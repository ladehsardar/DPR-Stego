"""DPR-Stego, Phase 5, step 2: let the code's own check choose the receiver.

HOW TO RUN (in the terminal, with .venv active):
    python phase5_selection.py

WHY
  In step 1 the clean-up helped after resizing and noise but not after blur or a median filter,
  and the receiver cannot see whether an image was blurred. But an LDPC decoder knows when it has
  succeeded: the decoded bits must pass all of the code's parity checks. So the receiver can try
  the cheap standard receiver first, and only if no message passes the check, try the clean-up,
  then the exact backwards run. A message is accepted only when it passes the check.

WHAT IT DOES
  No new images and no GPU: it reuses the values saved by phase3_messages.py, phase4_receiver.py
  and phase5_robustness.py, for all 8 channels, and compares three receivers:
    A  standard     the standard receiver only
    B  improved     the improved receiver only (clean-up; for PNG also the exact backwards run)
    C  selection    standard, then clean-up, then exact (where saved), stopping at the first
                    message that passes the check; at each stage calibrated, then confidence decoding
  The calibration tables are per kind of file (PNG, JPEG of a given quality, resized image): the
  receiver does not need to know about noise, blur or median filtering. It also counts how often a
  wrong message passes the check (this would be an undetected error).

TIME: about 5-15 minutes, using all CPU cores.
"""

# %% Step 1. Settings
CONFIG = {
    "ladder": [16, 12, 10, 8, 6, 5, 4, 3, 2, 1],    # repetition r + rate-1/2 LDPC
    "low_rates": ["1/3", "2/5"],                     # LDPC over all values (r = 1)
    "high_rates_png": ["9/16", "5/8", "11/16", "3/4"],
    "calibration_bins": 128,
    # approximate receiver time per image, from the Phase 4 tuning runs (RTX 4090):
    # standard = encoder + backwards run; clean-up = 300 Adam steps + backwards run; exact = 3 correction rounds
    "stage_seconds": {"standard": 2.0, "clean-up": 40.0, "exact": 12.0},
    "workers": "auto",
}

# %% Step 2. Imports and the saved results of Phases 3, 4 and 5
import os
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import json
import math
import multiprocessing
import time

import numpy as np

INTERACTIVE = "ipykernel" in sys.modules
import matplotlib
if not INTERACTIVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import tqdm as _tqdm_module
from scipy import stats
from tqdm.auto import tqdm

from dprstego import metrics, stego

_tqdm_module.tqdm.monitor_interval = 0  # no helper thread, so the decoding processes start cleanly

P3_DIR = PROJECT_DIR / "results" / "phase3_messages"
P4_DIR = PROJECT_DIR / "results" / "phase4_receiver"
P5_DIR = PROJECT_DIR / "results" / "phase5_robustness"
for _f in (P3_DIR / "run_info.json", P4_DIR / "run_info.json", P5_DIR / "run_info.json"):
    if not _f.exists():
        raise SystemExit(f"{_f} was not found. Finish phase3_messages.py, phase4_receiver.py and phase5_robustness.py first.")
with open(P3_DIR / "run_info.json", encoding="utf-8") as f:
    P3 = json.load(f)["config"]
with open(P4_DIR / "run_info.json", encoding="utf-8") as f:
    P4 = json.load(f)
with open(P5_DIR / "run_info.json", encoding="utf-8") as f:
    P5 = json.load(f)
N = min(P4["config"]["n_images"], P5["config"]["n_images"])
CH4 = ["png"] + [f"jpeg{q}" for q in P3["jpeg_qualities"]]
CH5 = list(P5["config"]["channels"])
CHANNELS = CH4 + CH5
# the kind of file the receiver sees: JPEG quality and image size are visible, noise/blur/median are not
FILE_KIND = {c: ("png file" if c == "png" else c) for c in CH4}
FILE_KIND.update({c: ("resized" if c.startswith("resize") else "png file") for c in CH5})


def load_phase3():
    parts = []
    for path in sorted((P3_DIR / "raw").glob("batch_*.npz")):
        with np.load(path) as d:
            parts.append({k: d[k] for k in ["idx", "bits"] + [f"zhat__{c}" for c in CH4]})
    idx = np.concatenate([p["idx"] for p in parts])
    order = np.argsort(idx)
    out = {k: np.concatenate([p[k] for p in parts])[order][:N] for k in parts[0] if k != "idx"}
    out["bits"] = out["bits"].reshape(N, -1)
    return out


def load_npz(folder, i, prefix=("zhat_",)):
    path = folder / "raw" / f"image_{i:03d}.npz"
    if not path.exists():
        raise SystemExit(f"{path} is missing: finish that run first.")
    with np.load(path) as d:
        return {k: d[k].ravel() for k in d.files if k.startswith(prefix)}


PH3 = load_phase3()
BITS = PH3["bits"]
N_VALUES = BITS.shape[1]
V4 = [load_npz(P4_DIR, i) for i in range(N)]
V5 = [load_npz(P5_DIR, i) for i in range(N)]
STAGES = ["standard", "clean-up", "exact"]


def stages_for(c):
    return STAGES if c in CH4 else STAGES[:2]  # the exact backwards run was saved for PNG and JPEG only


def values(i, c, stage):
    if c in CH4:
        if stage == "standard":
            return PH3[f"zhat__{c}"][i].ravel()
        return V4[i][("zhat_std__" if stage == "clean-up" else "zhat_exact__") + c]
    return V5[i][("zhat_std__" if stage == "standard" else "zhat_clean__") + c]


IMPROVED = {c: ("exact" if c == "png" else "clean-up") for c in CHANNELS}  # as proposed in Phases 4 and 5
OUT_DIR = PROJECT_DIR / "results" / "phase5_selection"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
print(f"{N} images, {N_VALUES} values each, channels: {', '.join(CHANNELS)}. Results folder: {OUT_DIR}")

# %% Step 3. Codes (LDPC only: repetition codes have no check) and calibration tables per kind of file
SEED = P3["ldpc_seed"]


def _k(frac):
    a, b = (int(x) for x in frac.split("/"))
    return N_VALUES * a // b


_codes = [stego.Code(N_VALUES, r, True, ldpc_seed=SEED) for r in CONFIG["ladder"]]
_codes += [stego.Code(N_VALUES, 1, True, ldpc_seed=SEED, ldpc_k=_k(f)) for f in CONFIG["low_rates"]]
HIGH = [stego.Code(N_VALUES, 1, True, ldpc_seed=SEED, ldpc_k=_k(f)) for f in CONFIG["high_rates_png"]]
CODES = sorted({c.name: c for c in _codes + HIGH if c.k >= 8}.values(), key=lambda c: c.k)
HIGH_NAMES = {c.name for c in HIGH}
CODES_FOR = {ch: [c for c in CODES if ch == "png" or c.name not in HIGH_NAMES] for ch in CHANNELS}
P3_NAMES = {f"rep{r}+LDPC" if ldpc else f"rep{r}" for r, ldpc in P3["codes"]}
MAIN_NAME = "rep{}+LDPC".format(P3["main_code"][0]) if P3["main_code"][1] else "rep{}".format(P3["main_code"][0])
KEY = stego.make_key(P3["key_label"])
PERM = stego.interleaver(KEY, N_VALUES)


def message_for(code, index):
    """As in Phase 3 for the Phase 3 codes; new codes add their size to the seed (as in phase4_analysis)."""
    seed = [P3["seed"], int(index), code.r, int(code.use_ldpc)]
    if code.name not in P3_NAMES:
        seed.append(code.k)
    return np.random.default_rng(seed).integers(0, 2, code.k).astype(np.uint8)


FOLD = np.arange(N) % 2
BINS = int(min(CONFIG["calibration_bins"], max(8, int(np.sum(FOLD == 0)) * N_VALUES // 1000)))
CAL = {}
for kind in sorted(set(FILE_KIND.values())):
    members = [c for c in CHANNELS if FILE_KIND[c] == kind]
    for stage in STAGES:
        have = [c for c in members if stage in stages_for(c)]
        if not have:
            continue
        v = {c: np.stack([values(i, c, stage) for i in range(N)]).astype(np.float64) for c in have}
        out = {c: np.empty((N, N_VALUES), dtype=np.float32) for c in have}
        for f in (0, 1):
            train, test = FOLD != f, FOLD == f
            vt = np.concatenate([v[c][train].ravel() for c in have])
            bt = np.concatenate([BITS[train].ravel() for _ in have])
            edges, table = metrics.binned_llr_table(vt, bt, BINS)
            for c in have:
                out[c][test] = metrics.apply_llr_table(v[c][test], edges, table)
        CAL.update({(c, stage): out[c] for c in have})
        del v
print("Calibration tables per kind of file:", ", ".join(sorted(set(FILE_KIND.values()))))

# %% Step 4. Decode every message with every receiver stage and both decoders (all CPU cores)
DECODERS = ["calibrated", "confidence"]


def decode_image(i):
    bits = BITS[i]
    keys = {}
    for code in CODES:
        msg = message_for(code, i)
        kb = (stego.keystream_bits(KEY, i, N_VALUES) if code.name == MAIN_NAME
              else stego.virtual_key_bits(bits, code, msg, PERM))
        keys[code.name] = (msg, kb)
    rows = []
    for c in CHANNELS:
        for stage in stages_for(c):
            zh, cal = values(i, c, stage), CAL[(c, stage)][i]
            for code in CODES_FOR[c]:
                msg, kb = keys[code.name]
                for d in DECODERS:
                    got, ok = stego.extract(cal if d == "calibrated" else zh, code, kb, PERM, True,
                                            max_iter=P3["ldpc_max_iter"], alpha=P3["ldpc_alpha"])
                    rows.append((i, c, stage, code.name, code.k, d, bool(np.array_equal(got, msg)), bool(ok)))
    return rows


WORKERS = (os.cpu_count() or 1) if CONFIG["workers"] == "auto" else int(CONFIG["workers"])
USE_FORK = WORKERS > 1 and "fork" in multiprocessing.get_all_start_methods()
if not USE_FORK:
    WORKERS = 1
print(f"Decoding with {WORKERS} CPU process(es). The progress bar moves once per image.")
ROWS, t0 = [], time.time()
if USE_FORK:
    with multiprocessing.get_context("fork").Pool(WORKERS) as pool:
        for rows in tqdm(pool.imap_unordered(decode_image, range(N)), total=N, desc="decoding"):
            ROWS.extend(rows)
else:
    for i in tqdm(range(N), desc="decoding"):
        ROWS.extend(decode_image(i))
T_DECODE = time.time() - t0
ATTEMPTS = (pd.DataFrame(ROWS, columns=["image", "channel", "stage", "code", "bits", "decoder", "success", "passed check"])
            .sort_values(["channel", "stage", "bits", "decoder", "image"]).reset_index(drop=True))

# %% Step 5. The three receivers: standard, improved, and selection by the check
SEC = CONFIG["stage_seconds"]
_grid = {key: g.sort_values("image") for key, g in ATTEMPTS.groupby(["channel", "code", "stage", "decoder"])}
policy_rows = []
for c in CHANNELS:
    order = [(s, d) for s in stages_for(c) for d in DECODERS]
    stage_cost = np.cumsum([SEC[s] for s in stages_for(c)])          # time spent once a stage is reached
    stage_of = np.array([stages_for(c).index(s) for s, _ in order])
    for code in CODES_FOR[c]:
        ok = np.stack([_grid[(c, code.name, s, d)]["success"].to_numpy(bool) for s, d in order])        # positions x images
        chk = np.stack([_grid[(c, code.name, s, d)]["passed check"].to_numpy(bool) for s, d in order])
        any_pass = chk.any(axis=0)
        first = np.where(any_pass, chk.argmax(axis=0), len(order) - 1)   # first message that passes the check
        sel_ok = any_pass & ok[first, np.arange(N)]
        sel_wrong = any_pass & ~ok[first, np.arange(N)]
        seconds = stage_cost[stage_of[first]]
        a = ok[order.index(("standard", "calibrated"))]
        b = ok[order.index((IMPROVED[c], "calibrated"))]
        for i in range(N):
            policy_rows.append({"channel": c, "code": code.name, "bits": code.k, "image": i,
                                "A standard": bool(a[i]), "B improved": bool(b[i]), "C selection": bool(sel_ok[i]),
                                "C wrong accepted": bool(sel_wrong[i]),
                                "C stage": order[first[i]][0] if any_pass[i] else "none", "C seconds": float(seconds[i])})
POLICY = pd.DataFrame(policy_rows)
POLICIES = ["A standard", "B improved", "C selection"]
# time of the single receivers, for comparison
COST_B = {c: SEC["clean-up"] + (SEC["exact"] if IMPROVED[c] == "exact" else 0.0) for c in CHANNELS}


def wilson(s, n, z=1.959964):
    p = s / n
    d = 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


MSR = POLICY.groupby(["channel", "code", "bits"])[POLICIES].mean().mul(100)
SECONDS = POLICY.groupby(["channel", "code", "bits"])["C seconds"].mean()


def largest(c, policy, level):
    t = MSR.loc[c][policy]
    ok = [b for (name, b), v in t.items() if v >= level]
    return max(ok) if ok else 0


BEST = {level: pd.DataFrame([{"channel": c, **{p: largest(c, p, level) for p in POLICIES}} for c in CHANNELS])
        .set_index("channel") for level in (95, 99)}


def mcnemar(a, b):
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = stats.binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return 100 * (only_a - only_b) / len(a), p


test_rows = []
for c in CHANNELS:
    for code in CODES_FOR[c]:
        t = POLICY[(POLICY.channel == c) & (POLICY.code == code.name)]
        row = {"channel": c, "code": code.name, "bits": code.k}
        for other in ("B improved", "A standard"):
            row[f"C vs {other}: points"], row[f"C vs {other}: p"] = mcnemar(t["C selection"].values, t[other].values)
        test_rows.append(row)
TESTS = pd.DataFrame(test_rows)

passed = ATTEMPTS[ATTEMPTS["passed check"]]
UNDETECTED = {"decodes": len(ATTEMPTS), "passed the check": len(passed),
              "passed but wrong": int((~passed["success"]).sum()),
              "selection: messages accepted but wrong": int(POLICY["C wrong accepted"].sum()),
              "selection: messages decided": int(len(POLICY))}

# %% Step 6. Figure
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#7f7f7f"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlecolor": INK, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
NAMES = {"png": "PNG", "resize50": "Resize to 50%", "noise5": "Gaussian noise 0.05", "blur3": "Gaussian blur 3x3",
         "median3": "Median filter 3x3", **{f"jpeg{q}": f"JPEG {q}" for q in P3["jpeg_qualities"]}}
ncol = 4
nrow = math.ceil(len(CHANNELS) / ncol)
fig, axes = plt.subplots(nrow, ncol, figsize=(3.5 * ncol, 3.2 * nrow), sharey=True, squeeze=False)
for ax in axes.ravel()[len(CHANNELS):]:
    ax.axis("off")
for ax, c in zip(axes.ravel(), CHANNELS):
    ax.axhline(95, color=INK2, lw=0.8, ls=":", zorder=1, label="95% success")
    t = MSR.loc[c].sort_index(level="bits")
    x = t.index.get_level_values("bits")
    for p, color, ls, mk, label in (("A standard", GRAY, "--", "o", "A: standard receiver"),
                                    ("B improved", BLUE, "-", "s", "B: improved receiver"),
                                    ("C selection", ORANGE, "-", "^", "C: selection by the LDPC check")):
        ax.plot(x, t[p].values, ls=ls, color=color, marker=mk, ms=4.5, lw=1.6, label=label, zorder=3,
                markeredgecolor="white", markeredgewidth=0.6)
    ax.set_xscale("log", base=2)
    ticks = sorted({v for v in (512, 1024, 2048, 4096, 8192) if v <= N_VALUES} | ({N_VALUES * 3 // 4} if c == "png" else set()))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{v / 1024:g}k" if v >= 1024 else str(v) for v in ticks])
    ax.minorticks_off()
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_title(NAMES.get(c, c))
    ax.set_ylim(-3, 103)
for ax in axes[:, 0]:
    ax.set_ylabel("message success rate (%)")
for ax in axes[-1]:
    ax.set_xlabel("message bits per image")
axes[0][0].legend(frameon=False, fontsize=7, loc="lower left")
fig.suptitle("Calibrated decoding with one receiver (A, B) or with the receiver chosen by the code's check (C)", y=1.01, color=INK)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig1_selection.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.show() if INTERACTIVE else plt.close(fig)

# %% Step 7. Save everything and print the summary
ATTEMPTS.to_csv(OUT_DIR / "attempts_per_image.csv", index=False)
POLICY.to_csv(OUT_DIR / "receivers_per_image.csv", index=False)
_tab = POLICY.groupby(["channel", "code", "bits"])[POLICIES].agg(["sum", "size"])
rows = []
for (c, name, bits), r in _tab.iterrows():
    for p in POLICIES:
        s, n = int(r[(p, "sum")]), int(r[(p, "size")])
        lo, hi = wilson(s, n)
        rows.append({"channel": c, "code": name, "bits": bits, "receiver": p, "successes": s, "images": n,
                     "success %": 100 * s / n, "low 95%": lo, "high 95%": hi,
                     "mean seconds": SECONDS.loc[(c, name, bits)] if p == "C selection" else
                     (SEC["standard"] if p == "A standard" else COST_B[c])})
pd.DataFrame(rows).round(3).to_csv(OUT_DIR / "success_table.csv", index=False)
TESTS.to_csv(OUT_DIR / "tests.csv", index=False)
with open(OUT_DIR / "run_info.json", "w", encoding="utf-8") as f:
    json.dump({"config": CONFIG, "images": N, "channels": CHANNELS, "file_kind": FILE_KIND, "improved": IMPROVED,
               "calibration_bins": BINS, "workers": WORKERS, "decoding_seconds": T_DECODE,
               "undetected": UNDETECTED}, f, indent=2)


def channel_table(c):
    t = MSR.loc[c].sort_index(level="bits").round(1)
    t.columns = ["A standard", "B improved", "C selection"]
    t["C seconds"] = SECONDS.loc[c].sort_index(level="bits").round(1).values
    tt = TESTS[TESTS.channel == c].set_index("code")
    t["C vs B"] = [f"{tt.loc[n, 'C vs B improved: points']:+.1f} (p={tt.loc[n, 'C vs B improved: p']:.3f})" for n, _ in t.index]
    t.index = [f"{b} ({n})" for n, b in t.index]
    return t


stage_share = (POLICY.groupby("channel")["C stage"].value_counts(normalize=True).mul(100).round(1)
               .unstack(fill_value=0.0).reindex(index=CHANNELS, columns=STAGES + ["none"], fill_value=0.0))
parts = [
    "DPR-Stego Phase 5, step 2: choosing the receiver with the code's own check",
    f"{N} images | {len(CHANNELS)} channels | decoding took {T_DECODE / 60:.1f} min on {WORKERS} CPU process(es)",
    "Receivers (all with calibrated decoding; tables per kind of file: " + ", ".join(sorted(set(FILE_KIND.values()))) + "):",
    "  A standard   standard receiver only (about {:g} s per image)".format(SEC["standard"]),
    "  B improved   " + ", ".join(f"{c} = {'clean-up + exact' if IMPROVED[c] == 'exact' else 'clean-up'}" for c in CHANNELS)
    + " (about {:g}-{:g} s)".format(SEC["clean-up"], SEC["clean-up"] + SEC["exact"]),
    "  C selection  standard, then clean-up, then exact (saved for PNG and JPEG only); at each stage calibrated,",
    "               then confidence decoding; the first message that passes the LDPC check is accepted",
    "",
    "1. Wrong messages that pass the LDPC check (undetected errors)",
    f"   all decodes: {UNDETECTED['passed but wrong']} wrong among {UNDETECTED['passed the check']:,} that passed the check "
    f"({UNDETECTED['decodes']:,} decodes)",
    f"   selection (C): {UNDETECTED['selection: messages accepted but wrong']} wrong among "
    f"{UNDETECTED['selection: messages decided']:,} messages",
    "",
    "2. Largest message with at least 95% success (bits per image)",
    BEST[95].to_string(),
    "",
    "3. Largest message with at least 99% success (bits per image)",
    BEST[99].to_string(),
    "",
    "4. Where selection (C) stopped (% of all messages, all sizes)",
    stage_share.to_string(),
    "",
    "5. Message success rate (%) per channel; C seconds = average receiver time with selection;",
    "   C vs B = paired difference in points (exact McNemar p-value)",
]
for c in CHANNELS:
    parts += ["", f"   {NAMES.get(c, c)}", channel_table(c).to_string()]
summary = "\n".join(parts)
with open(OUT_DIR / "summary.txt", "w", encoding="utf-8") as f:
    f.write(summary + "\n")
print(summary)
print("\nAll results are in:", OUT_DIR)
