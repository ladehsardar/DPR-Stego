"""DPR-Stego, Phase 4, step 4: a closer look at the saved Phase 4 results.

HOW TO RUN (in the terminal, with .venv active):
    python phase4_analysis.py

WHAT IT DOES
  No new images and no GPU: it reads the recovered values saved by phase3_messages.py and
  phase4_receiver.py and decodes them again, with three additions:
    1. a finer ladder of message sizes, from 512 to 12,288 bits per image: in-between sizes
       for every channel, and LDPC codes of rate 9/16 to 3/4 for PNG (in step 3 the PNG
       receiver already reached our largest code, so its limit is still unknown);
    2. a third decoder, "calibrated": like confidence decoding, but the confidence of each
       value is read from a table measured on the other half of the images (two-fold
       cross-validation, so no image is decoded with a table made from itself);
    3. information per hidden value (a measure that does not depend on the codes),
       95% intervals and paired tests for the main comparisons.

TIME: about 10-30 minutes, using all CPU cores.
"""

# %% Step 1. Settings
CONFIG = {
    "ladder": [16, 12, 10, 8, 6, 5, 4, 3, 2, 1],    # repetition r + rate-1/2 LDPC, every channel
    "low_rates": ["1/3", "2/5"],                     # LDPC codes over all values (r = 1), every channel
    "high_rates": ["9/16", "5/8", "11/16", "3/4"],   # LDPC codes over all values (r = 1), PNG only
    "calibration_bins": 128,
    "workers": "auto",                               # CPU processes for decoding ("auto" = all cores)
}

# %% Step 2. Imports and the saved results of Phases 3 and 4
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
from scipy import optimize, stats
from tqdm.auto import tqdm

from dprstego import metrics, stego

_tqdm_module.tqdm.monitor_interval = 0  # no helper thread, so the decoding processes start cleanly

P3_DIR = PROJECT_DIR / "results" / "phase3_messages"
P4_DIR = PROJECT_DIR / "results" / "phase4_receiver"
for _f in (P3_DIR / "run_info.json", P4_DIR / "run_info.json"):
    if not _f.exists():
        raise SystemExit(f"{_f} was not found. Finish phase3_messages.py and phase4_receiver.py first.")
with open(P3_DIR / "run_info.json", encoding="utf-8") as f:
    P3 = json.load(f)["config"]
with open(P4_DIR / "run_info.json", encoding="utf-8") as f:
    P4 = json.load(f)
N = P4["config"]["n_images"]
PROPOSED = P4["proposed"]
CHANNELS = ["png"] + [f"jpeg{q}" for q in P3["jpeg_qualities"]]


def load_phase3():
    parts = []
    for path in sorted((P3_DIR / "raw").glob("batch_*.npz")):
        with np.load(path) as d:
            parts.append({k: d[k] for k in d.files})
    idx = np.concatenate([p["idx"] for p in parts])
    order = np.argsort(idx)
    keys = ["bits"] + [f"zhat__{c}" for c in CHANNELS]
    out = {k: np.concatenate([p[k] for p in parts])[order][:N] for k in keys}
    out["bits"] = out["bits"].reshape(N, -1)
    return out


def load_phase4(i):
    path = P4_DIR / "raw" / f"image_{i:03d}.npz"
    if not path.exists():
        raise SystemExit(f"{path} is missing: finish phase4_receiver.py first.")
    with np.load(path) as d:
        return {k: d[k] for k in d.files if k.startswith("zhat_")}


PH3 = load_phase3()
NEW = [load_phase4(i) for i in range(N)]
N_VALUES = PH3["bits"].shape[1]
BITS = PH3["bits"]
RECEIVERS = ["Phase 3 receiver", "clean-up + standard", "clean-up + exact"]
DECODERS = ["plain 0/1", "confidence", "calibrated"]


def values(i, c, receiver):
    """Recovered noise values (flat) of image i, channel c, for one receiver."""
    if receiver == "Phase 3 receiver":
        return PH3[f"zhat__{c}"][i].ravel()
    return NEW[i][("zhat_exact__" if receiver == "clean-up + exact" else "zhat_std__") + c].ravel()


OUT_DIR = PROJECT_DIR / "results" / "phase4_analysis"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
print(f"{N} images, {N_VALUES} values each. Results folder: {OUT_DIR}")

# %% Step 3. The codes: a finer ladder of message sizes
SEED = P3["ldpc_seed"]


def _k(frac):
    a, b = (int(x) for x in frac.split("/"))
    return N_VALUES * a // b


_codes = [stego.Code(N_VALUES, r, True, ldpc_seed=SEED) for r in CONFIG["ladder"]]
_codes += [stego.Code(N_VALUES, 1, True, ldpc_seed=SEED, ldpc_k=_k(f)) for f in CONFIG["low_rates"]]
HIGH = [stego.Code(N_VALUES, 1, True, ldpc_seed=SEED, ldpc_k=_k(f)) for f in CONFIG["high_rates"]]
CODES = sorted({c.name: c for c in _codes + HIGH if c.k >= 8}.values(), key=lambda c: c.k)
HIGH_NAMES = {c.name for c in HIGH}
CODES_FOR = {ch: [c for c in CODES if ch == "png" or c.name not in HIGH_NAMES] for ch in CHANNELS}
P3_NAMES = {f"rep{r}+LDPC" if ldpc else f"rep{r}" for r, ldpc in P3["codes"]}
MAIN_NAME = "rep{}+LDPC".format(P3["main_code"][0]) if P3["main_code"][1] else "rep{}".format(P3["main_code"][0])
KEY = stego.make_key(P3["key_label"])
PERM = stego.interleaver(KEY, N_VALUES)


def message_for(code, index):
    """As in Phase 3 for the Phase 3 codes; new codes add their size to the seed."""
    seed = [P3["seed"], int(index), code.r, int(code.use_ldpc)]
    if code.name not in P3_NAMES:
        seed.append(code.k)
    return np.random.default_rng(seed).integers(0, 2, code.k).astype(np.uint8)


print("Message sizes (bits per image):", ", ".join(f"{c.k} ({c.name})" for c in CODES))

# %% Step 4. Calibration tables (two-fold) and information per hidden value
FOLD = np.arange(N) % 2  # images 0, 2, 4, ... and 1, 3, 5, ...
n_cal_values = int(np.sum(FOLD == 0)) * N_VALUES
BINS = int(min(CONFIG["calibration_bins"], max(8, n_cal_values // 1000)))
CAL = {}
info_rows = []
rng = np.random.default_rng(0)
for c in CHANNELS:
    for rname in RECEIVERS:
        v = np.stack([values(i, c, rname) for i in range(N)]).astype(np.float64)
        cal = np.empty_like(v, dtype=np.float32)
        lin = np.empty_like(v)
        for f in (0, 1):
            train, test = FOLD != f, FOLD == f
            vt, bt = v[train].ravel(), BITS[train].ravel()
            edges, table = metrics.binned_llr_table(vt, bt, BINS)
            cal[test] = metrics.apply_llr_table(v[test], edges, table)
            pick = rng.choice(vt.size, size=min(vt.size, 500_000), replace=False)
            fit = optimize.minimize_scalar(lambda s: -metrics.rate(math.exp(s) * vt[pick], bt[pick]),
                                           bounds=(-7.0, 7.0), method="bounded")
            lin[test] = math.exp(fit.x) * v[test]
        CAL[(c, rname)] = cal
        flips = float(np.mean((v > 0) != (BITS == 1)))
        r_hard = 1.0 - metrics.h2(flips)
        r_lin = metrics.rate(lin.ravel(), BITS.ravel())
        r_cal = metrics.rate(cal.ravel().astype(np.float64), BITS.ravel())
        info_rows.append({"channel": c, "receiver": rname, "flip rate": flips, "plain 0/1": r_hard,
                          "confidence": r_lin, "calibrated": r_cal,
                          "confidence gain %": 100 * (r_lin / r_hard - 1) if r_hard > 0 else np.nan,
                          "calibrated gain %": 100 * (r_cal / r_hard - 1) if r_hard > 0 else np.nan})
        del v, lin
INFO = pd.DataFrame(info_rows).set_index(["channel", "receiver"])
print(INFO.round(4).to_string())

# %% Step 5. Decode every message again (all CPU cores)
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
        for rname in RECEIVERS:
            zh = values(i, c, rname)
            cal = CAL[(c, rname)][i]
            for code in CODES_FOR[c]:
                msg, kb = keys[code.name]
                for d in DECODERS:
                    got, _ = stego.extract(cal if d == "calibrated" else zh, code, kb, PERM, d != "plain 0/1",
                                           max_iter=P3["ldpc_max_iter"], alpha=P3["ldpc_alpha"])
                    rows.append((i, c, rname, code.name, code.k, d, bool(np.array_equal(got, msg))))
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
RESULTS = (pd.DataFrame(ROWS, columns=["image", "channel", "receiver", "code", "bits", "decoder", "success"])
           .sort_values(["channel", "receiver", "bits", "decoder", "image"]).reset_index(drop=True))

# Check: the codes shared with step 3 must give exactly the same results there
old = pd.read_csv(P4_DIR / "results_per_image.csv")
old = old[old["code"].isin(set(RESULTS["code"])) & old["decoder"].isin(["plain 0/1", "confidence"])]
both = old.merge(RESULTS, on=["image", "channel", "receiver", "code", "decoder"], suffixes=("_old", "_new"))
SAME = int((both["success_old"].astype(bool) == both["success_new"].astype(bool)).sum())
CHECK = f"{SAME} of {len(both)} shared results identical" + ("" if SAME == len(both) else "  <-- NOT ALL: report this")
print("Check against phase4_receiver.py:", CHECK)

# %% Step 6. Success rates with 95% intervals, largest reliable messages, paired tests
def wilson(s, n, z=1.959964):
    p = s / n
    d = 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


g = RESULTS.groupby(["channel", "receiver", "code", "bits", "decoder"])["success"]
TABLE = pd.DataFrame({"successes": g.sum(), "images": g.size()}).reset_index()
TABLE["success %"] = 100 * TABLE["successes"] / TABLE["images"]
TABLE[["low 95%", "high 95%"]] = [wilson(s, n) for s, n in zip(TABLE["successes"], TABLE["images"])]


def msr(c, rname, d):
    t = TABLE[(TABLE.channel == c) & (TABLE.receiver == rname) & (TABLE.decoder == d)]
    return t.set_index("bits")["success %"].sort_index()


def largest(c, rname, d, level):
    s = msr(c, rname, d)
    ok = s[s >= level]
    return int(ok.index.max()) if len(ok) else 0


BEST = {level: pd.DataFrame([{"channel": c, "receiver": r, **{d: largest(c, r, d, level) for d in DECODERS}}
                             for c in CHANNELS for r in RECEIVERS]).set_index(["channel", "receiver"])
        for level in (95, 99)}


def paired(c, ra, da, rb, db):
    """Exact McNemar test: A vs B on the same images. Returns (difference in points, p-value) per size."""
    out = {}
    for code in CODES_FOR[c]:
        a = RESULTS[(RESULTS.channel == c) & (RESULTS.receiver == ra) & (RESULTS.decoder == da) & (RESULTS.code == code.name)]
        b = RESULTS[(RESULTS.channel == c) & (RESULTS.receiver == rb) & (RESULTS.decoder == db) & (RESULTS.code == code.name)]
        a = a.set_index("image")["success"].astype(bool)
        b = b.set_index("image")["success"].astype(bool).reindex(a.index)
        only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
        p = stats.binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        out[code.k] = (100 * (only_a - only_b) / len(a), p)
    return out


test_rows = []
for c in CHANNELS:
    pr = PROPOSED[c]
    tests = {"receiver gain (confidence)": paired(c, pr, "confidence", "Phase 3 receiver", "confidence"),
             "calibration gain": paired(c, pr, "calibrated", pr, "confidence"),
             "confidence gain": paired(c, pr, "confidence", pr, "plain 0/1")}
    for code in CODES_FOR[c]:
        row = {"channel": c, "bits": code.k, "code": code.name}
        for name, res in tests.items():
            row[f"{name}: points"], row[f"{name}: p"] = res[code.k]
        test_rows.append(row)
TESTS = pd.DataFrame(test_rows)

# %% Step 7. Figures
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#7f7f7f"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlecolor": INK, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
NAMES = {"png": "PNG", **{f"jpeg{q}": f"JPEG {q}" for q in P3["jpeg_qualities"]}}

fig, axes = plt.subplots(1, len(CHANNELS), figsize=(3.5 * len(CHANNELS), 3.6), sharey=True, squeeze=False)
for ax, c in zip(axes[0], CHANNELS):
    ax.axhline(95, color=INK2, lw=0.8, ls=":", zorder=1, label="95% success")
    # colour = decoder (as in fig2); dashed = Phase 3 receiver, solid = improved receiver
    lines = [("Phase 3 receiver", "plain 0/1", GRAY, "--", "o", 0.8, "Phase 3 receiver, plain 0/1"),
             ("Phase 3 receiver", "confidence", BLUE, "--", "s", 0.8, "Phase 3 receiver, confidence"),
             (PROPOSED[c], "plain 0/1", GRAY, "-", "o", 1.0, "improved receiver, plain 0/1"),
             (PROPOSED[c], "confidence", BLUE, "-", "s", 1.0, "improved receiver, confidence"),
             (PROPOSED[c], "calibrated", ORANGE, "-", "^", 1.0, "improved receiver, calibrated")]
    for rname, d, color, ls, mk, alpha, label in lines:
        s = msr(c, rname, d)
        ax.plot(s.index, s.values, ls=ls, color=color, marker=mk, ms=4.5, lw=1.6, alpha=alpha, label=label,
                zorder=3, markeredgecolor="white", markeredgewidth=0.6)
    ax.set_xscale("log", base=2)
    ticks = sorted({t for t in (512, 1024, 2048, 4096, 8192) if t <= N_VALUES} | ({N_VALUES * 3 // 4} if c == "png" else set()))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t / 1024:g}k" if t >= 1024 else str(t) for t in ticks])
    ax.minorticks_off()
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_title(NAMES[c])
    ax.set_xlabel("message bits per image")
    ax.set_ylim(-3, 103)
axes[0][0].set_ylabel("message success rate (%)")
axes[0][0].legend(frameon=False, fontsize=7, loc="lower left")
fig.suptitle("Share of images whose whole message came back", y=1.02, color=INK)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig1_ladder.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.show() if INTERACTIVE else plt.close(fig)

fig, axes = plt.subplots(1, len(CHANNELS), figsize=(3.5 * len(CHANNELS), 2.4), sharey=True, sharex=True, squeeze=False)
for ax, c in zip(axes[0], CHANNELS):
    for y, rname in enumerate(RECEIVERS[::-1]):
        row = INFO.loc[(c, rname)]
        span = [row["plain 0/1"], row["confidence"], row["calibrated"]]
        ax.plot([min(span), max(span)], [y, y], color=GRID, lw=2, zorder=1)
        for d, color, mk in (("plain 0/1", GRAY, "o"), ("confidence", BLUE, "s"), ("calibrated", ORANGE, "^")):
            ax.plot(row[d], y, marker=mk, color=color, ms=6.5, ls="none", zorder=3, markeredgecolor="white",
                    markeredgewidth=0.6, label=d if (c == CHANNELS[0] and y == 0) else None)
    ax.set_yticks(range(len(RECEIVERS)))
    ax.set_yticklabels(RECEIVERS[::-1])
    ax.set_ylim(-0.6, len(RECEIVERS) - 0.4)
    ax.grid(True, axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_title(NAMES[c])
    ax.set_xlabel("bits per hidden value")
fig.suptitle("Information each hidden value delivers, by receiver and decoder", y=1.04, color=INK)
plt.tight_layout()
fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3,
           frameon=False, fontsize=8, title="decoder", title_fontsize=8)
fig.savefig(FIG_DIR / "fig2_information.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.show() if INTERACTIVE else plt.close(fig)

# %% Step 8. Save everything and print the summary
RESULTS.to_csv(OUT_DIR / "results_per_image.csv", index=False)
TABLE.round(2).to_csv(OUT_DIR / "success_table.csv", index=False)
INFO.round(5).to_csv(OUT_DIR / "information.csv")
TESTS.to_csv(OUT_DIR / "tests.csv", index=False)
with open(OUT_DIR / "run_info.json", "w", encoding="utf-8") as f:
    json.dump({"config": CONFIG, "images": N, "values_per_image": N_VALUES, "calibration_bins": BINS,
               "codes": [{"name": c.name, "bits": c.k, "r": c.r} for c in CODES], "workers": WORKERS,
               "decoding_seconds": T_DECODE, "check": CHECK, "proposed": PROPOSED}, f, indent=2)


def ladder_table(c):
    cols = {}
    for rname, short in (("Phase 3 receiver", "P3"), (PROPOSED[c], "new")):
        for d, ds in zip(DECODERS, ("0/1", "conf", "cal")):
            cols[f"{short} {ds}"] = msr(c, rname, d)
    other = "clean-up + standard" if PROPOSED[c] == "clean-up + exact" else "clean-up + exact"
    cols[f"{'std' if 'standard' in other else 'exact'} conf"] = msr(c, other, "confidence")
    t = pd.DataFrame(cols)
    t.index = [f"{b} ({next(x.name for x in CODES if x.k == b)})" for b in t.index]
    return t.round(1)


def tests_table(c):
    t = TESTS[TESTS.channel == c].set_index("bits")
    out = pd.DataFrame(index=t.index)
    for name, short in (("receiver gain (confidence)", "receiver"), ("calibration gain", "calibration"),
                        ("confidence gain", "confidence")):
        out[short] = [f"{d:+.1f} (p={p:.3f})" for d, p in zip(t[f"{name}: points"], t[f"{name}: p"])]
    return out


_info = INFO.copy()
_info[["flip rate", "plain 0/1", "confidence", "calibrated"]] = _info[["flip rate", "plain 0/1", "confidence", "calibrated"]].round(4)
_info[["confidence gain %", "calibrated gain %"]] = _info[["confidence gain %", "calibrated gain %"]].round(1)
parts = [
    "DPR-Stego Phase 4, step 4: closer look at the saved results (no new images)",
    f"{N} images | {len(CODES)} message sizes | decoding took {T_DECODE / 60:.1f} min on {WORKERS} CPU process(es)",
    f"Check against phase4_receiver.py: {CHECK}",
    "Improved (proposed) receiver: " + ", ".join(f"{c} = {PROPOSED[c]}" for c in CHANNELS),
    f"Calibrated decoder: LLR table with {BINS} bins, measured on the other half of the images",
    "",
    f"1. Information per hidden value (bits; x {N_VALUES:,} = bits per image an ideal code could carry)",
    _info.to_string(),
    "",
    "2. Largest message with at least 95% success (bits per image)",
    BEST[95].to_string(),
    "",
    "3. Largest message with at least 99% success (bits per image)",
    BEST[99].to_string(),
    "",
    "4. Message success rate (%) on the finer ladder (P3 = Phase 3 receiver, new = improved receiver;",
    "   0/1 = plain, conf = confidence, cal = calibrated; last column = the other clean-up receiver)",
]
for c in CHANNELS:
    parts += ["", f"   {NAMES[c]}", ladder_table(c).to_string()]
parts += ["", "5. Paired tests on the same images, improved receiver (difference in points, exact McNemar p-value)",
          "   receiver = improved vs Phase 3 receiver (both confidence); calibration = calibrated vs confidence;",
          "   confidence = confidence vs plain 0/1"]
for c in CHANNELS:
    parts += ["", f"   {NAMES[c]}", tests_table(c).to_string()]
summary = "\n".join(parts)
with open(OUT_DIR / "summary.txt", "w", encoding="utf-8") as f:
    f.write(summary + "\n")
print(summary)
print("\nAll results are in:", OUT_DIR)
