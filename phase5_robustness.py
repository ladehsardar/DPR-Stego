"""DPR-Stego, Phase 5, step 1: robustness to other common image changes.

HOW TO RUN (in the terminal, with .venv active):
    python phase5_robustness.py

WHAT IT DOES
  It regenerates the 200 Phase 3 test images (same hidden messages) and changes each image in
  four ways that related papers also test (Gaussian Shading, RF-Stego/CIF):
    resize50   downscaled to half size (256 x 256, bilinear)
    noise5     Gaussian noise with standard deviation 0.05 of the pixel range
    blur3      Gaussian blur, 3 x 3 kernel, sigma 0.8
    median3    median filter, 3 x 3
  Each changed image is read by two receivers:
    standard    VAE encoder, then the standard backwards run (the Phase 3 receiver)
    clean-up    the Phase 4 clean-up (300 Adam steps), then the standard backwards run. The
                receiver sees the image size, so for resize50 the clean-up models the downscaling;
                noise, blur and median filtering are unknown to the receiver (plain clean-up).
  Then it decodes with plain, confidence and calibrated decoding, as in phase4_analysis.py, on
  the same ladder of message sizes, plus the repetition-only codes of Gaussian Shading style.
  It also saves the 200 generated images as PNG files, for later analyses and figures.

TIME: about 10 hours on an RTX 4090 (about 3 minutes per image). Start it in the evening.
  You can stop it with Ctrl+C and run the same command later: finished images are kept.
"""

# %% Step 1. Settings
CONFIG = {
    "n_images": 200,
    "channels": ["resize50", "noise5", "blur3", "median3"],
    "noise_std": 0.05,            # noise5: fraction of the pixel range
    "blur_sigma": 0.8,            # blur3: Gaussian 3 x 3 kernel
    "channel_seed": 5050,         # seed of the added noise
    "refine_steps": 300,
    "lr": 0.03,                   # the Phase 4 setting of the plain clean-up
    "refine_tf32": True,
    "regen_checks": 3,
    "ladder": [16, 12, 10, 8, 6, 5, 4, 3, 2, 1],   # repetition r + rate-1/2 LDPC
    "low_rates": ["1/3", "2/5"],                   # LDPC over all values (r = 1)
    "repetition": [64, 32],                        # repetition only (Gaussian Shading style)
    "calibration_bins": 128,
    "workers": "auto",
    "allow_cpu": False,
}

# %% Step 2. Imports, GPU check, folders and the Phase 3 results
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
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
import torch
import torch.nn.functional as F
import tqdm as _tqdm_module
from PIL import Image, ImageFilter
from scipy import optimize, stats
from tqdm.auto import tqdm

from dprstego import core, metrics, stego

_tqdm_module.tqdm.monitor_interval = 0  # no helper thread, so the decoding processes start cleanly

DEVICE = core.pick_device()
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}, {core.gpu_memory_gb():.1f} GB")
elif CONFIG["allow_cpu"]:
    print("No GPU found: running on the CPU because allow_cpu is True (for testing the code only).")
else:
    raise SystemExit("PyTorch cannot see an NVIDIA GPU. Run  python check_setup.py  and follow its advice.")
core.full_precision()

P3_DIR = PROJECT_DIR / "results" / "phase3_messages"
if not (P3_DIR / "run_info.json").exists():
    raise SystemExit("Phase 3 results were not found. Run  python phase3_messages.py  first.")
with open(P3_DIR / "run_info.json", encoding="utf-8") as f:
    P3 = json.load(f)["config"]
with open(P3_DIR / "prompts.json", encoding="utf-8") as f:
    PROMPTS = json.load(f)
N = CONFIG["n_images"]
if N > P3["n_images"]:
    raise SystemExit(f"Phase 3 has only {P3['n_images']} images; set n_images to at most that.")


def load_phase3():
    parts = []
    for path in sorted((P3_DIR / "raw").glob("batch_*.npz")):
        with np.load(path) as d:
            parts.append({k: d[k] for k in ("idx", "bits", "z_T", "zhat__png")})
    idx = np.concatenate([p["idx"] for p in parts])
    order = np.argsort(idx)
    if not np.array_equal(idx[order][:N], np.arange(N)):
        raise SystemExit("Some Phase 3 images are missing: finish Phase 3 first.")
    out = {k: np.concatenate([p[k] for p in parts])[order][:N] for k in ("bits", "z_T", "zhat__png")}
    out["bits"] = out["bits"].reshape(N, -1)
    return out


PH3 = load_phase3()
CHANNELS = list(CONFIG["channels"])
STEPS = P3["num_steps"]
H, W = P3["height"], P3["width"]

OUT_DIR = PROJECT_DIR / "results" / "phase5_robustness"
RAW_DIR, FIG_DIR, IMG_DIR = OUT_DIR / "raw", OUT_DIR / "figures", OUT_DIR / "images"
for _d in (RAW_DIR, FIG_DIR, IMG_DIR):
    _d.mkdir(parents=True, exist_ok=True)
_keys = ("n_images", "channels", "noise_std", "blur_sigma", "channel_seed", "refine_steps", "lr", "refine_tf32")
_settings = {"config": {k: CONFIG[k] for k in _keys}, "phase3": P3}
_settings_file = RAW_DIR / "settings.json"
if _settings_file.exists():
    with open(_settings_file, encoding="utf-8") as f:
        if json.load(f) != json.loads(json.dumps(_settings)):
            raise SystemExit("results/phase5_robustness/raw holds results made with different settings. "
                             "Rename or delete that folder, then run again.")
else:
    with open(_settings_file, "w", encoding="utf-8") as f:
        json.dump(_settings, f, indent=1)
print("Results folder:", OUT_DIR)

# %% Step 3. The image changes (channels) and the receiver's model of them
def _gauss3(sigma):
    k = np.exp(-np.array([-1.0, 0.0, 1.0]) ** 2 / (2.0 * sigma * sigma))
    return k / k.sum()


def apply_channel(image, name, index):
    """The change an image undergoes on its way to the receiver (8-bit RGB in, 8-bit RGB out)."""
    if name == "resize50":
        h, w = image.shape[:2]
        return np.asarray(Image.fromarray(image).resize((w // 2, h // 2), Image.BILINEAR))
    if name == "noise5":
        rng = np.random.default_rng([CONFIG["channel_seed"], int(index)])
        noisy = image.astype(np.float64) + rng.normal(0.0, CONFIG["noise_std"] * 255.0, image.shape)
        return np.clip(np.round(noisy), 0, 255).astype(np.uint8)
    if name == "blur3":
        k = _gauss3(CONFIG["blur_sigma"])
        x = np.pad(image.astype(np.float64), ((1, 1), (1, 1), (0, 0)), mode="reflect")
        x = k[0] * x[:-2] + k[1] * x[1:-1] + k[2] * x[2:]
        x = k[0] * x[:, :-2] + k[1] * x[:, 1:-1] + k[2] * x[:, 2:]
        return np.clip(np.round(x), 0, 255).astype(np.uint8)
    if name == "median3":
        return np.asarray(Image.fromarray(image).filter(ImageFilter.MedianFilter(3)))
    raise ValueError(f"unknown channel {name}")


def full_size(received):
    """What the receiver feeds to the VAE encoder: the image, enlarged back if it was made smaller."""
    if received.shape[:2] == (H, W):
        return received
    return np.asarray(Image.fromarray(received).resize((W, H), Image.BICUBIC))


def forward_model(name, received):
    """The receiver's differentiable model of the change, used inside the clean-up."""
    if received.shape[:2] != (H, W):  # the receiver sees that the image was made smaller
        size = received.shape[:2]
        return lambda x: F.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False)
    return None  # noise, blur and median filtering are invisible to the receiver


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)


# %% Step 4. Load the model and run the self-tests
SD = core.load_sd(P3["model_id"], DEVICE)
LATENT_SHAPE = SD.latent_shape(H, W)
N_VALUES = int(np.prod(LATENT_SHAPE))
_err = core.ddim_self_test(SD, LATENT_SHAPE, STEPS)
if _err > 1e-3:
    raise SystemExit(f"DDIM self-test failed ({_err:.1e}): stop and report this.")
stego.self_test(verbose=False)
print("Self-tests passed.")

# %% Step 5. The main run: regenerate each image, change it, read it back
def process_image(i):
    rec = {}
    cond = SD.text_embeddings([PROMPTS[i]["prompt"]])
    uncond = SD.text_embeddings([""])
    z_T = torch.from_numpy(PH3["z_T"][i][None].astype(np.float32)).to(DEVICE)
    z_0 = SD.ddim_sample(z_T, SD.eps_fn(cond, uncond, P3["guidance_scale"]), STEPS)
    image = SD.decode_to_uint8(z_0)[0]
    eps_std = SD.eps_fn(cond, uncond, P3["inversion_guidance"])

    if i < CONFIG["regen_checks"]:  # is this exactly the Phase 3 image?
        zh = SD.ddim_invert(SD.encode_uint8([image]), eps_std, STEPS).cpu().numpy()[0]
        saved = PH3["zhat__png"][i]
        rec["regen_check"] = np.array([np.abs(zh - saved).max(), np.mean((zh > 0) == (saved > 0))])
        if rec["regen_check"][1] < 0.99:
            raise SystemExit(f"Image {i} does not match the Phase 3 image (only {rec['regen_check'][1]:.1%} "
                             "of the signs agree). Stop here and send this message.")
    Image.fromarray(image).save(IMG_DIR / f"image_{i:03d}.png")

    for c in CHANNELS:
        received = apply_channel(image, c, i)
        rec[f"psnr__{c}"] = np.array(psnr(image, full_size(received)))
        start = SD.encode_uint8([full_size(received)])
        rec[f"zhat_std__{c}"] = SD.ddim_invert(start, eps_std, STEPS).cpu().numpy()[0]
        z_ref, hist = SD.refine_latent(start, received, CONFIG["refine_steps"], CONFIG["lr"],
                                       checkpoints=(0, CONFIG["refine_steps"]), z_true=z_0,
                                       tf32=CONFIG["refine_tf32"], forward_model=forward_model(c, received))
        rec[f"laterr__{c}"] = np.array([hist[0]["latent_error"], hist[-1]["latent_error"]])
        rec[f"zhat_clean__{c}"] = SD.ddim_invert(z_ref, eps_std, STEPS).cpu().numpy()[0]
    np.savez(RAW_DIR / f"image_{i:03d}.npz", **rec)


done = {int(p.stem[6:]) for p in RAW_DIR.glob("image_*.npz")}
todo = [i for i in range(N) if i not in done]
print(f"{N - len(todo)} images already finished, {len(todo)} to do.")
if todo:
    print("The progress bar moves once per finished image (about 3 minutes each on an RTX 4090).")
for k, i in enumerate(tqdm(todo, desc="images")):
    t0 = time.time()
    process_image(i)
    if k == 0:
        spent = time.time() - t0
        print(f"\nAbout {spent / 60:.1f} minutes per image, so about {spent * len(todo) / 3600:.1f} hours in total.")

# %% Step 6. Codes, calibration tables (two-fold) and information per hidden value
def _load(i):
    with np.load(RAW_DIR / f"image_{i:03d}.npz") as d:
        return {k: d[k] for k in d.files}


NEW = [_load(i) for i in range(N)]
REGEN = [r["regen_check"] for r in NEW if "regen_check" in r]
BITS = PH3["bits"]
RECEIVERS = ["standard", "clean-up"]
DECODERS = ["plain 0/1", "confidence", "calibrated"]


def values(i, c, receiver):
    return NEW[i][("zhat_std__" if receiver == "standard" else "zhat_clean__") + c].ravel()


SEED = P3["ldpc_seed"]


def _k(frac):
    a, b = (int(x) for x in frac.split("/"))
    return N_VALUES * a // b


_codes = [stego.Code(N_VALUES, r, False) for r in CONFIG["repetition"] if N_VALUES % r == 0]
_codes += [stego.Code(N_VALUES, r, True, ldpc_seed=SEED) for r in CONFIG["ladder"]]
_codes += [stego.Code(N_VALUES, 1, True, ldpc_seed=SEED, ldpc_k=_k(f)) for f in CONFIG["low_rates"]]
CODES = sorted({c.name: c for c in _codes if c.k >= 8}.values(), key=lambda c: (c.k, c.use_ldpc))
LDPC_CODES = [c for c in CODES if c.use_ldpc]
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
CAL, info_rows = {}, []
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
        info_rows.append({"channel": c, "receiver": rname, "bit accuracy": 1.0 - flips, "plain 0/1": r_hard,
                          "confidence": r_lin, "calibrated": r_cal,
                          "calibrated gain %": 100 * (r_cal / r_hard - 1) if r_hard > 0.01 else np.nan})
        del v, lin
INFO = pd.DataFrame(info_rows).set_index(["channel", "receiver"])

# %% Step 7. Decode every message (all CPU cores)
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
            zh, cal = values(i, c, rname), CAL[(c, rname)][i]
            for code in CODES:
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
           .sort_values(["channel", "receiver", "bits", "code", "decoder", "image"]).reset_index(drop=True))

# %% Step 8. Success rates with 95% intervals, largest reliable messages, paired tests
def wilson(s, n, z=1.959964):
    p = s / n
    d = 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


g = RESULTS.groupby(["channel", "receiver", "code", "bits", "decoder"])["success"]
TABLE = pd.DataFrame({"successes": g.sum(), "images": g.size()}).reset_index()
TABLE["success %"] = 100 * TABLE["successes"] / TABLE["images"]
TABLE[["low 95%", "high 95%"]] = [wilson(s, n) for s, n in zip(TABLE["successes"], TABLE["images"])]


def msr(c, rname, d, codes=None):
    """Success rate (%) per code name, in the order of `codes` (default: all codes)."""
    t = TABLE[(TABLE.channel == c) & (TABLE.receiver == rname) & (TABLE.decoder == d)].set_index("code")["success %"]
    return t.reindex([x.name for x in (codes or CODES)])


def largest(c, rname, d, level):
    s = msr(c, rname, d)
    ok = [x.k for x in CODES if s[x.name] >= level]
    return max(ok) if ok else 0


BEST = {level: pd.DataFrame([{"channel": c, "receiver": r, **{d: largest(c, r, d, level) for d in DECODERS}}
                             for c in CHANNELS for r in RECEIVERS]).set_index(["channel", "receiver"])
        for level in (95, 99)}


def paired(c, ra, da, rb, db, code):
    """Exact McNemar test on the same images: (difference in points, p-value)."""
    sel = (RESULTS.channel == c) & (RESULTS.code == code)
    a = RESULTS[sel & (RESULTS.receiver == ra) & (RESULTS.decoder == da)].set_index("image")["success"].astype(bool)
    b = RESULTS[sel & (RESULTS.receiver == rb) & (RESULTS.decoder == db)].set_index("image")["success"].astype(bool)
    b = b.reindex(a.index)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = stats.binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return 100 * (only_a - only_b) / len(a), p


TESTS = pd.DataFrame([{"channel": c, "code": code.name, "bits": code.k,
                       **{f"{name}: {part}": val
                          for name, args in (("receiver gain (calibrated)", ("clean-up", "calibrated", "standard", "calibrated")),
                                             ("calibration gain", ("clean-up", "calibrated", "clean-up", "confidence")),
                                             ("confidence gain", ("clean-up", "confidence", "clean-up", "plain 0/1")))
                          for part, val in zip(("points", "p"), paired(c, *args, code.name))}}
                      for c in CHANNELS for code in CODES])

# %% Step 9. Figures
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#7f7f7f"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlecolor": INK, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
NAMES = {"resize50": "Resize to 50%", "noise5": f"Gaussian noise {CONFIG['noise_std']:g}",
         "blur3": f"Gaussian blur 3x3 (sigma {CONFIG['blur_sigma']:g})", "median3": "Median filter 3x3"}

fig, axes = plt.subplots(1, len(CHANNELS), figsize=(3.5 * len(CHANNELS), 3.6), sharey=True, squeeze=False)
for ax, c in zip(axes[0], CHANNELS):
    ax.axhline(95, color=INK2, lw=0.8, ls=":", zorder=1, label="95% success")
    for rname, d, color, ls, mk, alpha, label in (
            ("standard", "plain 0/1", GRAY, "--", "o", 0.8, "standard receiver, plain 0/1"),
            ("standard", "confidence", BLUE, "--", "s", 0.8, "standard receiver, confidence"),
            ("clean-up", "plain 0/1", GRAY, "-", "o", 1.0, "clean-up receiver, plain 0/1"),
            ("clean-up", "confidence", BLUE, "-", "s", 1.0, "clean-up receiver, confidence"),
            ("clean-up", "calibrated", ORANGE, "-", "^", 1.0, "clean-up receiver, calibrated")):
        y = msr(c, rname, d, LDPC_CODES)
        ax.plot([x.k for x in LDPC_CODES], y.values, ls=ls, color=color, marker=mk, ms=4.5, lw=1.6, alpha=alpha,
                label=label, zorder=3, markeredgecolor="white", markeredgewidth=0.6)
    ax.set_xscale("log", base=2)
    ticks = [t for t in (512, 1024, 2048, 4096, 8192) if t <= N_VALUES]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t / 1024:g}k" if t >= 1024 else str(t) for t in ticks])
    ax.minorticks_off()
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_title(NAMES.get(c, c))
    ax.set_xlabel("message bits per image")
    ax.set_ylim(-3, 103)
axes[0][0].set_ylabel("message success rate (%)")
axes[0][0].legend(frameon=False, fontsize=7, loc="lower left")
fig.suptitle("Share of images whose whole message came back (repetition + LDPC codes)", y=1.02, color=INK)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig1_robustness.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.show() if INTERACTIVE else plt.close(fig)

fig, axes = plt.subplots(1, len(CHANNELS), figsize=(3.5 * len(CHANNELS), 1.9), sharey=True, sharex=True, squeeze=False)
for ax, c in zip(axes[0], CHANNELS):
    for y, rname in enumerate(RECEIVERS[::-1]):
        row = INFO.loc[(c, rname)]
        span = [row["plain 0/1"], row["confidence"], row["calibrated"]]
        ax.plot([min(span), max(span)], [y, y], color=GRID, lw=2, zorder=1)
        for d, color, mk in (("plain 0/1", GRAY, "o"), ("confidence", BLUE, "s"), ("calibrated", ORANGE, "^")):
            ax.plot(row[d], y, marker=mk, color=color, ms=6.5, ls="none", zorder=3, markeredgecolor="white",
                    markeredgewidth=0.6, label=d if (c == CHANNELS[0] and y == 0) else None)
    ax.set_yticks(range(len(RECEIVERS)))
    ax.set_yticklabels([f"{r} receiver" for r in RECEIVERS[::-1]])
    ax.set_ylim(-0.6, len(RECEIVERS) - 0.4)
    ax.grid(True, axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_title(NAMES.get(c, c))
    ax.set_xlabel("bits per hidden value")
fig.suptitle("Information each hidden value delivers, by receiver and decoder", y=1.08, color=INK)
plt.tight_layout()
fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3,
           frameon=False, fontsize=8, title="decoder", title_fontsize=8)
fig.savefig(FIG_DIR / "fig2_information.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.show() if INTERACTIVE else plt.close(fig)

# %% Step 10. Save everything and print the summary
RESULTS.to_csv(OUT_DIR / "results_per_image.csv", index=False)
TABLE.round(2).to_csv(OUT_DIR / "success_table.csv", index=False)
INFO.round(5).to_csv(OUT_DIR / "information.csv")
TESTS.to_csv(OUT_DIR / "tests.csv", index=False)
with open(OUT_DIR / "run_info.json", "w", encoding="utf-8") as f:
    json.dump({"config": CONFIG, "phase3_config": P3, "environment": core.environment_info(DEVICE),
               "codes": [{"name": c.name, "bits": c.k} for c in CODES], "calibration_bins": BINS,
               "workers": WORKERS, "decoding_seconds": T_DECODE,
               "regen_checks": [r.tolist() for r in REGEN]}, f, indent=2)

DIST = pd.DataFrame({c: [np.mean([float(r[f"psnr__{c}"]) for r in NEW]),
                         np.mean([r[f"laterr__{c}"][0] for r in NEW]),
                         np.mean([r[f"laterr__{c}"][1] for r in NEW])] for c in CHANNELS},
                    index=["image PSNR (dB)", "latent error before clean-up", "latent error after clean-up"])


def ladder_table(c):
    cols = {}
    for rname, short in (("standard", "std"), ("clean-up", "clean")):
        for d, ds in zip(DECODERS, ("0/1", "conf", "cal")):
            cols[f"{short} {ds}"] = msr(c, rname, d).values
    t = pd.DataFrame(cols, index=[f"{x.k} ({x.name})" for x in CODES])
    return t.round(1)


def tests_table(c):
    t = TESTS[TESTS.channel == c].set_index("code")
    out = pd.DataFrame(index=[f"{x.k} ({x.name})" for x in CODES])
    for name, short in (("receiver gain (calibrated)", "receiver"), ("calibration gain", "calibration"),
                        ("confidence gain", "confidence")):
        out[short] = [f"{t.loc[x.name, name + ': points']:+.1f} (p={t.loc[x.name, name + ': p']:.3f})" for x in CODES]
    return out


_info = INFO.copy()
_info[["bit accuracy", "plain 0/1", "confidence", "calibrated"]] = _info[["bit accuracy", "plain 0/1", "confidence", "calibrated"]].round(4)
_info["calibrated gain %"] = _info["calibrated gain %"].round(1)
regen_text = ("; ".join(f"max difference {m:.1e}, same signs {s * 100:.2f}%" for m, s in REGEN) if REGEN else "not run")
parts = [
    "DPR-Stego Phase 5, step 1: robustness to other image changes",
    f"{N} images | device {core.environment_info(DEVICE)['device']} | decoding took {T_DECODE / 60:.1f} min on {WORKERS} CPU process(es)",
    f"Regeneration check against Phase 3: {regen_text}",
    "Changes: " + "; ".join(f"{c} = {NAMES.get(c, c)}" for c in CHANNELS),
    f"Receivers: standard (no clean-up) and clean-up ({CONFIG['refine_steps']} Adam steps, lr {CONFIG['lr']}; "
    "models the downscaling for resize50, plain otherwise); both use the standard backwards run",
    f"Calibrated decoder: LLR table with {BINS} bins, measured on the other half of the images",
    "",
    "1. How strong each change is, and the latent error (distance to the true latent)",
    DIST.round(4).to_string(),
    "",
    f"2. Bit accuracy and information per hidden value (bits; x {N_VALUES:,} = bits per image an ideal code could carry)",
    _info.to_string(),
    "",
    "3. Largest message with at least 95% success (bits per image)",
    BEST[95].to_string(),
    "",
    "4. Largest message with at least 99% success (bits per image)",
    BEST[99].to_string(),
    "",
    "5. Message success rate (%) (std = standard receiver, clean = clean-up receiver;",
    "   0/1 = plain, conf = confidence, cal = calibrated; rep64 and rep32 = repetition only, Gaussian Shading style)",
]
for c in CHANNELS:
    parts += ["", f"   {NAMES.get(c, c)}", ladder_table(c).to_string()]
parts += ["", "6. Paired tests on the same images (difference in points, exact McNemar p-value)",
          "   receiver = clean-up vs standard (both calibrated); calibration = calibrated vs confidence and",
          "   confidence = confidence vs plain 0/1 (both with the clean-up receiver)"]
for c in CHANNELS:
    parts += ["", f"   {NAMES.get(c, c)}", tests_table(c).to_string()]
summary = "\n".join(parts)
with open(OUT_DIR / "summary.txt", "w", encoding="utf-8") as f:
    f.write(summary + "\n")
print(summary)
print("\nAll results are in:", OUT_DIR)
