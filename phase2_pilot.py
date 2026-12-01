"""DPR-Stego, Phase 2: setup and pilot experiment (local version for VS Code).

HOW TO RUN (full setup in README.md)
  Whole file:    press the "Run Python File" button (top right in VS Code),
                 or type in the terminal:  python phase2_pilot.py
  Step by step:  click "Run Cell" above each "# %%" line. Output and figures then
                 appear in VS Code's Interactive Window.

WHAT IT DOES
  Generates 100 images with Stable Diffusion 2.1, passes each one through five
  channels (oracle, PNG, JPEG 90, 70, 50), runs the generator backwards to recover
  the starting noise, and measures how many hidden bits survive.

WHY NO SECRET MESSAGE IS NEEDED YET
  Each of the 16,384 noise values of an image carries one bit in its sign
  (positive = 1, negative = 0), and our scheme makes stego noise statistically
  identical to ordinary noise. So ordinary noise is a perfect stand-in, and
  bit accuracy = the share of signs recovered correctly.

IF IT STOPS
  Power cut, error or Ctrl+C: run the file again. Finished images are kept in
  results/phase2_pilot/raw and skipped.
"""

# %% Step 1. Settings: the only part you normally change
CONFIG = {
    "model_id": "sd2-community/stable-diffusion-2-1-base",  # SD 2.1-base, as used by Li et al. (2026); the original stabilityai repository was removed
    "n_images": 100,              # use 40 for a quick first run
    "height": 512,
    "width": 512,                 # hidden noise: 4 x 64 x 64 = 16,384 values = 16,384 bits
    "num_steps": 50,              # DDIM steps, for generating and for running backwards
    "guidance_scale": 7.5,        # how strongly images follow the prompt (standard value)
    "batch_size": "auto",         # "auto" picks 4, 2 or 1 from your GPU memory; or set a number
    "attention_slicing": "auto",  # saves GPU memory; switched on automatically below 11 GB
    "seed": 2026,                 # fixes the noise and the prompt choice: the run is repeatable
    "jpeg_qualities": [90, 70, 50],
    "inversion_modes": {          # how the receiver runs backwards: with the true prompt or none
        "prompt_g1": {"prompt": "true", "guidance": 1.0},
        "empty_g1": {"prompt": "empty", "guidance": 1.0},
    },
    "n_examples_to_save": 8,
    "n_bins": 64,                 # bins of the measured confidence tables in the analysis
    "allow_cpu": False,           # the pilot needs an NVIDIA GPU; True only for testing the code
}

# %% Step 2. Imports, GPU check and folders
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # harmless Windows warning
PROJECT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import json
import math
import random
import time
import urllib.request
import zipfile

import numpy as np

INTERACTIVE = "ipykernel" in sys.modules  # True when run cell by cell in VS Code
import matplotlib
if not INTERACTIVE:
    matplotlib.use("Agg")  # running as a script: figures are saved to files, no windows open
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from scipy import special, stats
from tqdm.auto import tqdm

from dprstego import core, metrics

DEVICE = core.pick_device()
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}, {core.gpu_memory_gb():.1f} GB")
elif CONFIG["allow_cpu"]:
    print("No GPU found: running on the CPU because allow_cpu is True (for testing the code only).")
else:
    raise SystemExit("PyTorch cannot see an NVIDIA GPU. Run  python check_setup.py  and follow its advice.")

_vram = core.gpu_memory_gb()
if CONFIG["batch_size"] == "auto":
    CONFIG["batch_size"] = 4 if _vram >= 16 else 2 if _vram >= 11 else 1
if CONFIG["attention_slicing"] == "auto":
    CONFIG["attention_slicing"] = DEVICE == "cuda" and _vram < 11
core.full_precision()

OUT_DIR = PROJECT_DIR / "results" / "phase2_pilot"
RAW_DIR, FIG_DIR, EX_DIR = OUT_DIR / "raw", OUT_DIR / "figures", OUT_DIR / "examples"
DATA_DIR = PROJECT_DIR / "data" / "coco"
for _d in (RAW_DIR, FIG_DIR, EX_DIR, DATA_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def finish_figure(fig, name):
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    if INTERACTIVE:
        plt.show()
    else:
        plt.close(fig)


print(f"batch size {CONFIG['batch_size']}, attention slicing {CONFIG['attention_slicing']}")
print("Results folder:", OUT_DIR)

# %% Step 3. Prompts from MS-COCO
# Real image captions from the MS-COCO 2017 validation set. The official annotation
# file (about 241 MB) is downloaded once; only the captions file is kept, in data/coco.
# Repeatable choice: shuffle the 5,000 images with the fixed seed, take the first
# n_images, and use the first caption of each.
COCO_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
CAPTIONS_JSON = DATA_DIR / "captions_val2017.json"


def download_coco_val_captions():
    if CAPTIONS_JSON.exists():
        return
    zip_path = DATA_DIR / "annotations_trainval2017.zip"
    print("Downloading the MS-COCO 2017 annotations (about 241 MB, only once)...")
    bar = tqdm(unit="B", unit_scale=True)

    def hook(blocks, block_size, total):
        bar.total = total
        bar.update(blocks * block_size - bar.n)

    try:
        urllib.request.urlretrieve(COCO_ZIP_URL, zip_path, reporthook=hook)
    except Exception as err:
        raise SystemExit(f"Download failed ({err}). Download {COCO_ZIP_URL} in a browser, open the zip, "
                         f"and copy annotations/captions_val2017.json to {DATA_DIR}") from err
    finally:
        bar.close()
    with zipfile.ZipFile(zip_path) as zf, zf.open("annotations/captions_val2017.json") as src:
        CAPTIONS_JSON.write_bytes(src.read())
    zip_path.unlink()


def select_prompts(json_path, n, seed):
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    first_caption = {}
    for ann in sorted(data["annotations"], key=lambda a: a["id"]):
        first_caption.setdefault(ann["image_id"], " ".join(ann["caption"].split()))
    image_ids = sorted(first_caption)
    random.Random(seed).shuffle(image_ids)
    if n > len(image_ids):
        raise ValueError(f"Only {len(image_ids)} images have captions; n_images is {n}.")
    return [{"coco_image_id": int(i), "prompt": first_caption[i]} for i in image_ids[:n]]


download_coco_val_captions()
PROMPTS = select_prompts(CAPTIONS_JSON, CONFIG["n_images"], CONFIG["seed"])
with open(OUT_DIR / "prompts.json", "w", encoding="utf-8") as f:
    json.dump(PROMPTS, f, indent=1, ensure_ascii=False)
print(f"{len(PROMPTS)} prompts selected. First three:")
for _p in PROMPTS[:3]:
    print(" -", _p["prompt"])

# %% Step 4. Load Stable Diffusion
# The first time, this downloads about 5 GB into the Hugging Face cache (on Windows:
# C:\Users\<you>\.cache\huggingface). Later runs load it from disk.
# The model has four parts: the text encoder (prompt -> numbers), the U-Net (predicts
# the noise at each step), and the VAE (decoder: latent -> image; encoder: image -> latent).
SD = core.load_sd(CONFIG["model_id"], DEVICE, attention_slicing=CONFIG["attention_slicing"])
LATENT_SHAPE = SD.latent_shape(CONFIG["height"], CONFIG["width"])
VALUES_PER_IMAGE = int(np.prod(LATENT_SHAPE))
print("Model loaded. Hidden noise per image:", LATENT_SHAPE, "=", VALUES_PER_IMAGE, "values")

# %% Step 5. Self-test of the formulas
# A fake model whose prediction ignores the latent: for it, running backwards must
# undo generation exactly. A large error here means the formulas are inconsistent.
_err = core.ddim_self_test(SD, LATENT_SHAPE, CONFIG["num_steps"])
print(f"Largest round-trip error: {_err:.1e}")
if _err > 1e-3:
    raise SystemExit("Sampling and inversion are not consistent: stop and report this.")
print("Self-test passed: sampling and inversion formulas are consistent.")

# %% Step 6. The main run
# For each batch of images:
#   1. starting noise: one fixed seed per image, drawn on the CPU (same on every computer)
#   2. generate the image from the noise and its COCO prompt; convert to an 8-bit image
#   3. the channel; five versions reach the receiver:
#        oracle  the generated latent itself, no image: only the backwards run causes errors
#        png     the 8-bit image (PNG is lossless); the VAE encoder adds its own error
#        jpeg90, jpeg70, jpeg50   the image after JPEG compression
#   4. receive: the VAE encoder turns each version into a latent, and the generator is
#      run backwards, once per inversion mode, to estimate the starting noise.
# Every finished batch is saved at once to results/phase2_pilot/raw.
CHANNELS = ["oracle", "png"] + [f"jpeg{q}" for q in CONFIG["jpeg_qualities"]]
MODES = list(CONFIG["inversion_modes"])
N, B, STEPS = CONFIG["n_images"], CONFIG["batch_size"], CONFIG["num_steps"]

# Saved batches may only be combined if they were made with the same settings.
_settings = {k: CONFIG[k] for k in ("model_id", "height", "width", "num_steps", "guidance_scale",
                                    "seed", "jpeg_qualities", "inversion_modes")}
_settings_file = RAW_DIR / "settings.json"
if _settings_file.exists():
    with open(_settings_file, encoding="utf-8") as f:
        if json.load(f) != json.loads(json.dumps(_settings)):
            raise SystemExit("results/phase2_pilot/raw holds results made with different settings. "
                             "Rename or delete that folder, then run again.")
else:
    with open(_settings_file, "w", encoding="utf-8") as f:
        json.dump(_settings, f, indent=1)


def finished_indices():
    done = set()
    for path in RAW_DIR.glob("batch_*.npz"):
        with np.load(path) as d:
            done.update(int(i) for i in d["idx"])
    return done


def process_batch(idx):
    n = len(idx)
    cond = SD.text_embeddings([PROMPTS[i]["prompt"] for i in idx])
    uncond = EMPTY_EMB.repeat(n, 1, 1)

    # 1. starting noise
    z_T = core.seeded_noise([CONFIG["seed"] + i for i in idx], LATENT_SHAPE, DEVICE)

    # 2. generate
    core.sync(DEVICE); t0 = time.time()
    z_0 = SD.ddim_sample(z_T, SD.eps_fn(cond, uncond, CONFIG["guidance_scale"]), STEPS)
    images = SD.decode_to_uint8(z_0)
    core.sync(DEVICE); t_gen = (time.time() - t0) / n

    # 3. the channel, and the VAE encoder at the receiver
    received = {"png": list(images)}
    for q in CONFIG["jpeg_qualities"]:
        received[f"jpeg{q}"] = [core.jpeg_roundtrip(im, q) for im in images]
    start = {"oracle": z_0}
    out = {"idx": np.array(idx), "z_T": z_T.cpu().numpy()}
    for c, ims in received.items():
        start[c] = SD.encode_uint8(ims)
        rel = (start[c] - z_0).flatten(1).norm(dim=1) / z_0.flatten(1).norm(dim=1)
        out[f"vaeerr__{c}"] = rel.cpu().numpy()

    # 4. run backwards, for every received version and every inversion mode
    core.sync(DEVICE); t0 = time.time()
    for m in MODES:
        spec = CONFIG["inversion_modes"][m]
        emb = cond if spec["prompt"] == "true" else uncond
        eps_fn = SD.eps_fn(emb, uncond, spec["guidance"])
        for c in CHANNELS:
            out[f"zhat__{m}__{c}"] = SD.ddim_invert(start[c], eps_fn, STEPS).cpu().numpy()
    core.sync(DEVICE)
    out["t_gen"] = t_gen
    out["t_inv"] = (time.time() - t0) / (n * len(MODES) * len(CHANNELS))
    np.savez(RAW_DIR / f"batch_{idx[0]:05d}.npz", **out)

    lowest_q = f"jpeg{min(CONFIG['jpeg_qualities'])}" if CONFIG["jpeg_qualities"] else "png"
    for k, i in enumerate(idx):
        if i < CONFIG["n_examples_to_save"]:
            Image.fromarray(images[k]).save(EX_DIR / f"img_{i:03d}.png")
            Image.fromarray(received[lowest_q][k]).save(EX_DIR / f"img_{i:03d}_received_{lowest_q}.png")
    return t_gen + out["t_inv"] * len(MODES) * len(CHANNELS)


todo = [i for i in range(N) if i not in finished_indices()]
print(f"{N - len(todo)} images already finished, {len(todo)} to do.")
EMPTY_EMB = SD.text_embeddings([""])
try:
    for b_start in tqdm(range(0, len(todo), B), desc="batches"):
        per_image = process_batch(todo[b_start:b_start + B])
        if b_start == 0:
            print(f"\nAbout {per_image:.1f} s per image, so about {per_image * len(todo) / 60:.0f} minutes in total.")
except torch.cuda.OutOfMemoryError:
    raise SystemExit("The GPU ran out of memory. In Step 1 set \"batch_size\": 1 and \"attention_slicing\": True, "
                     "close other programs that use the GPU, and run again. Finished images are kept.") from None
print("Main run finished.")

# %% Step 7. Look at a few images
_files = sorted(p for p in EX_DIR.glob("img_*.png") if "_received" not in p.name)[:8]
if _files:
    fig, axes = plt.subplots(1, len(_files), figsize=(2.6 * len(_files), 3.2), squeeze=False)
    for ax, path in zip(axes[0], _files):
        i = int(path.stem[4:7])
        ax.imshow(Image.open(path))
        ax.set_title(PROMPTS[i]["prompt"][:38] + "...", fontsize=7)
        ax.axis("off")
    plt.tight_layout()
    finish_figure(fig, "fig0_examples.png")

# %% Step 8. Analysis
# For every inversion mode and channel:
#   bit_accuracy     share of hidden bits (signs) recovered correctly, all images
#   gain_a, resid_sigma, excess_kurtosis
#                    error model  recovered = a * true + error; kurtosis 0 = Gaussian error
#   R_hard, R_gauss, R_calibrated, R_calibrated_per_channel
#                    information per hidden value (bits) for four decoders:
#                    plain 0/1 decisions; confidence from a Gaussian error model;
#                    confidence measured from the data (64 bins); the same per latent channel.
#                    Fitted on half the images, evaluated on the other half.
#   soft_gain_%         best confidence-based decoder vs. plain 0/1 decisions
#   calibration_gain_%  best measured confidence vs. the simple Gaussian model
#   limit_hard_bits, limit_soft_bits   16,384 x R: upper limit on bits per image
def load_raw():
    parts = []
    for path in sorted(RAW_DIR.glob("batch_*.npz")):
        with np.load(path) as d:
            parts.append({k: d[k] for k in d.files})
    idx = np.concatenate([p["idx"] for p in parts])
    keys = [k for k in parts[0] if k not in ("idx", "t_gen", "t_inv")]
    keep = idx < N
    order = np.argsort(idx[keep])
    if not np.array_equal(idx[keep][order], np.arange(N)):
        raise SystemExit("Some images are missing: run Step 6 again.")
    data = {k: np.concatenate([p[k] for p in parts])[keep][order] for k in keys}
    data["t_gen"] = float(np.mean([p["t_gen"] for p in parts]))
    data["t_inv"] = float(np.mean([p["t_inv"] for p in parts]))
    return data


DATA = load_raw()
Z = DATA["z_T"]
BITS = Z > 0
CH = np.broadcast_to(np.arange(Z.shape[1])[None, :, None, None], Z.shape)
_perm = np.random.default_rng(CONFIG["seed"]).permutation(N)
FIT, EVAL = np.sort(_perm[: N // 2]), np.sort(_perm[N // 2:])


def analyse(zh_all, n_bins):
    z_f, zh_f, b_f, c_f = Z[FIT].ravel(), zh_all[FIT].ravel(), BITS[FIT].ravel(), CH[FIT].ravel()
    zh_e, b_e, c_e = zh_all[EVAL].ravel(), BITS[EVAL].ravel(), CH[EVAL].ravel()
    res = {"bit_accuracy": float(np.mean((zh_all > 0) == BITS))}
    for c in range(Z.shape[1]):
        res[f"acc_ch{c}"] = float(np.mean((zh_all[:, c] > 0) == BITS[:, c]))

    a = float(np.sum(z_f * zh_f) / np.sum(z_f ** 2))
    resid = zh_f - a * z_f
    sigma = float(resid.std())
    k = metrics.gaussian_k(a, sigma)
    res.update(gain_a=a, resid_sigma=sigma, excess_kurtosis=float(stats.kurtosis(resid)), k_gauss=k)

    llr_hard = metrics.hard_llr(zh_e, np.mean((zh_f > 0) != b_f))
    llr_gauss = metrics.gaussian_llr(zh_e, k)
    edges, table = metrics.binned_llr_table(zh_f, b_f, n_bins)
    llr_cal = metrics.apply_llr_table(zh_e, edges, table)
    llr_cal_ch = np.empty_like(zh_e)
    for c in range(Z.shape[1]):
        e_c, t_c = metrics.binned_llr_table(zh_f[c_f == c], b_f[c_f == c], n_bins)
        llr_cal_ch[c_e == c] = metrics.apply_llr_table(zh_e[c_e == c], e_c, t_c)

    res["R_hard"] = metrics.rate(llr_hard, b_e)
    res["R_gauss"] = metrics.rate(llr_gauss, b_e)
    res["R_calibrated"] = metrics.rate(llr_cal, b_e)
    res["R_calibrated_per_channel"] = metrics.rate(llr_cal_ch, b_e)
    return res


rows = []
for m in MODES:
    for c in CHANNELS:
        r = analyse(DATA[f"zhat__{m}__{c}"], CONFIG["n_bins"])
        r.update(mode=m, channel=c, flip_rate=1 - r["bit_accuracy"],
                 vae_rel_error=float(np.mean(DATA[f"vaeerr__{c}"])) if c != "oracle" else 0.0)
        best_soft = max(r["R_calibrated"], r["R_calibrated_per_channel"])
        # percentages are only meaningful when the reference carries real information
        r["soft_gain_%"] = 100 * (best_soft / r["R_hard"] - 1) if r["R_hard"] > 0.02 else float("nan")
        r["calibration_gain_%"] = 100 * (best_soft / r["R_gauss"] - 1) if r["R_gauss"] > 0.02 else float("nan")
        r["limit_hard_bits"] = VALUES_PER_IMAGE * r["R_hard"]
        r["limit_soft_bits"] = VALUES_PER_IMAGE * best_soft
        rows.append(r)

TABLE = pd.DataFrame(rows).set_index(["mode", "channel"])
BEST_MODE = TABLE.drop(index="oracle", level="channel")["bit_accuracy"].groupby(level="mode").mean().idxmax()
MAIN_COLS = ["bit_accuracy", "flip_rate", "vae_rel_error", "gain_a", "resid_sigma", "excess_kurtosis",
             "R_hard", "R_gauss", "R_calibrated", "R_calibrated_per_channel",
             "soft_gain_%", "calibration_gain_%", "limit_hard_bits", "limit_soft_bits"]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print("Best inversion mode (highest mean accuracy over the received images):", BEST_MODE)
print(TABLE[MAIN_COLS].round(4).to_string())

# %% Step 9. Figures
# Figure 1  bit accuracy for each channel and inversion mode
# Figure 2  reliability: measured P(hidden bit = 1) for each recovered value (dots) against
#           the Gaussian model (line). Values near 0 are unreliable: that is the information
#           confidence-based decoding uses and plain 0/1 decisions throw away.
# Figure 3  information per hidden value for the four decoders
# Figure 4  where errors happen in the 64 x 64 latent grid (one cell = one 8 x 8 pixel block,
#           the same block size JPEG uses)

fig, ax = plt.subplots(figsize=(7, 3.5))
width = 0.8 / len(MODES)
for j, m in enumerate(MODES):
    vals = [TABLE.loc[(m, c), "bit_accuracy"] for c in CHANNELS]
    ax.bar(np.arange(len(CHANNELS)) + (j - (len(MODES) - 1) / 2) * width, vals, width, label=m)
ax.set_xticks(np.arange(len(CHANNELS)), CHANNELS)
ax.set_ylabel("bit accuracy")
ax.set_ylim(max(0.5, TABLE["bit_accuracy"].min() - 0.05), 1.0)
ax.legend(frameon=False)
ax.set_title("Figure 1. Share of hidden bits recovered")
plt.tight_layout()
finish_figure(fig, "fig1_bit_accuracy.png")

show = [c for c in CHANNELS if c != "oracle"]
fig, axes = plt.subplots(1, len(show), figsize=(3.2 * len(show), 3.2), sharey=True, squeeze=False)
axes = axes[0]
grid = np.linspace(-3, 3, 61)
for ax, c in zip(axes, show):
    zh = DATA[f"zhat__{BEST_MODE}__{c}"][EVAL].ravel()
    b = BITS[EVAL].ravel()
    which = np.digitize(zh, grid)
    centres, frac = [], []
    for w in range(1, len(grid)):
        sel = which == w
        if sel.sum() >= 200:
            centres.append(0.5 * (grid[w - 1] + grid[w]))
            frac.append(b[sel].mean())
    ax.plot(grid, special.ndtr(TABLE.loc[(BEST_MODE, c), "k_gauss"] * grid), lw=1.5, label="Gaussian model")
    ax.plot(centres, frac, ".", ms=4, label="measured")
    ax.plot([-3, 0, 0, 3], [0, 0, 1, 1], lw=0.8, ls="--", color="grey", label="hard decision")
    ax.set_title(c)
    ax.set_xlabel("recovered value")
axes[0].set_ylabel("P(hidden bit = 1)")
axes[0].legend(frameon=False, fontsize=7)
fig.suptitle(f"Figure 2. Reliability of recovered values ({BEST_MODE})", y=1.02)
plt.tight_layout()
finish_figure(fig, "fig2_reliability.png")

decoders = ["R_hard", "R_gauss", "R_calibrated", "R_calibrated_per_channel"]
fig, ax = plt.subplots(figsize=(7, 3.5))
width = 0.8 / len(decoders)
for j, d in enumerate(decoders):
    vals = [TABLE.loc[(BEST_MODE, c), d] for c in CHANNELS]
    ax.bar(np.arange(len(CHANNELS)) + (j - (len(decoders) - 1) / 2) * width, vals, width, label=d)
ax.set_xticks(np.arange(len(CHANNELS)), CHANNELS)
ax.set_ylabel("bits of information per hidden value")
ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=8)
ax.set_title(f"Figure 3. Hard decisions vs. confidence-based decoding ({BEST_MODE})")
plt.tight_layout()
finish_figure(fig, "fig3_information.png")

maps = [c for c in ("png", f"jpeg{min(CONFIG['jpeg_qualities'])}") if c in CHANNELS]
fig, axes = plt.subplots(1, len(maps), figsize=(4 * len(maps), 3.6), squeeze=False)
for ax, c in zip(axes[0], maps):
    flips = ((DATA[f"zhat__{BEST_MODE}__{c}"] > 0) != BITS).mean(axis=(0, 1))
    im = ax.imshow(flips, cmap="magma")
    ax.set_title(f"{c}: flip rate per latent position")
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout()
finish_figure(fig, "fig4_error_map.png")
print("Figures saved in", FIG_DIR)

# %% Step 10. Save everything and print the summary
# Please paste the summary printed below into our chat and attach the four
# figures from results/phase2_pilot/figures.
TABLE.to_csv(OUT_DIR / "results_table.csv")
run_info = {
    "config": CONFIG,
    "environment": core.environment_info(DEVICE),
    "timing_seconds": {"generate_per_image": DATA["t_gen"], "invert_per_image_per_condition": DATA["t_inv"]},
    "best_mode": BEST_MODE,
}
with open(OUT_DIR / "run_info.json", "w", encoding="utf-8") as f:
    json.dump(run_info, f, indent=2)

T = TABLE.loc[BEST_MODE]
env = run_info["environment"]
summary = "\n".join([
    "DPR-Stego Phase 2 pilot: summary",
    f"model {CONFIG['model_id']} | {N} images | {STEPS} DDIM steps | guidance {CONFIG['guidance_scale']}",
    f"device {env['device']} ({env['gpu_memory_gb']} GB) | torch {env['torch']} | CUDA {env['cuda']} | "
    f"diffusers {env['diffusers']} | {env['os']}",
    f"batch size {CONFIG['batch_size']} | attention slicing {CONFIG['attention_slicing']}",
    f"time per image: generate {DATA['t_gen']:.1f} s, one inversion {DATA['t_inv']:.1f} s",
    "",
    "Bit accuracy (rows: inversion mode, columns: channel)",
    TABLE["bit_accuracy"].unstack("channel")[CHANNELS].round(4).to_string(),
    "",
    f"Details for the best mode: {BEST_MODE}",
    T[MAIN_COLS[1:]].loc[CHANNELS].round(4).to_string(),
    "",
    "Bit accuracy per latent channel (best mode)",
    T[[f"acc_ch{c}" for c in range(Z.shape[1])]].loc[CHANNELS].round(4).to_string(),
])
with open(OUT_DIR / "summary.txt", "w", encoding="utf-8") as f:
    f.write(summary + "\n")
print(summary)
print("\nAll results are in:", OUT_DIR)
