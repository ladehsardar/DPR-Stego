"""DPR-Stego, Phase 4, step 2: second tuning round on the same 10 tuning images.

HOW TO RUN (in the terminal, with .venv active):
    python phase4_tune2.py

WHAT THE FIRST ROUND SHOWED
  - Cleaning up the latent helps clearly; its error was still falling at the last step (100),
    and the largest learning rate tested (0.03) was the best.
  - The exact backwards run only helps when the latent is already accurate.

WHAT THIS ROUND TESTS
  1. Longer and stronger clean-up: learning rates 0.03 and 0.1, 300 steps.
  2. JPEG-aware clean-up for JPEG images: the latent is adjusted until the JPEG of its image
     matches the received JPEG (idea from "Better Inversion of Diffusion Models for Generative
     Steganography", ACM 2026). The receiver knows the JPEG quality: it is stored in the file.
  3. The exact backwards run (fixed point, guidance 7.5) after the clean-up.
  It ends with the best receiver for PNG and for JPEG, chosen on these tuning images only.

TIME: about one hour on an RTX 4090. If it stops, run it again: finished images are kept.
"""

# %% Step 1. Settings
CONFIG = {
    "model_id": "sd2-community/stable-diffusion-2-1-base",
    "n_images": 10,
    "height": 512,
    "width": 512,
    "num_steps": 50,
    "guidance_scale": 7.5,
    "seed": 4040,                    # the same 10 tuning images as the first round
    "key_label": "DPR-Stego Phase 4 tuning key",
    "jpeg_quality": 70,
    "refine_lrs": [0.03, 0.1],
    "refine_steps": 300,
    "refine_checkpoints": [0, 50, 100, 200, 300],
    "invert_at": [100, 300],
    "fixed_point_iters": 3,
    "refine_tf32": True,
    "main_code": [4, True],
    "allow_cpu": False,
}

# %% Step 2. Imports, GPU check and folders
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
PROJECT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import json
import time

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from dprstego import core, data, jpeg, metrics, stego

DEVICE = core.pick_device()
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}, {core.gpu_memory_gb():.1f} GB")
elif CONFIG["allow_cpu"]:
    print("No GPU found: running on the CPU because allow_cpu is True (for testing the code only).")
else:
    raise SystemExit("PyTorch cannot see an NVIDIA GPU. Run  python check_setup.py  and follow its advice.")
core.full_precision()

OUT_DIR = PROJECT_DIR / "results" / "phase4_tune2"
RAW_DIR = OUT_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
print("Results folder:", OUT_DIR)

# %% Step 3. Prompts, model, self-tests, key and code
PROMPTS = data.select_prompts(data.coco_captions_file(PROJECT_DIR / "data" / "coco"),
                              CONFIG["n_images"], CONFIG["seed"])
SD = core.load_sd(CONFIG["model_id"], DEVICE)
LATENT_SHAPE = SD.latent_shape(CONFIG["height"], CONFIG["width"])
N_VALUES = int(np.prod(LATENT_SHAPE))
STEPS, Q = CONFIG["num_steps"], CONFIG["jpeg_quality"]

_err = core.ddim_self_test(SD, LATENT_SHAPE, STEPS)
_plain, _fixed = core.fixed_point_self_test(SD, LATENT_SHAPE, STEPS)
if _err > 1e-3 or _fixed > 1e-3 or _fixed > _plain:
    raise SystemExit(f"Inversion self-tests failed ({_err:.1e}, {_plain:.1e}, {_fixed:.1e}): stop and report this.")
stego.self_test(verbose=False)
print("Self-tests passed.")

KEY = stego.make_key(CONFIG["key_label"])
PERM = stego.interleaver(KEY, N_VALUES)
MAIN = stego.Code(N_VALUES, *CONFIG["main_code"])
JPEG_MODEL = jpeg.jpeg_forward_model(Q)
JPG = f"jpeg{Q}"
# (channel, clean-up method) pairs to test
RUNS = [("png", "plain"), (JPG, "plain"), (JPG, "jpeg-aware")]

_settings = {k: CONFIG[k] for k in CONFIG if k != "allow_cpu"}
_settings_file = RAW_DIR / "settings.json"
if _settings_file.exists():
    with open(_settings_file, encoding="utf-8") as f:
        if json.load(f) != json.loads(json.dumps(_settings)):
            raise SystemExit("results/phase4_tune2/raw holds results made with different settings. "
                             "Rename or delete that folder, then run again.")
else:
    with open(_settings_file, "w", encoding="utf-8") as f:
        json.dump(_settings, f, indent=1)

# %% Step 4. For every image: clean-up variants, each followed by the backwards run
def process_image(i):
    rec, info = {}, {"history": {}, "seconds": {}}
    cond = SD.text_embeddings([PROMPTS[i]["prompt"]])
    uncond = SD.text_embeddings([""])
    rng = np.random.default_rng([CONFIG["seed"], i])  # same messages as the first round
    z, bits = stego.embed(rng.integers(0, 2, MAIN.k).astype(np.uint8), MAIN, KEY, i, PERM)
    rec["bits"], rec["z_T"] = bits, z.astype(np.float32)
    z_T = torch.from_numpy(z.reshape(1, *LATENT_SHAPE).astype(np.float32)).to(DEVICE)
    z_0 = SD.ddim_sample(z_T, SD.eps_fn(cond, uncond, CONFIG["guidance_scale"]), STEPS)
    image = SD.decode_to_uint8(z_0)[0]
    received = {"png": image, JPG: core.jpeg_roundtrip(image, Q)}

    # how closely the JPEG model matches Pillow's real JPEG on this image (PSNR in dB)
    with torch.no_grad():
        sim = jpeg.jpeg_simulate(torch.from_numpy(image).permute(2, 0, 1)[None].double(), Q)
    sim = sim[0].permute(1, 2, 0).round().numpy()
    info["jpeg_model_psnr"] = float(10 * np.log10(255 ** 2 / np.mean((sim - received[JPG]) ** 2)))

    eps_g1 = SD.eps_fn(cond, uncond, 1.0)
    eps_g75 = SD.eps_fn(cond, uncond, CONFIG["guidance_scale"])
    start = {c: SD.encode_uint8([received[c]]) for c in received}
    for c in received:  # reference: the Phase 3 receiver
        rec[f"enc__{c}__g1"] = SD.ddim_invert(start[c], eps_g1, STEPS).cpu().numpy().ravel()

    for c, method in RUNS:
        for lr in CONFIG["refine_lrs"]:
            name = f"{c}__{method}__{lr}"
            core.sync(DEVICE); t0 = time.time()
            z_ref, hist = SD.refine_latent(
                start[c], received[c], CONFIG["refine_steps"], lr, CONFIG["refine_checkpoints"],
                z_true=z_0, tf32=CONFIG["refine_tf32"],
                forward_model=JPEG_MODEL if method == "jpeg-aware" else None, keep=CONFIG["invert_at"])
            core.sync(DEVICE); info["seconds"][name] = time.time() - t0
            info["history"][name] = [{k: v for k, v in h.items() if k != "latent"} for h in hist]
            kept = {h["step"]: h["latent"] for h in hist if "latent" in h}
            for step in CONFIG["invert_at"]:
                rec[f"{name}__{step}__g1"] = SD.ddim_invert(kept[step], eps_g1, STEPS).cpu().numpy().ravel()
            last = CONFIG["invert_at"][-1]
            rec[f"{name}__{last}__g7.5"] = SD.ddim_invert(kept[last], eps_g75, STEPS).cpu().numpy().ravel()
            rec[f"{name}__{last}__exact"] = SD.ddim_invert(
                kept[last], eps_g75, STEPS, CONFIG["fixed_point_iters"]).cpu().numpy().ravel()
    np.savez(RAW_DIR / f"image_{i:03d}.npz", **rec)
    with open(RAW_DIR / f"image_{i:03d}.json", "w", encoding="utf-8") as f:
        json.dump(info, f)


done = {int(p.stem[6:]) for p in RAW_DIR.glob("image_*.npz")}
todo = [i for i in range(CONFIG["n_images"]) if i not in done]
print(f"{len(done)} images already finished, {len(todo)} to do.")
for k, i in enumerate(tqdm(todo, desc="tuning images")):
    t_img = time.time()
    process_image(i)
    if k == 0:
        spent = time.time() - t_img
        print(f"\nAbout {spent / 60:.1f} minutes per image, so about {spent * len(todo) / 60:.0f} minutes in total.")

# %% Step 5. Results
def _load(i):
    with np.load(RAW_DIR / f"image_{i:03d}.npz") as d:
        rec = {k: d[k] for k in d.files}
    with open(RAW_DIR / f"image_{i:03d}.json", encoding="utf-8") as f:
        return rec, json.load(f)


RAW, JS = zip(*[_load(i) for i in range(CONFIG["n_images"])])
BITS = np.concatenate([r["bits"] for r in RAW])
Z_TRUE = np.concatenate([r["z_T"] for r in RAW]).astype(np.float64)


def measures(key):
    zh = np.concatenate([r[key] for r in RAW]).astype(np.float64)
    acc = float(np.mean((zh > 0) == BITS))
    a = float(np.sum(Z_TRUE * zh) / np.sum(Z_TRUE ** 2))
    sigma = float(np.std(zh - a * Z_TRUE))
    soft = metrics.rate(metrics.gaussian_llr(zh, metrics.gaussian_k(a, sigma)), BITS == 1)
    return acc, 1 - metrics.h2(1 - acc), soft


# Latent error during the clean-up (distance to the true latent; lower is better)
rows = []
for c, method in RUNS:
    for lr in CONFIG["refine_lrs"]:
        name = f"{c}__{method}__{lr}"
        row = {"channel": c, "clean-up": method, "learning rate": lr,
               "seconds": float(np.mean([j["seconds"][name] for j in JS]))}
        for step in CONFIG["refine_checkpoints"]:
            row[f"error @{step}"] = float(np.mean([h["latent_error"] for j in JS
                                                   for h in j["history"][name] if h["step"] == step]))
        rows.append(row)
TABLE_D = pd.DataFrame(rows).set_index(["channel", "clean-up", "learning rate"])

# Every receiver: accuracy and information per value (plain 0/1 and confidence)
rows = []
for c in ["png", JPG]:
    acc, hard, soft = measures(f"enc__{c}__g1")
    rows.append({"channel": c, "receiver": "Phase 3 receiver (no clean-up, standard g1)",
                 "accuracy": acc, "info plain": hard, "info confidence": soft})
for c, method in RUNS:
    for lr in CONFIG["refine_lrs"]:
        name = f"{c}__{method}__{lr}"
        variants = [(f"{s} steps, standard g1", f"{name}__{s}__g1") for s in CONFIG["invert_at"]]
        last = CONFIG["invert_at"][-1]
        variants += [(f"{last} steps, standard g7.5", f"{name}__{last}__g7.5"),
                     (f"{last} steps, exact g7.5 x{CONFIG['fixed_point_iters']}", f"{name}__{last}__exact")]
        for label, key in variants:
            acc, hard, soft = measures(key)
            rows.append({"channel": c, "receiver": f"{method} clean-up, lr {lr}, {label}",
                         "accuracy": acc, "info plain": hard, "info confidence": soft})
TABLE_E = pd.DataFrame(rows)
BEST = TABLE_E.loc[TABLE_E.groupby("channel")["info confidence"].idxmax()].set_index("channel")
TABLE_E = TABLE_E.set_index(["channel", "receiver"])
PSNR = float(np.mean([j["jpeg_model_psnr"] for j in JS]))

# %% Step 6. Save and print the summary
TABLE_D.to_csv(OUT_DIR / "table_d_latent_error.csv")
TABLE_E.to_csv(OUT_DIR / "table_e_receivers.csv")
with open(OUT_DIR / "run_info.json", "w", encoding="utf-8") as f:
    json.dump({"config": CONFIG, "environment": core.environment_info(DEVICE),
               "best": BEST.reset_index().to_dict(orient="records"), "jpeg_model_psnr_db": PSNR}, f, indent=2)

pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 70)
summary = "\n".join([
    "DPR-Stego Phase 4 tuning, round 2: summary",
    f"{CONFIG['n_images']} tuning images (same as round 1) | JPEG quality {Q} | device "
    f"{core.environment_info(DEVICE)['device']}",
    f"JPEG model vs Pillow's real JPEG: {PSNR:.1f} dB PSNR (higher = closer)",
    "info = information per hidden value (bits; higher is better)",
    "",
    "D. Latent error during the clean-up (lower is better)",
    TABLE_D.round(4).to_string(),
    "",
    "E. Receivers",
    TABLE_E.round(4).to_string(),
    "",
    "Best receiver per channel (by info confidence)",
    BEST.round(4).to_string(),
])
with open(OUT_DIR / "summary_tune2.txt", "w", encoding="utf-8") as f:
    f.write(summary + "\n")
print(summary)
print("\nAll results are in:", OUT_DIR)
