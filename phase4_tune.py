"""DPR-Stego, Phase 4, step 1: tuning the two receiver improvements on 10 separate images.

HOW TO RUN (in the terminal, with .venv active):
    python phase4_tune.py

WHY A SEPARATE TUNING RUN
  The receiver improvements have settings (how fast to correct, how many correction rounds).
  Choosing them on the 200 test images of Phase 3 would make the results look better than
  they are. So they are chosen here, on 10 new images, and then fixed for the test images.

WHAT IT TESTS
  A. Running the generator backwards more exactly ("fixed-point" inversion): each step is
     redone a few times so that it matches the sender's step; with the sender's guidance 7.5
     it can, in principle, undo generation exactly.
  B. Cleaning up the latent before running backwards ("latent refinement"): the latent is
     adjusted until the image decoder reproduces the received image (Li et al. 2026 idea).
  C. The two together.
  Each is measured by bit accuracy and by the information per hidden value that confidence
  decoding can use (higher is better).

TIME: about 30-40 minutes on an RTX 4090. If it stops, run it again: finished images are kept.
"""

# %% Step 1. Settings
CONFIG = {
    "model_id": "sd2-community/stable-diffusion-2-1-base",
    "n_images": 10,
    "height": 512,
    "width": 512,
    "num_steps": 50,
    "guidance_scale": 7.5,
    "seed": 4040,                   # tuning prompts: different from the Phase 3 test images (3030)
    "key_label": "DPR-Stego Phase 4 tuning key",
    "channels": ["png", "jpeg70"],
    "inversion_variants": {         # guidance used while running backwards, and correction rounds
        "standard g1": {"guidance": 1.0, "fixed_point_iters": 0},
        "standard g7.5": {"guidance": 7.5, "fixed_point_iters": 0},
        "fixed-point g1 x3": {"guidance": 1.0, "fixed_point_iters": 3},
        "fixed-point g7.5 x2": {"guidance": 7.5, "fixed_point_iters": 2},
        "fixed-point g7.5 x5": {"guidance": 7.5, "fixed_point_iters": 5},
    },
    "refine_lrs": [0.003, 0.01, 0.03],
    "refine_steps": 100,
    "refine_checkpoints": [0, 10, 25, 50, 100],
    "refine_tf32": True,            # faster arithmetic inside the refinement only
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

from dprstego import core, data, metrics, stego

DEVICE = core.pick_device()
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}, {core.gpu_memory_gb():.1f} GB")
elif CONFIG["allow_cpu"]:
    print("No GPU found: running on the CPU because allow_cpu is True (for testing the code only).")
else:
    raise SystemExit("PyTorch cannot see an NVIDIA GPU. Run  python check_setup.py  and follow its advice.")
core.full_precision()

OUT_DIR = PROJECT_DIR / "results" / "phase4_tune"
RAW_DIR = OUT_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
print("Results folder:", OUT_DIR)

# %% Step 3. Prompts, model, self-tests, key and code
PROMPTS = data.select_prompts(data.coco_captions_file(PROJECT_DIR / "data" / "coco"),
                              CONFIG["n_images"], CONFIG["seed"])
SD = core.load_sd(CONFIG["model_id"], DEVICE)
LATENT_SHAPE = SD.latent_shape(CONFIG["height"], CONFIG["width"])
N_VALUES = int(np.prod(LATENT_SHAPE))
STEPS = CONFIG["num_steps"]

_err = core.ddim_self_test(SD, LATENT_SHAPE, STEPS)
_plain, _fixed = core.fixed_point_self_test(SD, LATENT_SHAPE, STEPS)
if _err > 1e-3 or _fixed > 1e-3 or _fixed > _plain:
    raise SystemExit(f"Inversion self-tests failed ({_err:.1e}, {_plain:.1e}, {_fixed:.1e}): stop and report this.")
print(f"Inversion self-tests passed: exact {_err:.1e}; fixed point {_plain:.1e} -> {_fixed:.1e}.")
stego.self_test(verbose=False)
print("Scheme self-test passed.")

KEY = stego.make_key(CONFIG["key_label"])
PERM = stego.interleaver(KEY, N_VALUES)
MAIN = stego.Code(N_VALUES, *CONFIG["main_code"])
VARIANTS = CONFIG["inversion_variants"]
INPUTS = ["oracle"] + CONFIG["channels"]

_settings = {k: CONFIG[k] for k in CONFIG if k not in ("allow_cpu",)}
_settings_file = RAW_DIR / "settings.json"
if _settings_file.exists():
    with open(_settings_file, encoding="utf-8") as f:
        if json.load(f) != json.loads(json.dumps(_settings)):
            raise SystemExit("results/phase4_tune/raw holds results made with different settings. "
                             "Rename or delete that folder, then run again.")
else:
    with open(_settings_file, "w", encoding="utf-8") as f:
        json.dump(_settings, f, indent=1)

# %% Step 4. Pass 1: for every image, test the inversion variants and the refinement settings
def timed(fn):
    core.sync(DEVICE)
    t0 = time.time()
    out = fn()
    core.sync(DEVICE)
    return out, time.time() - t0


def process_image(i):
    rec = {"idx": np.array([i])}
    times = {}
    cond = SD.text_embeddings([PROMPTS[i]["prompt"]])
    uncond = SD.text_embeddings([""])
    rng = np.random.default_rng([CONFIG["seed"], i])
    z, bits = stego.embed(rng.integers(0, 2, MAIN.k).astype(np.uint8), MAIN, KEY, i, PERM)
    rec["bits"] = bits
    rec["z_T"] = z.astype(np.float32)
    z_T = torch.from_numpy(z.reshape(1, *LATENT_SHAPE).astype(np.float32)).to(DEVICE)
    z_0 = SD.ddim_sample(z_T, SD.eps_fn(cond, uncond, CONFIG["guidance_scale"]), STEPS)
    image = SD.decode_to_uint8(z_0)[0]
    received = {"png": image}
    for c in CONFIG["channels"]:
        if c.startswith("jpeg"):
            received[c] = core.jpeg_roundtrip(image, int(c[4:]))
    start = {"oracle": z_0}
    for c in CONFIG["channels"]:
        start[c] = SD.encode_uint8([received[c]])
        rec[f"vaeerr__{c}"] = np.array([((start[c] - z_0).norm() / z_0.norm()).item()])

    # A. inversion variants
    for v, spec in VARIANTS.items():
        eps = SD.eps_fn(cond, uncond, spec["guidance"])
        for inp in INPUTS:
            zh, dt = timed(lambda: SD.ddim_invert(start[inp], eps, STEPS, spec["fixed_point_iters"]))
            rec[f"inv__{v}__{inp}"] = zh.cpu().numpy().ravel()
            times[f"inv__{v}"] = times.get(f"inv__{v}", 0.0) + dt / len(INPUTS)

    # B. refinement settings, each followed by the standard inversion
    eps_std = SD.eps_fn(cond, uncond, 1.0)
    hist_all = {}
    for c in CONFIG["channels"]:
        for lr in CONFIG["refine_lrs"]:
            (z_ref, hist), dt = timed(lambda: SD.refine_latent(
                start[c], received[c], CONFIG["refine_steps"], lr, CONFIG["refine_checkpoints"],
                z_true=z_0, tf32=CONFIG["refine_tf32"]))
            times[f"refine__{lr}"] = times.get(f"refine__{lr}", 0.0) + dt / len(CONFIG["channels"])
            rec[f"ref__{lr}__{c}"] = z_ref.cpu().numpy()
            rec[f"refinv__{lr}__{c}"] = SD.ddim_invert(z_ref, eps_std, STEPS).cpu().numpy().ravel()
            hist_all[f"{lr}__{c}"] = hist
    rec["z_0"] = z_0.cpu().numpy()
    np.savez(RAW_DIR / f"image_{i:03d}.npz", **rec)
    with open(RAW_DIR / f"image_{i:03d}.json", "w", encoding="utf-8") as f:
        json.dump({"history": hist_all, "times": times}, f)
    return sum(times.values())


done = {int(p.stem[6:]) for p in RAW_DIR.glob("image_*.npz")}
todo = [i for i in range(CONFIG["n_images"]) if i not in done]
print(f"{len(done)} images already finished, {len(todo)} to do.")
for k, i in enumerate(tqdm(todo, desc="tuning images")):
    spent = process_image(i)
    if k == 0:
        print(f"\nAbout {spent / 60:.1f} minutes per image, so about {spent * len(todo) / 60:.0f} minutes in total.")

# %% Step 5. Choose the best settings (on these tuning images only)
def _load(i):
    with np.load(RAW_DIR / f"image_{i:03d}.npz") as d:
        rec = {k: d[k] for k in d.files}
    with open(RAW_DIR / f"image_{i:03d}.json", encoding="utf-8") as f:
        return rec, json.load(f)


RAW, JS = zip(*[_load(i) for i in range(CONFIG["n_images"])])
BITS = np.concatenate([r["bits"] for r in RAW])
Z_TRUE = np.concatenate([r["z_T"] for r in RAW]).astype(np.float64)


def measures(key):
    """Bit accuracy and information per value (plain 0/1 and confidence) for one receiver.
    Confidence uses the Gaussian error model recovered = a * true + error, as in Phase 2."""
    zh = np.concatenate([r[key] for r in RAW]).astype(np.float64)
    acc = float(np.mean((zh > 0) == BITS))
    a = float(np.sum(Z_TRUE * zh) / np.sum(Z_TRUE ** 2))
    sigma = float(np.std(zh - a * Z_TRUE))
    soft = metrics.rate(metrics.gaussian_llr(zh, metrics.gaussian_k(a, sigma)), BITS == 1)
    hard = 1 - metrics.h2(1 - acc)
    return {"bit_accuracy": acc, "info_plain": hard, "info_confidence": soft}


rows = []
for v, spec in VARIANTS.items():
    row = {"variant": v, "seconds_per_inversion": float(np.mean([j["times"][f"inv__{v}"] for j in JS]))}
    for inp in INPUTS:
        m = measures(f"inv__{v}__{inp}")
        row[f"{inp} accuracy"] = m["bit_accuracy"]
        row[f"{inp} info"] = m["info_confidence"]
    rows.append(row)
TABLE_A = pd.DataFrame(rows).set_index("variant")
BEST_VARIANT = TABLE_A[[f"{c} info" for c in CONFIG["channels"]]].mean(axis=1).idxmax()

rows = []
for lr in CONFIG["refine_lrs"]:
    row = {"learning rate": lr,
           "seconds_per_refinement": float(np.mean([j["times"][f"refine__{lr}"] for j in JS]))}
    for c in CONFIG["channels"]:
        for step in CONFIG["refine_checkpoints"]:
            errs = [h["latent_error"] for j in JS for h in j["history"][f"{lr}__{c}"] if h["step"] == step]
            row[f"{c} latent error @{step}"] = float(np.mean(errs))
        m = measures(f"refinv__{lr}__{c}")
        row[f"{c} accuracy"] = m["bit_accuracy"]
        row[f"{c} info"] = m["info_confidence"]
    rows.append(row)
TABLE_B = pd.DataFrame(rows).set_index("learning rate")
BEST_LR = TABLE_B[[f"{c} info" for c in CONFIG["channels"]]].mean(axis=1).idxmax()
print("Best inversion variant:", BEST_VARIANT, "| best refinement learning rate:", BEST_LR)

# %% Step 6. Pass 2: the two improvements together
spec = VARIANTS[BEST_VARIANT]
COMB = {c: [] for c in CONFIG["channels"]}
for i in tqdm(range(CONFIG["n_images"]), desc="combined"):
    cond = SD.text_embeddings([PROMPTS[i]["prompt"]])
    uncond = SD.text_embeddings([""])
    eps = SD.eps_fn(cond, uncond, spec["guidance"])
    for c in CONFIG["channels"]:
        z_ref = torch.from_numpy(RAW[i][f"ref__{BEST_LR}__{c}"]).to(DEVICE)
        COMB[c].append(SD.ddim_invert(z_ref, eps, STEPS, spec["fixed_point_iters"]).cpu().numpy().ravel())
for i, r in enumerate(RAW):
    for c in CONFIG["channels"]:
        r[f"comb__{c}"] = COMB[c][i]

rows = []
for label, key in [("Phase 3 receiver (encoder, standard g1)", "inv__standard g1__{c}"),
                   (f"encoder + {BEST_VARIANT}", f"inv__{BEST_VARIANT}__{{c}}"),
                   (f"refined (lr {BEST_LR}) + standard g1", f"refinv__{BEST_LR}__{{c}}"),
                   (f"refined (lr {BEST_LR}) + {BEST_VARIANT}", "comb__{c}")]:
    row = {"receiver": label}
    for c in CONFIG["channels"]:
        m = measures(key.format(c=c))
        row[f"{c} accuracy"] = m["bit_accuracy"]
        row[f"{c} info plain"] = m["info_plain"]
        row[f"{c} info confidence"] = m["info_confidence"]
    rows.append(row)
TABLE_C = pd.DataFrame(rows).set_index("receiver")
TABLE_C = TABLE_C[~TABLE_C.index.duplicated()]  # if the best variant is the standard one, rows repeat

# %% Step 7. Save and print the summary
TABLE_A.to_csv(OUT_DIR / "table_a_inversion.csv")
TABLE_B.to_csv(OUT_DIR / "table_b_refinement.csv")
TABLE_C.to_csv(OUT_DIR / "table_c_combined.csv")
with open(OUT_DIR / "run_info.json", "w", encoding="utf-8") as f:
    json.dump({"config": CONFIG, "environment": core.environment_info(DEVICE),
               "best_variant": BEST_VARIANT, "best_lr": BEST_LR}, f, indent=2)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
summary = "\n".join([
    "DPR-Stego Phase 4 tuning: summary",
    f"{CONFIG['n_images']} tuning images | {STEPS} DDIM steps | generation guidance {CONFIG['guidance_scale']} "
    f"| device {core.environment_info(DEVICE)['device']}",
    "info = information per hidden value usable by confidence decoding (bits; higher is better)",
    "",
    "A. Running backwards: variants (oracle = generated latent, no image)",
    TABLE_A.round(4).to_string(),
    "",
    "B. Latent refinement (latent error = distance to the true latent; lower is better), then standard g1",
    TABLE_B.round(4).T.to_string(),
    "",
    f"C. Together: best variant '{BEST_VARIANT}', best learning rate {BEST_LR}",
    TABLE_C.round(4).T.to_string(),
])
with open(OUT_DIR / "summary_tune.txt", "w", encoding="utf-8") as f:
    f.write(summary + "\n")
print(summary)
print("\nAll results are in:", OUT_DIR)
