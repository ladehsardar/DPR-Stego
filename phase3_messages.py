"""DPR-Stego, Phase 3: hiding real encrypted messages, and reading them back.

HOW TO RUN (in the terminal, with .venv active):
    python phase3_messages.py

WHAT IT DOES
  For each of 200 images:
    1. a secret message gets error-correcting bits, then everything is encrypted (ChaCha20)
       and written into the signs of the starting noise (distribution-preserving mapping);
    2. the image is generated and saved as PNG, or compressed as JPEG (quality 90, 70, 50);
    3. the receiver runs the generator backwards and decodes the message.

  Two receivers are compared on exactly the same images:
    plain 0/1    uses only the sign of each recovered value (the usual approach)
    confidence   also uses the size of each value (our method)
  with eight codes, carrying from 256 to 8,192 message bits per image.

  Main result: the message success rate = share of images whose WHOLE message comes back exactly.

HOW ONE SET OF IMAGES TESTS EVERY CODE
  Each image carries a real message in the 2,048-bit code. Because everything written into the
  noise is encrypted, the transmitted bits are uniform random, so for any other code the same
  image is exactly what that code's receiver would face with some valid keystream.

IF IT STOPS: run it again. Finished images are kept in results/phase3_messages/raw.
"""

# %% Step 1. Settings
CONFIG = {
    "model_id": "sd2-community/stable-diffusion-2-1-base",
    "n_images": 200,
    "height": 512,
    "width": 512,
    "num_steps": 50,
    "guidance_scale": 7.5,           # generation
    "inversion_guidance": 1.0,       # receiver: true prompt, guidance 1 (the best mode in Phase 2)
    "batch_size": "auto",
    "attention_slicing": "auto",
    "seed": 3030,                    # prompts and messages; different from Phase 2, so new images
    "key_label": "DPR-Stego Phase 3 experiment key",
    "jpeg_qualities": [90, 70, 50],
    # codes: [repetition factor, with LDPC?]; message bits = 16384 / r, or 16384 / (2 r) with LDPC
    "codes": [[64, False], [32, False], [16, False],
              [16, True], [8, True], [4, True], [2, True], [1, True]],
    "main_code": [4, True],          # the code of the real messages (2,048 bits)
    "ldpc_seed": 0,
    "ldpc_max_iter": 100,
    "ldpc_alpha": 0.8,
    "n_examples_to_save": 8,
    "allow_cpu": False,              # needs an NVIDIA GPU; True only for testing the code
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

INTERACTIVE = "ipykernel" in sys.modules
import matplotlib
if not INTERACTIVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from scipy import stats
from tqdm.auto import tqdm

from dprstego import core, data, stego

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

OUT_DIR = PROJECT_DIR / "results" / "phase3_messages"
RAW_DIR, FIG_DIR, EX_DIR = OUT_DIR / "raw", OUT_DIR / "figures", OUT_DIR / "examples"
for _d in (RAW_DIR, FIG_DIR, EX_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def finish_figure(fig, name):
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    if INTERACTIVE:
        plt.show()
    else:
        plt.close(fig)


print("Results folder:", OUT_DIR)

# %% Step 3. Prompts from MS-COCO (new prompts: a different seed from Phase 2)
PROMPTS = data.select_prompts(data.coco_captions_file(PROJECT_DIR / "data" / "coco"),
                              CONFIG["n_images"], CONFIG["seed"])
with open(OUT_DIR / "prompts.json", "w", encoding="utf-8") as f:
    json.dump(PROMPTS, f, indent=1, ensure_ascii=False)
print(f"{len(PROMPTS)} prompts selected, for example: {PROMPTS[0]['prompt']}")

# %% Step 4. Load Stable Diffusion and run both self-tests
SD = core.load_sd(CONFIG["model_id"], DEVICE, attention_slicing=CONFIG["attention_slicing"])
LATENT_SHAPE = SD.latent_shape(CONFIG["height"], CONFIG["width"])
N_VALUES = int(np.prod(LATENT_SHAPE))
_err = core.ddim_self_test(SD, LATENT_SHAPE, CONFIG["num_steps"])
if _err > 1e-3:
    raise SystemExit(f"Sampling and inversion are not consistent (error {_err:.1e}): stop and report this.")
print(f"Formula self-test passed (round-trip error {_err:.1e}).")
stego.self_test()

# %% Step 5. Key, interleaver, codes and messages
KEY = stego.make_key(CONFIG["key_label"])
PERM = stego.interleaver(KEY, N_VALUES)
CODES = stego.build_codes(N_VALUES, [tuple(c) for c in CONFIG["codes"]], ldpc_seed=CONFIG["ldpc_seed"])
MAIN = next(c for c in CODES if [c.r, c.use_ldpc] == list(CONFIG["main_code"]))


def message_for(code, index):
    """The secret message of one image for one code (random bits, like compressed or encrypted data)."""
    rng = np.random.default_rng([CONFIG["seed"], int(index), code.r, int(code.use_ldpc)])
    return rng.integers(0, 2, code.k).astype(np.uint8)


print("Codes (message bits per image):", ", ".join(f"{c.name} {c.k}" for c in CODES))
print(f"Real messages use {MAIN.name} ({MAIN.k} bits).")

# %% Step 6. The main run: embed, generate, compress, receive
CHANNELS = ["png"] + [f"jpeg{q}" for q in CONFIG["jpeg_qualities"]]
N, B, STEPS = CONFIG["n_images"], CONFIG["batch_size"], CONFIG["num_steps"]

_settings = {k: CONFIG[k] for k in ("model_id", "height", "width", "num_steps", "guidance_scale",
                                    "inversion_guidance", "seed", "key_label", "jpeg_qualities", "main_code")}
_settings_file = RAW_DIR / "settings.json"
if _settings_file.exists():
    with open(_settings_file, encoding="utf-8") as f:
        if json.load(f) != json.loads(json.dumps(_settings)):
            raise SystemExit("results/phase3_messages/raw holds results made with different settings. "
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

    # 1. sender: message -> code -> encryption -> noise
    z_list, bits_list = [], []
    for i in idx:
        z, bits = stego.embed(message_for(MAIN, i), MAIN, KEY, i, PERM)
        z_list.append(z.reshape(LATENT_SHAPE))
        bits_list.append(bits)
    z_T = torch.from_numpy(np.stack(z_list).astype(np.float32)).to(DEVICE)

    # 2. generate the stego images
    core.sync(DEVICE); t0 = time.time()
    z_0 = SD.ddim_sample(z_T, SD.eps_fn(cond, uncond, CONFIG["guidance_scale"]), STEPS)
    images = SD.decode_to_uint8(z_0)
    core.sync(DEVICE); t_gen = (time.time() - t0) / n

    # 3. the channel, and 4. the receiver: VAE encoder, then run backwards with the true prompt
    received = {"png": list(images)}
    for q in CONFIG["jpeg_qualities"]:
        received[f"jpeg{q}"] = [core.jpeg_roundtrip(im, q) for im in images]
    eps_inv = SD.eps_fn(cond, uncond, CONFIG["inversion_guidance"])
    out = {"idx": np.array(idx), "bits": np.stack(bits_list), "z_T": z_T.cpu().numpy()}
    core.sync(DEVICE); t0 = time.time()
    for c, ims in received.items():
        out[f"zhat__{c}"] = SD.ddim_invert(SD.encode_uint8(ims), eps_inv, STEPS).cpu().numpy()
    core.sync(DEVICE)
    out["t_gen"] = t_gen
    out["t_inv"] = (time.time() - t0) / (n * len(received))
    np.savez(RAW_DIR / f"batch_{idx[0]:05d}.npz", **out)

    for k, i in enumerate(idx):
        if i < CONFIG["n_examples_to_save"]:
            Image.fromarray(images[k]).save(EX_DIR / f"stego_{i:03d}.png")
    return t_gen + out["t_inv"] * len(received)


todo = [i for i in range(N) if i not in finished_indices()]
print(f"{N - len(todo)} images already finished, {len(todo)} to do.")
EMPTY_EMB = SD.text_embeddings([""])
try:
    for b_start in tqdm(range(0, len(todo), B), desc="batches"):
        per_image = process_batch(todo[b_start:b_start + B])
        if b_start == 0:
            print(f"\nAbout {per_image:.1f} s per image, so about {per_image * len(todo) / 60:.0f} minutes "
                  "for the images, plus a few minutes of decoding at the end.")
except torch.cuda.OutOfMemoryError:
    raise SystemExit("The GPU ran out of memory. In Step 1 set \"batch_size\": 1 and \"attention_slicing\": True, "
                     "close other programs that use the GPU, and run again. Finished images are kept.") from None
print("Main run finished.")

# %% Step 7. Decode every image with every code and both receivers
def load_raw():
    parts = []
    for path in sorted(RAW_DIR.glob("batch_*.npz")):
        with np.load(path) as d:
            parts.append({k: d[k] for k in d.files})
    idx = np.concatenate([p["idx"] for p in parts])
    keep = idx < N
    order = np.argsort(idx[keep])
    if not np.array_equal(idx[keep][order], np.arange(N)):
        raise SystemExit("Some images are missing: run the script again.")
    keys = [k for k in parts[0] if k not in ("idx", "t_gen", "t_inv")]
    out = {k: np.concatenate([p[k] for p in parts])[keep][order] for k in keys}
    out["t_gen"] = float(np.mean([p["t_gen"] for p in parts]))
    out["t_inv"] = float(np.mean([p["t_inv"] for p in parts]))
    return out


DATA = load_raw()
rows, t0 = [], time.time()
for i in tqdm(range(N), desc="decoding"):
    bits = DATA["bits"][i]
    key_bits = {}
    for code in CODES:
        if code is MAIN:
            key_bits[code.name] = stego.keystream_bits(KEY, i, N_VALUES)  # the real keystream
        else:
            key_bits[code.name] = stego.virtual_key_bits(bits, code, message_for(code, i), PERM)
    for c in CHANNELS:
        zh = DATA[f"zhat__{c}"][i].ravel()
        raw_acc = float(np.mean((zh > 0) == bits))
        for code in CODES:
            msg = message_for(code, i)
            for soft in (False, True):
                got, _ = stego.extract(zh, code, key_bits[code.name], PERM, soft,
                                       max_iter=CONFIG["ldpc_max_iter"], alpha=CONFIG["ldpc_alpha"])
                rows.append({"image": i, "channel": c, "code": code.name, "bits": code.k,
                             "family": "repetition + LDPC" if code.use_ldpc else "repetition",
                             "decoder": "confidence" if soft else "plain 0/1",
                             "success": bool(np.array_equal(got, msg)),
                             "bit_errors": int(np.sum(got != msg)), "raw_accuracy": raw_acc})
RESULTS = pd.DataFrame(rows)
T_DECODE = time.time() - t0

# Success table: rows = codes, columns = channel x decoder, values in percent
SUCCESS = (RESULTS.groupby(["code", "bits", "channel", "decoder"])["success"].mean().mul(100)
           .unstack(["channel", "decoder"]))
SUCCESS = SUCCESS.reindex(columns=pd.MultiIndex.from_product([CHANNELS, ["plain 0/1", "confidence"]]))
SUCCESS = SUCCESS.reindex([(c.name, c.k) for c in CODES])

# Largest message that comes back in at least 95% of images
BEST = {}
for c in CHANNELS:
    for d in ("plain 0/1", "confidence"):
        ok = [bits for (name, bits), v in SUCCESS[(c, d)].items() if v >= 95]
        BEST[(c, d)] = max(ok) if ok else 0
BEST = pd.DataFrame({d: [BEST[(c, d)] for c in CHANNELS] for d in ("plain 0/1", "confidence")}, index=CHANNELS)

RAW_ACC = RESULTS.groupby("channel")["raw_accuracy"].mean().reindex(CHANNELS)

# Noise check: the stego noise must be exactly standard Gaussian
_z = DATA["z_T"].ravel().astype(np.float64)
NOISE = {"mean": float(_z.mean()), "std": float(_z.std()), "share_positive": float(np.mean(_z > 0)),
         "ks_p": float(stats.kstest(_z, "norm").pvalue), "n_values": int(_z.size)}

pd.set_option("display.width", 250)
print("Message success rate (%)")
print(SUCCESS.round(1).to_string())
print("\nLargest message with at least 95% success (bits per image)")
print(BEST.to_string())

# %% Step 8. Figure: message success rate against message size
fig, axes = plt.subplots(1, len(CHANNELS), figsize=(3.6 * len(CHANNELS), 3.4), sharey=True, squeeze=False)
for ax, c in zip(axes[0], CHANNELS):
    for family, marker in (("repetition + LDPC", "o"), ("repetition", "s")):
        fam = [code for code in CODES if (code.use_ldpc == (family == "repetition + LDPC"))]
        x = [code.k for code in fam]
        for d, ls in (("plain 0/1", "--"), ("confidence", "-")):
            y = [SUCCESS.loc[(code.name, code.k), (c, d)] for code in fam]
            ax.plot(x, y, ls, marker=marker, ms=4, label=f"{d}, {family}")
    ax.set_xscale("log", base=2)
    ax.set_title(c)
    ax.set_xlabel("message bits per image")
    ax.set_ylim(-3, 103)
axes[0][0].set_ylabel("message success rate (%)")
axes[0][0].legend(frameon=False, fontsize=6.5, loc="lower left")
fig.suptitle("Share of images whose whole message came back", y=1.03)
plt.tight_layout()
finish_figure(fig, "fig1_success_vs_bits.png")

# %% Step 9. Save everything and print the summary
RESULTS.to_csv(OUT_DIR / "results_per_image.csv", index=False)
SUCCESS.round(2).to_csv(OUT_DIR / "success_table.csv")
run_info = {
    "config": CONFIG,
    "environment": core.environment_info(DEVICE),
    "timing_seconds": {"generate_per_image": DATA["t_gen"], "invert_per_image_per_channel": DATA["t_inv"],
                       "decoding_total": T_DECODE},
    "noise_check": NOISE,
    "codes": [{"name": c.name, "message_bits": c.k, "repetition": c.r, "ldpc": c.use_ldpc} for c in CODES],
}
with open(OUT_DIR / "run_info.json", "w", encoding="utf-8") as f:
    json.dump(run_info, f, indent=2)

_tab = SUCCESS.round(1).copy()
_tab.columns = [f"{c} {'0/1' if d == 'plain 0/1' else 'conf'}" for c, d in _tab.columns]
env = run_info["environment"]
summary = "\n".join([
    "DPR-Stego Phase 3: summary",
    f"model {CONFIG['model_id']} | {N} images | {STEPS} DDIM steps | guidance {CONFIG['guidance_scale']} "
    f"| inversion guidance {CONFIG['inversion_guidance']}",
    f"device {env['device']} | torch {env['torch']} | diffusers {env['diffusers']}",
    f"time per image: generate {DATA['t_gen']:.1f} s, one inversion {DATA['t_inv']:.1f} s; "
    f"decoding all {len(RESULTS)} cases took {T_DECODE / 60:.1f} min",
    "",
    f"Noise check ({NOISE['n_values']} values): mean {NOISE['mean']:+.4f}, std {NOISE['std']:.4f}, "
    f"share positive {NOISE['share_positive']:.4f}, KS test against N(0,1) p = {NOISE['ks_p']:.3f}",
    "Raw bit accuracy before decoding: " + ", ".join(f"{c} {v:.4f}" for c, v in RAW_ACC.items()),
    "",
    "Message success rate (% of images whose whole message came back exactly)",
    _tab.to_string(),
    "",
    "Largest message with at least 95% success (bits per image)",
    BEST.to_string(),
])
with open(OUT_DIR / "summary.txt", "w", encoding="utf-8") as f:
    f.write(summary + "\n")
print(summary)
print("\nAll results are in:", OUT_DIR)
