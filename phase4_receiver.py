"""DPR-Stego, Phase 4, step 3: the improved receiver on the 200 test images of Phase 3.

HOW TO RUN (in the terminal, with .venv active):
    python phase4_receiver.py

WHAT IT DOES
  It regenerates exactly the same 200 stego images as Phase 3 (from the saved starting noise)
  and reads every message again with the improved receiver chosen in the tuning rounds:
    PNG    clean-up (learning rate 0.03, 300 steps), then the exact backwards run
           (guidance 7.5, 3 correction rounds)
    JPEG   JPEG-aware clean-up (learning rate 0.1, 300 steps, at the file's JPEG quality),
           then the standard backwards run; the exact backwards run is also tested
  The Phase 3 results are reused as the baseline, so old and new receivers are compared on
  exactly the same images and messages.

TIME: about 12 hours on an RTX 4090 (about 3.5 to 4 minutes per image). Start it in the evening.
  You can stop it at any time with Ctrl+C and run the same command later: finished images
  are kept in results/phase4_receiver/raw.
"""

# %% Step 1. Settings
CONFIG = {
    "n_images": 200,                  # the Phase 3 test images (at most as many as Phase 3 has)
    "refine_steps": 300,
    "lr_png": 0.03,                   # chosen in tuning round 2
    "lr_jpeg": 0.1,                   # chosen in tuning round 2 (JPEG-aware clean-up)
    "fixed_point_iters": 3,
    "refine_tf32": True,
    "regen_checks": 3,                # images on which to check that regeneration matches Phase 3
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
import time

import numpy as np

INTERACTIVE = "ipykernel" in sys.modules
import matplotlib
if not INTERACTIVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from tqdm.auto import tqdm

from dprstego import core, jpeg, stego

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
            parts.append({k: d[k] for k in d.files})
    idx = np.concatenate([p["idx"] for p in parts])
    order = np.argsort(idx)
    keys = [k for k in parts[0] if k not in ("idx", "t_gen", "t_inv")]
    out = {k: np.concatenate([p[k] for p in parts])[order] for k in keys}
    if not np.array_equal(idx[order][:N], np.arange(N)):
        raise SystemExit("Some Phase 3 images are missing: finish Phase 3 first.")
    return {k: v[:N] for k, v in out.items()}


PH3 = load_phase3()
CHANNELS = ["png"] + [f"jpeg{q}" for q in P3["jpeg_qualities"]]
STEPS = P3["num_steps"]

OUT_DIR = PROJECT_DIR / "results" / "phase4_receiver"
RAW_DIR, FIG_DIR = OUT_DIR / "raw", OUT_DIR / "figures"
for _d in (RAW_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

_settings = {"config": {k: v for k, v in CONFIG.items() if k != "allow_cpu"}, "phase3": P3}
_settings_file = RAW_DIR / "settings.json"
if _settings_file.exists():
    with open(_settings_file, encoding="utf-8") as f:
        if json.load(f) != json.loads(json.dumps(_settings)):
            raise SystemExit("results/phase4_receiver/raw holds results made with different settings. "
                             "Rename or delete that folder, then run again.")
else:
    with open(_settings_file, "w", encoding="utf-8") as f:
        json.dump(_settings, f, indent=1)
print("Results folder:", OUT_DIR)

# %% Step 3. Load the model and run the self-tests
SD = core.load_sd(P3["model_id"], DEVICE)
LATENT_SHAPE = SD.latent_shape(P3["height"], P3["width"])
N_VALUES = int(np.prod(LATENT_SHAPE))
_err = core.ddim_self_test(SD, LATENT_SHAPE, STEPS)
_plain, _fixed = core.fixed_point_self_test(SD, LATENT_SHAPE, STEPS)
if _err > 1e-3 or _fixed > 1e-3 or _fixed > _plain:
    raise SystemExit(f"Inversion self-tests failed ({_err:.1e}, {_plain:.1e}, {_fixed:.1e}): stop and report this.")
stego.self_test(verbose=False)
print("Self-tests passed.")

# %% Step 4. The main run: regenerate each image, clean up, run backwards
def process_image(i):
    rec = {}
    cond = SD.text_embeddings([PROMPTS[i]["prompt"]])
    uncond = SD.text_embeddings([""])
    z_T = torch.from_numpy(PH3["z_T"][i][None].astype(np.float32)).to(DEVICE)
    z_0 = SD.ddim_sample(z_T, SD.eps_fn(cond, uncond, P3["guidance_scale"]), STEPS)
    image = SD.decode_to_uint8(z_0)[0]
    received = {"png": image}
    for q in P3["jpeg_qualities"]:
        received[f"jpeg{q}"] = core.jpeg_roundtrip(image, q)
    eps_std = SD.eps_fn(cond, uncond, P3["inversion_guidance"])
    eps_exact = SD.eps_fn(cond, uncond, P3["guidance_scale"])

    if i < CONFIG["regen_checks"]:  # is this exactly the Phase 3 image?
        zh = SD.ddim_invert(SD.encode_uint8([image]), eps_std, STEPS).cpu().numpy()[0]
        saved = PH3["zhat__png"][i]
        rec["regen_check"] = np.array([np.abs(zh - saved).max(), np.mean((zh > 0) == (saved > 0))])
        if rec["regen_check"][1] < 0.99:
            raise SystemExit(f"Image {i} does not match the Phase 3 image (only {rec['regen_check'][1]:.1%} "
                             "of the signs agree). Stop here and send this message.")

    for c in CHANNELS:
        start = SD.encode_uint8([received[c]])
        if c.startswith("jpeg"):
            lr, model = CONFIG["lr_jpeg"], jpeg.jpeg_forward_model(int(c[4:]))
        else:
            lr, model = CONFIG["lr_png"], None
        z_ref, hist = SD.refine_latent(start, received[c], CONFIG["refine_steps"], lr,
                                       checkpoints=(0, CONFIG["refine_steps"]), z_true=z_0,
                                       tf32=CONFIG["refine_tf32"], forward_model=model)
        rec[f"laterr__{c}"] = np.array([hist[0]["latent_error"], hist[-1]["latent_error"]])
        rec[f"zhat_std__{c}"] = SD.ddim_invert(z_ref, eps_std, STEPS).cpu().numpy()[0]
        rec[f"zhat_exact__{c}"] = SD.ddim_invert(z_ref, eps_exact, STEPS,
                                                 CONFIG["fixed_point_iters"]).cpu().numpy()[0]
    np.savez(RAW_DIR / f"image_{i:03d}.npz", **rec)


done = {int(p.stem[6:]) for p in RAW_DIR.glob("image_*.npz")}
todo = [i for i in range(N) if i not in done]
print(f"{N - len(todo)} images already finished, {len(todo)} to do.")
if todo:
    print("The progress bar moves once per finished image (about 3.5 to 4 minutes each on an RTX 4090).")
for k, i in enumerate(tqdm(todo, desc="images")):
    t0 = time.time()
    process_image(i)
    if k == 0:
        spent = time.time() - t0
        print(f"\nAbout {spent / 60:.1f} minutes per image, so about {spent * len(todo) / 3600:.1f} hours in total.")

# %% Step 5. Decode every message with every receiver, code and decoder
def _load(i):
    with np.load(RAW_DIR / f"image_{i:03d}.npz") as d:
        return {k: d[k] for k in d.files}


NEW = [_load(i) for i in range(N)]
REGEN = [r["regen_check"] for r in NEW if "regen_check" in r]
RECEIVERS = {"Phase 3 receiver": lambda i, c: PH3[f"zhat__{c}"][i],
             "clean-up + standard": lambda i, c: NEW[i][f"zhat_std__{c}"],
             "clean-up + exact": lambda i, c: NEW[i][f"zhat_exact__{c}"]}
PROPOSED = {c: ("clean-up + exact" if c == "png" else "clean-up + standard") for c in CHANNELS}

KEY = stego.make_key(P3["key_label"])
PERM = stego.interleaver(KEY, N_VALUES)
CODES = stego.build_codes(N_VALUES, [tuple(c) for c in P3["codes"]], ldpc_seed=P3["ldpc_seed"])
MAIN = next(c for c in CODES if [c.r, c.use_ldpc] == list(P3["main_code"]))


def message_for(code, index):  # exactly as in Phase 3
    rng = np.random.default_rng([P3["seed"], int(index), code.r, int(code.use_ldpc)])
    return rng.integers(0, 2, code.k).astype(np.uint8)


rows, t0 = [], time.time()
for i in tqdm(range(N), desc="decoding"):
    bits = PH3["bits"][i]
    key_bits = {code.name: (stego.keystream_bits(KEY, i, N_VALUES) if code is MAIN else
                            stego.virtual_key_bits(bits, code, message_for(code, i), PERM)) for code in CODES}
    for c in CHANNELS:
        for rname, get in RECEIVERS.items():
            zh = get(i, c).ravel()
            raw_acc = float(np.mean((zh > 0) == bits))
            for code in CODES:
                msg = message_for(code, i)
                for soft in (False, True):
                    got, _ = stego.extract(zh, code, key_bits[code.name], PERM, soft,
                                           max_iter=P3["ldpc_max_iter"], alpha=P3["ldpc_alpha"])
                    rows.append({"image": i, "channel": c, "receiver": rname, "code": code.name,
                                 "bits": code.k, "decoder": "confidence" if soft else "plain 0/1",
                                 "success": bool(np.array_equal(got, msg)), "raw_accuracy": raw_acc})
RESULTS = pd.DataFrame(rows)
T_DECODE = time.time() - t0

SUCCESS = (RESULTS.groupby(["receiver", "code", "bits", "channel", "decoder"])["success"].mean().mul(100)
           .unstack(["channel", "decoder"]))
SUCCESS = SUCCESS.reindex(columns=pd.MultiIndex.from_product([CHANNELS, ["plain 0/1", "confidence"]]))


def best_bits(receiver, channel, decoder):
    tab = SUCCESS.loc[receiver][(channel, decoder)]
    ok = [bits for (name, bits), v in tab.items() if v >= 95]
    return max(ok) if ok else 0


BEST = pd.DataFrame([{"channel": c, "receiver": r, "plain 0/1": best_bits(r, c, "plain 0/1"),
                      "confidence": best_bits(r, c, "confidence")}
                     for c in CHANNELS for r in RECEIVERS]).set_index(["channel", "receiver"])

# raw accuracy per receiver: mean and the hardest images (5th and 25th percentile over images)
per_image = RESULTS.drop_duplicates(["image", "channel", "receiver"])
ACC = per_image.groupby(["channel", "receiver"])["raw_accuracy"].agg(
    mean="mean", p05=lambda s: s.quantile(0.05), p25=lambda s: s.quantile(0.25), median="median")
ACC = ACC.reindex(pd.MultiIndex.from_product([CHANNELS, list(RECEIVERS)]))
LATERR = pd.DataFrame({c: [np.mean([r[f"laterr__{c}"][0] for r in NEW]),
                           np.mean([r[f"laterr__{c}"][1] for r in NEW])] for c in CHANNELS},
                      index=["before clean-up", "after clean-up"])

pd.set_option("display.width", 250)
print(BEST.to_string())

# %% Step 6. Figure: Phase 3 receiver vs improved receiver
fig, axes = plt.subplots(1, len(CHANNELS), figsize=(3.6 * len(CHANNELS), 3.4), sharey=True, squeeze=False)
ldpc = [code for code in CODES if code.use_ldpc]
for ax, c in zip(axes[0], CHANNELS):
    for rname, color in (("Phase 3 receiver", "tab:gray"), (PROPOSED[c], "tab:red")):
        for d, ls in (("plain 0/1", "--"), ("confidence", "-")):
            y = [SUCCESS.loc[(rname, code.name, code.k), (c, d)] for code in ldpc]
            label = f"{'improved' if rname != 'Phase 3 receiver' else 'Phase 3'} receiver, {d}"
            ax.plot([code.k for code in ldpc], y, ls, marker="o", ms=3.5, color=color,
                    alpha=1.0 if d == "confidence" else 0.7, label=label)
    ax.set_xscale("log", base=2)
    ax.set_title(c)
    ax.set_xlabel("message bits per image")
    ax.set_ylim(-3, 103)
axes[0][0].set_ylabel("message success rate (%)")
axes[0][0].legend(frameon=False, fontsize=6.5, loc="lower left")
fig.suptitle("Repetition + LDPC codes: share of images whose whole message came back", y=1.03)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig1_receivers.png", dpi=150, bbox_inches="tight")
plt.show() if INTERACTIVE else plt.close(fig)

# %% Step 7. Save everything and print the summary
RESULTS.to_csv(OUT_DIR / "results_per_image.csv", index=False)
SUCCESS.round(2).to_csv(OUT_DIR / "success_table.csv")
with open(OUT_DIR / "run_info.json", "w", encoding="utf-8") as f:
    json.dump({"config": CONFIG, "phase3_config": P3, "environment": core.environment_info(DEVICE),
               "proposed": PROPOSED, "decoding_seconds": T_DECODE,
               "regen_checks": [r.tolist() for r in REGEN]}, f, indent=2)

_tab = SUCCESS.round(1).copy()
_tab.columns = [f"{c} {'0/1' if d == 'plain 0/1' else 'conf'}" for c, d in _tab.columns]
regen_text = ("; ".join(f"max difference {m:.1e}, same signs {s * 100:.2f}%" for m, s in REGEN)
              if REGEN else "not run")
summary = "\n".join([
    "DPR-Stego Phase 4: improved receiver on the Phase 3 test images",
    f"{N} images | device {core.environment_info(DEVICE)['device']} | decoding took {T_DECODE / 60:.1f} min",
    f"Regeneration check against Phase 3: {regen_text}",
    "Improved receiver: " + ", ".join(f"{c} = {PROPOSED[c]}" for c in CHANNELS),
    "",
    "Latent error (distance to the true latent)",
    LATERR.round(4).to_string(),
    "",
    "Raw bit accuracy over images (mean, 5% hardest, 25% hardest, median)",
    ACC.round(4).to_string(),
    "",
    "Largest message with at least 95% success (bits per image)",
    BEST.to_string(),
    "",
    "Message success rate (% of images whose whole message came back exactly)",
    _tab.to_string(),
])
with open(OUT_DIR / "summary.txt", "w", encoding="utf-8") as f:
    f.write(summary + "\n")
print(summary)
print("\nAll results are in:", OUT_DIR)
