"""DPR-Stego, Phase 6, step 3: what if the sender and the receiver do not compute exactly alike?

HOW TO RUN (in the terminal, with .venv active):
    python phase6_mismatch.py

WHAT IT DOES
  Reading a message runs the model backwards, so it relies on the receiver computing like the
  sender. This step measures what happens when they differ in realistic ways. It regenerates the
  200 Phase 3 images (32-bit sender, as in Phases 3-5) and reads them with the standard receiver
  under these conditions:
    reference                 the same settings as the sender (32-bit, exact arithmetic, 50 steps)
    receiver fp16             the receiver uses 16-bit numbers (a common speed setting)
    receiver TF32             the receiver lets the GPU use its fast, less exact matrix arithmetic
    receiver 25 / 100 steps   the receiver runs backwards in 25 or 100 steps instead of 50
    receiver trailing steps   the receiver's scheduler uses the other common timestep spacing
    sender fp16               the images were made with 16-bit numbers; 32-bit receiver
    receiver on CPU           32-bit receiver on the processor instead of the GPU (first 10 images, PNG)
  on PNG and JPEG 70 images, and decodes with plain, confidence and calibrated decoding. The
  calibration tables come from the reference condition: the receiver does not know it is mismatched.
  It reports how many bits change, how much the reliable message size shrinks, and how many of the
  messages that mismatch costs plain decoding are recovered by confidence and calibrated decoding.

TIME: about 1.5-2 hours on an RTX 4090 (about 25 seconds per image, plus about 15-20 minutes on the CPU).
  You can stop it with Ctrl+C and run the same command later: finished images are kept.
"""

# %% Step 1. Settings
CONFIG = {
    "n_images": 200,
    "channels": ["png", "jpeg70"],
    "cpu_images": 10,                # "receiver on CPU" for the first images (slow); 0 skips it
    "ladder": [16, 12, 10, 8, 6, 5, 4, 3, 2, 1],
    "low_rates": ["1/3", "2/5"],
    "calibration_bins": 128,
    "regen_checks": 3,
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

import copy
import json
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
import tqdm as _tqdm_module
from diffusers import DDIMScheduler
from tqdm.auto import tqdm

from dprstego import core, metrics, stego

_tqdm_module.tqdm.monitor_interval = 0

DEVICE = core.pick_device()
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}, {core.gpu_memory_gb():.1f} GB")
elif CONFIG["allow_cpu"]:
    print("No GPU found: running on the CPU because allow_cpu is True (for testing the code only).")
else:
    raise SystemExit("PyTorch cannot see an NVIDIA GPU. Run  python check_setup.py  and follow its advice.")
core.full_precision()
HALF = torch.float16 if DEVICE == "cuda" else torch.bfloat16  # 16-bit numbers (bfloat16 only when testing on a CPU)

P3_DIR = PROJECT_DIR / "results" / "phase3_messages"
if not (P3_DIR / "run_info.json").exists():
    raise SystemExit("Phase 3 results were not found. Run  python phase3_messages.py  first.")
with open(P3_DIR / "run_info.json", encoding="utf-8") as f:
    P3 = json.load(f)["config"]
with open(P3_DIR / "prompts.json", encoding="utf-8") as f:
    PROMPTS = json.load(f)
N = min(CONFIG["n_images"], P3["n_images"])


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
STEPS = P3["num_steps"]
CHANNELS = list(CONFIG["channels"])
CONDITIONS = {"ref": "reference", "rx_fp16": "receiver fp16", "rx_tf32": "receiver TF32",
              "rx_25": f"receiver {STEPS // 2} steps", "rx_100": f"receiver {STEPS * 2} steps",
              "rx_trailing": "receiver trailing steps", "tx_fp16": "sender fp16", "rx_cpu": "receiver on CPU"}

OUT_DIR = PROJECT_DIR / "results" / "phase6_mismatch"
RAW_DIR, FIG_DIR = OUT_DIR / "raw", OUT_DIR / "figures"
for _d in (RAW_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)
_settings = {"config": {k: CONFIG[k] for k in ("n_images", "channels", "cpu_images")}, "phase3": P3}
_settings_file = RAW_DIR / "settings.json"
if _settings_file.exists():
    with open(_settings_file, encoding="utf-8") as f:
        if json.load(f) != json.loads(json.dumps(_settings)):
            raise SystemExit("results/phase6_mismatch/raw holds results made with different settings. "
                             "Rename or delete that folder, then run again.")
else:
    with open(_settings_file, "w", encoding="utf-8") as f:
        json.dump(_settings, f, indent=1)
print("Results folder:", OUT_DIR)

# %% Step 3. The sender's model, and the receivers' variants of it
SD = core.load_sd(P3["model_id"], DEVICE)
LATENT_SHAPE = SD.latent_shape(P3["height"], P3["width"])
N_VALUES = int(np.prod(LATENT_SHAPE))
_err = core.ddim_self_test(SD, LATENT_SHAPE, STEPS)
if _err > 1e-3:
    raise SystemExit(f"DDIM self-test failed ({_err:.1e}): stop and report this.")
stego.self_test(verbose=False)


class HalfParts(core.SDParts):
    """The same model with 16-bit weights and 16-bit arithmetic, as a 16-bit pipeline runs it."""

    def eps_fn(self, cond_emb, uncond_emb, guidance):
        base = super().eps_fn(cond_emb.to(HALF), uncond_emb.to(HALF), guidance)
        return lambda x, t: base(x.to(HALF), t)

    @torch.no_grad()
    def encode_uint8(self, images):
        out = []
        for im in images:
            x = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1)[None].to(self.device, HALF)
            out.append(self.vae.encode(x / 127.5 - 1.0).latent_dist.mean * self.scale)
        return torch.cat(out)


from diffusers.utils import logging as _dlog
_verbosity = _dlog.get_verbosity()
_dlog.set_verbosity_error()  # hide a general notice about casting models to 16 bits
SD16 = HalfParts(copy.deepcopy(SD.unet).to(HALF), copy.deepcopy(SD.vae).to(HALF),
                 copy.deepcopy(SD.text_encoder).to(HALF), SD.tokenizer, copy.deepcopy(SD.scheduler), DEVICE)
_dlog.set_verbosity(_verbosity)
SD_TRAIL = core.SDParts(SD.unet, SD.vae, SD.text_encoder, SD.tokenizer,
                        DDIMScheduler.from_config(SD.scheduler.config, timestep_spacing="trailing"), DEVICE)
_lead, _trail = SD.schedule(STEPS)[0], SD_TRAIL.schedule(STEPS)[0]
print(f"Timesteps, sender (leading): {_lead[0]}, {_lead[1]}, ..., {_lead[-1]};  "
      f"receiver trailing: {_trail[0]}, {_trail[1]}, ..., {_trail[-1]}")
print("Model and its variants ready; self-tests passed.")

# %% Step 4. The main run on the GPU: regenerate, then read with every receiver
def tf32_on():
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    return saved


def received_versions(image):
    out = {}
    for c in CHANNELS:
        out[c] = image if c == "png" else core.jpeg_roundtrip(image, int(c[4:]))
    return out


def process_image(i):
    rec = {}
    prompt = [PROMPTS[i]["prompt"]]
    cond, uncond = SD.text_embeddings(prompt), SD.text_embeddings([""])
    cond16, uncond16 = SD16.text_embeddings(prompt), SD16.text_embeddings([""])
    z_T = torch.from_numpy(PH3["z_T"][i][None].astype(np.float32)).to(DEVICE)
    img32 = SD.decode_to_uint8(SD.ddim_sample(z_T, SD.eps_fn(cond, uncond, P3["guidance_scale"]), STEPS))[0]
    img16 = SD16.decode_to_uint8(SD16.ddim_sample(z_T.to(HALF), SD16.eps_fn(cond16, uncond16, P3["guidance_scale"]),
                                                  STEPS))[0]
    eps_ref = SD.eps_fn(cond, uncond, P3["inversion_guidance"])
    eps_half = SD16.eps_fn(cond16, uncond16, P3["inversion_guidance"])
    rx32, rx16 = received_versions(img32), received_versions(img16)
    for c in CHANNELS:
        z0 = SD.encode_uint8([rx32[c]])
        rec[f"zhat__ref__{c}"] = SD.ddim_invert(z0, eps_ref, STEPS).float().cpu().numpy()[0]
        rec[f"zhat__rx_fp16__{c}"] = SD16.ddim_invert(SD16.encode_uint8([rx32[c]]), eps_half, STEPS).float().cpu().numpy()[0]
        saved = tf32_on()
        try:
            rec[f"zhat__rx_tf32__{c}"] = SD.ddim_invert(SD.encode_uint8([rx32[c]]), eps_ref, STEPS).float().cpu().numpy()[0]
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved
        rec[f"zhat__rx_25__{c}"] = SD.ddim_invert(z0, eps_ref, STEPS // 2).float().cpu().numpy()[0]
        rec[f"zhat__rx_100__{c}"] = SD.ddim_invert(z0, eps_ref, STEPS * 2).float().cpu().numpy()[0]
        rec[f"zhat__rx_trailing__{c}"] = SD_TRAIL.ddim_invert(z0, eps_ref, STEPS).float().cpu().numpy()[0]
        rec[f"zhat__tx_fp16__{c}"] = SD.ddim_invert(SD.encode_uint8([rx16[c]]), eps_ref, STEPS).float().cpu().numpy()[0]
    if i < CONFIG["regen_checks"]:
        saved_png = PH3["zhat__png"][i]
        same = float(np.mean((rec["zhat__ref__png"] > 0) == (saved_png > 0)))
        rec["regen_check"] = np.array([np.abs(rec["zhat__ref__png"] - saved_png).max(), same])
        if same < 0.99:
            raise SystemExit(f"Image {i} does not match the Phase 3 image (only {same:.1%} of the signs agree). "
                             "Stop here and send this message.")
    rec["pixels_changed_tx_fp16"] = np.array(np.mean(img32 != img16))
    np.savez(RAW_DIR / f"image_{i:03d}.npz", **rec)


done = {int(p.stem[6:]) for p in RAW_DIR.glob("image_*.npz")}
todo = [i for i in range(N) if i not in done]
print(f"{N - len(todo)} images already finished, {len(todo)} to do.")
if todo:
    print("The progress bar moves once per finished image (about 25 seconds each on an RTX 4090).")
for k, i in enumerate(tqdm(todo, desc="images")):
    t0 = time.time()
    process_image(i)
    if k == 0:
        spent = time.time() - t0
        print(f"\nAbout {spent:.0f} s per image, so about {spent * len(todo) / 3600:.1f} hours on the GPU.")

# the receiver on the CPU (32-bit, the same formulas), for the first images only: it is slow
CPU_IDS = list(range(min(CONFIG["cpu_images"], N))) if DEVICE == "cuda" else []
cpu_todo = [i for i in CPU_IDS if not (RAW_DIR / f"cpu_{i:03d}.npz").exists()]
if cpu_todo:
    print(f"Now the receiver on the CPU for {len(cpu_todo)} images (a few minutes each; the progress bar moves per image).")
    SD_CPU = core.load_sd(P3["model_id"], "cpu")
    for i in tqdm(cpu_todo, desc="CPU receiver"):
        cond, uncond = SD_CPU.text_embeddings([PROMPTS[i]["prompt"]]), SD_CPU.text_embeddings([""])
        z_T = torch.from_numpy(PH3["z_T"][i][None].astype(np.float32)).to(DEVICE)
        img32 = SD.decode_to_uint8(SD.ddim_sample(z_T, SD.eps_fn(SD.text_embeddings([PROMPTS[i]["prompt"]]),
                                                                  SD.text_embeddings([""]), P3["guidance_scale"]), STEPS))[0]
        rec = {"zhat__rx_cpu__png": SD_CPU.ddim_invert(SD_CPU.encode_uint8([img32]),
                                                         SD_CPU.eps_fn(cond, uncond, P3["inversion_guidance"]),
                                                         STEPS).float().numpy()[0]}
        np.savez(RAW_DIR / f"cpu_{i:03d}.npz", **rec)
    del SD_CPU

# %% Step 5. Decode every message under every condition (all CPU cores)
def _load(i):
    with np.load(RAW_DIR / f"image_{i:03d}.npz") as d:
        rec = {k: d[k] for k in d.files}
    cpu = RAW_DIR / f"cpu_{i:03d}.npz"
    if cpu.exists():
        with np.load(cpu) as d:
            rec.update({k: d[k] for k in d.files})
    return rec


NEW = [_load(i) for i in range(N)]
REGEN = [r["regen_check"] for r in NEW if "regen_check" in r]
BITS = PH3["bits"]
COND_KEYS = [k for k in CONDITIONS if all(f"zhat__{k}__{CHANNELS[0]}" in NEW[i] for i in range(N))]
CPU_KEYS = ["rx_cpu"] if NEW[0].get("zhat__rx_cpu__png") is not None else []
DECODERS = ["plain 0/1", "confidence", "calibrated"]


def values(i, k, c):
    return NEW[i][f"zhat__{k}__{c}"].ravel()


SEED = P3["ldpc_seed"]


def _k(frac):
    a, b = (int(x) for x in frac.split("/"))
    return N_VALUES * a // b


_codes = [stego.Code(N_VALUES, r, True, ldpc_seed=SEED) for r in CONFIG["ladder"]]
_codes += [stego.Code(N_VALUES, 1, True, ldpc_seed=SEED, ldpc_k=_k(f)) for f in CONFIG["low_rates"]]
CODES = sorted({c.name: c for c in _codes if c.k >= 8}.values(), key=lambda c: c.k)
P3_NAMES = {f"rep{r}+LDPC" if ldpc else f"rep{r}" for r, ldpc in P3["codes"]}
MAIN_NAME = "rep{}+LDPC".format(P3["main_code"][0]) if P3["main_code"][1] else "rep{}".format(P3["main_code"][0])
KEY = stego.make_key(P3["key_label"])
PERM = stego.interleaver(KEY, N_VALUES)


def message_for(code, index):
    seed = [P3["seed"], int(index), code.r, int(code.use_ldpc)]
    if code.name not in P3_NAMES:
        seed.append(code.k)
    return np.random.default_rng(seed).integers(0, 2, code.k).astype(np.uint8)


# calibration tables from the reference condition (two-fold), applied to every condition
FOLD = np.arange(N) % 2
BINS = int(min(CONFIG["calibration_bins"], max(8, int(np.sum(FOLD == 0)) * N_VALUES // 1000)))
TABLES = {}
for c in CHANNELS:
    v = np.stack([values(i, "ref", c) for i in range(N)]).astype(np.float64)
    for f in (0, 1):
        train = FOLD != f
        TABLES[(c, f)] = metrics.binned_llr_table(v[train].ravel(), BITS[train].ravel(), BINS)


def calibrated(i, k, c):
    edges, table = TABLES[(c, FOLD[i])]
    return metrics.apply_llr_table(values(i, k, c).astype(np.float64), edges, table)


def decode_image(i):
    bits = BITS[i]
    keys = {}
    for code in CODES:
        msg = message_for(code, i)
        kb = (stego.keystream_bits(KEY, i, N_VALUES) if code.name == MAIN_NAME
              else stego.virtual_key_bits(bits, code, msg, PERM))
        keys[code.name] = (msg, kb)
    rows = []
    for k in COND_KEYS + CPU_KEYS:
        for c in CHANNELS:
            if f"zhat__{k}__{c}" not in NEW[i]:
                continue
            zh, cal = values(i, k, c), calibrated(i, k, c)
            for code in CODES:
                msg, kb = keys[code.name]
                for d in DECODERS:
                    got, _ = stego.extract(cal if d == "calibrated" else zh, code, kb, PERM, d != "plain 0/1",
                                           max_iter=P3["ldpc_max_iter"], alpha=P3["ldpc_alpha"])
                    rows.append((i, k, c, code.name, code.k, d, bool(np.array_equal(got, msg))))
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
RESULTS = (pd.DataFrame(ROWS, columns=["image", "condition", "channel", "code", "bits", "decoder", "success"])
           .sort_values(["condition", "channel", "bits", "decoder", "image"]).reset_index(drop=True))
RESULTS["condition"] = RESULTS["condition"].map(CONDITIONS)

# %% Step 6. Bits changed, reliable message sizes, and what soft decoding recovers
acc_rows = []
for k in COND_KEYS + CPU_KEYS:
    for c in CHANNELS:
        ids = [i for i in range(N) if f"zhat__{k}__{c}" in NEW[i]]
        if not ids:
            continue
        acc = [np.mean((values(i, k, c) > 0) == (BITS[i] == 1)) for i in ids]
        changed = [np.mean((values(i, k, c) > 0) != (values(i, "ref", c) > 0)) for i in ids]
        acc_rows.append({"condition": CONDITIONS[k], "channel": c, "images": len(ids),
                         "bit accuracy": np.mean(acc), "signs changed vs reference %": 100 * np.mean(changed),
                         "values changed vs reference (mean abs)": np.mean([np.abs(values(i, k, c) - values(i, "ref", c)).mean()
                                                                            for i in ids])})
ACC = pd.DataFrame(acc_rows).set_index(["condition", "channel"])

MSR = RESULTS.groupby(["condition", "channel", "code", "bits", "decoder"])["success"].mean().mul(100)


def largest(cond, c, d, level=95):
    t = MSR.loc[(cond, c)].xs(d, level="decoder")
    ok = [b for (name, b), v in t.items() if v >= level]
    return max(ok) if ok else 0


BEST = pd.DataFrame([{"condition": CONDITIONS[k], "channel": c, **{d: largest(CONDITIONS[k], c, d) for d in DECODERS}}
                     for k in COND_KEYS for c in CHANNELS]).set_index(["condition", "channel"])

# messages that the matched receiver delivers with plain decoding, but the mismatched one does not
piv = RESULTS.pivot_table(index=["image", "channel", "code"], columns=["condition", "decoder"], values="success",
                          aggfunc="first")
rec_rows = []
for k in COND_KEYS:
    if k == "ref":
        continue
    name = CONDITIONS[k]
    for c in CHANNELS + ["all"]:
        sub = piv if c == "all" else piv.xs(c, level="channel", drop_level=False)
        ref_ok = sub[("reference", "plain 0/1")].astype(bool)
        lost = ref_ok & ~sub[(name, "plain 0/1")].astype(bool)
        n_lost = int(lost.sum())
        rec_rows.append({"condition": name, "channel": c,
                         "messages (image x size)": len(sub),
                         "lost with plain decoding": n_lost,
                         "recovered by confidence %": 100 * float(sub.loc[lost, (name, "confidence")].astype(bool).mean()) if n_lost else np.nan,
                         "recovered by calibrated %": 100 * float(sub.loc[lost, (name, "calibrated")].astype(bool).mean()) if n_lost else np.nan,
                         "lost even with calibrated (vs reference calibrated)": int(
                             (sub[("reference", "calibrated")].astype(bool) & ~sub[(name, "calibrated")].astype(bool)).sum())})
RECOVERY = pd.DataFrame(rec_rows).set_index(["condition", "channel"])

# %% Step 7. Figure
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlecolor": INK, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
CH_COLORS = {"png": "#257de0", "jpeg70": "#f47230"}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.8))
conds = [CONDITIONS[k] for k in COND_KEYS + CPU_KEYS if k != "ref"]
y = np.arange(len(conds))
for j, c in enumerate(CHANNELS):
    vals = [ACC.loc[(cn, c), "signs changed vs reference %"] if (cn, c) in ACC.index else 0.0 for cn in conds]
    ax1.barh(y + (j - 0.5) * 0.38, vals, height=0.36, color=CH_COLORS.get(c, INK2), label=c.upper(), zorder=3)
ax1.set_yticks(y)
ax1.set_yticklabels(conds)
ax1.invert_yaxis()
ax1.set_xlabel("signs that change compared with the matched receiver (%)")
ax1.grid(True, axis="x", color=GRID, lw=0.6, zorder=0)
ax1.legend(frameon=False, fontsize=7)
ax1.set_title("How much each mismatch changes the recovered bits")
conds2 = [CONDITIONS[k] for k in COND_KEYS]
y2 = np.arange(len(conds2))
for j, (d, color) in enumerate((("plain 0/1", "#7f7f7f"), ("calibrated", "#f47230"))):
    ax2.barh(y2 + (j - 0.5) * 0.38, [BEST.loc[(cn, "png"), d] for cn in conds2], height=0.36, color=color,
             label=f"{d} decoding", zorder=3)
ax2.set_yticks(y2)
ax2.set_yticklabels(conds2)
ax2.invert_yaxis()
ax2.set_xlim(left=0)
ax2.set_xlabel("largest message with at least 95% success, PNG (bits per image)")
ax2.grid(True, axis="x", color=GRID, lw=0.6, zorder=0)
ax2.legend(frameon=False, fontsize=7, loc="lower right")
ax2.set_title("Reliable message size under each mismatch")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig1_mismatch.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.show() if INTERACTIVE else plt.close(fig)

# %% Step 8. Save everything and print the summary
RESULTS.to_csv(OUT_DIR / "results_per_image.csv", index=False)
MSR.round(2).to_csv(OUT_DIR / "success_table.csv")
ACC.round(5).to_csv(OUT_DIR / "bits.csv")
RECOVERY.round(2).to_csv(OUT_DIR / "recovery.csv")
with open(OUT_DIR / "run_info.json", "w", encoding="utf-8") as f:
    json.dump({"config": CONFIG, "phase3_config": P3, "environment": core.environment_info(DEVICE),
               "conditions": CONDITIONS, "calibration_bins": BINS, "workers": WORKERS, "decoding_seconds": T_DECODE,
               "regen_checks": [r.tolist() for r in REGEN],
               "timesteps": {"leading": _lead, "trailing": _trail}}, f, indent=2)


def msr_table(c):
    t = MSR.xs(c, level="channel").unstack(["decoder"])
    out = {}
    for k in COND_KEYS:
        cn = CONDITIONS[k]
        sub = t.loc[cn].sort_index(level="bits")
        out[f"{cn}: 0/1 / cal"] = [f"{a:.1f} / {b:.1f}" for a, b in zip(sub["plain 0/1"], sub["calibrated"])]
        index = [f"{b} ({n})" for n, b in sub.index]
    return pd.DataFrame(out, index=index)


regen_text = "; ".join(f"max difference {m:.1e}, same signs {s * 100:.2f}%" for m, s in REGEN) if REGEN else "not run"
px = np.mean([float(r["pixels_changed_tx_fp16"]) for r in NEW])
_acc = ACC.copy()
_acc["bit accuracy"] = _acc["bit accuracy"].round(4)
_acc["signs changed vs reference %"] = _acc["signs changed vs reference %"].round(3)
_acc["values changed vs reference (mean abs)"] = _acc["values changed vs reference (mean abs)"].round(5)
_rec = RECOVERY.copy()
for col in ("recovered by confidence %", "recovered by calibrated %"):
    _rec[col] = _rec[col].round(1)
parts = [
    "DPR-Stego Phase 6, step 3: sender-receiver mismatch",
    f"{N} images (Phase 3 set, regenerated by the 32-bit sender) | standard receiver | decoding took {T_DECODE / 60:.1f} min",
    f"Regeneration check against Phase 3: {regen_text}",
    f"Sender fp16 changes {100 * px:.1f}% of the pixel values of the images (compared with the 32-bit sender)",
    f"Calibrated decoder: tables from the reference condition ({BINS} bins, other half of the images)",
    "",
    "1. Bit accuracy, and how many recovered signs change compared with the matched receiver",
    _acc.to_string(),
    "",
    "2. Largest message with at least 95% success (bits per image)",
    BEST.to_string(),
    "",
    "3. Messages that the matched receiver delivers with plain decoding but the mismatched receiver does not,",
    "   and the share of them recovered by confidence and by calibrated decoding (all sizes together)",
    _rec.to_string(),
    "",
    "4. Message success rate (%), plain / calibrated decoding",
]
for c in CHANNELS:
    parts += ["", f"   {c.upper()}", msr_table(c).to_string()]
summary = "\n".join(parts)
with open(OUT_DIR / "summary.txt", "w", encoding="utf-8") as f:
    f.write(summary + "\n")
print(summary)
print("\nAll results are in:", OUT_DIR)
