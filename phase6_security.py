"""DPR-Stego, Phase 6, step 1: can a warden tell our stego images from ordinary generated images?

HOW TO RUN (in the terminal, with .venv active):
    python phase6_security.py

WHAT IT DOES
  It generates pairs of images with the same model, settings and prompts (new MS-COCO captions):
    cover    ordinary generation: the starting noise is plain random noise
    stego    our scheme: the starting noise carries an encrypted, coded message
  plus "control" images whose noise carries a message with a mapping that is NOT distribution-
  preserving (noise values near zero are never used, which makes messages easier to read back).
  The control checks that the test can find a scheme that should be findable.

  Then it plays the warden of NS-DSer (Zhu et al., arXiv 2602.10219). The warden knows the model
  but not the prompt, so it runs each image backwards with an empty prompt (20 steps), computes
  10 statistics of the recovered noise (mean, variance, skewness, kurtosis and interquartile range,
  directly and on the DCT of each channel), and trains three classifiers to tell the groups apart,
  with 10-fold cross-validation. 50% accuracy means the warden does no better than guessing.
  It also saves all images as PNG files (about 2.5 GB), for an image-based test later.

TIME: about 4-5 hours on an RTX 4090. You can stop it with Ctrl+C and run the same command
  later: finished batches are kept in results/phase6_security/raw.
"""

# %% Step 1. Settings
CONFIG = {
    "model_id": "sd2-community/stable-diffusion-2-1-base",
    "n_pairs": 2000,                 # cover/stego pairs (NS-DSer used 1,800 + 200)
    "n_control": 1000,               # control images (paired with the first covers)
    "height": 512,
    "width": 512,
    "num_steps": 50,
    "guidance_scale": 7.5,
    "seed": 6060,                    # prompts, cover noise and messages: new images
    "key_label": "DPR-Stego Phase 6 security key",
    "code": [1, True],               # message code (rep1 + LDPC, 8,192 bits); every code gives the same noise distribution
    "control_gap": 0.2,              # control: the 20% of noise values closest to zero are never used
    "warden_steps": 20,              # warden: empty prompt, DDIM, 20 steps
    "folds": 10,
    "save_images": True,
    "batch_size": "auto",
    "attention_slicing": "auto",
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
import math
import shutil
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
from scipy import special, stats
from scipy.fft import dctn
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

KINDS = ["cover", "stego", "control"]
OUT_DIR = PROJECT_DIR / "results" / "phase6_security"
RAW_DIR, FIG_DIR, IMG_DIR = OUT_DIR / "raw", OUT_DIR / "figures", OUT_DIR / "images"
for _d in [RAW_DIR, FIG_DIR] + [IMG_DIR / k for k in KINDS]:
    _d.mkdir(parents=True, exist_ok=True)
NP, NC = CONFIG["n_pairs"], min(CONFIG["n_control"], CONFIG["n_pairs"])
if CONFIG["save_images"]:
    _need_gb = (2 * NP + NC) * 0.5 / 1024 + 0.5
    _free_gb = shutil.disk_usage(OUT_DIR).free / 1024 ** 3
    if _free_gb < _need_gb:
        raise SystemExit(f"Only {_free_gb:.1f} GB of disk space is free, and the images need about {_need_gb:.1f} GB. "
                         "Free some space, or set \"save_images\": False.")
print("Results folder:", OUT_DIR)

# %% Step 3. Prompts from MS-COCO (new prompts: a different seed from the earlier phases)
PROMPTS = data.select_prompts(data.coco_captions_file(PROJECT_DIR / "data" / "coco"), NP, CONFIG["seed"])
with open(OUT_DIR / "prompts.json", "w", encoding="utf-8") as f:
    json.dump(PROMPTS, f, indent=1, ensure_ascii=False)
print(f"{len(PROMPTS)} prompts selected, for example: {PROMPTS[0]['prompt']}")

# %% Step 4. Load Stable Diffusion and run the self-tests
SD = core.load_sd(CONFIG["model_id"], DEVICE, attention_slicing=CONFIG["attention_slicing"])
LATENT_SHAPE = SD.latent_shape(CONFIG["height"], CONFIG["width"])
N_VALUES = int(np.prod(LATENT_SHAPE))
_err = core.ddim_self_test(SD, LATENT_SHAPE, CONFIG["num_steps"])
if _err > 1e-3:
    raise SystemExit(f"Sampling and inversion are not consistent (error {_err:.1e}): stop and report this.")
stego.self_test(verbose=False)
print("Self-tests passed.")

# %% Step 5. The three kinds of starting noise
KEY = stego.make_key(CONFIG["key_label"])
PERM = stego.interleaver(KEY, N_VALUES)
CODE = stego.Code(N_VALUES, CONFIG["code"][0], CONFIG["code"][1], ldpc_seed=0)


def start_noise(kind, i):
    """The starting noise of image i of one kind (flat float64 array)."""
    if kind == "cover":  # ordinary generation
        return core.seeded_noise([CONFIG["seed"] * 100_000 + i], LATENT_SHAPE, "cpu")[0].numpy().ravel().astype(np.float64)
    if kind == "stego":  # our scheme: message -> code -> encryption -> distribution-preserving mapping
        msg = np.random.default_rng([CONFIG["seed"], i, 1]).integers(0, 2, CODE.k).astype(np.uint8)
        return stego.embed(msg, CODE, KEY, i, PERM)[0]
    # control: same idea, but magnitudes never come from the 20% of the distribution nearest zero
    rng = np.random.default_rng([CONFIG["seed"], i, 2])
    bits = rng.integers(0, 2, N_VALUES)
    u = CONFIG["control_gap"] + (1.0 - CONFIG["control_gap"]) * rng.random(N_VALUES)
    mag = special.ndtri((1.0 + u) / 2.0)
    return np.where(bits == 1, mag, -mag)


def features(x):
    """The 10 NS-DSer statistics of a recovered noise (C x h x w): on the values and on their per-channel DCT."""
    out = []
    for arr in (x.ravel(), dctn(x, axes=(1, 2), norm="ortho").ravel()):
        q25, q75 = np.percentile(arr, [25, 75])
        out += [arr.mean(), arr.var(), stats.skew(arr), stats.kurtosis(arr), q75 - q25]
    return np.array(out)


FEATURE_NAMES = [f"{s} ({w})" for w in ("noise", "DCT") for s in ("mean", "variance", "skewness", "kurtosis", "IQR")]

# %% Step 6. The main run: generate, save, and let the warden run each image backwards
B, STEPS = CONFIG["batch_size"], CONFIG["num_steps"]
_settings = {k: CONFIG[k] for k in ("model_id", "n_pairs", "n_control", "height", "width", "num_steps", "guidance_scale",
                                    "seed", "key_label", "code", "control_gap", "warden_steps")}
_settings_file = RAW_DIR / "settings.json"
if _settings_file.exists():
    with open(_settings_file, encoding="utf-8") as f:
        if json.load(f) != json.loads(json.dumps(_settings)):
            raise SystemExit("results/phase6_security/raw holds results made with different settings. "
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
    cond = SD.text_embeddings([PROMPTS[i]["prompt"] for i in idx])
    out = {"idx": np.array(idx)}
    core.sync(DEVICE); t0 = time.time()
    for kind in KINDS:
        sel = [i for i in idx if kind != "control" or i < NC]
        if not sel:
            continue
        rows = [idx.index(i) for i in sel]
        z_true = np.stack([start_noise(kind, i) for i in sel])
        z_T = torch.from_numpy(z_true.reshape((len(sel),) + tuple(LATENT_SHAPE)).astype(np.float32)).to(DEVICE)
        uncond = EMPTY_EMB.repeat(len(sel), 1, 1)
        z_0 = SD.ddim_sample(z_T, SD.eps_fn(cond[rows], uncond, CONFIG["guidance_scale"]), STEPS)
        images = SD.decode_to_uint8(z_0)
        if CONFIG["save_images"]:
            for k, i in enumerate(sel):
                Image.fromarray(images[k]).save(IMG_DIR / kind / f"{i:05d}.png")
        # the warden: empty prompt, no guidance, a short deterministic backwards run
        warden_eps = SD.eps_fn(uncond, uncond, 1.0)
        x_hat = SD.ddim_invert(SD.encode_uint8(list(images)), warden_eps, CONFIG["warden_steps"]).cpu().numpy()
        out[f"idx__{kind}"] = np.array(sel)
        out[f"features__{kind}"] = np.stack([features(x.astype(np.float64)) for x in x_hat])
        out[f"agree__{kind}"] = np.mean((x_hat.reshape(len(sel), -1) > 0) == (z_true > 0), axis=1)
        out[f"xhat__{kind}"] = x_hat.astype(np.float16)
    core.sync(DEVICE)
    out["seconds"] = time.time() - t0
    np.savez(RAW_DIR / f"batch_{idx[0]:05d}.npz", **out)
    return out["seconds"]


todo = [i for i in range(NP) if i not in finished_indices()]
print(f"{NP - len(todo)} pairs already finished, {len(todo)} to do.")
EMPTY_EMB = SD.text_embeddings([""])
if todo:
    print("The progress bar moves once per batch of images.")
try:
    for b_start in tqdm(range(0, len(todo), B), desc="batches"):
        spent = process_batch(todo[b_start:b_start + B])
        if b_start == 0:
            n_img = sum(1 for i in range(len(todo)) for k in KINDS if k != "control" or todo[i] < NC)
            per_image = spent / sum(1 for i in todo[:B] for k in KINDS if k != "control" or i < NC)
            print(f"\nAbout {per_image:.1f} s per image, so about {per_image * n_img / 3600:.1f} hours in total.")
except torch.cuda.OutOfMemoryError:
    raise SystemExit("The GPU ran out of memory. In Step 1 set \"batch_size\": 1 and \"attention_slicing\": True, "
                     "close other programs that use the GPU, and run again. Finished batches are kept.") from None
print("Main run finished.")

# %% Step 7. The warden's classifiers, with 10-fold cross-validation
def load_raw():
    feats, agree = {k: {} for k in KINDS}, {k: {} for k in KINDS}
    for path in sorted(RAW_DIR.glob("batch_*.npz")):
        with np.load(path) as d:
            for k in KINDS:
                if f"idx__{k}" in d.files:
                    for j, i in enumerate(d[f"idx__{k}"]):
                        feats[k][int(i)] = d[f"features__{k}"][j]
                        agree[k][int(i)] = float(d[f"agree__{k}"][j])
    return feats, agree


FEATS, AGREE = load_raw()


def standardize(train, test):
    mu, sd = train.mean(axis=0), train.std(axis=0) + 1e-12
    return (train - mu) / sd, (test - mu) / sd


def fld_ensemble(xtr, ytr, xte, n_learners=51, sub=5, seed=0):
    """Fisher linear discriminants on random feature subsets, majority vote (as NS-DSer)."""
    rng = np.random.default_rng(seed)
    votes = np.zeros(len(xte))
    for _ in range(n_learners):
        f = rng.choice(xtr.shape[1], size=min(sub, xtr.shape[1]), replace=False)
        boot = rng.integers(0, len(xtr), len(xtr))
        a, y = xtr[boot][:, f], ytr[boot]
        if min(np.sum(y == 0), np.sum(y == 1)) < 2:
            continue
        m0, m1 = a[y == 0].mean(axis=0), a[y == 1].mean(axis=0)
        sw = np.cov(a[y == 0], rowvar=False) + np.cov(a[y == 1], rowvar=False)
        w = np.linalg.solve(sw + 1e-6 * np.trace(sw) / len(f) * np.eye(len(f)), m1 - m0)
        thr = 0.5 * (m0 + m1) @ w
        votes += np.where(xte[:, f] @ w > thr, 1.0, -1.0)
    return (votes > 0).astype(int)


def logistic(xtr, ytr, xte, l2=1e-3, iters=50):
    """L2-regularised logistic regression, fitted by Newton steps."""
    a = np.c_[np.ones(len(xtr)), xtr]
    w = np.zeros(a.shape[1])
    for _ in range(iters):
        p = special.expit(a @ w)
        g = a.T @ (p - ytr) + l2 * np.r_[0.0, w[1:]]
        h = (a * (p * (1 - p))[:, None]).T @ a + l2 * np.eye(len(w))
        step = np.linalg.solve(h, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return (np.c_[np.ones(len(xte)), xte] @ w > 0).astype(int)


def knn(xtr, ytr, xte, k=25):
    k = max(1, min(k, len(xtr) - 1))
    d = ((xte[:, None, :] - xtr[None, :, :]) ** 2).sum(axis=2)
    nearest = np.argpartition(d, k, axis=1)[:, :k]
    return (ytr[nearest].mean(axis=1) > 0.5).astype(int)


CLASSIFIERS = {"FLD ensemble (NS-DSer)": fld_ensemble, "logistic regression": logistic, "25 nearest neighbours": knn}


def wilson(s, n, z=1.959964):
    p = s / n
    d = 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def detect(kind):
    """Cover vs `kind` on the same prompts; folds keep each pair together."""
    ids = np.array(sorted(set(FEATS["cover"]) & set(FEATS[kind])))
    x = np.concatenate([np.stack([FEATS["cover"][i] for i in ids]), np.stack([FEATS[kind][i] for i in ids])])
    y = np.r_[np.zeros(len(ids)), np.ones(len(ids))].astype(int)
    pair = np.r_[ids, ids]
    fold_of = {int(i): f for f, part in enumerate(np.array_split(np.random.default_rng(1).permutation(ids), CONFIG["folds"]))
               for i in part}
    fold = np.array([fold_of[int(i)] for i in pair])
    res = {}
    for name, clf in CLASSIFIERS.items():
        correct = 0
        for f in range(CONFIG["folds"]):
            tr, te = fold != f, fold == f
            xtr, xte = standardize(x[tr], x[te])
            correct += int(np.sum(clf(xtr, y[tr], xte) == y[te]))
        lo, hi = wilson(correct, len(y))
        res[name] = (100 * correct / len(y), lo, hi)
    return len(ids), res


DETECT = {kind: detect(kind) for kind in ("stego", "control") if FEATS[kind]}

# per-feature comparison (two-sample Kolmogorov-Smirnov tests)
feat_rows = []
for j, name in enumerate(FEATURE_NAMES):
    row = {"feature": name}
    for k in KINDS:
        if FEATS[k]:
            row[f"mean {k}"] = np.mean([v[j] for v in FEATS[k].values()])
    for k in ("stego", "control"):
        if FEATS[k]:
            row[f"KS p, cover vs {k}"] = stats.ks_2samp([v[j] for v in FEATS["cover"].values()],
                                                         [v[j] for v in FEATS[k].values()]).pvalue
    feat_rows.append(row)
FEATURE_TABLE = pd.DataFrame(feat_rows).set_index("feature")

# the starting noise itself, against the standard normal distribution (sender side, first 200 images)
NOISE_KS = {}
for k in KINDS:
    ids = sorted(FEATS[k])[:200]
    if ids:
        v = np.concatenate([start_noise(k, i) for i in ids])
        NOISE_KS[k] = (len(v), float(v.mean()), float(v.std()), stats.kstest(v, "norm").pvalue)

# %% Step 8. Figure: detection accuracy, and the variance feature of the three kinds
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"cover": "#7f7f7f", "stego": "#257de0", "control": "#f47230"}
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlecolor": INK, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})
names = list(CLASSIFIERS)
for j, kind in enumerate(k for k in ("stego", "control") if k in DETECT):
    acc = [DETECT[kind][1][n] for n in names]
    pos = np.arange(len(names)) + (j - 0.5) * 0.36
    ax1.bar(pos, [a[0] for a in acc], width=0.34, color=COLORS[kind], label=f"cover vs {kind}", zorder=3)
    ax1.errorbar(pos, [a[0] for a in acc], yerr=[[a[0] - a[1] for a in acc], [a[2] - a[0] for a in acc]],
                 fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=4)
ax1.axhline(50, color=INK2, lw=0.8, ls=":", zorder=2, label="chance (50%)")
ax1.set_xticks(range(len(names)))
ax1.set_xticklabels(names)
ax1.set_ylim(0, 100)
ax1.set_ylabel("detection accuracy (%)")
ax1.grid(True, axis="y", color=GRID, lw=0.6, zorder=0)
ax1.legend(frameon=False, fontsize=7, loc="upper left")
ax1.set_title("How well the warden tells the groups apart (95% intervals)")
j = FEATURE_NAMES.index("variance (noise)")
vals = {k: np.array([v[j] for v in FEATS[k].values()]) for k in KINDS if FEATS[k]}
lo, hi = np.percentile(np.concatenate(list(vals.values())), [0.5, 99.5])
bins = np.linspace(lo, hi, 60)
for k, v in vals.items():
    ax2.hist(v, bins=bins, density=True, histtype="step", lw=1.6, color=COLORS[k], label=k)
ax2.set_xlabel("variance of the recovered noise")
ax2.set_ylabel("density")
ax2.grid(True, color=GRID, lw=0.6)
ax2.legend(frameon=False, fontsize=7)
ax2.set_title("One of the warden's 10 statistics")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig1_security.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.show() if INTERACTIVE else plt.close(fig)

# %% Step 9. Save everything and print the summary
rows = [{"task": f"cover vs {k}", "pairs": DETECT[k][0], "classifier": n, "accuracy %": a, "low 95%": lo_, "high 95%": hi_}
        for k in DETECT for n, (a, lo_, hi_) in DETECT[k][1].items()]
pd.DataFrame(rows).round(3).to_csv(OUT_DIR / "detection.csv", index=False)
FEATURE_TABLE.to_csv(OUT_DIR / "features.csv")
with open(OUT_DIR / "run_info.json", "w", encoding="utf-8") as f:
    json.dump({"config": CONFIG, "environment": core.environment_info(DEVICE), "code": CODE.name,
               "message_bits": CODE.k, "noise_ks": NOISE_KS}, f, indent=2)

det = pd.DataFrame({f"cover vs {k}": {n: f"{a:.1f}% [{lo_:.1f}, {hi_:.1f}]" for n, (a, lo_, hi_) in DETECT[k][1].items()}
                    for k in DETECT})
agree = pd.DataFrame({k: [np.mean(list(AGREE[k].values())), np.std(list(AGREE[k].values()))] for k in KINDS if AGREE[k]},
                     index=["mean", "std"])
ftab = FEATURE_TABLE.copy()
for col in ftab.columns:
    ftab[col] = ftab[col].map(lambda v: f"{v:.3g}" if "KS p" in col else f"{v:.5f}")
summary = "\n".join([
    "DPR-Stego Phase 6, step 1: can a warden tell stego images from ordinary generated ones?",
    f"{len(FEATS['cover'])} covers, {len(FEATS['stego'])} stego images, {len(FEATS['control'])} control images | "
    f"device {core.environment_info(DEVICE)['device']}",
    f"Stego: {CODE.name} ({CODE.k} message bits per image), encrypted, distribution-preserving mapping",
    f"Control: same, but the {CONFIG['control_gap']:.0%} of noise values nearest zero are never used (not distribution-preserving)",
    f"Warden (NS-DSer style): empty prompt, {CONFIG['warden_steps']}-step backwards run, 10 statistics, "
    f"{CONFIG['folds']}-fold cross-validation",
    "",
    "1. Detection accuracy (50% = guessing), with 95% interval",
    det.to_string(),
    "",
    "2. The starting noise itself against the standard normal distribution (first 200 images of each kind)",
    "\n".join(f"   {k:8s} {n:,} values: mean {m:+.4f}, std {s:.4f}, Kolmogorov-Smirnov p = {p:.3g}"
              for k, (n, m, s, p) in NOISE_KS.items()),
    "",
    "3. The warden's 10 statistics: averages, and two-sample Kolmogorov-Smirnov p-values against the covers",
    ftab.to_string(),
    "",
    "4. Share of starting-noise signs the warden's backwards run gets right (how readable the noise is)",
    agree.round(4).to_string(),
])
with open(OUT_DIR / "summary.txt", "w", encoding="utf-8") as f:
    f.write(summary + "\n")
print(summary)
print("\nAll results are in:", OUT_DIR)
