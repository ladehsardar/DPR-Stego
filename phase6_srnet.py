"""DPR-Stego, Phase 6, step 2: an image-based detector (SRNet) on the images saved in step 1.

HOW TO RUN (in the terminal, with .venv active):
    python phase6_srnet.py

WHAT IT DOES
  Step 1 tested the warden that looks at the recovered noise (NS-DSer). This step tests a warden
  that looks at the pixels: SRNet (Boroumand, Chen and Fridrich, IEEE TIFS 2019), a standard
  deep-learning steganalysis detector. It is trained from scratch on the images saved in step 1:
    cover vs stego     2,000 pairs with the same prompts
    cover vs control   1,000 pairs: the control images use a mapping that is not
                       distribution-preserving, so a working detector should find them
  80% of the pairs train the detector (each batch holds whole pairs, as usual for SRNet) and 20%
  test it on the full 512 x 512 images. 50% accuracy means the detector does no better than guessing.

TIME: about 45-60 minutes on an RTX 4090.
"""

# %% Step 1. Settings
CONFIG = {
    "tasks": ["stego", "control"],   # cover vs stego, and cover vs control (the check that the detector works)
    "train_share": 0.8,              # share of pairs used for training; the rest test the detector
    "crop": 256,                     # training on random 256 x 256 crops (testing on the full images)
    "batch_pairs": 16,               # 32 images per training step
    "iterations": 10000,             # training steps per task
    "lr": 1e-3,                      # Adamax, as in the SRNet paper
    "lr_drop": 0.7,                  # learning rate divided by 10 after 70% of the steps
    "weight_decay": 2e-4,
    "eval_every": 2000,              # test accuracy along the way (for the learning-curve figure only)
    "seed": 7070,
    "allow_cpu": False,
}

# %% Step 2. Imports, GPU check, folders and the images of step 1
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import json
import math
import time

import numpy as np

INTERACTIVE = "ipykernel" in sys.modules
import matplotlib
if not INTERACTIVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import stats
from tqdm.auto import tqdm

from dprstego import core

DEVICE = core.pick_device()
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}, {core.gpu_memory_gb():.1f} GB")
    torch.backends.cuda.matmul.allow_tf32 = True   # the detector may use fast maths (it is not part of the scheme)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
elif CONFIG["allow_cpu"]:
    print("No GPU found: running on the CPU because allow_cpu is True (for testing the code only).")
else:
    raise SystemExit("PyTorch cannot see an NVIDIA GPU. Run  python check_setup.py  and follow its advice.")

IMG_DIR = PROJECT_DIR / "results" / "phase6_security" / "images"
OUT_DIR = PROJECT_DIR / "results" / "phase6_srnet"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def ids_of(kind):
    folder = IMG_DIR / kind
    return sorted(int(p.stem) for p in folder.glob("*.png")) if folder.exists() else []


if not ids_of("cover"):
    raise SystemExit("No images found in results/phase6_security/images. Run  python phase6_security.py  first "
                     "(with \"save_images\": True).")


def load_images(kind, ids):
    """All images of one kind as one uint8 tensor (n, 3, H, W), kept on the GPU when there is one."""
    arr = np.stack([np.asarray(Image.open(IMG_DIR / kind / f"{i:05d}.png").convert("RGB")) for i in ids])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(DEVICE)


print("Results folder:", OUT_DIR)

# %% Step 3. SRNet (Boroumand, Chen and Fridrich, IEEE TIFS 2019), with a 3-channel (colour) input
def _conv(cin, cout, k=3, stride=1):
    return nn.Conv2d(cin, cout, k, stride=stride, padding=k // 2, bias=False)


class T1(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(_conv(cin, cout), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class T2(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(T1(c, c), _conv(c, c), nn.BatchNorm2d(c))

    def forward(self, x):
        return x + self.body(x)


class T3(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(T1(cin, cout), _conv(cout, cout), nn.BatchNorm2d(cout),
                                  nn.AvgPool2d(3, stride=2, padding=1))
        self.skip = nn.Sequential(_conv(cin, cout, k=1, stride=2), nn.BatchNorm2d(cout))

    def forward(self, x):
        return self.body(x) + self.skip(x)


class SRNet(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        self.features = nn.Sequential(
            T1(in_channels, 64), T1(64, 16),                     # layers 1-2
            *[T2(16) for _ in range(5)],                         # layers 3-7
            T3(16, 16), T3(16, 64), T3(64, 128), T3(128, 256),   # layers 8-11
            T1(256, 512), _conv(512, 512), nn.BatchNorm2d(512),  # layer 12 (then global average pooling)
        )
        self.fc = nn.Linear(512, 2)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        nn.init.normal_(self.fc.weight, std=0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return self.fc(self.features(x).mean(dim=(2, 3)))


def to_input(x_uint8):
    return x_uint8.float() / 127.5 - 1.0


# %% Step 4. Training and testing, one task at a time
def augment_pairs(a, b, crop, gen):
    """Same random crop, flip and quarter turn for both images of a pair (a, b: n x 3 x H x W, uint8)."""
    n, _, h, w = a.shape
    out_a, out_b = [], []
    for j in range(n):
        y = int(torch.randint(0, h - crop + 1, (1,), generator=gen))
        x = int(torch.randint(0, w - crop + 1, (1,), generator=gen))
        k = int(torch.randint(0, 4, (1,), generator=gen))
        flip = bool(torch.randint(0, 2, (1,), generator=gen))
        pa, pb = a[j, :, y:y + crop, x:x + crop], b[j, :, y:y + crop, x:x + crop]
        if flip:
            pa, pb = pa.flip(-1), pb.flip(-1)
        out_a.append(torch.rot90(pa, k, dims=(1, 2)))
        out_b.append(torch.rot90(pb, k, dims=(1, 2)))
    return torch.stack(out_a), torch.stack(out_b)


@torch.no_grad()
def scores(model, images, batch=16):
    """Probability that each image carries a message (full-size images)."""
    model.eval()
    out = []
    for s in range(0, len(images), batch):
        out.append(torch.softmax(model(to_input(images[s:s + batch])), dim=1)[:, 1].float().cpu())
    model.train()
    return torch.cat(out).numpy()


def wilson(s, n, z=1.959964):
    p = s / n
    d = 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def run_task(kind):
    ids = sorted(set(ids_of("cover")) & set(ids_of(kind)))
    rng = np.random.default_rng([CONFIG["seed"], len(ids)])
    perm = rng.permutation(len(ids))
    n_train = int(round(CONFIG["train_share"] * len(ids)))
    train, test = perm[:n_train], perm[n_train:]
    test_t = torch.from_numpy(test).to(DEVICE)
    cover, other = load_images("cover", ids), load_images(kind, ids)
    torch.manual_seed(CONFIG["seed"])
    gen = torch.Generator().manual_seed(CONFIG["seed"])
    model = SRNet().to(DEVICE)
    opt = torch.optim.Adamax(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    drop_at = int(CONFIG["lr_drop"] * CONFIG["iterations"])
    labels = torch.cat([torch.zeros(CONFIG["batch_pairs"]), torch.ones(CONFIG["batch_pairs"])]).long().to(DEVICE)
    curve, running, t0 = [], [], time.time()
    model.train()
    for it in tqdm(range(1, CONFIG["iterations"] + 1), desc=f"cover vs {kind}"):
        if it == drop_at + 1:
            for g in opt.param_groups:
                g["lr"] = CONFIG["lr"] / 10
        pick = torch.from_numpy(rng.choice(train, size=CONFIG["batch_pairs"], replace=False)).to(DEVICE)
        a, b = augment_pairs(cover[pick], other[pick], CONFIG["crop"], gen)
        logits = model(to_input(torch.cat([a, b])))
        loss = F.cross_entropy(logits, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running.append((float(loss), float((logits.argmax(1) == labels).float().mean())))
        if it == 50 and kind == CONFIG["tasks"][0]:
            per_it = (time.time() - t0) / 50
            total = per_it * CONFIG["iterations"] * len(CONFIG["tasks"]) / 60
            print(f"\nAbout {per_it:.2f} s per step, so about {total:.0f} minutes for all tasks.")
        if it % CONFIG["eval_every"] == 0 or it == CONFIG["iterations"]:
            sc, so = scores(model, cover[test_t]), scores(model, other[test_t])
            acc = 100 * (np.sum(sc < 0.5) + np.sum(so >= 0.5)) / (2 * len(test))
            curve.append({"task": f"cover vs {kind}", "step": it, "train loss": np.mean([r[0] for r in running]),
                          "train accuracy %": 100 * np.mean([r[1] for r in running]), "test accuracy %": acc})
            running = []
    # final test: every test image on its own, and each test pair (does the other image score higher?)
    sc, so = scores(model, cover[test_t]), scores(model, other[test_t])
    correct = int(np.sum(sc < 0.5) + np.sum(so >= 0.5))
    n_img = 2 * len(test)
    pair_wins = int(np.sum(so > sc))
    res = {"task": f"cover vs {kind}", "train pairs": len(train), "test pairs": len(test),
           "train accuracy %": curve[-1]["train accuracy %"],
           "test accuracy %": 100 * correct / n_img, "test low 95%": wilson(correct, n_img)[0],
           "test high 95%": wilson(correct, n_img)[1],
           "p (vs guessing)": stats.binomtest(correct, n_img, 0.5).pvalue,
           "pair accuracy %": 100 * pair_wins / len(test), "pair low 95%": wilson(pair_wins, len(test))[0],
           "pair high 95%": wilson(pair_wins, len(test))[1],
           "pair p (vs guessing)": stats.binomtest(pair_wins, len(test), 0.5).pvalue,
           "minutes": (time.time() - t0) / 60}
    del cover, other, model, opt
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return res, curve


RESULTS, CURVES = [], []
for kind in CONFIG["tasks"]:
    if not ids_of(kind):
        print(f"No {kind} images found: skipping cover vs {kind}.")
        continue
    res, curve = run_task(kind)
    RESULTS.append(res)
    CURVES += curve
RESULTS = pd.DataFrame(RESULTS).set_index("task")
CURVES = pd.DataFrame(CURVES)

# %% Step 5. Figure: test accuracy while training
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"cover vs stego": "#257de0", "cover vs control": "#f47230"}
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlecolor": INK, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.axhline(50, color=INK2, lw=0.8, ls=":", label="guessing (50%)")
for task, g in CURVES.groupby("task", sort=False):
    ax.plot(g["step"], g["test accuracy %"], marker="o", ms=4.5, lw=1.6, color=COLORS.get(task, INK), label=f"{task}, test")
    ax.plot(g["step"], g["train accuracy %"], ls="--", lw=1.2, color=COLORS.get(task, INK), alpha=0.6,
            label=f"{task}, training crops")
ax.set_ylim(0, 103)
ax.set_xlabel("training step")
ax.set_ylabel("accuracy (%)")
ax.grid(True, color=GRID, lw=0.6)
ax.legend(frameon=False, fontsize=7, loc="lower right")
ax.set_title("SRNet: can it learn to tell the images apart?")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig1_srnet.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.show() if INTERACTIVE else plt.close(fig)

# %% Step 6. Save and print the summary
RESULTS.round(4).to_csv(OUT_DIR / "results.csv")
CURVES.round(3).to_csv(OUT_DIR / "learning_curves.csv", index=False)
with open(OUT_DIR / "run_info.json", "w", encoding="utf-8") as f:
    json.dump({"config": CONFIG, "environment": core.environment_info(DEVICE)}, f, indent=2)
lines = ["DPR-Stego Phase 6, step 2: an image-based detector (SRNet) on the step-1 images",
         f"SRNet trained from scratch, {CONFIG['iterations']} steps of {2 * CONFIG['batch_pairs']} random "
         f"{CONFIG['crop']}x{CONFIG['crop']} crops (whole pairs), tested on full images of pairs it never saw",
         ""]
for task, r in RESULTS.iterrows():
    lines += [f"{task}: {int(r['train pairs'])} training pairs, {int(r['test pairs'])} test pairs, {r['minutes']:.0f} min",
              f"   accuracy on the training crops (last {CONFIG['eval_every']} steps): {r['train accuracy %']:.1f}%",
              f"   test accuracy, each image on its own: {r['test accuracy %']:.1f}% "
              f"[{r['test low 95%']:.1f}, {r['test high 95%']:.1f}], p = {r['p (vs guessing)']:.3g} against guessing",
              f"   test pairs where the {task.split()[-1]} image scored higher: {r['pair accuracy %']:.1f}% "
              f"[{r['pair low 95%']:.1f}, {r['pair high 95%']:.1f}], p = {r['pair p (vs guessing)']:.3g}",
              ""]
lines += ["Test accuracy while training (for information; the result above is the final model)",
          CURVES.pivot(index="step", columns="task", values="test accuracy %").round(1).to_string()]
summary = "\n".join(lines)
with open(OUT_DIR / "summary.txt", "w", encoding="utf-8") as f:
    f.write(summary + "\n")
print(summary)
print("\nAll results are in:", OUT_DIR)
