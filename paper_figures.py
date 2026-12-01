"""Redraws Figures 2-4 of the paper from the result files.

Run it after phase4_analysis.py and phase5_selection.py:
    python paper_figures.py

Figure 2 reads results/phase4_analysis/summary.txt and Figure 3 reads
results/phase5_selection/summary.txt. The values in Figure 4 are copied from
results/phase6_security/summary.txt, results/phase6_srnet/summary.txt and
results/phase6_mismatch/summary.txt. The figures are written as PDF and PNG to
results/paper_figures. They are drawn at the text width of the ETRI Journal
template with 6-8 pt text in Liberation Serif (metrically identical to Times
New Roman); another serif font is used if Liberation Serif is not installed.
"""
import re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "paper_figures"
OUT.mkdir(parents=True, exist_ok=True)
P4A = (ROOT / "results" / "phase4_analysis" / "summary.txt").read_text(encoding="utf-8")
SEL = (ROOT / "results" / "phase5_selection" / "summary.txt").read_text(encoding="utf-8")

TEXTW = 507.50787 / 72.27      # inches
COLW = 247.75394 / 72.27

FONT = "Liberation Serif"
if not any("LiberationSerif" in f for f in font_manager.findSystemFonts()):
    FONT = "serif"
    print("Liberation Serif is not installed; using the default serif font.")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#7f7f7f"
plt.rcParams.update({
    "font.family": FONT,
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.2, "lines.markersize": 3.4,
    "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
})
SIZES = [7.5, 8, 7.5, 7.5, 7, 7, 7]          # every font size used below, in pt
assert all(6 <= s <= 8 for s in SIZES)


def blocks(text, start_marker, names, end_marker=None):
    """Rows 'bits (code) v1 v2 ...' under each channel heading between the markers."""
    text = text[text.index(start_marker):]
    if end_marker:
        text = text[:text.index(end_marker)]
    out, cur = {}, None
    for line in text.splitlines():
        s = line.strip()
        if s in names:
            cur = s; out[cur] = []
            continue
        m = re.match(r"^(\d+) \(([^)]+)\)\s+(.*)$", s)
        if cur and m:
            nums = re.findall(r"[-+]?\d+\.\d+", m.group(3))
            out[cur].append((int(m.group(1)), m.group(2), [float(x) for x in nums]))
        elif cur and s.startswith(("5.", "6.")) and out[cur]:
            cur = None
    return out


CH4 = ["PNG", "JPEG 90", "JPEG 70", "JPEG 50"]
LAD = blocks(P4A, "4. Message success rate", CH4, "5. Paired tests")
CH8 = ["PNG", "JPEG 90", "JPEG 70", "JPEG 50", "Resize to 50%", "Gaussian noise 0.05",
       "Gaussian blur 3x3", "Median filter 3x3"]
PROG = blocks(SEL, "5. Message success rate", CH8)
for k, v in list(LAD.items()) + list(PROG.items()):
    assert v, k


def style_axis(ax, maxbits, title):
    ax.axhline(95, color=INK2, lw=0.7, ls=":", zorder=1)
    ax.set_xscale("log", base=2)
    ticks = [t for t in (512, 1024, 2048, 4096, 8192) if t <= maxbits] + ([12288] if maxbits > 8192 else [])
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t / 1024:g}k" if t >= 1024 else str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_title(title, pad=3)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")                      # no cropping: exact size
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


# Figure 2: decoders and receivers on lossless and JPEG images
fig, axes = plt.subplots(1, 4, figsize=(TEXTW, 1.95), sharey=True, layout="constrained")
series = [(0, GRAY, "--", "o", 0.85, "standard receiver, plain"),
          (1, BLUE, "--", "s", 0.85, "standard receiver, confidence"),
          (3, GRAY, "-", "o", 1.0, "improved receiver, plain"),
          (4, BLUE, "-", "s", 1.0, "improved receiver, confidence"),
          (5, ORANGE, "-", "^", 1.0, "improved receiver, calibrated")]
for ax, ch, letter in zip(axes, CH4, "abcd"):
    rows = LAD[ch]
    x = [r[0] for r in rows]
    for col, color, ls, mk, alpha, label in series:
        ax.plot(x, [r[2][col] for r in rows], ls=ls, color=color, marker=mk, alpha=alpha, label=label,
                markeredgecolor="white", markeredgewidth=0.4, zorder=3)
    style_axis(ax, max(x), f"({letter}) {ch}")
    ax.set_xlabel("message bits per image")
axes[0].set_ylabel("message success rate (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False, handlelength=2.2, columnspacing=1.5)
save(fig, "fig2_decoders")

# Figure 3: progressive decoding on all eight channels
TITLES = {"Resize to 50%": "Resizing to 50%", "Gaussian noise 0.05": "Gaussian noise (σ = 0.05)",
          "Gaussian blur 3x3": "Gaussian blur 3×3", "Median filter 3x3": "Median filter 3×3"}
fig, axes = plt.subplots(2, 4, figsize=(TEXTW, 2.65), sharey=True, layout="constrained")
for ax, ch, letter in zip(axes.ravel(), CH8, "abcdefgh"):
    rows = PROG[ch]
    x = [r[0] for r in rows]
    for col, color, ls, mk, label in ((0, GRAY, "--", "o", "A: standard receiver"),
                                      (1, BLUE, "-", "s", "B: improved receiver"),
                                      (2, ORANGE, "-", "^", "C: progressive decoding")):
        ax.plot(x, [r[2][col] for r in rows], ls=ls, color=color, marker=mk, label=label,
                markeredgecolor="white", markeredgewidth=0.4, zorder=3)
    style_axis(ax, max(x), f"({letter}) {TITLES.get(ch, ch)}")
for ax in axes[:, 0]:
    ax.set_ylabel("message success rate (%)")
for ax in axes[1]:
    ax.set_xlabel("message bits per image")
h, l = axes[0][0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False, handlelength=2.2)
save(fig, "fig3_progressive")

# Figure 4: values from the Phase 6 summary files
det = {  # detector: (cover vs stego: acc, lo, hi), (cover vs control: acc, lo, hi)
    "FLD ensemble\n(NS-DSer)": ((50.6, 49.1, 52.2), (100.0, 99.8, 100.0)),
    "logistic\nregression": ((50.1, 48.6, 51.7), (100.0, 99.8, 100.0)),
    "25-nearest\nneighbors": ((51.0, 49.4, 52.5), (100.0, 99.8, 100.0)),
    "SRNet\n(pixels)": ((48.9, 45.4, 52.3), (100.0, 99.0, 100.0)),
}
names = list(det)
xs = np.arange(len(names))
mm = [("receiver 16-bit", 0.217, 0.271), ("receiver TF32", 0.021, 0.024), ("receiver 25 steps", 2.736, 2.591),
      ("receiver 100 steps", 1.753, 1.639), ("receiver trailing timesteps", 0.447, 0.382),
      ("sender 16-bit", 2.899, 12.213), ("receiver on CPU", 0.000, None)]
y = np.arange(len(mm))

# Figure 4 (combined): (a) detection accuracy, (b) sender-receiver mismatch
fig, (axa, axb) = plt.subplots(1, 2, figsize=(TEXTW, 1.85), layout="constrained",
                               gridspec_kw={"width_ratios": [1.0, 1.0]})
for j, (lab, color) in enumerate((("cover vs stego (DPR-Stego)", BLUE), ("cover vs control", ORANGE))):
    vals = [det[n][j] for n in names]
    pos = xs + (j - 0.5) * 0.38
    axa.bar(pos, [v[0] for v in vals], width=0.36, color=color, label=lab, zorder=3)
    axa.errorbar(pos, [v[0] for v in vals], yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]],
                 fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=4)
axa.axhline(50, color=INK2, lw=0.7, ls=":", zorder=2)
axa.set_xticks(xs)
axa.set_xticklabels(names)
axa.set_ylim(0, 128)
axa.set_yticks([0, 20, 40, 60, 80, 100])
axa.set_ylabel("detection accuracy (%)")
axa.grid(True, axis="y", color=GRID, lw=0.5, zorder=0)
axa.legend(loc="upper center", ncol=2, frameon=False, handlelength=1.2, columnspacing=1.0,
           bbox_to_anchor=(0.5, 1.02))
axa.set_title("(a) Steganalysis", pad=3)
axb.barh(y - 0.19, [m[1] for m in mm], height=0.36, color=BLUE, label="PNG", zorder=3)
axb.barh(y + 0.19, [m[2] if m[2] is not None else 0 for m in mm], height=0.36, color=ORANGE,
         label="JPEG 70", zorder=3)
for yi, m in zip(y, mm):
    for off, v in ((-0.19, m[1]), (0.19, m[2])):
        if v is not None:
            axb.text(v + 0.15, yi + off, f"{v:.2f}" if v < 10 else f"{v:.1f}", va="center", fontsize=6,
                     color=INK2)
axb.set_yticks(y)
axb.set_yticklabels([m[0] for m in mm])
axb.invert_yaxis()
axb.set_xlim(0, 14.5)
axb.set_xlabel("signs that differ from the matched receiver (%)")
axb.grid(True, axis="x", color=GRID, lw=0.5, zorder=0)
axb.legend(frameon=False, loc="upper right")
axb.set_title("(b) Sender–receiver mismatch", pad=3)
save(fig, "fig4_security_mismatch")
print("figures written to", OUT)
