"""Figures for the NoCollapse final report. Every number below is copied from
score.py validation logs (see results/ tables); nothing is simulated."""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "figs"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
    "axes.labelcolor": "#191919", "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
BLUE, ORANGE, AQUA, GRAY, DGRAY, TXT = "#257de0", "#f47230", "#00b894", "#b5b5b5", "#6b6b6b", "#191919"

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png", dpi=300); plt.close(fig)

# ---------------- Fig 2: main comparison, 872-d features ----------------
names = ["TrajReg-wA0", "Random init", "SIGReg (fixed)", "No reg.", "SIGReg", "VICReg"]
lin   = [0.0504, 0.0503, 0.0593, 0.0627, 0.0628, 0.0632]
knn   = [0.138, 0.147, None, 0.211, 0.238, 0.144]
cols  = [BLUE, DGRAY, GRAY, GRAY, GRAY, GRAY]
fig, axs = plt.subplots(1, 2, figsize=(6.75, 1.9))
for ax, vals, title in [(axs[0], lin, "Linear probe (val MSE)"), (axs[1], knn, "kNN probe (val MSE)")]:
    y = range(len(names))[::-1]
    for yi, v, c, n in zip(y, vals, cols, names):
        if v is None:
            ax.text(0.002, yi, "not exported", va="center", fontsize=7, color=DGRAY, style="italic"); continue
        ax.barh(yi, v, color=c, height=0.62, edgecolor="white", linewidth=1)
        ax.text(v + max(x for x in vals if x) * 0.015, yi, f"{v:.3f}", va="center", fontsize=7, color=TXT)
    ax.set_yticks(list(y)); ax.set_yticklabels(names); ax.set_title(title, fontsize=8.5, color=TXT, loc="left")
    ax.grid(axis="y", visible=False); ax.set_xlim(0, max(x for x in vals if x) * 1.18)
axs[1].set_yticklabels([])
fig.tight_layout(w_pad=1.0); save(fig, "fig2_main_results")

# ---------------- Fig 3: validation MSE vs training epoch (736-d features) ----------------
fig, ax = plt.subplots(figsize=(3.25, 2.0))
ax.axhline(0.079, color=DGRAY, lw=1, ls=(0, (4, 3)))
ax.text(31.5, 0.0797, "random init", ha="right", va="bottom", fontsize=6.5, color=DGRAY)
e = [6, 8, 14, 22, 30]; v = [0.073, 0.074, 0.086, 0.089, 0.087]
ax.plot(e, v, color=BLUE, lw=2, marker="o", ms=4.5, mec="white", mew=1, label="TrajReg-wA0, 30-ep schedule")
ax.plot([14, 30], [0.086, 0.085], color=AQUA, lw=2, marker="s", ms=4.5, mec="white", mew=1, label="TrajReg (full), 30-ep schedule")
ax.plot([30], [0.082], ls="none", color=BLUE, marker="^", ms=5.5, mec="white", mew=1, label="TrajReg-wA0, seed 3")
ax.plot([8], [0.069], ls="none", color=ORANGE, marker="D", ms=6, mec="white", mew=1, label="TrajReg-wA0, 8-ep schedule")
ax.plot([22], [0.093], ls="none", color=DGRAY, marker="v", ms=5.5, mec="white", mew=1, label="VICReg, batch 16")
ax.set_xlabel("epochs trained"); ax.set_ylabel("val linear MSE (mean of α, ζ)")
ax.set_xlim(0, 33); ax.set_ylim(0.064, 0.097); ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
fig.legend(fontsize=6.2, frameon=False, loc="lower center", ncol=2, handlelength=1.5, bbox_to_anchor=(0.55, -0.2), columnspacing=0.8)
fig.tight_layout(); save(fig, "fig3_val_vs_epoch")

# ---------------- Fig 4: pooling ----------------
groups = ["last-stage mean\n128-d", "all-stage\nmean+std, 736-d", "+ log-std, Gram$_0$\n872-d"]
series = [("TrajReg-wA0 (8 ep)", BLUE, [0.225, 0.069, 0.0504]),
          ("Random init", DGRAY, [None, 0.079, 0.0503]),
          ("VICReg (batch 16)", GRAY, [0.264, 0.093, 0.0632])]
fig, ax = plt.subplots(figsize=(3.25, 2.1)); w = 0.26
for i, (lab, c, vals) in enumerate(series):
    for g, val in enumerate(vals):
        x = g + (i - 1) * w
        if val is None:
            ax.text(x, 0.006, "n/a", ha="center", fontsize=6, color=DGRAY, rotation=90); continue
        ax.bar(x, val, w * 0.92, color=c, label=lab if g == 1 else None, edgecolor="white", linewidth=0.8)
        ax.text(x, val + 0.004, f"{val:.3f}".lstrip("0"), ha="center", fontsize=6, color=TXT)
ax.set_xticks(range(3)); ax.set_xticklabels(groups, fontsize=6.8); ax.grid(axis="x", visible=False)
ax.set_ylabel("val linear MSE"); ax.set_ylim(0, 0.29); ax.legend(fontsize=6.5, frameon=False)
fig.tight_layout(); save(fig, "fig4_pooling")

# ---------------- Fig 1: method diagram ----------------
fig, ax = plt.subplots(figsize=(6.75, 2.5)); ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis("off")
def box(x, y, w, h, text, fc="#ffffff", ec="#444444", fs=6.8, tc=TXT):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
    if text: ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)
def arrow(pts, c="#444444"):
    for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]): ax.plot([x0, x1], [y0, y1], color=c, lw=0.9)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=8, color=c, lw=0.9, shrinkA=0, shrinkB=0))
G = "#f4f4f4"
box(1, 25, 12, 7, "context $x$\n(frames 1–4)", fc=G)
box(1, 2, 12, 7, "target $y$\n(frames 5–8)", fc=G)
box(18, 25, 10, 7, "encoder $f_\\theta$"); box(18, 2, 10, 7, "encoder $f_\\theta$")
ax.text(23, 17.5, "shared\nweights", ha="center", va="center", fontsize=6.2, color=DGRAY, style="italic")
ax.plot([23, 23], [9.6, 14.8], color=GRAY, lw=0.8, ls=":"); ax.plot([23, 23], [20.2, 24.4], color=GRAY, lw=0.8, ls=":")
box(33, 25, 13, 7, "feature map\n$128\\times14\\times14$"); box(33, 2, 13, 7, "feature map\n$128\\times14\\times14$")
box(53, 25, 11, 7, "predictor $g_\\phi$")
box(74, 25, 25, 7, "$\\|g(f(x)) - f(y)\\|^2$\n+ patch-level VICReg", fc=G)
box(50, 13.5, 15, 7, "mean-pool over\nspace and time")
box(69.5, 12.5, 24.5, 9, "", fc="#e8f1fc", ec=BLUE)
ax.text(81.75, 19.4, "TrajReg on first $k$ channels", ha="center", fontsize=6.0, color=BLUE, weight="bold")
ax.text(81.75, 16.6, "$w_A\\mathcal{L}_A + \\mathcal{L}_{\\mathrm{var}} + 0.04\\,\\mathcal{L}_{\\mathrm{cov}}$", ha="center", fontsize=6.8, color=TXT)
ax.text(81.75, 14.0, "on $c_i$ (past), $t_i$ (future)", ha="center", fontsize=6.2, color=DGRAY)
arrow([(13.4, 28.5), (17.6, 28.5)]); arrow([(13.4, 5.5), (17.6, 5.5)])
arrow([(28.4, 28.5), (32.6, 28.5)]); arrow([(28.4, 5.5), (32.6, 5.5)])
arrow([(46.4, 28.5), (52.6, 28.5)]); arrow([(64.4, 28.5), (73.6, 28.5)])
arrow([(39.5, 24.6), (39.5, 18.5), (49.6, 18.5)], c=BLUE); arrow([(39.5, 9.4), (39.5, 15.5), (49.6, 15.5)], c=BLUE)
arrow([(65.4, 17), (69.1, 17)], c=BLUE)
arrow([(46.4, 4.0), (96, 4.0), (96, 24.6)])
ax.text(71, 5.0, "target embedding $f(y)$", ha="center", fontsize=6.2, color=DGRAY)
ax.text(72, 33.6, "prediction loss", fontsize=6.2, color=DGRAY)
save(fig, "fig1_method")
print("ok")
