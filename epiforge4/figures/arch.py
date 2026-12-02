"""EpiForge V4 architecture schematic."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

C_IN   = "#e2e8f0"
C_EMB  = "#bee3f8"
C_ENC  = "#90cdf4"
C_SIDE = "#fefcbf"
C_HEAD = "#c6f6d5"
C_OUT  = "#fed7d7"
EDGE   = "#2d3748"


def box(ax, x, y, w, h, text, fc, fs=9, bold=False, ls="solid"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fc, ec=EDGE, lw=1.0, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal",
            color="#1a202c", linespacing=1.45)


def arrow(ax, x0, y0, x1, y1, ls="solid", lw=1.3, col=EDGE):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), lw=lw, color=col,
                                 linestyle=ls, arrowstyle="-|>",
                                 mutation_scale=13, shrinkA=1, shrinkB=1,
                                 zorder=1))


def make_arch_figure(outdir, tag=""):
    fig, ax = plt.subplots(figsize=(10.2, 11.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    # inputs
    box(ax, 10, 89, 36, 8,
        "dCas9 site (anchor)\nposition, dose, site class", C_IN)
    box(ax, 54, 89, 36, 8,
        "peak tokens in neighbourhood\n38 features after ablation", C_IN)
    arrow(ax, 28, 89, 36, 83.5); arrow(ax, 72, 89, 64, 83.5)

    # embedding
    box(ax, 18, 73, 64, 10.5,
        "token embedding  (d = 256)\n"
        "tok_in  38 $\\rightarrow$ 256      +  mark_emb (26 marks)\n"
        "+  dist_emb (log-bucketed distance to site)  "
        "+  role_emb (site class)", C_EMB, bold=False)
    arrow(ax, 50, 73, 50, 68)

    # encoder
    box(ax, 18, 51, 64, 17,
        "Transformer encoder\n4 layers  |  8 heads  |  d = 256\n\n"
        "out_norm", C_ENC, fs=10, bold=True)

    # side modules
    box(ax, 1.5, 58, 14.5, 8,
        "rel_bias\nattention bias by\nlog-distance\nbetween tokens",
        C_SIDE, fs=8)
    arrow(ax, 16, 62, 18, 62, lw=1.0)
    box(ax, 84, 58, 14.5, 8,
        "FiLM cond\nscale / shift from\nbep_emb (9 BEPs)",
        C_SIDE, fs=8)
    arrow(ax, 84, 62, 82, 62, lw=1.0)

    arrow(ax, 30, 51, 22, 44.5)
    arrow(ax, 50, 51, 50, 44.5)
    arrow(ax, 70, 51, 78, 44.5)

    # heads
    box(ax, 2, 32, 36, 12.5,
        "peak head\nhead / head_b\n\n"
        "$\\Delta = \\Delta_{bg} + \\rho(d,\\ dose)\\cdot\\Delta_{rec}$\n"
        "$\\rho = \\sigma(g_b)\\,e^{-|d|/\\tau_b}(1-e^{-k_b\\,dose})$",
        C_HEAD, fs=8.5)
    box(ax, 41, 32, 24, 12.5,
        "gene head\ngene_in\n$\\rightarrow$ agg_w + gene_tau\n"
        "(distance-weighted\npooling)\n$\\rightarrow$ gene_head",
        C_HEAD, fs=8.5)
    box(ax, 68, 32, 30, 12.5,
        "recon_head\nmask one mark's GFP\nbaseline, predict it from\n"
        "the others + position",
        C_HEAD, fs=8.5, ls="dashed")

    arrow(ax, 20, 32, 20, 26.5)
    arrow(ax, 53, 32, 53, 26.5)
    arrow(ax, 83, 32, 83, 26.5)

    # outputs
    box(ax, 2, 18, 36, 8.5,
        "$\\Delta$ per mark per position\n"
        "log2FC vs GFP, cross-BEP centred", C_OUT, fs=9)
    box(ax, 41, 18, 24, 8.5,
        "$\\Delta$ gene expression\nlog2FC, cross-BEP\ncentred", C_OUT, fs=9)
    box(ax, 68, 18, 30, 8.5,
        "reconstructed baseline\n(pre-training only)", C_OUT, fs=9,
        ls="dashed")

    # stages
    ax.text(50, 11.5, "training stages", ha="center", fontsize=10,
            fontweight="bold", color="#1a365d")
    rows = [
        ("s1", "masked baseline reconstruction -- control data only; "
               "initialises the encoder"),
        ("s2", "peak layer: per-mark log2FC. Main stage. "
               "Model selected on near-distance R$^2$"),
        ("s3", "adds the gene head. With --freeze-encoder only the gene head "
               "trains, so the\n        peak outputs stay bit-identical to s2"),
    ]
    y = 8.0
    for nm, txt in rows:
        ax.text(6, y, nm, fontsize=9.5, fontweight="bold", color="#2b6cb0",
                va="top")
        ax.text(12, y, txt, fontsize=8.5, va="top", color="#2d3748",
                linespacing=1.4)
        y -= 3.0

    fig.suptitle("EpiForge V4 -- model architecture\n"
                 "4.56 M parameters; BEP identity enters through FiLM "
                 "modulation, not concatenation",
                 fontsize=12.5, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])

    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, "fig0_architecture" + tag)
    fig.savefig(base + ".png", dpi=300)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print("[arch] wrote %s.png / .pdf" % base)
    return base
