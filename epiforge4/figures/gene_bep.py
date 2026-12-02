"""Gene (RNA) layer performance split by BEP. Computed within each BEP."""
import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .names import resolve_names, short

T_AP = 0.5
MIN_N = 50
MIN_POS = 10


def _ap(lab, score):
    lab = np.asarray(lab, bool)
    if lab.sum() < 1:
        return np.nan
    o = np.argsort(-score, kind="mergesort")
    tp = np.cumsum(lab[o])
    return float(np.sum(np.diff(np.r_[0.0, tp / lab.sum()])
                        * tp / np.arange(1, len(o) + 1)))


def _strkey(z, want):
    for k in z.files:
        if want in k.lower() and z[k].dtype.kind in "US":
            return [str(x) for x in z[k]]
    return None


def make_gene_bep_figure(pred_glob, tokens_dir, outdir,
                         test_chroms=("chr8", "chr18"), tag=""):
    files = sorted(glob.glob(pred_glob))
    if not files:
        raise FileNotFoundError("no predictions at " + pred_glob)
    Z = [np.load(f, allow_pickle=False) for f in files]
    if "gene_pred" not in Z[0].files:
        raise KeyError("predictions.npz has no gene_pred")
    bep_id = Z[0]["gene_bep"]
    beps_u = np.unique(bep_id)
    nB = len(beps_u)

    R2 = np.full((len(Z), nB), np.nan)
    RR = np.full((len(Z), nB), np.nan)
    EN = np.full((len(Z), nB), np.nan)
    BASE = np.full(nB, np.nan)
    for si, z in enumerate(Z):
        y, p, b = z["gene_y"], z["gene_pred"], z["gene_bep"]
        for k, bb in enumerate(beps_u):
            s = b == bb
            if s.sum() < MIN_N or y[s].std() < 1e-9 or p[s].std() < 1e-9:
                continue
            R2[si, k] = 1 - np.mean((y[s] - p[s]) ** 2) / y[s].var()
            RR[si, k] = np.corrcoef(y[s], p[s])[0, 1]
            lab = np.abs(y[s]) > T_AP
            if lab.sum() >= MIN_POS:
                EN[si, k] = _ap(lab, np.abs(p[s]))
                BASE[k] = lab.mean()

    Yl, Y1l, Y2l = [], [], []
    for c in test_chroms:
        f = os.path.join(tokens_dir, "tokens_%s.npz" % c)
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=False)
        ex = z["gene_expressed"].astype(bool)
        Yl.append(z["gene_Y"][ex])
        Y1l.append(z["gene_Y1"][ex])
        Y2l.append(z["gene_Y2"][ex])
    _, names = resolve_names(pred_glob, tokens_dir)
    names = names or ["BEP%d" % i for i in range(nB)]

    ceil_r2 = np.full(nB, np.nan)
    ceil_en = np.full(nB, np.nan)
    if Yl:
        Y = np.concatenate(Yl)
        Y1 = np.concatenate(Y1l)
        Y2 = np.concatenate(Y2l)
        for a in (Y, Y1, Y2):
            a -= a.mean(1, keepdims=True)
        for k, bb in enumerate(beps_u):
            i = int(bb)
            if i >= Y.shape[1]:
                continue
            ceil_r2[k] = 1 - (np.var(Y1[:, i] - Y2[:, i]) / 4) / Y[:, i].var()
            lab = np.abs(Y1[:, i]) > T_AP
            if lab.sum() >= MIN_POS:
                ceil_en[k] = _ap(lab, np.abs(Y2[:, i]))

    lab_b = [short(names[int(b)]) if int(b) < len(names)
             else "BEP%d" % int(b) for b in beps_u]
    order = np.argsort(-np.nanmean(R2, axis=0))
    x = np.arange(nB)
    fig, axes = plt.subplots(3, 1, figsize=(max(7.0, 0.85 * nB + 2.0), 8.2),
                             sharex=True)
    specs = [
        (R2, ceil_r2, "gene R$^2$", "#2b6cb0", True),
        (RR, None, "Pearson r", "#2f855a", False),
        (EN, ceil_en, "auPRC\n(|log2FC| > %s)" % T_AP, "#975a16", True),
    ]
    for ax, (M, C, ylab, col, show_c) in zip(axes, specs):
        mu = np.nanmean(M, axis=0)[order]
        sd = (np.nanstd(M, axis=0, ddof=1) if M.shape[0] > 1
              else np.zeros(nB))[order]
        if show_c and C is not None and np.any(np.isfinite(C)):
            ax.bar(x, C[order], color="0.85", width=0.78,
                   label="replicate ceiling")
        ax.bar(x, mu, yerr=sd, color=col, width=0.50,
               error_kw=dict(lw=0.9, capsize=2.5, ecolor="0.25"), label="model")
        ax.set_ylabel(ylab, fontsize=9)
        ax.axhline(0, color="0.4", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.3, alpha=0.35)
        ax.tick_params(labelsize=8)
        if show_c and C is not None and np.any(np.isfinite(C)):
            ax.legend(fontsize=7.5, frameon=False, loc="upper right", ncol=2)
    if np.any(np.isfinite(BASE)):
        axes[2].hlines(BASE[order], x - 0.39, x + 0.39, color="0.25",
                       lw=1.1, ls="--", zorder=5, label="random baseline")
        axes[2].legend(fontsize=7.5, frameon=False, loc="upper right", ncol=3)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([lab_b[i] for i in order], rotation=40,
                             ha="right", fontsize=8.5)
    fig.suptitle("Gene-expression prediction per BEP  (%d seeds, within-BEP; "
                 "error bars = sd across seeds)" % len(Z), fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, "fig12_gene_per_bep" + tag)
    fig.savefig(base + ".png", dpi=300)
    fig.savefig(base + ".pdf")
    plt.close(fig)

    with open(base + ".tsv", "w") as fh:
        fh.write("bep\tr2_mean\tr2_sd\tr\tr_sd\tauprc\tauprc_sd"
                 "\tceiling_r2\tceiling_enrich\tpct_of_ceiling\n")
        for k in range(nB):
            m = np.nanmean(R2[:, k])
            pct = 100 * m / ceil_r2[k] if ceil_r2[k] == ceil_r2[k] else np.nan
            fh.write("%s\t%.4f\t%.4f\t%.4f\t%.4f\t%.3f\t%.3f\t%.4f\t%.3f\t%.1f\n"
                     % (lab_b[k], m,
                        np.nanstd(R2[:, k], ddof=1) if len(Z) > 1 else 0.0,
                        np.nanmean(RR[:, k]),
                        np.nanstd(RR[:, k], ddof=1) if len(Z) > 1 else 0.0,
                        np.nanmean(EN[:, k]),
                        np.nanstd(EN[:, k], ddof=1) if len(Z) > 1 else 0.0,
                        ceil_r2[k], ceil_en[k], pct))
    print("[gene-per-bep] wrote %s  (%d seeds, %d BEPs)" % (base, len(Z), nB))
    return base
