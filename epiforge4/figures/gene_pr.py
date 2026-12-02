"""PR and ROC curves for the gene (RNA) layer."""
import os
import glob
import numpy as np
# numpy 2.0 dropped np.trapz in favour of np.trapezoid; support both.
_trapz = getattr(np, "trapezoid", None) or np.trapz

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

THRESH = (0.3, 0.5, 0.8)
COLS = ("#2b6cb0", "#975a16", "#c53030")


def _pr(lab, sc):
    o = np.argsort(-sc, kind="mergesort")
    tp = np.cumsum(lab[o])
    rec = tp / lab.sum()
    prec = tp / np.arange(1, len(o) + 1)
    ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
    return rec, prec, ap


def _roc(lab, sc):
    o = np.argsort(-sc, kind="mergesort")
    l = lab[o]
    tp = np.cumsum(l); fp = np.cumsum(~l)
    tpr = tp / max(tp[-1], 1); fpr = fp / max(fp[-1], 1)
    return fpr, tpr, float(_trapz(tpr, fpr))


def make_gene_pr_figure(pred_glob, outdir, tag=""):
    files = sorted(glob.glob(pred_glob))
    if not files:
        raise FileNotFoundError("no predictions at " + pred_glob)
    Z = [np.load(f, allow_pickle=False) for f in files]
    if "gene_pred" not in Z[0].files:
        raise KeyError("predictions.npz has no gene_pred")
    y = Z[0]["gene_y"]
    p = np.abs(np.mean([z["gene_pred"] for z in Z], axis=0))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.6))
    for T, c in zip(THRESH, COLS):
        lab = np.abs(y) > T
        if lab.sum() < 20:
            continue
        prev = lab.mean()
        rec, prec, ap = _pr(lab, p)
        a1.plot(rec, prec, color=c, lw=1.6,
                label="|log2FC| > %.1f   AP %.3f  (base %.3f)" % (T, ap, prev))
        a1.axhline(prev, color=c, lw=0.8, ls=":")
        fpr, tpr, auc = _roc(lab, p)
        a2.plot(fpr, tpr, color=c, lw=1.6,
                label="|log2FC| > %.1f   AUC %.3f  (n+ %d)" % (T, auc, lab.sum()))

    a1.set_xlabel("Recall"); a1.set_ylabel("Precision")
    a1.set_title("Gene expression change -- precision/recall", fontsize=10)
    a1.set_xlim(0, 1); a1.set_ylim(0, 1)
    a2.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls="--")
    a2.set_xlabel("False positive rate"); a2.set_ylabel("True positive rate")
    a2.set_title("Gene expression change -- ROC", fontsize=10)
    a2.set_xlim(0, 1); a2.set_ylim(0, 1)
    for ax in (a1, a2):
        ax.legend(fontsize=7.5, frameon=False, loc="lower right"
                  if ax is a2 else "upper right")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(lw=0.3, alpha=0.3)
        ax.tick_params(labelsize=8)
    fig.suptitle("%d seeds, ensemble; %s genes x BEP pooled "
                 "(dotted = random baseline)"
                 % (len(Z), format(len(y), ",")), fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, "fig13_gene_pr" + tag)
    fig.savefig(base + ".png", dpi=300)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print("[gene-pr] wrote %s  (%d seeds)" % (base, len(Z)))
    return base
