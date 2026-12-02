"""Decomposing the contribution of each mark to the gene expression change.
fig10 = Shapley/LMG share + marginal r; fig11 = normalised BEP x mark coupling.
Contribution ~ effect size x coverage, so the two panels rank marks differently.
"""
import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .names import resolve_names, short

W_DEFAULT = 5_000
NPERM     = 400
MINCOV    = 0.10
MINGENE   = 100
RIDGE     = 1e-5
NORM_REF  = ["H3K9ac", "H3K4me3", "H3K27ac", "ATAC"]


def _strkey(z, want):
    for k in z.files:
        if want in k.lower() and z[k].dtype.kind in "US":
            return [str(x) for x in z[k]]
    return None


def _collect(tokens_dir, W, pred_glob):
    files = sorted(glob.glob(os.path.join(tokens_dir, "tokens_*.npz")))
    if not files:
        raise FileNotFoundError("no tokens_*.npz in " + tokens_dir)
    names, beps = resolve_names(pred_glob, tokens_dir)
    nmark = max(int(np.load(f, allow_pickle=False)["peak_mark_id"].max()) + 1
                for f in files)
    if not names or len(names) < nmark:
        names = ["mark%d" % i for i in range(nmark)]

    Xs, Ys, Hs = [], [], []
    for f in files:
        z = np.load(f, allow_pickle=False)
        ex = z["gene_expressed"].astype(bool)
        if ex.sum() == 0:
            continue
        pm = (z["peak_start"] + z["peak_end"]) / 2.0
        mid, pY = z["peak_mark_id"], z["peak_Y"]
        tss, gY = z["gene_tss"][ex], z["gene_Y"][ex]
        o = np.argsort(pm)
        pms = pm[o]
        lo = np.searchsorted(pms, tss - W)
        hi = np.searchsorted(pms, tss + W)
        Xg = np.zeros((len(tss), nmark, gY.shape[1]))
        hs = np.zeros((len(tss), nmark), bool)
        for i in range(len(tss)):
            idx = o[lo[i]:hi[i]]
            if idx.size == 0:
                continue
            m = mid[idx]
            for mk in np.unique(m):
                Xg[i, mk] = pY[idx[m == mk]].mean(0)
                hs[i, mk] = True
        Xs.append(Xg)
        Ys.append(gY)
        Hs.append(hs)

    X = np.concatenate(Xs)
    Y = np.concatenate(Ys)
    has = np.concatenate(Hs)
    X -= X.mean(2, keepdims=True)
    Y -= Y.mean(1, keepdims=True)
    if beps is None:
        beps = ["BEP%d" % i for i in range(Y.shape[1])]
    return X, Y, has, names, beps


def _shapley(X, Y, has, keep):
    nB = Y.shape[1]
    p = len(keep)
    V = X[:, keep, :].transpose(0, 2, 1).reshape(-1, p)
    H = np.repeat(has[:, keep], nB, axis=0).astype(float)
    Xf = np.empty((V.shape[0], 2 * p))
    Xf[:, 0::2] = V
    Xf[:, 1::2] = H
    yf = Y.reshape(-1)
    Xf = (Xf - Xf.mean(0)) / np.maximum(Xf.std(0), 1e-9)
    yf = (yf - yf.mean()) / max(yf.std(), 1e-9)
    n = len(yf)
    C = Xf.T @ Xf / n + RIDGE * np.eye(2 * p)
    c = Xf.T @ yf / n

    def r2(S):
        if not S:
            return 0.0
        cols = np.array([k for j in S for k in (2 * j, 2 * j + 1)])
        return float(c[cols] @ np.linalg.solve(C[np.ix_(cols, cols)], c[cols]))

    rng = np.random.default_rng(0)
    share = np.zeros(p)
    for _ in range(NPERM):
        cur, prev = [], 0.0
        for j in rng.permutation(p):
            cur.append(int(j))
            now = r2(cur)
            share[j] += now - prev
            prev = now
    return share / NPERM, r2(list(range(p))), n


def make_mark_contrib_figures(tokens_dir, outdir, pred_glob,
                              W=W_DEFAULT, tag=""):
    X, Y, has, names, beps = _collect(tokens_dir, W, pred_glob)
    nmark, nB = X.shape[1], Y.shape[1]
    cov = has.mean(0)
    keep = np.flatnonzero(cov >= MINCOV)
    share, tot, nrow = _shapley(X, Y, has, keep)

    marg = np.full(nmark, np.nan)
    ngen = np.zeros(nmark, int)
    for j in range(nmark):
        g = has[:, j]
        ngen[j] = int(g.sum())
        if g.sum() < MINGENE:
            continue
        x, y = X[g, j, :].ravel(), Y[g].ravel()
        if x.std() > 1e-9:
            marg[j] = float(np.corrcoef(x, y)[0, 1])

    R = np.full((nB, nmark), np.nan)
    for j in range(nmark):
        g = has[:, j]
        if g.sum() < MINGENE:
            continue
        for b in range(nB):
            x, y = X[g, j, b], Y[g, b]
            if x.std() > 1e-9:
                R[b, j] = float(np.corrcoef(x, y)[0, 1])
    ref = [names.index(m) for m in NORM_REF if m in names]
    if not ref:
        ref = list(np.argsort(-np.nan_to_num(marg))[:4])
    denom = np.nanmean(np.abs(R[:, ref]), axis=1)
    Rn = R / np.maximum(denom, 1e-9)[:, None]

    os.makedirs(outdir, exist_ok=True)
    sh_full = np.zeros(nmark)
    sh_full[keep] = share
    o1 = [i for i in np.argsort(-sh_full) if sh_full[i] > 0]
    o2 = [i for i in np.argsort(-np.nan_to_num(marg, nan=-9))
          if marg[i] == marg[i]]
    h = max(4.2, 0.26 * max(len(o1), len(o2)) + 1.5)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, h))

    y1 = np.arange(len(o1))[::-1]
    a1.barh(y1, sh_full[o1] / tot * 100, color="#2b6cb0")
    a1.set_yticks(y1)
    a1.set_yticklabels([names[i] for i in o1], fontsize=7.5)
    a1.set_xlabel("share of model R2  (%)", fontsize=9)
    a1.set_title("Shapley/LMG contribution\nall expressed genes, "
                 "total R2 = %.3f  (n = %s)" % (tot, format(nrow, ",")),
                 fontsize=9)

    y2 = np.arange(len(o2))[::-1]
    a2.barh(y2, [marg[i] for i in o2],
            color=["#c53030" if marg[i] < 0 else "#2f855a" for i in o2])
    a2.axvline(0, color="0.4", lw=0.8)
    a2.set_yticks(y2)
    a2.set_yticklabels(["%s  (%s)" % (names[i], format(ngen[i], ","))
                        for i in o2], fontsize=7.5)
    a2.set_xlabel("marginal Pearson r  (genes where measured)", fontsize=9)
    a2.set_title("Marginal effect\nsign is collinearity-free; "
                 "n genes in brackets", fontsize=9)
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", lw=0.3, alpha=0.35)
        ax.tick_params(labelsize=7.5)
    fig.suptitle("Per-mark contribution to gene expression change  "
                 "(TSS +/-%d kb)" % (W // 1000), fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    b10 = os.path.join(outdir, "fig10_mark_contrib" + tag)
    fig.savefig(b10 + ".png", dpi=300)
    fig.savefig(b10 + ".pdf")
    plt.close(fig)

    show = sorted([i for i in range(nmark) if marg[i] == marg[i]],
                  key=lambda i: -marg[i])
    Zm = Rn[:, show]
    v = float(np.nanmax(np.abs(Zm))) if np.any(np.isfinite(Zm)) else 1.0
    fig, ax = plt.subplots(figsize=(max(7.5, 0.46 * len(show) + 2.4),
                                    0.42 * nB + 2.4))
    im = ax.imshow(Zm, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(len(show)))
    ax.set_xticklabels([names[i] for i in show], rotation=90, fontsize=7.5)
    ax.set_yticks(range(nB))
    ax.set_yticklabels([short(b) for b in beps], fontsize=8)
    for r in range(nB):
        for c in range(len(show)):
            if np.isfinite(Zm[r, c]):
                ax.text(c, r, "%+.1f" % Zm[r, c], ha="center", va="center",
                        fontsize=5.6,
                        color="white" if abs(Zm[r, c]) > 0.62 * v else "black")
    fig.colorbar(im, ax=ax, shrink=0.8,
                 label="marginal r / BEP signal strength")
    ax.set_title("Mark-expression coupling per BEP  (TSS +/-%d kb)\n"
                 "normalised by each BEP's mean |r| over %s"
                 % (W // 1000, ", ".join(names[i] for i in ref)), fontsize=9)
    fig.tight_layout()
    b11 = os.path.join(outdir, "fig11_bep_mark" + tag)
    fig.savefig(b11 + ".png", dpi=300)
    fig.savefig(b11 + ".pdf")
    plt.close(fig)

    with open(b10 + ".tsv", "w") as fh:
        fh.write("mark\tshapley_r2\tshare_pct\tmarginal_r\tn_genes\tcoverage\n")
        for i in range(nmark):
            fh.write("%s\t%.5f\t%.2f\t%.4f\t%d\t%.3f\n"
                     % (names[i], sh_full[i], sh_full[i] / tot * 100,
                        marg[i], ngen[i], cov[i]))
    with open(b11 + ".tsv", "w") as fh:
        fh.write("bep\t" + "\t".join(names[i] for i in show) + "\n")
        for b in range(nB):
            fh.write(beps[b] + "\t" +
                     "\t".join("%.4f" % Rn[b, i] for i in show) + "\n")
    print("[mark-contrib] wrote %s and %s  (window +/-%d kb, total R2 = %.4f)"
          % (b10, b11, W // 1000, tot))
    return b10, b11
