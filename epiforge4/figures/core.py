#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Core result figures fig1-fig8. All labels are English -- clusters rarely have CJK fonts.

Label versions (mixing them makes the figure wrong):
  performance (R2 / Pearson / PR / scatter)  centred labels -- what the model was trained on
  effect vs distance                         both are drawn
  mark x BEP heatmap                         uncentred -- the real log2FC matters here.
                                             Selection bias is one constant per mark, so a
                                             **row is comparable across BEPs**, rows are not
  BEP similarity                             centred -- uncentred is dominated by the shared
                                             position effect and every BEP looks correlated (falsely)
"""
import argparse, glob, json, os, sys
import numpy as np
# numpy 2.0 dropped np.trapz in favour of np.trapezoid; support both.
_trapz = getattr(np, "trapezoid", None) or np.trapz


try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
except ImportError:
    sys.exit("matplotlib missing: pip install matplotlib --no-cache-dir")
try:
    from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list
    from scipy.spatial.distance import squareform
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8,
    "ytick.major.width": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
})
# colour-blind safe
C_GBT, C_V4, C_CEIL = "#7F7F7F", "#0072B2", "#D55E00"
PAL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9",
       "#E69F00", "#8C564B", "#444444", "#AEC7E8"]

ACTIVE = {"H3K4me3", "H3K4me2", "H3K4me1", "H3K27ac", "H3K9ac", "H3K14ac",
          "H3K18ac", "H4K16ac", "H4K5ac", "H4K8ac", "H4K20ac", "H2BK20ac",
          "H3K36me3", "H3K36me2", "ATAC", "Pol_II_Ser2P", "Total_RNA_Pol_II",
          "H3R17me2a", "H3R8me2a"}
REPRESSIVE = {"H3K27me3", "H3K9me3", "H3K9me2", "H4K20me3", "H2AK119ub1",
              "H3K27me1", "H4K20me1"}
EDGES = [0, 1000, 5000, 20000, 50000, np.inf]
SNAMES = ["<1kb", "1-5kb", "5-20kb", "20-50kb", ">50kb"]


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  {name}.pdf / .png")


def r2(y, p):
    ss = np.sum((y - p) ** 2)
    sv = np.sum((y - y.mean()) ** 2)
    return 1 - ss / sv if sv > 0 else np.nan


def ceiling(y, y1, y2):
    if len(y) < 10:
        return np.nan
    v = np.var(y)
    return 1 - (np.var(y1 - y2) / 4.0) / v if v > 0 else np.nan


def pearson(y, p):
    if len(y) < 3 or y.std() == 0 or p.std() == 0:
        return np.nan
    return float(np.corrcoef(y, p)[0, 1])


def strat(dist):
    out = np.full(len(dist), -1, dtype=int)
    for i in range(len(EDGES) - 1):
        out[(dist >= EDGES[i]) & (dist < EDGES[i + 1])] = i
    return out


# -------------------------------------------------------------- loading

def load_pred(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["marks"] = [str(x) for x in d["marks"]]
    d["beps"] = [str(x) for x in d["beps"]]
    return d


def load_gbt(path):
    """baseline json -> {stratum: R2}.

    Must use results.gbt["pooled"] -- it pools the samples of all 9 BEPs, the
    same way this script computes R2 for V4. Averaging the per-BEP R2 values is
    a **different estimator** (between-BEP mean differences never enter SS_tot)
    and reads systematically lower: 0.302 vs 0.380 at <1kb, the whole 0.078 gap
    """
    if not os.path.exists(path):
        return {}, {}
    d = json.load(open(path))
    g = d["results"]["gbt"]
    if "pooled" not in g:
        sys.exit(f"{path} has no results.gbt['pooled'] -- "
                 "the baseline came from an older version, rerun baseline.py")
    pl = g["pooled"]
    by_s = {k: v["r2"] for k, v in pl["by_stratum"].items()}
    by_s["overall"] = pl["overall"]["r2"]
    # the per-BEP figure has no pooled version (each BEP is its own bar), use per_bep
    per_bep = {b: v["overall"]["r2"] for b, v in g["per_bep"].items()}
    return by_s, per_bep


def load_tokens(tok, chroms=None):
    """Uncentred and centred labels, read straight from the npz (no model)."""
    Y, D, M, C = [], [], [], []
    files = sorted(glob.glob(os.path.join(tok, "tokens_*.npz")))
    if chroms:
        files = [f for f in files
                 if os.path.basename(f)[7:-4] in chroms]
    for f in files:
        z = np.load(f, allow_pickle=False)
        y = z["peak_Y"].astype(np.float32)
        if not len(y):
            continue
        Y.append(y)
        D.append(np.abs(z["peak_d_dcas9"]))
        M.append(z["peak_mark_id"])
        C.append(np.full(len(y), os.path.basename(f)[7:-4]))
    if not Y:
        sys.exit(f"no token tables in {tok}")
    Y = np.concatenate(Y)                       # (n_peak, n_bep) uncentred
    Yc = Y - Y.mean(axis=1, keepdims=True)      # centred
    return Y, Yc, np.concatenate(D), np.concatenate(M), np.concatenate(C)


# -------------------------------------------------------------- figures

def fig_perf_distance(P, gbt_s, out):
    y, p, d = P["y"], P["pred"], P["dist"]
    st = strat(d)
    rows = []
    for i, nm in enumerate(SNAMES):
        s = st == i
        if s.sum() < 50:
            continue
        rows.append((nm, int(s.sum()), r2(y[s], p[s]), pearson(y[s], p[s]),
                     ceiling(y[s], P["y1"][s], P["y2"][s]),
                     gbt_s.get(nm, np.nan)))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    x = np.arange(len(rows)); w = 0.36
    nm = [r[0] for r in rows]
    ax = axes[0]
    ax.bar(x - w/2, [r[5] for r in rows], w, color=C_GBT, label="GBT (38 static feats)")
    ax.bar(x + w/2, [r[2] for r in rows], w, color=C_V4, label="EpiForge V4")
    for xi, r in zip(x, rows):
        ax.plot([xi - 0.46, xi + 0.46], [r[4]] * 2, color=C_CEIL, lw=1.6)
    ax.plot([], [], color=C_CEIL, lw=1.6, label="Noise ceiling (replicates)")
    ax.set_xticks(x); ax.set_xticklabels(nm)
    ax.set_xlabel("Distance to nearest dCas9 site")
    ax.set_ylabel(r"Test $R^2$")
    ax.set_title("Predictive performance by distance")
    ax.axhline(0, color="k", lw=0.6)
    ax.legend(loc="upper right")
    ax = axes[1]
    ax.bar(x, [r[3] for r in rows], 0.55, color=C_V4)
    for xi, r in zip(x, rows):
        ax.text(xi, r[3] + 0.012, f"n={r[1]:,}", ha="center", fontsize=6.3)
    ax.set_xticks(x); ax.set_xticklabels(nm)
    ax.set_xlabel("Distance to nearest dCas9 site")
    ax.set_ylabel("Pearson r (V4)")
    ax.set_title("Correlation by distance")
    fig.tight_layout()
    save(fig, out, "fig1_performance_by_distance")
    return rows


def fig_perf_mark(P, out):
    y, p, m = P["y"], P["pred"], P["mark_id"]
    marks = P["marks"]
    rows = []
    for i, nm in enumerate(marks):
        s = m == i
        if s.sum() < 100:
            continue
        rows.append((nm, int(s.sum()), r2(y[s], p[s]),
                     ceiling(y[s], P["y1"][s], P["y2"][s])))
    rows.sort(key=lambda r: r[2])
    fig, ax = plt.subplots(figsize=(5.0, 0.21 * len(rows) + 1.0))
    yy = np.arange(len(rows))
    cols = [C_V4 if r[0] in ACTIVE else "#009E73" for r in rows]
    ax.barh(yy, [r[2] for r in rows], 0.68, color=cols)
    ax.plot([r[3] for r in rows], yy, "|", color=C_CEIL, ms=9, mew=1.6)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{r[0]}  (n={r[1]:,})" for r in rows])
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel(r"Test $R^2$ (V4, centered labels)")
    ax.set_title("Per-mark performance vs noise ceiling")
    h = [plt.Rectangle((0, 0), 1, 1, color=C_V4),
         plt.Rectangle((0, 0), 1, 1, color="#009E73"),
         plt.Line2D([], [], color=C_CEIL, marker="|", ls="", ms=9, mew=1.6)]
    ax.legend(h, ["Active mark", "Repressive mark", "Noise ceiling"],
              loc="lower right")
    fig.tight_layout()
    save(fig, out, "fig2_performance_by_mark")
    return rows


def fig_perf_bep(P, gbt_bep, out):
    y, p, b = P["y"], P["pred"], P["bep_id"]
    beps = P["beps"]
    rows = []
    for i, nm in enumerate(beps):
        s = b == i
        if s.sum() < 100:
            continue
        rows.append((nm, r2(y[s], p[s]),
                     ceiling(y[s], P["y1"][s], P["y2"][s]),
                     gbt_bep.get(nm, np.nan)))
    rows.sort(key=lambda r: -r[1])
    fig, ax = plt.subplots(figsize=(6.0, 3.1))
    x = np.arange(len(rows)); w = 0.36
    ax.bar(x - w/2, [r[3] for r in rows], w, color=C_GBT, label="GBT")
    ax.bar(x + w/2, [r[1] for r in rows], w, color=C_V4, label="EpiForge V4")
    for xi, r in zip(x, rows):
        ax.plot([xi - 0.46, xi + 0.46], [r[2]] * 2, color=C_CEIL, lw=1.6)
    ax.plot([], [], color=C_CEIL, lw=1.6, label="Noise ceiling")
    ax.set_xticks(x)
    ax.set_xticklabels([r[0].split("_", 1)[-1] for r in rows],
                       rotation=35, ha="right")
    ax.set_ylabel(r"Test $R^2$"); ax.axhline(0, color="k", lw=0.6)
    ax.set_title("Per-BEP performance")
    ax.legend()
    fig.tight_layout()
    save(fig, out, "fig3_performance_by_bep")


def fig_effect_distance(Y, Yc, D, beps, out):
    bins = [0, 500, 1000, 2000, 5000, 10000, 20000, 50000, 200000]
    cen = [np.sqrt(max(bins[i], 1) * bins[i + 1]) for i in range(len(bins) - 1)]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), sharex=True)
    for ax, A, ttl in ((axes[0], Y, "Observed log2FC (uncentered)"),
                       (axes[1], Yc, "BEP-specific effect (cross-BEP centered)")):
        for bi, nm in enumerate(beps):
            mu, se = [], []
            for i in range(len(bins) - 1):
                s = (D >= bins[i]) & (D < bins[i + 1])
                v = A[s, bi]
                if len(v) < 30:
                    mu.append(np.nan); se.append(np.nan); continue
                mu.append(v.mean()); se.append(v.std(ddof=1) / np.sqrt(len(v)))
            mu, se = np.array(mu), np.array(se)
            ax.plot(cen, mu, "-o", ms=2.6, lw=1.2, color=PAL[bi % len(PAL)],
                    label=nm.split("_", 1)[-1])
            ax.fill_between(cen, mu - 1.96 * se, mu + 1.96 * se,
                            color=PAL[bi % len(PAL)], alpha=0.16, lw=0)
        ax.set_xscale("log"); ax.axhline(0, color="k", lw=0.6, ls=":")
        ax.set_xlabel("Distance to dCas9 site (bp, log)")
        ax.set_title(ttl)
    axes[0].set_ylabel(r"Mean $\log_2$FC vs GFP")
    axes[1].set_ylabel("Mean centered effect")
    axes[1].legend(ncol=2, loc="best")
    fig.suptitle("Chromatin effect vs distance, per BEP (model-free; shading = 95% CI)",
                 y=1.02, fontsize=9.5)
    fig.tight_layout()
    save(fig, out, "fig4_effect_vs_distance")


def fig_mark_bep_heatmap(Y, D, M, marks, beps, out, dmax=20000):
    s = D <= dmax
    rows = [i for i in range(len(marks)) if (s & (M == i)).sum() >= 50]
    A = np.full((len(rows), len(beps)), np.nan)
    N = np.zeros(len(rows), dtype=int)
    for r, mi in enumerate(rows):
        sel = s & (M == mi)
        N[r] = sel.sum()
        A[r] = Y[sel].mean(axis=0)
    order = sorted(range(len(rows)),
                   key=lambda r: (marks[rows[r]] not in ACTIVE, -np.nanmean(A[r])))
    A, rows, N = A[order], [rows[i] for i in order], N[order]
    v = np.nanmax(np.abs(A))
    fig, ax = plt.subplots(figsize=(0.52 * len(beps) + 3.6, 0.24 * len(rows) + 1.3))
    im = ax.imshow(A, cmap="RdBu_r", aspect="auto",
                   norm=TwoSlopeNorm(vcenter=0, vmin=-v, vmax=v))
    ax.set_xticks(range(len(beps)))
    ax.set_xticklabels([b.split("_", 1)[-1] for b in beps],
                       rotation=40, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{marks[i]}" + ("" if marks[i] in ACTIVE else "  (R)")
                        for i in rows])
    for r in range(A.shape[0]):
        for c in range(A.shape[1]):
            if A[r, c] == A[r, c]:
                ax.text(c, r, f"{A[r,c]:+.2f}", ha="center", va="center",
                        fontsize=5.4,
                        color="white" if abs(A[r, c]) > 0.62 * v else "black")
    fig.colorbar(im, ax=ax, shrink=0.65, label=r"Mean $\log_2$FC vs GFP")
    ax.set_title(f"Mark x BEP response (tokens within {dmax//1000} kb of a site)\n"
                 "Compare WITHIN rows; absolute level per row carries selection bias",
                 fontsize=8.6)
    fig.tight_layout()
    save(fig, out, "fig5_mark_bep_heatmap")
    np.savetxt(os.path.join(out, "fig5_mark_bep_matrix.tsv"),
               A, delimiter="\t", fmt="%.4f",
               header="\t".join(beps) + "\nrows: " +
                      ",".join(marks[i] for i in rows))


def fig_bep_similarity(Yc, D, beps, out, dmax=20000):
    s = D <= dmax
    A = Yc[s]                                   # (n, n_bep) centred
    n_bep = A.shape[1]
    R = np.corrcoef(A.T)
    off = -1.0 / (n_bep - 1)                    # structural offset imposed by centring
    fig = plt.figure(figsize=(8.6, 4.8))
    if HAVE_SCIPY:
        gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.5, 0.06], wspace=0.35)
        axd = fig.add_subplot(gs[0, 0]); axh = fig.add_subplot(gs[0, 1])
        Dm = 1 - R
        np.fill_diagonal(Dm, 0)
        Dm = (Dm + Dm.T) / 2
        Z = linkage(squareform(Dm, checks=False), method="average")
        dn = dendrogram(Z, labels=[b.split("_", 1)[-1] for b in beps],
                        orientation="left", ax=axd, color_threshold=0,
                        above_threshold_color="#555555", no_labels=True)
        axd.set_xlabel("1 - r"); axd.spines["left"].set_visible(False)
        axd.tick_params(axis="y", length=0)
        idx = leaves_list(Z)[::-1]
    else:
        axh = fig.add_subplot(111); idx = np.arange(n_bep)
    Rp = R[np.ix_(idx, idx)]
    lab = [beps[i].split("_", 1)[-1] for i in idx]
    v = np.nanmax(np.abs(Rp - np.eye(len(idx))))
    im = axh.imshow(Rp, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    axh.set_xticks(range(len(idx))); axh.set_xticklabels(lab, rotation=40, ha="right")
    axh.set_yticks(range(len(idx))); axh.set_yticklabels(lab)
    for r in range(len(idx)):
        for c in range(len(idx)):
            axh.text(c, r, f"{Rp[r,c]:+.2f}", ha="center", va="center",
                     fontsize=5.8,
                     color="white" if abs(Rp[r, c]) > 0.62 * v else "black")
    fig.colorbar(im, ax=axh, shrink=0.72, label="Pearson r")
    axh.set_title(f"BEP similarity (centered effects, <={dmax//1000} kb, "
                  f"n={s.sum():,} peaks)\n"
                  f"Centering imposes a structural offset of {off:+.3f} "
                  "-- read relative, not absolute",
                  fontsize=8.4)
    save(fig, out, "fig6_bep_similarity")
    np.savetxt(os.path.join(out, "fig6_bep_correlation.tsv"), R,
               delimiter="\t", fmt="%.4f", header="\t".join(beps))


def fig_pred_obs(P, out):
    st = strat(P["dist"])
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9))
    for ax, i, nm in zip(axes, (0, 1, 2), SNAMES[:3]):
        s = st == i
        y, p = P["y"][s], P["pred"][s]
        lim = np.percentile(np.abs(np.r_[y, p]), 99.5)
        hb = ax.hexbin(y, p, gridsize=48, bins="log", cmap="viridis",
                       extent=(-lim, lim, -lim, lim), linewidths=0)
        ax.plot([-lim, lim], [-lim, lim], "w--", lw=0.9)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xlabel("Observed (centered)")
        if i == 0:
            ax.set_ylabel("Predicted")
        ax.set_title(f"{nm}   n={s.sum():,}\n"
                     fr"$R^2$={r2(y,p):.3f}  r={pearson(y,p):.3f}", fontsize=8.6)
        ax.set_aspect("equal")
    fig.colorbar(hb, ax=axes, shrink=0.8, label="peaks (log)")
    save(fig, out, "fig7_predicted_vs_observed")


def fig_pr(P, out, thr=(0.3, 0.5, 0.8)):
    """Positives are |observed| > threshold, ranked by |predicted|. The threshold is a choice, not in the data."""
    st = strat(P["dist"])
    near = st <= 1                              # <5kb
    y, p = np.abs(P["y"][near]), np.abs(P["pred"][near])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axes[0]
    for k, t in enumerate(thr):
        lab = y > t
        if lab.sum() < 50:
            continue
        o = np.argsort(-p)
        tp = np.cumsum(lab[o])
        prec = tp / np.arange(1, len(o) + 1)
        rec = tp / lab.sum()
        ap = np.sum(np.diff(np.r_[0, rec]) * prec)
        ax.plot(rec, prec, lw=1.4, color=PAL[k],
                label=fr"|$\log_2$FC|>{t}  ({lab.mean()*100:.1f}% pos, AP={ap:.3f})")
        ax.axhline(lab.mean(), color=PAL[k], lw=0.7, ls=":")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Retrieving strongly changed peaks (<5 kb)\n"
                 "dotted = random baseline (prevalence)", fontsize=8.6)
    ax.set_ylim(0, 1); ax.legend(loc="upper right")
    ax = axes[1]
    t = thr[1]
    lab = y > t
    o = np.argsort(-p)
    tp = np.cumsum(lab[o]); fp = np.cumsum(~lab[o])
    tpr = tp / max(lab.sum(), 1); fpr = fp / max((~lab).sum(), 1)
    auc = _trapz(tpr, fpr)
    ax.plot(fpr, tpr, lw=1.4, color=C_V4, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.7)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(fr"ROC, threshold |$\log_2$FC| > {t}", fontsize=8.6)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, out, "fig8_precision_recall")


# -------------------------------------------------------------- main


def make_core_figures(pred_path, tokens_dir, baseline_json, test_chroms,
                      outdir, heatmap_dmax=20000):
    """fig1-fig8 + summary.tsv. Returns the key numbers by distance stratum."""
    os.makedirs(outdir, exist_ok=True)
    print(f"predictions: {pred_path}")
    P = load_pred(pred_path)
    print(f"  {len(P['y']):,} samples, {len(P['marks'])} marks, "
          f"{len(P['beps'])} BEPs")
    gbt_s, gbt_b = load_gbt(baseline_json)
    print(f"baseline: {baseline_json}" + ("" if gbt_s else "  (missing, GBT omitted from the figures)"))
    print(f"raw labels: {tokens_dir}  test chromosomes {list(test_chroms)}")
    Y, Yc, Dd, M, _ = load_tokens(tokens_dir, list(test_chroms))
    print(f"  {len(Y):,} peak tokens")

    rows = fig_perf_distance(P, gbt_s, outdir)
    fig_perf_mark(P, outdir)
    fig_perf_bep(P, gbt_b, outdir)
    fig_effect_distance(Y, Yc, Dd, P["beps"], outdir)
    fig_mark_bep_heatmap(Y, Dd, M, P["marks"], P["beps"], outdir,
                         dmax=heatmap_dmax)
    fig_bep_similarity(Yc, Dd, P["beps"], outdir)
    fig_pred_obs(P, outdir)
    fig_pr(P, outdir)

    print("\n=== key numbers (the data behind fig1) ===")
    print(f"  {'stratum':<9}{'n':>9}{'GBT R2':>9}{'V4 R2':>8}{'V4 r':>8}"
          f"{'ceiling':>9}{'GBT/ceil':>10}{'V4/ceil':>9}{'V4-GBT':>9}")
    for nm, n, v, r, c, g in rows:
        fv = f"{v/c*100:.0f}%" if c == c and c > 0 else "-"
        fg = f"{g/c*100:.0f}%" if (c == c and c > 0 and g == g) else "-"
        dd = f"{v-g:+.3f}" if g == g else "-"
        print(f"  {nm:<9}{n:>9,}{g:>9.3f}{v:>8.3f}{r:>8.3f}{c:>8.3f}"
              f"{fg:>8}{fv:>8}{dd:>9}")
    with open(os.path.join(outdir, "summary.tsv"), "w") as f:
        f.write("stratum\tn\tgbt_r2\tv4_r2\tv4_pearson\tceiling\n")
        for nm, n, v, r, c, g in rows:
            f.write(f"{nm}\t{n}\t{g:.4f}\t{v:.4f}\t{r:.4f}\t{c:.4f}\n")
    return rows
