"""One column per mark: auPRC on top, Pearson r below, each split into five
distance bars. Error bars = sd across BEPs. Missing marks keep an empty column."""
import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .names import MARK_ORDER


STRATA = [("<1kb", 0, 1_000), ("1-5kb", 1_000, 5_000), ("5-20kb", 5_000, 20_000),
          ("20-50kb", 20_000, 50_000), (">50kb", 50_000, np.inf)]

T_AP    = 0.3    # |log2FC| threshold defining a positive for auPRC
MIN_POS = 8      # minimum positives per (mark, BEP, distance bin)
MIN_N   = 30     # minimum samples per (mark, BEP, distance bin)


def _ap(lab, score):
    lab = np.asarray(lab, bool)
    if lab.sum() < 1:
        return np.nan
    o = np.argsort(-score, kind="mergesort")
    tp = np.cumsum(lab[o])
    return float(np.sum(np.diff(np.r_[0.0, tp / lab.sum()])
                        * tp / np.arange(1, len(o) + 1)))


def _msd(v):
    v = np.asarray([x for x in v if x == x], float)
    if v.size == 0:
        return np.nan, np.nan, 0
    return float(v.mean()), (float(v.std(ddof=1)) if v.size > 1 else 0.0), v.size


def make_per_mark_figure(pred_glob, outdir, tag=""):
    paths = sorted(glob.glob(pred_glob))
    if not paths:
        raise FileNotFoundError(f"nothing matched {pred_glob}")
    Z = [np.load(p, allow_pickle=False) for p in paths]
    z0 = Z[0]
    for z in Z[1:]:
        if not np.allclose(z["y"], z0["y"]):
            raise ValueError("sample order differs between seeds, cannot ensemble")
    pred = np.mean([z["pred"] for z in Z], axis=0)

    names = [str(x) for x in z0["marks"]]
    idx = {n: i for i, n in enumerate(names)}
    mark_id, bep, dist = z0["mark_id"], z0["bep_id"], z0["dist"]
    y, y1, y2 = z0["y"], z0["y1"], z0["y2"]
    beps = np.unique(bep)

    tsv = ["panel\tstratum\tmark\tmean\tsd\tn_bep"]
    ap_d, pr_d = {}, {}

    for nm, lo, hi in STRATA:
        band = (dist >= lo) & (dist < hi)
        a_mu, a_sd, a_nb, a_base = [], [], [], []
        r_mu, r_sd, r_nb = [], [], []
        for mn in MARK_ORDER:
            aps, prevs, rs = [], [], []
            if mn in idx:
                sel0 = band & (mark_id == idx[mn])
                for b in beps:
                    s = sel0 & (bep == b)
                    if s.sum() < MIN_N:
                        continue
                    yy, pp = y[s], pred[s]
                    if yy.std() > 1e-9 and pp.std() > 1e-9:
                        rs.append(float(np.corrcoef(yy, pp)[0, 1]))
                    a, c = y1[s], y2[s]
                    lab = ((np.abs(a) > T_AP) & (np.abs(c) > T_AP)
                           & (np.sign(a) == np.sign(c)))
                    if lab.sum() >= MIN_POS:
                        aps.append(_ap(lab, np.abs(pp)))
                        prevs.append(float(lab.mean()))
            m, sd, n = _msd(aps)
            a_mu.append(m); a_sd.append(sd); a_nb.append(n)
            a_base.append(_msd(prevs)[0])
            tsv.append(f"auPRC\t{nm}\t{mn}\t{m:.4f}\t{sd:.4f}\t{n}")
            m, sd, n = _msd(rs)
            r_mu.append(m); r_sd.append(sd); r_nb.append(n)
            tsv.append(f"pearson\t{nm}\t{mn}\t{m:.4f}\t{sd:.4f}\t{n}")
        ap_d[nm] = (a_mu, a_sd, a_nb, a_base)
        pr_d[nm] = (r_mu, r_sd, r_nb)

    # ---- plotting ----
    x = np.arange(len(MARK_ORDER))
    K = len(STRATA)
    w = 0.80 / K
    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(max(10, 0.50 * len(MARK_ORDER)), 7.4), sharex=True,
        gridspec_kw=dict(height_ratios=[1.0, 1.0], hspace=0.08))
    cmap = plt.get_cmap("viridis")

    for k, (nm, _, _) in enumerate(STRATA):
        col = cmap(0.10 + 0.78 * k / max(1, K - 1))
        xx = x - 0.40 + w * (k + 0.5)
        a_mu, a_sd, _, a_base = ap_d[nm]
        ax0.hlines(a_base, xx - w * 0.46, xx + w * 0.46,
                   color="0.45", lw=0.8, zorder=3)
        ax0.bar(xx, a_mu, width=w * 0.92, color=col, zorder=2, label=nm)
        r_mu, r_sd, _ = pr_d[nm]
        ax1.bar(xx, r_mu, yerr=r_sd, width=w * 0.92, color=col,
                error_kw=dict(lw=0.7, capsize=1.3, ecolor="0.3"))

    ax0.set_ylabel(f"auPRC   (|log2FC| > {T_AP})", fontsize=9)
    ax0.legend(fontsize=7.5, frameon=False, ncol=K + 1, loc="upper right",
               title="distance to dCas9 site   (line = random baseline)",
               title_fontsize=7.5)
    ax1.axhline(0, color="0.4", lw=0.7)
    ax1.set_ylabel("Pearson r", fontsize=9)

    def _top(d, j):
        v = np.concatenate([np.array(d[n][j], float)
                            + np.array(d[n][j + 1], float) for n, _, _ in STRATA])
        return np.nanmax(v) if np.any(np.isfinite(v)) else 1.0
    ax0.set_ylim(0, max(0.1, _top(ap_d, 0) * 1.30))
    lo = np.nanmin(np.concatenate([np.array(pr_d[n][0], float)
                                   for n, _, _ in STRATA]))
    ax1.set_ylim(min(0, lo * 1.2 if np.isfinite(lo) else 0),
                 max(0.1, _top(pr_d, 0) * 1.15))

    for ax in (ax0, ax1):
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.3, alpha=0.35)
        for xv in x[:-1]:
            ax.axvline(xv + 0.5, color="0.9", lw=0.4, zorder=0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m if m in idx else f"{m} (n/a)" for m in MARK_ORDER],
                        rotation=90, fontsize=7.5)
    for t, m in zip(ax1.get_xticklabels(), MARK_ORDER):
        if m not in idx:
            t.set_color("0.6")
    ax1.set_xlim(-0.7, len(MARK_ORDER) - 0.3)

    fig.suptitle(f"Per-mark performance  ({len(paths)} seed"
                 f"{'s' if len(paths) > 1 else ''}, ensemble; "
                 f"error bars = sd across {len(beps)} BEPs)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    os.makedirs(outdir, exist_ok=True)
    base = f"{outdir}/fig9_per_mark{tag}"
    fig.savefig(base + ".png", dpi=300)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    with open(base + ".tsv", "w") as fh:
        fh.write("\n".join(tsv) + "\n")
    print(f"[per-mark] wrote {base}.png / .pdf / .tsv  "
          f"({len(paths)} seeds, {len(beps)} BEPs)")
    return base
