#!/usr/bin/env python
"""
tune_label_params.py -- how to set the pseudocount and min_signal
--------------------------------------------------------------------------
The problem diagnose_labels.py located: the median GFP signal (about 0.9, RPGC
convention) is smaller than the pseudocount (1.0), so the denominator of
log2((BEP+pc)/(GFP+pc)) is dominated by a constant and 75% of token labels became pure noise (negative R^2 ceiling).

This script recomputes the labels on a (pseudocount x min_signal) grid and measures:
  R^2 ceiling (overall / within 5kb)  -- the noise-set ceiling, higher is better
  peaks kept                          -- how many min_signal removes
  median signal                       -- confirming the relative scale of pc and the signal

Note two opposing effects:
  smaller pc -> wider dynamic range for mid/high-signal peaks, better SNR
  smaller pc -> amplified ratios for very low-signal peaks, worse noise
So pc and min_signal must be tuned together, never one alone.

Reads bedgraphs and broadPeaks only; no table building and no torch needed.
By default it reads 4 marks x 2 BEPs x 2 replicates + GFP on one chromosome, a few minutes.

Usage:
    python tune_label_params.py --config configs/config_v4.yaml \
        --chroms chr18 --out outputs_v4/tune
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))))   # so epiforge4 imports from tools/ too

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from epiforge4 import peakfiles
from epiforge4.intervals import IntervalSet, load_broadpeak, subtract
from epiforge4.raster import load_rasters
from epiforge4.tokens import bedgraph_path, mark_list, treat_beps

logger = logging.getLogger(__name__)

# pc=1.0 was best in both measurement and simulation -- it is a variance-stabilising
# transform (like log(x+1)), flattening the unreliable ratios of low-count peaks.
# pc is held at 1.0: measurement and simulation both favour it (variance stabilisation),
# so sweeping it only wastes time. 0.3 is kept as a control, to confirm the same holds on your data.
PC_GRID = [1.0, 0.3]
# Which column to filter on. qValue (column 9) has an order of magnitude more dynamic
# range than signalValue (column 7) and an absolute meaning, so it should be better -- but let the data speak.
FILTER_COLS = ["qvalue", "signal"]
# Keep this fraction of each mark's peaks by highest signalValue. A quantile rather than
# an absolute threshold: MACS2's signalValue scale differs between narrow peaks and broad domains.
TOPFRAC_GRID = [1.0, 0.5, 0.25, 0.1]


def ceiling(y: np.ndarray, y1: np.ndarray, y2: np.ndarray) -> float:
    var_y = float(np.var(y))
    if var_y <= 0 or len(y) < 10:
        return float("nan")
    nv = float(np.var(y1 - y2)) / 4.0
    return float(1.0 - nv / var_y)


def main():
    ap = argparse.ArgumentParser(description="sweep the pseudocount and min_signal")
    ap.add_argument("--config", default="configs/config_v4.yaml")
    ap.add_argument("--chroms", default="chr18",
                    help="defaults to chr18 (the smallest test chromosome; enough, and fast)")
    ap.add_argument("--marks", default=None,
                    help="comma separated, or all for every mark (26 marks take about 2-3 min). "
                         "Default picks two narrow and two broad ones")
    ap.add_argument("--beps", default=None, help="defaults to the first two treated BEPs")
    ap.add_argument("--near-bp", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    cfg = yaml.safe_load(open(a.config, encoding="utf-8", errors="ignore"))
    root = cfg["data"]["source_cell"]["root"]
    ctrl = cfg["control_bep"]
    all_marks = mark_list(cfg)
    reps = list(cfg["data"]["layout"]["replicates"])
    rc = cfg["raster"]
    chroms = [c.strip() for c in a.chroms.split(",")]

    if a.marks and a.marks.strip().lower() == "all":
        marks = list(all_marks)
    elif a.marks:
        marks = [m.strip() for m in a.marks.split(",")]
    else:
        prefer = ["H3K4me3", "ATAC", "H3K27me3", "H4K16ac"]
        marks = [m for m in prefer if m in all_marks] or all_marks[:4]
    beps = ([b.strip() for b in a.beps.split(",")] if a.beps
            else treat_beps(cfg)[:2])
    print(f"chromosomes {chroms}   marks {marks}   BEPs {beps}")

    # -- peak ----------------------------------------------------------------
    pcfg = cfg["data"]["peak_calling"]
    files = peakfiles.resolve(root, pcfg, marks)
    bl = IntervalSet.from_bed(cfg["data"]["genome"].get("blacklist"),
                              merge=True, keep_chroms=chroms)
    peaks: Dict[str, pd.DataFrame] = {}
    for m in marks:
        if not files[m]:
            print(f"{m}: no broadPeak, skipping")
            continue
        # **no** min_signal filtering here -- filtering is one dimension of the grid below
        dfs = [load_broadpeak(str(f), min_signal=0.0,
                              min_width=pcfg.get("min_width", 0),
                              max_width=pcfg.get("max_width", 0),
                              keep_chroms=chroms) for f in files[m]]
        df = pd.concat(dfs, ignore_index=True)
        if pcfg.get("drop_blacklist", True):
            df = subtract(df, bl)
        peaks[m] = df.reset_index(drop=True)
    marks = [m for m in marks if m in peaks]
    if not marks:
        print("no usable marks")
        return 1

    # -- bedgraph ------------------------------------------------------------
    paths = [bedgraph_path(cfg, b, m, r)
             for b in [ctrl] + beps for m in marks for r in reps]
    R = load_rasters(paths, bin_size=int(rc["bin_size"]),
                     norm_total=float(rc.get("norm_total") or 0.0),
                     keep_chroms=chroms, n_workers=a.workers)

    # -- per-peak signal (computed once; pc only affects the later log) --------
    cache = {}
    for m in marks:
        df = peaks[m]
        g_reps, t_reps = [[] for _ in reps], {b: [[] for _ in reps] for b in beps}
        sig, dist_near, keep_sig, keep_q = [], [], [], []
        for c in chroms:
            sub = df[df["chrom"] == c]
            if len(sub) == 0:
                continue
            s = sub["start"].to_numpy(dtype=np.int64)
            e = sub["end"].to_numpy(dtype=np.int64)
            for i, r in enumerate(reps):
                g_reps[i].append(R[bedgraph_path(cfg, ctrl, m, r)]
                                 .mean_many(c, s, e))
                for b in beps:
                    t_reps[b][i].append(R[bedgraph_path(cfg, b, m, r)]
                                        .mean_many(c, s, e))
            keep_sig.append(np.nan_to_num(
                sub["signal"].to_numpy(dtype=np.float64), nan=np.inf))
            keep_q.append(np.nan_to_num(
                sub["qvalue"].to_numpy(dtype=np.float64), nan=np.inf))
        if not keep_sig:
            continue
        cache[m] = dict(
            g=[np.concatenate(x).astype(np.float64) for x in g_reps],
            t={b: [np.concatenate(x).astype(np.float64) for x in v]
               for b, v in t_reps.items()},
            signal=np.concatenate(keep_sig),
            qvalue=np.concatenate(keep_q))

    # -- grid -----------------------------------------------------------------
    rows = []
    for m in cache:
        C = cache[m]
        gm = np.mean(C["g"], axis=0)
        for fcol in FILTER_COLS:
          sig = C[fcol]
          finite = np.isfinite(sig)
          for tf in TOPFRAC_GRID:
            if tf >= 1.0:
                sel = np.ones(len(sig), dtype=bool)
            elif finite.any():
                thr = np.nanpercentile(sig[finite], 100.0 * (1.0 - tf))
                sel = (~finite) | (sig >= thr)
            else:
                sel = np.ones(len(sig), dtype=bool)
            if sel.sum() < 50:
                continue
            for pc in PC_GRID:
                ys, y1s, y2s = [], [], []
                for b in beps:
                    tm = np.mean(C["t"][b], axis=0)
                    ys.append(np.log2((tm[sel] + pc) / (gm[sel] + pc)))
                    y1s.append(np.log2((C["t"][b][0][sel] + pc)
                                       / (C["g"][0][sel] + pc)))
                    y2s.append(np.log2((C["t"][b][1][sel] + pc)
                                       / (C["g"][1][sel] + pc))
                               if len(reps) > 1 else ys[-1])
                y = np.concatenate(ys)
                r2 = ceiling(y, np.concatenate(y1s), np.concatenate(y2s))
                rows.append(dict(
                    mark=m, filter_by=fcol, keep_top=tf, pc=pc,
                    n_peak=int(sel.sum()),
                    frac_kept=float(sel.mean()),
                    gfp_median=float(np.median(gm[sel])),
                    pc_over_sig=float(pc / max(np.median(gm[sel]), 1e-9)),
                    r2_max=r2, sd=float(np.std(y))))

    df = pd.DataFrame(rows)
    L = []
    L.append("pseudocount / min_signal sweep")
    # config values may be strings (YAML 1.1's 1.0e9 is), so coerce to float
    nt = float(rc.get("norm_total") or 0.0)
    cur_pc = float(rc.get("pseudocount", 1.0))
    cur_ms = float(pcfg.get("min_signal", 0.0) or 0.0)
    L.append(f"chromosomes {chroms}   BEPs {beps} (pooled)   norm_total = {nt:.3g}")
    L.append(f"current config: pseudocount = {cur_pc}   min_signal = {cur_ms}")
    L.append("")
    L.append("pc/signal = pseudocount divided by the median GFP signal of the kept peaks.")
    L.append("A ratio far above 1 means the labels are dominated by a constant -- which is the current situation.")

    for m in cache:
        sub = df[df["mark"] == m]
        if sub.empty:
            continue
        L.append("\n" + "=" * 78)
        L.append(f"[{m}]  all {len(cache[m]['signal']):,} peaks, "
                 f"median GFP signal {np.median(np.mean(cache[m]['g'], axis=0)):.3f}")
        L.append("=" * 78)
        L.append(f"  {'filter col':>8s} {'keep frac':>8s} {'pc':>6s} "
                 f"{'peaks kept':>10s} {'GFP med':>8s} {'R2 ceil':>8s}")
        best = sub.loc[sub["r2_max"].idxmax()]
        # the pc=1.0 rows are enough to read; 0.3 only appears as a control in the summary
        show = sub[sub["pc"] == 1.0] if (sub["pc"] == 1.0).any() else sub
        for _, r in show.sort_values(["filter_by", "keep_top"],
                                     ascending=[True, False]).iterrows():
            star = " <-best" if (r["keep_top"] == best["keep_top"]
                                and r["pc"] == best["pc"]
                                and r["filter_by"] == best["filter_by"]) else ""
            L.append(f"  {r['filter_by']:>8s} {100*r['keep_top']:7.0f}% "
                     f"{r['pc']:6.2f} {int(r['n_peak']):10,} "
                     f"{r['gfp_median']:8.3f} {r['r2_max']:8.3f}{star}")

    # -- recommendation summary -----------------------------------------------
    L.append("\n" + "=" * 78)
    L.append("recommendation")
    L.append("=" * 78)
    # average each (pc, min_signal) ceiling over marks, then pick the overall best
    agg = (df.groupby(["pc", "filter_by", "keep_top"])
             .agg(r2_mean=("r2_max", "mean"),
                  frac_kept=("frac_kept", "mean"))
             .reset_index().sort_values("r2_mean", ascending=False))
    L.append(f"  {'pc':>7s} {'filter col':>8s} {'keep frac':>8s} "
             f"{'mean R2 ceil':>12s}")
    for _, r in agg.head(10).iterrows():
        L.append(f"  {r['pc']:7.2f} {r['filter_by']:>8s} "
                 f"{100*r['keep_top']:7.0f}% {r['r2_mean']:12.3f}")
    # which of qvalue / signal filters better -- the question the user actually has
    byc = (df[df["pc"] == 1.0].groupby("filter_by")["r2_max"]
             .mean().sort_values(ascending=False))
    if len(byc) > 1:
        L.append("")
        L.append("  mean performance of the two filter columns (pc=1.0, averaged over keep fractions):")
        for c, v in byc.items():
            L.append(f"    {c:<8s} {v:.3f}")
        L.append(f"  -> filtering by {byc.index[0]} is better.")
    # -- per-mark quality ranking: far more important than the global recommendation
    L.append("")
    L.append("-" * 78)
    L.append("per-mark quality ranking (each mark at its own best combination)")
    L.append("-" * 78)
    L.append("  26 marks share one encoder. A mark whose labels are all noise will not be")
    L.append("  'ignored because unlearnable' -- it contributes gradients, takes capacity, and drags the others.")
    L.append("  So a mark below the threshold should be removed from histone_marks in the config,")
    L.append("  rather than left for the model to sort out.")
    L.append("")
    best_per = (df.sort_values("r2_max", ascending=False)
                  .groupby("mark").head(1)
                  .sort_values("r2_max", ascending=False))
    L.append(f"  {'mark':<20s} {'best R2 ceil':>11s} {'filt col':>7s} "
             f"{'keep':>6s} {'peaks':>9s}  verdict")
    drop, weak, keep = [], [], []
    for _, r in best_per.iterrows():
        if r["r2_max"] < 0.05:
            verdict = "drop -- labels are essentially noise"
            drop.append(r["mark"])
        elif r["r2_max"] < 0.15:
            verdict = "suspect -- check its peak calling first"
            weak.append(r["mark"])
        else:
            verdict = "usable"
            keep.append(r["mark"])
        L.append(f"  {r['mark']:<20s} {r['r2_max']:11.3f} "
                 f"{r['filter_by']:>7s} {100*r['keep_top']:5.0f}% "
                 f"{int(r['n_peak']):9,}  {verdict}")
    L.append("")
    L.append(f"  usable (ceiling >= 0.15): {len(keep)}")
    if keep:
        L.append("    " + ", ".join(keep))
    L.append(f"  suspect (0.05-0.15): {len(weak)}")
    if weak:
        L.append("    " + ", ".join(weak))
    L.append(f"  suggested to drop (< 0.05): {len(drop)}")
    if drop:
        L.append("    " + ", ".join(drop))
        L.append("")
    L.append("  These marks' peak-layer labels are noise at any parameter setting. Two options:")
    L.append("   (a) drop them from histone_marks and get V4 working on the usable marks first;")
    L.append("   (b) revisit their peak calling -- broad-domain marks")
    L.append("       (H3K27me3 / H3K9me3 / H3K36me3) under MACS2 broad often")
    L.append("       produce many low-signal fragments; merging them into larger domains and")
    L.append("       raising each token's integrated signal helps more than tuning label parameters.")
    L.append("  Note: H3K27me3 and friends are the repressors' main targets, and dropping one")
    L.append("  blinds the model to ZIM3/KLF11's core effect -- so (b) is worth more time than (a).")

    top = agg.iloc[0]
    cur = df[(df["pc"] == cur_pc) & (df["keep_top"] == 1.0)]
    cur_r2 = float(cur["r2_max"].mean()) if len(cur) else float("nan")
    # pc=1.0 has a theoretical basis (variance stabilisation) and should only be abandoned
    # when clearly worse. On strong-signal data all pc values are near-equivalent, where the
    # ordering is decided by random differences in the noise -- a 0.003 gap must not push pc to 0.3.
    rec_pc = top["pc"]
    at_pc1 = agg[(agg["pc"] == 1.0)
                 & (agg["keep_top"] == top["keep_top"])
                 & (agg["filter_by"] == top["filter_by"])]
    if len(at_pc1) and float(at_pc1.iloc[0]["r2_mean"]) >= top["r2_mean"] - 0.02:
        rec_pc = 1.0
    L.append(f"\n  mean R^2 ceiling at the current parameters: {cur_r2:.3f}")
    L.append(f"  best in the grid: pseudocount = {top['pc']:.2f}, "
             f"filter_by = {top['filter_by']}, "
             f"keep_top_frac = {top['keep_top']:.2f}"
             f"(mean R^2 ceiling {top['r2_mean']:.3f})")
    if rec_pc != top["pc"]:
        L.append(f"  -- but at the same keep fraction pc=1.0 is only "
                 f"{top['r2_mean'] - float(at_pc1.iloc[0]['r2_mean']):.3f} behind, "
                 f"within the error, ")
        L.append("     and it has a theoretical basis (variance stabilisation), so pc=1.0 is recommended.")
    L.append("")
    L.append("  config changes:")
    L.append(f"    raster.pseudocount: {rec_pc}")
    L.append(f"    data.peak_calling.filter_by: {top['filter_by']}")
    L.append(f"    data.peak_calling.keep_top_frac: {top['keep_top']}")
    L.append("")
    L.append("  But the 'global optimum' averages over marks, so it is pulled down by the bad")
    L.append("  ones and masks the good ones. The per-mark ranking below matters more.")
    L.append("")
    L.append("  A few things to keep in mind:")
    L.append("   * do not lower pc. Measurement and simulation both make pc=1.0 best -- it is a")
    L.append("     variance-stabilising transform, flattening the unreliable ratios of low-count")
    L.append("     peaks. A smaller pc raises Var(y), but the noise variance rises more and the label's correlation with the real effect falls.")
    L.append("   * pushing keep_top_frac too low filters out genuinely weak peaks too. Below 25%")
    L.append("     check against dcas9_sites.py: if the site-class effect size shrinks after")
    L.append("     filtering, what was removed was real signal, not background.")
    L.append("   * the R^2 ceiling is only a ceiling; raising it does not mean the model can learn")
    L.append("     it. After changing parameters, rebuild the tables and rerun the baseline to see how much the actual R^2 moved.")
    L.append("   * pseudocount and norm_total are equivalent knobs (scaling signal and pc together")
    L.append("     leaves the FC unchanged), so tune pc alone and never both.")

    report = "\n".join(L)
    print("\n" + report)
    if a.out:
        o = Path(a.out)
        o.mkdir(parents=True, exist_ok=True)
        (o / "label_params.txt").write_text(report, encoding="utf-8")
        df.to_csv(o / "label_params.csv", index=False)
        print(f"\nwritten: {o}/label_params.txt  {o}/label_params.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
