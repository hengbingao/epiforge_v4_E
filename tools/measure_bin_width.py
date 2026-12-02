#!/usr/bin/env python
"""
measure_bin_width.py -- how fine a sub-peak bin is worth it
--------------------------------------------------------------------------
Sub-binning trades signal-to-noise for spatial resolution: the smaller the bin, the fewer
counts and the noisier the log2FC. This script measures that trade-off curve, so segment_bp need not be guessed.

For each candidate bin width, using the two replicates:
  R^2 ceiling = 1 - Var(FC_rep1 - FC_rep2)/4 / Var(FC)
             -- the explainable-variance ceiling set by measurement noise. It must fall as
                bins shrink; the question is at which width it collapses.
  sd(FC)    the scale of the labels themselves
  |FC|>0.2  how many tokens really changed
  n tokens  by what factor the row count grows

How to read it: pick the width where the R^2 ceiling has not yet dropped much and the token count is still acceptable.
If at some width the R^2 ceiling is already below the baseline R^2 you get with whole peaks,
splitting that fine is a pure loss -- label noise already exceeds the signal you could learn.

No table building needed; it reads bedgraphs and GFP peaks directly. No torch.

Usage:
    python measure_bin_width.py --config configs/config_v4.yaml \
        --chroms chr8 --marks H3K4me3,H3K27me3,H3K36me3 \
        --beps BEP100_ZIM3,BEP486_SREBF2ddr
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
from epiforge4.raster import PrefixRaster, load_rasters
from epiforge4.tokens import TokenBuilder, bedgraph_path, mark_list, treat_beps

logger = logging.getLogger(__name__)

DEFAULT_WIDTHS = [0, 5000, 2000, 1000, 500, 200]   # 0 = whole peak, no split


def split_at(df: pd.DataFrame, seg_bp: int, max_segments: int = 200
             ) -> pd.DataFrame:
    """seg_bp=0 means no split. Otherwise every peak is split by seg_bp (min_width=0)."""
    if seg_bp <= 0:
        out = df.copy()
        out["parent_start"] = out["start"]
        out["parent_end"] = out["end"]
        out["seg_i"] = 0
        out["n_seg"] = 1
        return out
    return TokenBuilder.split_wide_peaks(df.copy(), min_width=0,
                                         segment_bp=seg_bp,
                                         max_segments=max_segments)


def main():
    ap = argparse.ArgumentParser(description="measure the SNR cost of sub-peak binning")
    ap.add_argument("--config", default="configs/config_v4.yaml")
    ap.add_argument("--chroms", default=None,
                    help="comma separated; defaults to one medium chromosome (enough, and fast)")
    ap.add_argument("--marks", default=None,
                    help="comma separated; defaults to a few narrow and a few broad representatives")
    ap.add_argument("--beps", default=None, help="comma separated; defaults to the first two treated BEPs")
    ap.add_argument("--widths", default=None,
                    help=f"comma-separated bin widths, 0 meaning the whole peak. Default "
                         f"{','.join(str(w) for w in DEFAULT_WIDTHS)}")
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
    pc_val = float(rc.get("pseudocount", 1.0))

    chroms = ([c.strip() for c in a.chroms.split(",")] if a.chroms
              else ["chr8"])
    widths = ([int(w) for w in a.widths.split(",")] if a.widths
              else DEFAULT_WIDTHS)
    if a.marks:
        marks = [m.strip() for m in a.marks.split(",")]
    else:
        # pick a few narrow (promoter-type) and a few broad (domain-type) -- their curves differ
        prefer = ["H3K4me3", "H3K27ac", "ATAC", "H3K27me3", "H3K36me3",
                  "H3K9me3"]
        marks = [m for m in prefer if m in all_marks][:4] or all_marks[:4]
    beps = ([b.strip() for b in a.beps.split(",")] if a.beps
            else treat_beps(cfg)[:2])
    bad = [m for m in marks if m not in all_marks]
    if bad:
        print(f"unrecognised marks: {bad}")
        return 1

    print(f"chromosomes {chroms}   marks {marks}   BEPs {beps}")
    print(f"candidate bin widths: " + ", ".join("whole peak" if w == 0 else f"{w}bp"
                                       for w in widths))

    # -- load the GFP peaks ---------------------------------------------------
    pcfg = cfg["data"]["peak_calling"]
    files = peakfiles.resolve(root, pcfg, marks)
    bl = IntervalSet.from_bed(cfg["data"]["genome"].get("blacklist"),
                              merge=True, keep_chroms=chroms)
    peaks: Dict[str, pd.DataFrame] = {}
    for m in marks:
        if not files[m]:
            print(f"{m}: no GFP broadPeak file, skipping")
            continue
        dfs = [load_broadpeak(str(f), min_signal=pcfg.get("min_signal", 0.0),
                              min_width=pcfg.get("min_width", 0),
                              max_width=pcfg.get("max_width", 0),
                              keep_chroms=chroms) for f in files[m]]
        df = pd.concat(dfs, ignore_index=True)
        if pcfg.get("drop_blacklist", True):
            df = subtract(df, bl)
        peaks[m] = df.reset_index(drop=True)
    if not peaks:
        print("no peaks were read for any mark")
        return 1
    marks = [m for m in marks if m in peaks]

    # -- load the bedgraphs ---------------------------------------------------
    paths = [bedgraph_path(cfg, b, m, r)
             for b in [ctrl] + beps for m in marks for r in reps]
    R = load_rasters(paths, bin_size=int(rc["bin_size"]),
                     norm_total=float(rc.get("norm_total") or 0.0),
                     keep_chroms=chroms, n_workers=a.workers)

    # -- measure per bin width ------------------------------------------------
    rows = []
    for m in marks:
        base_n = len(peaks[m])
        for w in widths:
            sp = split_at(peaks[m], w)
            per_bep = []
            for b in beps:
                fc, fc1, fc2 = [], [], []
                for c in chroms:
                    sub = sp[sp["chrom"] == c]
                    if len(sub) == 0:
                        continue
                    s = sub["start"].to_numpy(dtype=np.int64)
                    e = sub["end"].to_numpy(dtype=np.int64)
                    g = [R[bedgraph_path(cfg, ctrl, m, r)].mean_many(c, s, e)
                         for r in reps]
                    t = [R[bedgraph_path(cfg, b, m, r)].mean_many(c, s, e)
                         for r in reps]
                    gm, tm = np.mean(g, axis=0), np.mean(t, axis=0)
                    fc.append(np.log2((tm + pc_val) / (gm + pc_val)))
                    fc1.append(np.log2((t[0] + pc_val) / (g[0] + pc_val)))
                    fc2.append(np.log2((t[1] + pc_val) / (g[1] + pc_val))
                               if len(reps) > 1 else fc1[-1])
                if not fc:
                    continue
                y = np.concatenate(fc).astype(np.float64)
                y1 = np.concatenate(fc1).astype(np.float64)
                y2 = np.concatenate(fc2).astype(np.float64)
                var_y = float(np.var(y))
                nv = float(np.var(y1 - y2)) / 4.0
                per_bep.append(dict(
                    bep=b, n=len(y), sd=float(np.sqrt(var_y)),
                    r2_max=(1.0 - nv / var_y) if var_y > 0 else np.nan,
                    frac_big=float((np.abs(y) > 0.2).mean()),
                    noise_sd=float(np.sqrt(nv))))
            if not per_bep:
                continue
            rows.append(dict(
                mark=m, width=w, n_token=per_bep[0]["n"],
                fold=per_bep[0]["n"] / max(base_n, 1),
                sd=np.mean([p["sd"] for p in per_bep]),
                noise_sd=np.mean([p["noise_sd"] for p in per_bep]),
                r2_max=np.mean([p["r2_max"] for p in per_bep]),
                frac_big=np.mean([p["frac_big"] for p in per_bep])))

    df = pd.DataFrame(rows)
    L = []
    L.append("the SNR cost of sub-peak binning (measurement noise estimated from two replicates)")
    L.append(f"chromosomes {chroms}   BEPs {beps} (averaged)")
    L.append("")
    for m in marks:
        sub = df[df["mark"] == m]
        if sub.empty:
            continue
        w0 = sub[sub["width"] == 0]
        base_r2 = float(w0["r2_max"].iloc[0]) if len(w0) else np.nan
        L.append(f"[{m}]  whole peak {int(sub['n_token'].iloc[0]):,} tokens, "
                 f"median width {int(peaks[m]['width'].median()):,} bp")
        L.append(f"  {'bin width':>10s} {'tokens':>10s} {'factor':>6s} "
                 f"{'R2 ceil':>8s} {'vs whole':>10s} {'sd(FC)':>8s} "
                 f"{'noise sd':>8s} {'|FC|>0.2':>9s}")
        for _, r in sub.iterrows():
            wl = "whole peak" if r["width"] == 0 else f"{int(r['width'])}bp"
            delta = ("--" if r["width"] == 0 or not np.isfinite(base_r2)
                     else f"{r['r2_max'] - base_r2:+.3f}")
            L.append(f"  {wl:>10s} {int(r['n_token']):10,} "
                     f"{r['fold']:6.1f} {r['r2_max']:8.3f} {delta:>10s} "
                     f"{r['sd']:8.3f} {r['noise_sd']:8.3f} "
                     f"{100*r['frac_big']:8.1f}%")
        L.append("")

    L.append("How to use this table:")
    L.append(" * the R^2 ceiling necessarily falls as bins shrink -- that is rising noise, not lost information.")
    L.append("   Pick the width that has 'not yet dropped much' and write it into "
             "data.peak_split.segment_bp in the config.")
    L.append(" * if some width's R^2 ceiling is already below your **actual** whole-peak "
             "baseline R^2 (see the baseline report),")
    L.append("   splitting that fine is a pure loss: label noise already exceeds the learnable signal.")
    L.append(" * narrow marks (H3K4me3 / ATAC) and broad ones (H3K27me3 / H3K36me3) "
             "usually have very different curves.")
    L.append("   If only broad marks are worth splitting, set min_width higher so narrow "
             "peaks stay single tokens.")
    L.append(" * the token factor multiplies table-building time, memory and the Transformer's "
             "O(T^2) directly. With splitting on, raise k_up/k_down accordingly,")
    L.append("   or the genomic range covered by 10 nearest tokens per mark shrinks.")
    L.append(" * the R^2 ceiling here reflects **measurement noise** only, not effect size. "
             "The real gains from splitting (heterogeneity inside wide peaks,")
    L.append("   and more accurate dCas9 distances) are not measured here -- for those, split "
             "and rerun the baseline, comparing actual peak-layer and bin-layer R^2.")

    report = "\n".join(L)
    print("\n" + report)
    if a.out:
        o = Path(a.out)
        o.mkdir(parents=True, exist_ok=True)
        (o / "bin_width.txt").write_text(report, encoding="utf-8")
        df.to_csv(o / "bin_width.csv", index=False)
        print(f"\nwritten: {o}/bin_width.txt  {o}/bin_width.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
