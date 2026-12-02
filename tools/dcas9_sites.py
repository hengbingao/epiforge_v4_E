#!/usr/bin/env python
"""
dcas9_sites.py -- where the dCas9 binding sites fall, and how their downstream effects differ
--------------------------------------------------------------------------
This is descriptive analysis, with **no model involved**. It asks about the data itself:

  1. where the dCas9 sites fall (promoter / UTR5 / exon / intron / UTR3 / intergenic) and
     how far from the nearest TSS (signed distance relative to gene direction)
  2. whether nearby chromatin changes differ in magnitude by site class
  3. whether the RNA change of the site's nearest gene differs by site class
  4. from the gene's side: dCas9 inside this gene's promoter / inside its body / nearby /
     far away -- whether those four groups' RNA changes differ
  5. whether any of these differences survive a statistical test (Kruskal-Wallis + pairwise Mann-Whitney)

Why this comes before reading model metrics: if the labels themselves do not differ across
site classes, then differences in stratified model metrics are only sample-size and variance effects, not biology.

Usage:
    python dcas9_sites.py --tokens outputs_v4/tokens_m1 --out outputs_v4/sites
    # restrict to a few chromosomes
    python dcas9_sites.py --tokens outputs_v4/tokens_m1 --chroms chr8,chr18
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))))   # so epiforge4 imports from tools/ too

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from epiforge4 import metrics as M

# groups seen from the gene's side
OWN_GROUPS = ["site in this gene's promoter", "site in this gene's body (not promoter)",
              "site outside this gene <10kb", "site outside this gene 10-50kb",
              "site outside this gene >50kb"]


def load(tokens_dir: str, chroms: Sequence[str]) -> dict:
    """Concatenate the needed arrays across chromosomes."""
    out: Dict[str, list] = {k: [] for k in (
        "site_class", "site_tss_bin", "site_dose", "site_gene_y",
        "site_gene_ok", "peak_site_class", "peak_site_tss_bin", "peak_Y",
        "peak_dist", "gene_Y", "gene_own", "gene_expressed", "gene_dist")}
    for c in chroms:
        p = Path(tokens_dir) / f"tokens_{c}.npz"
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=False)
        if "site_class" not in z:
            raise SystemExit(
                f"no site_* arrays in {p}. This table was built before site classification "
                f"and has to be rebuilt with the current build_tokens.py.")
        out["site_class"].append(z["site_class"])
        out["site_tss_bin"].append(z["site_tss_bin"])
        out["site_dose"].append(z["site_dose"])
        # site -> nearest gene -> that gene's RNA log2FC
        gid = z["gene_id"]
        gmap = {g: i for i, g in enumerate(gid)}
        sg = z["site_gene_id"]
        rows = np.array([gmap.get(g, -1) for g in sg], dtype=np.int64) \
            if len(sg) else np.zeros(0, dtype=np.int64)
        ok = rows >= 0
        gy = np.zeros((len(rows), z["gene_Y"].shape[1]), dtype=np.float32)
        if ok.any():
            gy[ok] = z["gene_Y"][rows[ok]]
        out["site_gene_y"].append(gy)
        out["site_gene_ok"].append(ok)

        out["peak_site_class"].append(z["peak_site_class"])
        out["peak_site_tss_bin"].append(z["peak_site_tss_bin"])
        out["peak_Y"].append(z["peak_Y"])
        out["peak_dist"].append(np.abs(z["peak_d_dcas9"]))

        out["gene_Y"].append(z["gene_Y"])
        out["gene_expressed"].append(z["gene_expressed"])
        # the last 5 columns of gene_X are site_in_own_promoter / site_in_own_body /
        # site_own_tss_log_dist / site_own_tss_side / site_targets_this_gene
        gx = z["gene_X"]
        in_prom = gx[:, -5] > 0.5
        in_body = gx[:, -4] > 0.5
        own_d = np.power(10.0, gx[:, -3]) - 1.0
        grp = np.full(len(gx), 4, dtype=np.int64)
        grp[own_d <= 50000] = 3
        grp[own_d < 10000] = 2
        grp[in_body] = 1
        grp[in_prom] = 0
        out["gene_own"].append(grp)
        out["gene_dist"].append(own_d)
    if not out["site_class"]:
        raise SystemExit("no chromosome tables were read")
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}


def kruskal(groups: List[np.ndarray]):
    from scipy.stats import kruskal as kw
    gs = [g for g in groups if len(g) >= 5]
    if len(gs) < 2:
        return None
    try:
        r = kw(*gs)
        return float(r.statistic), float(r.pvalue)
    except ValueError:
        return None


def pairwise(groups: Dict[str, np.ndarray], max_pairs: int = 10):
    """Pairwise Mann-Whitney, reporting the effect size (median difference)."""
    from scipy.stats import mannwhitneyu
    keys = [k for k, v in groups.items() if len(v) >= 10]
    rows = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = groups[keys[i]], groups[keys[j]]
            try:
                u = mannwhitneyu(a, b, alternative="two-sided")
            except ValueError:
                continue
            rows.append((keys[i], keys[j],
                         float(np.median(a) - np.median(b)),
                         float(u.pvalue)))
    rows.sort(key=lambda r: r[3])
    return rows[:max_pairs]


def main():
    ap = argparse.ArgumentParser(
        description="descriptive analysis of dCas9 site class and target-gene response")
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--chroms", default=None, help="comma separated; defaults to everything built")
    ap.add_argument("--near-bp", type=int, default=5000,
                    help="how near a peak must be for the 'nearby chromatin change'")
    a = ap.parse_args()

    meta = json.load(open(Path(a.tokens) / "meta.json"))
    built = sorted({p.stem.replace("tokens_", "")
                    for p in Path(a.tokens).glob("tokens_*.npz")},
                   key=lambda c: (len(c), c))
    chroms = ([c.strip() for c in a.chroms.split(",")] if a.chroms else built)
    chroms = [c for c in chroms if c in built]
    beps = meta["beps"]
    roles = meta.get("bep_roles", {})
    classes = meta["site_classes"]
    tss_names = meta["tss_bin_names"]
    D = load(a.tokens, chroms)

    L = []
    L.append("where the dCas9 binding sites fall, and how their downstream effects differ")
    L.append(f"chromosomes: {', '.join(chroms)}")
    L.append(f"sites: {len(D['site_class']):,}    "
             f"peak tokens: {len(D['peak_Y']):,}    "
             f"genes: {len(D['gene_Y']):,}")
    L.append("\nThis is descriptive analysis; no model is involved.")

    # -- 1. site distribution -------------------------------------------------
    L.append("\n" + "=" * 78)
    L.append("1. where the dCas9 sites fall")
    L.append("=" * 78)
    cnt = np.bincount(D["site_class"], minlength=len(classes))
    n = max(len(D["site_class"]), 1)
    L.append(f"  {'class':<14s} {'sites':>8s} {'share':>7s} {'median dose':>9s}")
    for i, c in enumerate(classes):
        sel = D["site_class"] == i
        dm = float(np.median(D["site_dose"][sel])) if sel.any() else float("nan")
        L.append(f"  {c:<14s} {int(cnt[i]):8,} {100*cnt[i]/n:6.1f}% {dm:9.2f}")
    L.append(f"\n  {'to nearest TSS (by gene direction)':<26s} {'sites':>8s} {'share':>7s}")
    nb = np.bincount(D["site_tss_bin"], minlength=len(tss_names))
    for i, c in enumerate(tss_names):
        if nb[i]:
            L.append(f"  {c:<26s} {int(nb[i]):8,} {100*nb[i]/n:6.1f}%")
    L.append("  Note: this is the sites' own distribution, reflecting the sgRNA library's design "
             "preference, not a biological conclusion.")

    # -- 2. nearby chromatin change vs site class -----------------------------
    L.append("\n" + "=" * 78)
    L.append(f"2. site class vs nearby (within {a.near_bp/1000:.0f}kb) chromatin change")
    L.append("=" * 78)
    near = D["peak_dist"] <= a.near_bp
    L.append(f"  peak tokens within {a.near_bp/1000:.0f}kb: {int(near.sum()):,}")
    for bi, bep in enumerate(beps):
        y = D["peak_Y"][near, bi]
        g = D["peak_site_class"][near]
        st = M.label_stats(y, g, classes)
        if not st:
            continue
        L.append(f"\n  [{bep} ({roles.get(bep, '?')})]")
        for k, s in st.items():
            L.append("  " + M.fmt_label_row(k, s).strip())
        kw = kruskal([y[g == i] for i in range(len(classes))])
        if kw:
            L.append(f"    Kruskal-Wallis: H={kw[0]:.1f}  p={kw[1]:.2e}")

    # -- 3. nearest gene's RNA change vs site class ---------------------------
    L.append("\n" + "=" * 78)
    L.append("3. site class vs the RNA change of its nearest gene")
    L.append("=" * 78)
    ok = D["site_gene_ok"]
    L.append(f"  sites with a nearest gene: {int(ok.sum()):,} / {len(ok):,}")
    for bi, bep in enumerate(beps):
        y = D["site_gene_y"][ok, bi]
        g = D["site_class"][ok]
        st = M.label_stats(y, g, classes, min_n=5)
        if not st:
            continue
        L.append(f"\n  [{bep} ({roles.get(bep, '?')})]")
        for k, s in st.items():
            L.append("  " + M.fmt_label_row(k, s).strip())
        kw = kruskal([y[g == i] for i in range(len(classes))])
        if kw:
            L.append(f"    Kruskal-Wallis: H={kw[0]:.1f}  p={kw[1]:.2e}")
        pw = pairwise({c: y[g == i] for i, c in enumerate(classes)}, max_pairs=3)
        for x, z, dm, pv in pw:
            L.append(f"    {x} vs {z}: median difference {dm:+.3f}  p={pv:.2e}")

    # -- 4. seen from the gene's side -----------------------------------------
    L.append("\n" + "=" * 78)
    L.append("4. from the gene's side: where dCas9 falls relative to this gene")
    L.append("=" * 78)
    L.append("  (section 3 was 'the site's nearest gene'; this is 'each gene's nearest site' -- "
             "the two are asymmetric, since one site can be the nearest for several genes)")
    expr = D["gene_expressed"].astype(bool)
    L.append(f"  expressed genes: {int(expr.sum()):,} / {len(expr):,}")
    gc = np.bincount(D["gene_own"][expr], minlength=len(OWN_GROUPS))
    for i, c in enumerate(OWN_GROUPS):
        L.append(f"  {c:<30s} {int(gc[i]):8,}")
    for bi, bep in enumerate(beps):
        y = D["gene_Y"][expr, bi]
        g = D["gene_own"][expr]
        st = M.label_stats(y, g, OWN_GROUPS, min_n=5)
        if not st:
            continue
        L.append(f"\n  [{bep} ({roles.get(bep, '?')})]")
        for k, s in st.items():
            L.append("  " + M.fmt_label_row(k, s).strip())
        kw = kruskal([y[g == i] for i in range(len(OWN_GROUPS))])
        if kw:
            L.append(f"    Kruskal-Wallis: H={kw[0]:.1f}  p={kw[1]:.2e}")
        pw = pairwise({c: y[g == i] for i, c in enumerate(OWN_GROUPS)},
                      max_pairs=3)
        for x, z, dm, pv in pw:
            L.append(f"    {x} vs {z}: median difference {dm:+.3f}  p={pv:.2e}")

    # -- 5. how to read it ----------------------------------------------------
    L.append("\n" + "=" * 78)
    L.append("how to read this report")
    L.append("=" * 78)
    L.append(" * Section 1 is the sgRNA library's design preference, not a conclusion. If 90% of "
             "sites are at promoters, 'promoter sites have stronger effects' has no control group.")
    L.append(" * The p values in sections 3 and 4 become significant easily with large samples. "
             "The median difference (effect size) matters more than the p value.")
    L.append(" * The groups' site doses may differ to begin with (last column of section 1). "
             "If promoter sites are systematically higher-dose, the effect difference may come "
             "from dose rather than class -- separating them needs a dose-matched subset or a "
             "model that controls dose (which is what baseline.py --ablate site_location does).")
    L.append(" * Every comparison here is observational. Site class and chromatin background "
             "covary (a promoter already carries H3K4me3), so 'the effect of the class' and "
             "'the effect of the chromatin state at that class' cannot be separated in this data.")

    report = "\n".join(L)
    print(report)
    out = Path(a.out or (Path(a.tokens).parent / "sites"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "dcas9_sites.txt").write_text(report, encoding="utf-8")
    print(f"\nwritten: {out}/dcas9_sites.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
