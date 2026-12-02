#!/usr/bin/env python
"""
diagnose_labels.py -- where the label noise comes from, and how large d_max should be
--------------------------------------------------------------------------
Reads the already-built token tables only, runs in minutes, needs no rebuild and no torch.

Three numbers in the M1 report have to be explained first:
  1. the noise ceiling is only 0.069 (93% of the label variance is measurement noise)
  2. gbt reports 0.547, but only 0.050 remains once the GFP baseline signal is removed
  3. after --ablate dcas9 the R^2 does not move at all, and every stratum is flat

This script answers:
  [1] noise stratified by GFP signal strength -- whether low-signal peaks are the main
      noise source (if so, min_signal / pseudocount is the first knob to touch)
  [2] noise stratified by distance -- whether near labels are cleaner than far ones
      (decides whether a stratified R^2 may be compared with the overall noise ceiling)
  [3] noise stratified by mark -- which marks have unreliable peak calling
  [4] sample count by distance -- how large d_max can be before >50kb drowns everything
  [5] the correlation between log_gfp and the label -- measuring that 0.497 spurious correlation directly

Usage:
    python diagnose_labels.py --tokens outputs_v4/tokens_m1 \
        --out outputs_v4/diag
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

from epiforge4.strata import distance_strata, strata_names


def ceiling(y: np.ndarray, y1: np.ndarray, y2: np.ndarray) -> dict:
    """R2_max = 1 - Var(y1-y2)/4 / Var(y). See metrics.noise_ceiling."""
    d = y1 - y2
    var_y = float(np.var(y))
    if var_y <= 0 or len(d) < 2:
        return dict(n=len(y), r2_max=np.nan, var_y=var_y, noise_var=np.nan,
                    snr=np.nan, r2_max_log=np.nan, var_y_log=np.nan)
    nv = float(np.var(d)) / 4.0
    y_log = 0.5 * (np.asarray(y1, float) + np.asarray(y2, float))
    var_log = float(np.var(y_log))
    return dict(n=int(len(y)), r2_max=float(1.0 - nv / var_y), var_y=var_y,
                noise_var=nv, snr=float((var_y - nv) / nv) if nv > 0 else np.inf,
                r2_max_log=float(1.0 - nv / var_log) if var_log > 0 else np.nan,
                var_y_log=var_log)


def load(tokens: Path, chroms: Sequence[str], feat: List[str]) -> dict:
    """Read only the arrays needed, instead of pulling the whole X into memory."""
    i_gfp = feat.index("log_gfp")
    Y, Y1, Y2, M, D, G = [], [], [], [], [], []
    for c in chroms:
        p = tokens / f"tokens_{c}.npz"
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=False)
        if len(z["peak_Y"]) == 0:
            continue
        Y.append(z["peak_Y"]); Y1.append(z["peak_Y1"]); Y2.append(z["peak_Y2"])
        M.append(z["peak_mark_id"])
        D.append(np.abs(z["peak_d_dcas9"]))
        G.append(z["peak_X"][:, i_gfp])
    if not Y:
        raise SystemExit("no data read")
    return dict(Y=np.concatenate(Y), Y1=np.concatenate(Y1),
                Y2=np.concatenate(Y2), mark=np.concatenate(M),
                dist=np.concatenate(D), log_gfp=np.concatenate(G))


def main():
    ap = argparse.ArgumentParser(description="diagnose the sources of label noise")
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--chroms", default=None,
                    help="defaults to the test chromosomes in split (the same samples as the baseline report)")
    a = ap.parse_args()

    tokens = Path(a.tokens)
    meta = json.load(open(tokens / "meta.json", encoding="utf-8"))
    feat = meta["peak_features"]
    marks = meta["marks"]
    beps = meta["beps"]
    edges = meta["strata_edges"]
    pc = meta["pseudocount"]
    built = sorted({p.stem.replace("tokens_", "")
                    for p in tokens.glob("tokens_*.npz")},
                   key=lambda c: (len(c), c))
    chroms = ([c.strip() for c in a.chroms.split(",")] if a.chroms
              else [c for c in meta["split"]["test_chroms"] if c in built])
    chroms = [c for c in chroms if c in built]
    if not chroms:
        chroms = built
    print(f"chromosomes used: {chroms}")

    D = load(tokens, chroms, feat)
    n_peak, n_bep = D["Y"].shape
    # flatten to (peak x BEP) samples, the same convention as the baseline report
    y = D["Y"].ravel()
    y1 = D["Y1"].ravel()
    y2 = D["Y2"].ravel()
    mark = np.repeat(D["mark"], n_bep)
    dist = np.repeat(D["dist"], n_bep)
    lg = np.repeat(D["log_gfp"], n_bep)
    # log_gfp = log2(GFP + pc) -> invert to the absolute GFP signal
    gfp = np.maximum(np.power(2.0, lg) - pc, 0.0)

    L = []
    L.append("label noise diagnosis")
    L.append(f"chromosomes {chroms}   peak tokens {n_peak:,}   "
             f"samples (peak x BEP) {len(y):,}")
    ov = ceiling(y, y1, y2)
    L.append(f"\noverall: R^2 ceiling {ov['r2_max']:.3f}   "
             f"Var(label) {ov['var_y']:.4f}   noise variance {ov['noise_var']:.4f}   "
             f"SNR {ov['snr']:.3f}")
    L.append("SNR = (signal variance)/(noise variance). Below 1 means more noise than signal.")
    # >>> patch:note
    if ov.get("var_y_log"):
        L.append(f"self-consistent convention: R^2 ceiling {ov['r2_max_log']:.3f}   "
                 f"Var((y1+y2)/2) {ov['var_y_log']:.4f}   "
                 f"variance ratio {ov['var_y'] / ov['var_y_log']:.3f}")
        L.append("  The ceiling formula wants y=(y1+y2)/2, but y averages in linear space first, then logs.")
        L.append("  Simulation confirmed the direction: linear averaging raises the denominator, so the first ceiling is optimistic,")
        L.append("  and the self-consistent one is more conservative. A model R^2 above the ceiling cannot be excused by the convention.")
        L.append("  A variance ratio >1.1 means low-count instability dominates; treat it as an order of magnitude only.")
    # <<< patch:note

    def block(title: str, groups, note: str = ""):
        L.append("\n" + "=" * 76)
        L.append(title)
        L.append("=" * 76)
        if note:
            L.append(note)
        L.append(f"  {'group':<22s} {'samples':>12s} {'R2 ceil':>8s} "
                 f"{'Var(label)':>11s} {'noise var':>10s} {'SNR':>8s}")
        for name, sel in groups:
            if sel.sum() < 100:
                continue
            c = ceiling(y[sel], y1[sel], y2[sel])
            L.append(f"  {name:<22s} {c['n']:12,} {c['r2_max']:8.3f} "
                     f"{c['var_y']:11.4f} {c['noise_var']:10.4f} "
                     f"{c['snr']:8.3f}")

    # -- [1] by GFP signal strength -------------------------------------------
    qs = [0, 10, 25, 50, 75, 90, 95, 99, 100]
    cuts = np.percentile(gfp, qs)
    groups = []
    for i in range(len(qs) - 1):
        lo, hi = cuts[i], cuts[i + 1]
        sel = (gfp >= lo) & (gfp < hi) if i < len(qs) - 2 else (gfp >= lo)
        groups.append((f"{qs[i]}-{qs[i+1]}% ({lo:.2f}-{hi:.2f})", sel))
    block("[1] noise vs GFP baseline signal strength",
          groups,
          f"  pseudocount = {pc}. The low-signal group's R^2 ceiling is negative, meaning those\n"
          f"  peaks have no reproducible signal of their own -- it is **not** the pseudocount drowning it.\n"
          f"  (pc is in fact doing variance stabilisation: it flattens the unreliable ratios of\n"
          f"   low-count peaks. Both measurement and simulation show a smaller pc makes the\n"
          f"   noise ceiling worse, so leave it alone. See the sweep in tune_label_params.py.)\n"
          f"  This section is for setting the filter threshold: use peak_calling.keep_top_frac\n"
          f"  to drop low-signal peaks by each mark's own signalValue quantile.")

    # -- [2] by distance ------------------------------------------------------
    st = distance_strata(dist, edges)
    names = strata_names(edges)
    block("[2] noise vs distance to the nearest dCas9 site",
          [(nm, st == i) for i, nm in enumerate(names)],
          "  If the near R^2 ceiling is clearly higher, a stratified R^2 must not be compared with\n"
          "  the overall ceiling but with that stratum's own. This is the key to whether peak-layer 0.264 is credible.")

    # -- [3] by mark ----------------------------------------------------------
    rows = []
    for mi, nm in enumerate(marks):
        sel = mark == mi
        if sel.sum() < 100:
            continue
        c = ceiling(y[sel], y1[sel], y2[sel])
        rows.append((nm, c, int(sel.sum() / n_bep)))
    rows.sort(key=lambda r: r[1]["r2_max"])
    L.append("\n" + "=" * 76)
    L.append("[3] noise vs mark (ascending R^2 ceiling -- the top rows are the least reliable)")
    L.append("=" * 76)
    L.append(f"  {'mark':<20s} {'peaks':>10s} {'R2 ceil':>8s} "
             f"{'Var(label)':>11s} {'SNR':>8s}")
    for nm, c, npk in rows:
        L.append(f"  {nm:<20s} {npk:10,} {c['r2_max']:8.3f} "
                 f"{c['var_y']:11.4f} {c['snr']:8.3f}")
    L.append("  A mark with very many peaks and a very low R^2 ceiling usually means MACS2 broad "
             "called background as peaks.")

    # -- [4] sample distribution ----------------------------------------------
    L.append("\n" + "=" * 76)
    L.append("[4] sample count by distance -- how large d_max should be")
    L.append("=" * 76)
    tot = len(y)
    cum = 0
    L.append(f"  {'stratum':<12s} {'samples':>12s} {'share':>8s} {'cumulative':>10s}")
    for i, nm in enumerate(names):
        k = int((st == i).sum())
        cum += k
        L.append(f"  {nm:<12s} {k:12,} {100*k/tot:7.1f}% {100*cum/tot:9.1f}%")
    far = int((st == len(names) - 1).sum())
    frac_far = 100 * far / tot
    if frac_far > 50:
        L.append(f"\n  >50kb is {frac_far:.1f}% -- the overall R^2 is essentially this layer's "
                 f"number, and it carries almost no recruitment information.")
        L.append("  In that case the 'overall R^2' should not support any conclusion.")
    elif frac_far > 10:
        L.append(f"\n  >50kb is {frac_far:.1f}%, which dilutes the overall R^2 noticeably.")
    else:
        L.append(f"\n  >50kb is only {frac_far:.1f}%, so the overall R^2 is not drowned by "
                 f"distant samples.")
    L.append(f"  current d_max = {meta['d_max_bp']:,.0f} bp.")
    L.append("  Suggestion: set d_max to the range where signal actually exists (see [2] and the "
             "baseline report's stratified R^2),")
    L.append("  which cuts the token count sharply, trains much faster, and stops the overall "
             "metric being diluted by uninformative samples.")

    # -- [5] log_gfp's spurious correlation -----------------------------------
    L.append("\n" + "=" * 76)
    L.append("[5] the spurious correlation between log_gfp and the label -- where that 0.497 R^2 comes from")
    L.append("=" * 76)
    r_all = float(np.corrcoef(lg, y)[0, 1])
    L.append(f"  corr(log_gfp, label) overall = {r_all:+.3f}   "
             f"(r^2 = {r_all**2:.3f})")
    L.append("  The label is log2((BEP+pc)/(GFP+pc)) while log_gfp = log2(GFP+pc),")
    L.append("  sharing a denominator: the higher GFP is, the smaller the log2FC of the same absolute change.")
    L.append("  That correlation has nothing to do with where dCas9 is, so the R^2 a model gets")
    L.append("  from it is equally high in every stratum -- exactly what the M1 report showed.")
    L.append(f"\n  {'stratum':<12s} {'corr(log_gfp, label)':>22s} {'r^2':>8s}")
    for i, nm in enumerate(names):
        sel = st == i
        if sel.sum() < 100:
            continue
        r = float(np.corrcoef(lg[sel], y[sel])[0, 1])
        L.append(f"  {nm:<12s} {r:>22.3f} {r**2:>8.3f}")
    L.append("\n  Similar r^2 in every layer = spurious; high only near = a real effect.")

    # -- [6] peak-calling leak check ------------------------------------------
    L.append("\n" + "=" * 76)
    L.append("[6] peak-calling leak check")
    L.append("=" * 76)
    L.append("  Only relevant when the broadPeaks were called on 'GFP + all BEPs merged'.")
    L.append("  The consequence of a merged call: a peak may exist only because it has signal")
    L.append("  in **some** BEP (a BEP-induced de novo peak). Such a peak has near-zero GFP")
    L.append("  signal, so log2((BEP+pc)/(GFP+pc)) is a large positive number -- and that large")
    L.append("  FC is precisely why it was called. The model learns 'low GFP signal -> large FC',")
    L.append("  information available only once the outcome is known.")
    L.append("")
    # each peak's maximum |FC| over the 9 BEPs, and which BEP it occurs in
    Y2d = D["Y"]
    absY = np.abs(Y2d)
    max_abs = absY.max(axis=1)
    arg_max = absY.argmax(axis=1)
    gfp_pk = np.maximum(np.power(2.0, D["log_gfp"]) - pc, 0.0)
    qs6 = [0, 10, 25, 50, 75, 90, 100]
    cuts6 = np.percentile(gfp_pk, qs6)
    L.append(f"  {'GFP signal quantile':<26s} {'peaks':>9s} {'median max|FC|':>13s} "
             f"{'max|FC|>1':>14s} {'argmax entropy':>10s}")
    n_bep_eff = Y2d.shape[1]
    max_ent = np.log(n_bep_eff) if n_bep_eff > 1 else 1.0
    for i in range(len(qs6) - 1):
        lo_, hi_ = cuts6[i], cuts6[i + 1]
        sel = ((gfp_pk >= lo_) & (gfp_pk < hi_)) if i < len(qs6) - 2 \
            else (gfp_pk >= lo_)
        if sel.sum() < 50:
            continue
        cnt = np.bincount(arg_max[sel], minlength=n_bep_eff).astype(float)
        pr = cnt / cnt.sum()
        ent = float(-(pr[pr > 0] * np.log(pr[pr > 0])).sum()) / max_ent
        label = f"{qs6[i]}-{qs6[i+1]}% ({lo_:.2f}-{hi_:.2f})"
        L.append(f"  {label:<26s} {int(sel.sum()):9,} "
                 f"{float(np.median(max_abs[sel])):13.3f} "
                 f"{100*float((max_abs[sel] > 1).mean()):13.1f}% "
                 f"{ent:10.3f}")
    r_leak = float(np.corrcoef(D["log_gfp"], max_abs)[0, 1])
    L.append(f"\n  corr(log_gfp, max|FC|) = {r_leak:+.3f}")
    L.append("")
    L.append("  How to read this:")
    L.append("   * a clearly larger median max|FC| in the low-GFP group = traces of a merged call.")
    L.append("     With peaks called on GFP alone, a low-signal peak is simply a weak peak,")
    L.append("     and its FC should not be systematically larger.")
    L.append("   * argmax entropy (normalised to 0-1): near 1 means the largest change is spread")
    L.append("     evenly over the 9 BEPs -- more like a pseudocount artefact than a real de novo")
    L.append("     peak (a real one should concentrate in the one or two BEPs that induced it).")
    L.append("   * the more negative corr(log_gfp, max|FC|), the stronger the leak.")
    L.append("")
    L.append("  The fix: data.peak_calling.gfp_keep_top_frac (or gfp_min_signal).")
    L.append("  It looks only at the actual GFP bedgraph signal, the only basis free of treatment")
    L.append("  information -- a broadPeak's signalValue and qValue are both computed from the")
    L.append("  merged BAMs, so filtering on them cannot undo the leak.")

    # -- conclusions ----------------------------------------------------------
    L.append("\n" + "=" * 76)
    L.append("what to tune next")
    L.append("=" * 76)
    L.append(" 1. See [1]: a negative R^2 ceiling in the low-signal group = those peaks have no "
             "reproducible signal. Use data.peak_calling.keep_top_frac")
    L.append("    to drop them by each mark's own quantile (not a global min_signal: MACS2's "
             "signalValue scale differs for broad")
    L.append("    domains, and one absolute threshold can cut some marks down to a few dozen "
             "peaks). Do not touch the pseudocount.")
    L.append(" 2. See [3]: for a mark with a very low R^2 ceiling, revisit its peak-calling "
             "parameters, or drop it from")
    L.append("    histone_marks for now -- training with an all-noise mark only drags the "
             "shared encoder down.")
    L.append(" 3. See [4]: set tokens.d_max_bp to the range where signal actually exists.")
    L.append(" 4. See [5]: log_gfp's spurious correlation must be handled in training, or V4 "
             "learns the same shortcut")
    L.append("    and reports a meaningless 0.5+ R^2.")

    report = "\n".join(L)
    print("\n" + report)
    if a.out:
        o = Path(a.out)
        o.mkdir(parents=True, exist_ok=True)
        (o / "label_diagnosis.txt").write_text(report, encoding="utf-8")
        print(f"\nwritten: {o}/label_diagnosis.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
