"""
metrics.py -- metrics and stratified reports (shared by baseline.py and eval_v4.py)
--------------------------------------------------------------------------
Both sides must use the same definitions, otherwise "V4 beats the baseline"
means nothing. Hence these functions are defined exactly once, here.

Aggregation convention (important):
  the baseline emits one prediction per (peak, BEP).
  the model emits one per (anchor, peak, BEP) -- the same peak appears in the
  neighbourhood of several anchors and so collects several predictions.
  To make the two comparable, eval_v4.py first averages the model's predictions
  per (peak, BEP) and then calls these functions. See aggregate_by_peak().
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .strata import distance_strata, strata_names


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    sst = float(((y - y.mean()) ** 2).sum())
    if sst <= 0:
        return float("nan")
    return 1.0 - float(((y - p) ** 2).sum()) / sst


def pearson(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.std() == 0 or p.std() == 0:
        return float("nan")
    return float(np.corrcoef(y, p)[0, 1])


def spearman(y, p) -> float:
    from scipy.stats import spearmanr
    if len(y) < 3:
        return float("nan")
    r = spearmanr(y, p).statistic
    return float(r) if np.isfinite(r) else float("nan")


def metrics(y, p) -> Dict[str, float]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return dict(n=int(len(y)), r2=r2(y, p), pearson=pearson(y, p),
                spearman=spearman(y, p),
                mae=float(np.abs(y - p).mean()) if len(y) else float("nan"),
                y_std=float(y.std()) if len(y) else float("nan"))


def noise_ceiling(y: np.ndarray, y1: np.ndarray, y2: np.ndarray) -> Dict[str, float]:
    """
    R2_max = 1 - Var(y1-y2)/4 / Var(y).

    The derivation assumes y = (y1+y2)/2, but the table's y averages in linear
    space before taking the log, so y != (y1+y2)/2. Simulation confirmed the
    direction: linear averaging inflates the denominator Var(y), hence
    r2_max > r2_max_log (0.155 vs 0.074 at depth=1). The original definition is
    therefore the optimistic one -- if the model exceeds it, go look for leakage.
    """
    y1 = np.asarray(y1, float)
    y2 = np.asarray(y2, float)
    d = y1 - y2
    y_log = 0.5 * (y1 + y2)
    var_y = float(np.var(y))
    var_log = float(np.var(y_log))
    if var_y <= 0 or len(d) < 2:
        return dict(r2_max=float("nan"), noise_var=float("nan"), var_y=var_y)
    nv = float(np.var(d)) / 4.0
    out = dict(r2_max=float(1.0 - nv / var_y), noise_var=nv, var_y=var_y,
               var_y_log=var_log,
               r2_max_log=float(1.0 - nv / var_log) if var_log > 0
               else float("nan"))
    if var_log > 0:
        out["var_ratio"] = var_y / var_log
        yc = np.asarray(y, float)
        if len(yc) == len(y_log) and yc.std() > 0 and y_log.std() > 0:
            out["corr_y_ylog"] = float(np.corrcoef(yc, y_log)[0, 1])
            out["mean_gap"] = float(np.mean(yc - y_log))
    return out


def evaluate(y, p, mark_id, dist, marks: Sequence[str],
             edges: Sequence[int], site_class=None, site_class_names=None,
             tss_bin=None, tss_bin_names=None, min_n: int = 10) -> dict:
    """
    Overall + by distance + by mark + by genomic location of the dCas9 site +

    The last two answer "does where the dCas9 site sits change the effect?":
    the same predictions, split by whether the nearest dCas9 site falls in a
    promoter / exon / intron / intergenic region. Note this splits on the
    **site's location**, which is a different thing from by_stratum's
    """
    out = dict(overall=metrics(y, p), by_stratum={}, by_mark={},
               by_site_class={}, by_tss_bin={})
    st = distance_strata(dist, edges)
    for i, nm in enumerate(strata_names(edges)):
        sel = st == i
        if sel.sum() >= min_n:
            out["by_stratum"][nm] = metrics(y[sel], p[sel])
    for mi, nm in enumerate(marks):
        sel = mark_id == mi
        if sel.sum() >= min_n:
            out["by_mark"][nm] = metrics(y[sel], p[sel])
    if site_class is not None and site_class_names:
        for i, nm in enumerate(site_class_names):
            sel = np.asarray(site_class) == i
            if sel.sum() >= min_n:
                out["by_site_class"][nm] = metrics(y[sel], p[sel])
    if tss_bin is not None and tss_bin_names:
        for i, nm in enumerate(tss_bin_names):
            sel = np.asarray(tss_bin) == i
            if sel.sum() >= min_n:
                out["by_tss_bin"][nm] = metrics(y[sel], p[sel])
    return out


def label_stats(y, group, names: Sequence[str], min_n: int = 10) -> dict:
    """
    Distribution of **the labels themselves**, with no model involved.
    Before asking "are changes larger near dCas9 sites in promoters?", look
    here -- if the labels show no difference, differences in the model's
    """
    out = {}
    g = np.asarray(group)
    y = np.asarray(y, float)
    for i, nm in enumerate(names):
        sel = g == i
        if sel.sum() < min_n:
            continue
        v = y[sel]
        out[nm] = dict(n=int(sel.sum()), mean=float(v.mean()),
                       median=float(np.median(v)), sd=float(v.std()),
                       mean_abs=float(np.abs(v).mean()),
                       q95_abs=float(np.percentile(np.abs(v), 95)),
                       frac_up=float((v > 0.2).mean()),
                       frac_down=float((v < -0.2).mean()))
    return out


def aggregate_by_peak(peak_idx: np.ndarray, pred: np.ndarray, n_peak: int):
    """
    Average the (anchor, peak) level predictions down to one per peak.
    -> (pred_per_peak (n_peak,), covered (n_peak,) bool)
    Peaks covered by no anchor are marked covered=False -- the model made no
    prediction for them, and the report must say so rather than silently
    """
    s = np.zeros(n_peak, dtype=np.float64)
    c = np.zeros(n_peak, dtype=np.int64)
    np.add.at(s, peak_idx, np.asarray(pred, dtype=np.float64))
    np.add.at(c, peak_idx, 1)
    covered = c > 0
    out = np.zeros(n_peak, dtype=np.float64)
    out[covered] = s[covered] / c[covered]
    return out, covered


def fmt_row(label: str, m: dict) -> str:
    return (f"  {label:<14s} n={m['n']:>9,}  R2={m['r2']:>7.3f}  "
            f"r={m['pearson']:>6.3f}  rho={m['spearman']:>6.3f}  "
            f"MAE={m['mae']:>6.3f}  sd(y)={m['y_std']:>6.3f}")


def fmt_label_row(label: str, s: dict) -> str:
    return (f"  {label:<14s} n={s['n']:>9,}  mean={s['mean']:>7.3f}  "
            f"median={s['median']:>7.3f}  |mean|={s['mean_abs']:>6.3f}  "
            f"sd={s['sd']:>6.3f}  up={100*s['frac_up']:>5.1f}%  "
            f"down={100*s['frac_down']:>5.1f}%")


def label_block(title: str, stats: dict) -> list:
    lines = [f"\n{title}"]
    if not stats:
        lines.append("  (too few samples)")
        return lines
    for k, s in stats.items():
        lines.append(fmt_label_row(k, s))
    return lines


def report_block(name: str, ev: dict, max_marks: int = 5) -> list:
    """The stratified report block for one model."""
    lines = [f"\n[{name}]", fmt_row("overall", ev["overall"])]
    if ev.get("by_stratum"):
        lines.append("  by distance from the token to the nearest dCas9 site:")
        for k, m in ev["by_stratum"].items():
            lines.append(fmt_row("  " + k, m))
    if ev.get("by_site_class"):
        lines.append("  by where that dCas9 site falls:")
        for k, m in ev["by_site_class"].items():
            lines.append(fmt_row("  " + k, m))
    if ev.get("by_tss_bin"):
        lines.append("  by signed distance from the dCas9 site to the nearest TSS"
                     " (negative = upstream, relative to the gene):")
        for k, m in ev["by_tss_bin"].items():
            lines.append(fmt_row("  " + k, m))
    if ev.get("by_mark"):
        lines.append(f"  by mark (ascending R2, worst and best {max_marks}):")
        bm = sorted(ev["by_mark"].items(),
                    key=lambda kv: (kv[1]["r2"] if np.isfinite(kv[1]["r2"]) else -9))
        if len(bm) <= 2 * max_marks:
            # list them all rather than head+tail -- otherwise a mark gets printed twice when there are few
            for k, m in bm:
                lines.append(fmt_row("  " + k, m))
        else:
            for k, m in bm[:max_marks]:
                lines.append(fmt_row("  " + k, m))
            lines.append(f"    ... ({len(bm) - 2 * max_marks} in the middle omitted)")
            for k, m in bm[-max_marks:]:
                lines.append(fmt_row("  " + k, m))
    return lines
