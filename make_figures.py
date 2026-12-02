#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EpiForge V4 figure driver.

    python make_figures.py                                  # defaults to the final model
    python make_figures.py --out figs_v2
    python make_figures.py --only arch,per_mark             # only some of them
    python make_figures.py --skip report

Each figure is a module under epiforge4/figures/; this file only calls them in order.
A failing figure does not stop the others, and index.html collects whatever was made.

Figure numbers are fixed so they can be matched against the paper:
  fig0   model architecture
  fig1-8 core results (performance vs distance / mark / BEP, effect heatmaps, PR-ROC ...)
  fig9   auPRC and Pearson r per mark, stratified by distance
  fig10  per-mark contribution to expression change (Shapley + marginal r)
  fig11  mark-expression coupling, split by BEP
  fig12  gene-layer performance, split by BEP
  fig13  gene-layer PR / ROC
  fig14  matched recruitment-effect matrix (measurement only, no model)
"""
from __future__ import annotations
import argparse
import os
import sys
import traceback


def build_parser():
    ap = argparse.ArgumentParser()
    g = ap.add_argument_group("inputs")
    g.add_argument("--run", default="outputs_v4/run_s2_seed0",
                   help="the single run used for fig1-8")
    g.add_argument("--stage", default="s2", choices=["s2", "s3"])
    g.add_argument("--tokens", default="outputs_v4/tokens_all")
    g.add_argument("--baseline",
                   default="outputs_v4/baseline_all/"
                           "metrics_selection_d20kb_ctr.json")
    g.add_argument("--peak-pred",
                   default="outputs_v4/run_s2_seed*/s2/test/predictions.npz",
                   help="multi-seed peak-layer predictions (fig9/10/11/14, ensembled)")
    g.add_argument("--gene-pred",
                   default="outputs_v4/run_s3_seed*/s3/test/predictions.npz",
                   help="multi-seed gene-layer predictions (fig12/13)")
    g.add_argument("--test-chroms", default="chr8,chr18")

    g = ap.add_argument_group("outputs")
    g.add_argument("--out", default=None, help="defaults to <run>/<stage>/figures")
    g.add_argument("--report-title", default="EpiForge V4 - results")
    g.add_argument("--report-txt", default="",
                   help="extra text reports for index.html, comma-separated globs")

    g = ap.add_argument_group("parameters")
    g.add_argument("--heatmap-dmax", type=int, default=20000)
    g.add_argument("--contrib-window", type=int, default=5000,
                   help="TSS window for fig10/11 (bp)")

    g = ap.add_argument_group("selection")
    g.add_argument("--only", default="", help="comma-separated figure names to run")
    g.add_argument("--skip", default="", help="comma-separated figure names to skip")
    ap.add_argument("--list", action="store_true", help="list the figure names and exit")
    return ap


def main():
    a = build_parser().parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    from epiforge4.figures import arch, core, per_mark, mark_contrib
    from epiforge4.figures import gene_bep, gene_pr, bep_mark_effect, report

    pred = os.path.join(a.run, a.stage, "test", "predictions.npz")
    out = a.out or os.path.join(a.run, a.stage, "figures")
    chroms = tuple(c for c in a.test_chroms.split(",") if c)

    # (name, callable) -- this order is the plotting order; report must be last
    JOBS = [
        ("arch", lambda: arch.make_arch_figure(out)),
        ("core", lambda: core.make_core_figures(
            pred, a.tokens, a.baseline, chroms, out, a.heatmap_dmax)),
        ("per_mark", lambda: per_mark.make_per_mark_figure(a.peak_pred, out)),
        ("mark_contrib", lambda: mark_contrib.make_mark_contrib_figures(
            a.tokens, out, a.peak_pred, W=a.contrib_window)),
        ("gene_bep", lambda: gene_bep.make_gene_bep_figure(
            a.gene_pred, a.tokens, out, chroms)),
        ("gene_pr", lambda: gene_pr.make_gene_pr_figure(a.gene_pred, out)),
        ("bep_mark_effect", lambda: bep_mark_effect.make_bep_mark_effect_figure(
            a.tokens, out, a.peak_pred)),
        ("report", lambda: report.make_report(out, a.report_title, _txt(a))),
    ]

    if a.list:
        print("available figures: " + ", ".join(n for n, _ in JOBS))
        return 0

    only = {x for x in a.only.split(",") if x}
    skip = {x for x in a.skip.split(",") if x}
    os.makedirs(out, exist_ok=True)

    ok, failed = [], []
    for name, fn in JOBS:
        if (only and name not in only) or name in skip:
            continue
        print(f"\n--- {name} ---")
        try:
            fn()
            ok.append(name)
        except Exception as e:
            failed.append((name, f"{type(e).__name__}: {e}"))
            print(f"[{name}] skipped: {type(e).__name__}: {e}")
            if os.environ.get("EF4_TRACEBACK"):
                traceback.print_exc()

    print(f"\ndone {len(ok)}/{len(ok) + len(failed)}: {', '.join(ok)}")
    if failed:
        print("failed:")
        for n, m in failed:
            print(f"  {n:<18}{m}")
        print("  for the full traceback: EF4_TRACEBACK=1 python make_figures.py ...")
    print(f"output directory: {out}")
    return 0


def _txt(a):
    import glob
    return [t for pat in a.report_txt.split(",") if pat
            for t in sorted(glob.glob(pat))]


if __name__ == "__main__":
    sys.exit(main())
