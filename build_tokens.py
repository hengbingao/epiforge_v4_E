#!/usr/bin/env python
"""
build_tokens.py -- build V4's token tables
--------------------------------------------------------------------------
Usage (M1: start with two chromosomes, to check counts and the baseline):

    python build_tokens.py --config configs/config_v4.yaml \
        --chroms chr8,chr18,chr9 --out outputs_v4/tokens_m1

Full run (in batches of a few chromosomes, so the rasters do not blow up memory):

    python build_tokens.py --config configs/config_v4.yaml \
        --chroms chr1,chr2 --out outputs_v4/tokens_full
    ... (the remaining chromosomes are appended to the same --out directory)

Notes:
 * the 522 bedgraphs are re-read once per batch (bedgraphs have no index, so a single
   chromosome cannot be read on its own), so fewer batches means less total I/O; but the
   resident memory of a batch grows linearly with chromosome length.
   Rough estimate: one chromosome's raster per file ~ length/50*8 bytes, so
   chr8 (145 Mb) ~ 23 MB/file, 52 resident + 52 in flight ~ 2.4 GB.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import List, Sequence

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from epiforge4 import peakfiles
from epiforge4.raster import autosomes, load_chrom_sizes
from epiforge4.tokens import (TokenBuilder, all_bedgraph_paths, bedgraph_path,
                              mark_list, root_path, rna_path, treat_beps)


def _mark_token(name: str) -> str:
    """Normalise a mark name to lowercase alphanumerics, for name matching."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _suggest(want: str, have: Sequence[str]) -> List[str]:
    """Pick the files that might be `want` out of the names that exist (clues about naming mismatches)."""
    w = _mark_token(want)
    out = []
    for h in have:
        hb = _mark_token(Path(h).stem)
        if w and (w in hb or hb in w):
            out.append(h)
            continue
        # H3K4me3 <-> H3K4Me3 <-> H3-K4-me3 are already handled by _mark_token;
        # now check whether the stem before the me/ac suffix matches
        if w[:6] and w[:6] == hb[:6]:
            out.append(h)
    return out[:4]


def diagnose_path(p) -> str:
    """
    When a path does not exist, find out which level actually broke.
    With genome / HEK293T mounted in by symlink, a broken link is the most common failure:
    every file then reports "missing", but what needs fixing is one link further up.
    Walk down from the root and return the first level that is broken.
    """
    pp = Path(p)
    if pp.exists():
        return ""
    chain = list(pp.parents)[::-1] + [pp]
    for a in chain:
        if a.is_symlink() and not a.exists():
            try:
                tgt = os.readlink(a)
            except OSError:
                tgt = "?"
            return f"** broken symlink: {a} -> {tgt} (target does not exist)"
        if not a.exists():
            return f"this level does not exist: {a}"
    return ""


def link_note(p) -> str:
    """When the path exists, say where it (or one of its parents) points, if it is a
    symlink -- so a correct mount can be confirmed at a glance."""
    pp = Path(p)
    chain = list(pp.parents)[::-1] + [pp]
    for a in chain:
        if a.is_symlink():
            try:
                return f"  ({a.name} is a symlink -> {os.readlink(a)})"
            except OSError:
                return f"  ({a.name} is a symlink)"
    return ""


def check_inputs(cfg: dict, verbose: bool = True) -> int:
    """
    Check the input files and return the number of blocking problems.
    Beyond reporting what is missing, it also:
      * scans the names that **actually exist** in each directory and suggests candidate
        files for unmatched marks -- naming mismatches across the 25 marks are the most
        common problem, and a bare "missing" report cannot be acted on
    """
    root = Path(cfg["data"]["source_cell"]["root"])
    marks = mark_list(cfg)
    reps = cfg["data"]["layout"]["replicates"]
    beps = [x["name"] for x in cfg["beps"]]
    atac = cfg.get("atac_name", "ATAC")
    blocking = 0

    print("=" * 78)
    print(f"data root: {root}")
    print(f"   exists: {root.is_dir()}{link_note(root)}")
    if not root.is_dir():
        d = diagnose_path(root)
        if d:
            print(f"   {d}")
        print("   root unusable -- fix data.source_cell.root in the config, "
              "or repair the symlink")
        return 1
    print("=" * 78)

    # -- 1. BEP directories ---------------------------------------------------
    have_dirs = sorted(p.name for p in root.iterdir() if p.is_dir())
    missing_bep = [b for b in beps if b not in have_dirs]
    extra_dirs = [d for d in have_dirs
                  if d not in beps and d not in
                  ("rna", "dcas9", "chromhmm",
                   cfg["data"]["peak_calling"].get("dir", "marker_peakcalling"))]
    print(f"\n[1] BEP directories: the config asks for {len(beps)}, found "
          f"{len(beps) - len(missing_bep)}")
    if missing_bep:
        print("    missing: " + ", ".join(missing_bep))
        blocking += len(missing_bep)
    if extra_dirs:
        print("    also present (unused by the config): " + ", ".join(extra_dirs))

    # -- 2. bedgraphs per BEP -------------------------------------------------
    print(f"\n[2] bedgraphs: each BEP needs {len(marks)} marks x "
          f"{len(reps)} replicates = {len(marks) * len(reps)}")
    n_bg_missing = 0
    first_report = True
    for b in beps:
        if b in missing_bep:
            continue
        miss_marks = []
        for m in marks:
            for r in reps:
                if not os.path.exists(bedgraph_path(cfg, b, m, r)):
                    miss_marks.append((m, r))
        n_bg_missing += len(miss_marks)
        if not miss_marks:
            continue
        print(f"    {b}: {len(miss_marks)} missing")
        if first_report:
            # diagnose only the first problematic BEP in detail, or the output explodes
            hist_dir = root / b / "histone"
            atac_dir = root / b / "atac"
            have = ([p.name for p in hist_dir.iterdir()] if hist_dir.is_dir()
                    else [])
            have += ([p.name for p in atac_dir.iterdir()] if atac_dir.is_dir()
                     else [])
            if not have:
                print(f"       no files in {hist_dir} or {atac_dir}"
                      f" (directories exist: {hist_dir.is_dir()} / {atac_dir.is_dir()})")
            else:
                print(f"       this directory actually holds {len(have)} files. "
                      f"Marks the config asks for but could not find may correspond to:")
                shown = set()
                for m, r in miss_marks:
                    if m in shown:
                        continue
                    shown.add(m)
                    s = _suggest(m, have)
                    if s:
                        print(f"         {m:20s} <- maybe {', '.join(s)}")
                    else:
                        print(f"         {m:20s} <- nothing similar in the directory")
                    if len(shown) >= 8:
                        print(f"         ... and "
                              f"{len({m for m, _ in miss_marks}) - 8} more marks")
                        break
                print("       if the naming differs, edit histone_marks in the config, "
                      "or adjust the template under data.layout.histone")
            first_report = False
    if n_bg_missing:
        print(f"    {n_bg_missing} bedgraphs missing in total")
        print("    note: a missing file is treated as zero signal, without an error -- "
              "but that mark's log2FC is then entirely fake")
        blocking += n_bg_missing
    else:
        print(f"    all {len(beps) * len(marks) * len(reps)} present")

    # -- 3. GFP broadPeaks (a hard dependency of V4) --------------------------
    pc = cfg["data"]["peak_calling"]
    peak_dir = root / pc.get("dir", "marker_peakcalling")
    print(f"\n[3] GFP broadPeaks: {peak_dir}")
    print(f"    directory exists: {peak_dir.is_dir()}"
          + (link_note(peak_dir) if peak_dir.is_dir() else ""))
    if not peak_dir.is_dir():
        diag = diagnose_path(peak_dir)
        if diag:
            print(f"    {diag}")
        print("    ** hard dependency of V4 **: every peak token comes from a GFP "
              "broadPeak,")
        print(f"       without which the token table cannot be built. {len(marks)} files needed"
              f" ({len(marks)-1} histone marks + {atac}),")
        print(f"       MACS2 broad's 9 columns, with the mark name and one of "
              f"{pc.get('control_tokens')} both present in the filename.")
        blocking += 1
    else:
        files = peakfiles.resolve(str(root), pc, marks)
        no_peak = [m for m in marks if not files[m]]
        have = [p.name for p in peak_dir.iterdir()
                if p.name.lower().endswith(pc.get("suffix", ".broadPeak").lower())]
        print(f"    {len(marks) - len(no_peak)}/{len(marks)} marks matched a file"
              f" ({len(have)} {pc.get('suffix')} files in the directory)")
        if no_peak:
            print("    unmatched marks may correspond to:")
            for m in no_peak[:10]:
                s = _suggest(m, have)
                print(f"      {m:20s} <- " +
                      (", ".join(s) if s else "nothing similar in the directory"))
            if len(no_peak) > 10:
                print(f"      ... and {len(no_peak) - 10} more")
            print("    matching rule: the filename must contain the mark name (whole token)"
                  f" and one of {pc.get('control_tokens')}.")
            # Enough files but almost nothing matching -- usually the control token, not
            # the mark names. Call that out separately, or one starts editing mark names one by one.
            toks = pc.get("control_tokens") or []
            n_with_tok = sum(1 for h in have
                             if any(t.lower() in h.lower() for t in toks))
            if len(have) >= len(marks) * 0.8 and n_with_tok < len(have) * 0.5:
                print()
                print(f"    ** {len(have)} files in the directory, but only {n_with_tok}"
                      f" contain {toks} -- the problem is most likely the control token, not the mark names.")
                print("       check how your control samples are spelled in the filenames"
                      " (ctrl / control / WT / dCas9only ...),")
                print("       then edit data.peak_calling.control_tokens in the config, e.g.")
                print('         control_tokens: ["GFP", "BEP073", "ctrl"]')
                print("       the point of this token is to guarantee that a BEP-treated "
                      "sample's peaks are never used as baseline peaks,")
                print("       so do not simply leave it empty -- that would accept any file.")
            print("    aliases go in data.peak_calling.aliases in the config, e.g.")
            print("      aliases: {Pol_II_Ser2P: [\"PolII_Ser2P\", "
                  "\"PolIIS2\"]}")
            blocking += len(no_peak)

    # -- 4. dCas9 / ChromHMM / RNA -------------------------------------------
    print("\n[4] other required files")
    for label, key in (("dCas9 ChIP", "dcas9_chip"),
                       ("dCas9 Input", "dcas9_input"),
                       ("dCas9 peaks", "dcas9_peaks"),
                       ("ChromHMM", "chromhmm")):
        p = root_path(cfg, key)
        ok = os.path.exists(p)
        print(f"    {'OK  ' if ok else 'MISS'} {label:14s} {p}"
              + (link_note(p) if ok else ""))
        if not ok:
            blocking += 1
            diag = diagnose_path(p)
            if diag:
                print(f"         {diag}")
            d = Path(p).parent
            if d.is_dir():
                print(f"         the directory actually holds:"
                      + ", ".join(sorted(x.name for x in d.iterdir())[:8]))
    rna_missing = [(b, r) for b in beps for r in reps
                   if not os.path.exists(rna_path(cfg, b, r))]
    print(f"    RNA: {len(beps) * len(reps) - len(rna_missing)}/"
          f"{len(beps) * len(reps)} TSVs present")
    if rna_missing:
        for b, r in rna_missing[:8]:
            print(f"         missing {Path(rna_path(cfg, b, r)).name}")
        if len(rna_missing) > 8:
            print(f"         ... and {len(rna_missing) - 8} more")
        d = root / "rna"
        if d.is_dir():
            have = sorted(x.name for x in d.iterdir())
            print(f"         {len(have)} files in rna/, e.g.:"
                  + ", ".join(have[:4]))
            # if only one replicate is missing it is usually naming or unsequenced -- hint at it
            for b, r in rna_missing[:3]:
                s = _suggest(b, have)
                if s:
                    print(f"         {b} rep{r} <- maybe {', '.join(s)}")
        blocking += len(rna_missing)

    # -- 5. genome files ------------------------------------------------------
    print("\n[5] genome files (outside the data root)")
    need = {"chrom_sizes": "required", "annotation_gtf": "required (all site positioning depends on it)",
            "blacklist": "recommended", "cpg_bed": "optional"}
    g = cfg["data"]["genome"]
    for k, why in need.items():
        p = g.get(k)
        if not p:
            print(f"    -   {k:16s} not set in the config ({why})")
            if why.startswith("required"):
                blocking += 1
            continue
        ok = os.path.exists(p)
        print(f"    {'OK  ' if ok else 'MISS'} {k:16s} {p}   [{why}]"
              + (link_note(p) if ok else ""))
        if not ok:
            diag = diagnose_path(p)
            if diag:
                print(f"         {diag}")
            if why.startswith("required"):
                blocking += 1
    print("    fasta: the V4 main model does not use DNA sequence, so it is not needed")

    print("\n" + "=" * 78)
    if blocking:
        print(f"{blocking} problems. The ones marked ** are hard blockers; the rest are "
              "silently treated as zero signal.")
    else:
        print("inputs complete, ready to build tables.")
    print("=" * 78)
    return blocking


def main():
    ap = argparse.ArgumentParser(description="build EpiForge V4's token tables")
    ap.add_argument("--config", default="configs/config_v4.yaml")
    ap.add_argument("--out", default=None, help="output directory (default logging.out_dir/tokens)")
    ap.add_argument("--chroms", default=None,
                    help="comma separated; defaults to chr1-22 per the config's autosomes_only")
    ap.add_argument("--d-max", type=float, default=None,
                    help="override tokens.d_max_bp")
    # The next few override config filter parameters. They are on the command line so
    # slurm jobs are self-contained: one config can run different filter settings, written
    # at the top of the job script, without editing the config per experiment (and forgetting to revert).
    ap.add_argument("--min-qvalue", type=float, default=None,
                    help="override peak_calling.min_qvalue. Floor on broadPeak column 9"
                         " (-log10 q); 2.0 ~ FDR 1%%")
    ap.add_argument("--min-signal", type=float, default=None,
                    help="override peak_calling.min_signal (column 7)")
    ap.add_argument("--keep-top-frac", type=float, default=None,
                    help="override peak_calling.keep_top_frac")
    ap.add_argument("--gfp-keep-top-frac", type=float, default=None,
                    help="override peak_calling.gfp_keep_top_frac. Only needed when peaks"
                         " were called on merged samples")
    ap.add_argument("--pseudocount", type=float, default=None,
                    help="override raster.pseudocount. 1.0 measured best, "
                         "do not lower it")
    ap.add_argument("--workers", type=int, default=8, help="bedgraph loading threads")
    ap.add_argument("--dry-run", action="store_true",
                    help="only check the input files, do not build tables")
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    cfg = yaml.safe_load(open(a.config, encoding="utf-8", errors="ignore"))

    # Command line overrides the config. Print what was overridden -- otherwise the log
    # does not say whether a value came from the config or the command line.
    ov = []
    pc_cfg = cfg["data"]["peak_calling"]
    for key, val, where in (
            ("min_qvalue", a.min_qvalue, pc_cfg),
            ("min_signal", a.min_signal, pc_cfg),
            ("keep_top_frac", a.keep_top_frac, pc_cfg),
            ("gfp_keep_top_frac", a.gfp_keep_top_frac, pc_cfg)):
        if val is not None:
            ov.append(f"peak_calling.{key}: {where.get(key)} -> {val}")
            where[key] = val
    if a.pseudocount is not None:
        ov.append(f"raster.pseudocount: {cfg['raster'].get('pseudocount')}"
                  f" -> {a.pseudocount}")
        cfg["raster"]["pseudocount"] = a.pseudocount
    if ov:
        print("the command line overrode these config values:")
        for line in ov:
            print(f"  {line}")
        print()

    n_bad = check_inputs(cfg)
    if a.dry_run:
        return 0 if n_bad == 0 else 1
    if n_bad:
        print(f"\nwarning: {n_bad} problems; missing parts are treated as zero signal / skipped."
              f" Building anyway.\n       Run --dry-run first to see the detail.")

    sizes = load_chrom_sizes(cfg["data"]["genome"]["chrom_sizes"])
    if a.chroms:
        chroms = [c.strip() for c in a.chroms.split(",") if c.strip()]
    elif cfg["split"].get("autosomes_only", True):
        chroms = autosomes(sizes)
    else:
        chroms = sorted(sizes)
    out = a.out or os.path.join(cfg["logging"]["out_dir"], "tokens")

    logging.info(f"chromosomes to build ({len(chroms)}): {', '.join(chroms)}")
    tb = TokenBuilder(cfg, chroms, d_max=a.d_max, n_workers=a.workers)
    stats = tb.build(out)

    print(f"\n{'chrom':>8s} {'peak':>10s} {'gene':>8s} {'anchor':>9s} {'edge':>11s}")
    for s in stats:
        print(f"{s.chrom:>8s} {s.n_peak:10,} {s.n_gene:8,} "
              f"{s.n_anchor:9,} {s.n_edge:11,}")
    print(f"{'total':>8s} {sum(s.n_peak for s in stats):10,} "
          f"{sum(s.n_gene for s in stats):8,} "
          f"{sum(s.n_anchor for s in stats):9,} "
          f"{sum(s.n_edge for s in stats):11,}")
    print(f"\npeak tokens per mark (summed over this batch of chromosomes):")
    agg = {}
    for s in stats:
        for m, v in s.per_mark.items():
            agg[m] = agg.get(m, 0) + v
    for m, v in sorted(agg.items(), key=lambda kv: -kv[1]):
        print(f"  {m:20s} {v:9,}")
    print(f"\noutput: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
