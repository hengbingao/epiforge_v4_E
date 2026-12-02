"""
peakfiles.py -- locate each mark's GFP broadPeak file under marker_peakcalling/
--------------------------------------------------------------------------
Same logic as V3's data/strata.py: the mark name (or an alias) must appear in
the file name as a complete token, and the name must contain one of the
control_tokens (GFP / BEP073). That way a BEP-treated sample's peaks can never

Self-check: python -m epiforge4.peakfiles --config configs/config_v4.yaml
"""
from __future__ import annotations

import logging
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)


def find(peak_dir, name: str, suffix: str = ".broadPeak",
         control_tokens: Optional[Sequence[str]] = None,
         aliases: Optional[Sequence[str]] = None) -> List[Path]:
    peak_dir = Path(peak_dir)
    if not peak_dir.is_dir():
        return []
    pats = [re.compile(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])", re.I)
            for t in [name] + list(aliases or [])]
    out = []
    for f in sorted(peak_dir.iterdir()):
        n = f.name
        if not n.lower().endswith(suffix.lower()):
            continue
        if control_tokens and not any(t.lower() in n.lower() for t in control_tokens):
            continue
        if any(p.search(n) for p in pats):
            out.append(f)
    return out


def resolve(root, pc_cfg: dict, marks: Sequence[str]) -> Dict[str, List[Path]]:
    peak_dir = Path(root) / pc_cfg.get("dir", "marker_peakcalling")
    suffix = pc_cfg.get("suffix", ".broadPeak")
    tokens = pc_cfg.get("control_tokens", ["GFP", "BEP073"])
    aliases = pc_cfg.get("aliases", {}) or {}
    out: Dict[str, List[Path]] = {}
    seen: Dict[str, str] = {}
    for m in marks:
        fs = find(peak_dir, m, suffix, tokens, aliases.get(m))
        for f in fs:
            if f.name in seen and seen[f.name] != m:
                logger.warning(f"peak file {f.name} matches both {seen[f.name]} and {m}")
            seen[f.name] = m
        out[m] = fs
    return out


def expected_names(marks: Sequence[str], control: str = "GFP",
                   suffix: str = ".broadPeak") -> List[str]:
    """The recommended file name. Setting MACS2's -n to <mark>_<control> produces it directly."""
    return [f"{m}_{control}_peaks{suffix}" for m in marks]


if __name__ == "__main__":
    import argparse
    import yaml
    from .intervals import load_broadpeak
    ap = argparse.ArgumentParser(description="list the GFP broadPeak found for each mark")
    ap.add_argument("--config", default="configs/config_v4.yaml")
    ap.add_argument("--expected", action="store_true",
                    help="only print the recommended names and MACS2 -n values, do not scan the directory")
    ap.add_argument("--control", default="GFP",
                    help="the token standing for the control sample in a file name (default GFP)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8", errors="ignore"))
    marks = list(cfg["histone_marks"]) + [cfg.get("atac_name", "ATAC")]
    root = cfg["data"]["source_cell"]["root"]
    pc = cfg["data"]["peak_calling"]
    d = Path(root) / pc.get("dir", "marker_peakcalling")

    if a.expected:
        suffix = pc.get("suffix", ".broadPeak")
        names = expected_names(marks, a.control, suffix)
        print(f"place them in: {d}/")
        print(f"{len(names)} files ({len(marks)-1} histone marks + "
              f"{cfg.get('atac_name', 'ATAC')})\n")
        for m, n in zip(marks, names):
            print(f"  {n}")
        print(f"\nMACS2 -n values (it appends _peaks{suffix} itself):")
        for m in marks:
            print(f"  -n {m}_{a.control}")
        print("\nBatch form (MACS2 cannot read bedgraph, so this assumes BAMs):")
        print(f'  OUT={d}')
        print("  mkdir -p $OUT")
        print(f'  for M in {" ".join(marks)}; do')
        print(f'      macs2 callpeak -t <GFP BAM for $M> -c <Input BAM> \\')
        print(f'          --broad -g hs -f BAMPE -q 0.05 \\')
        print(f'          -n ${{M}}_{a.control} --outdir $OUT')
        print("  done")
        print("\nThree naming rules, all of which must hold:")
        print(f"  1. ends with {suffix}")
        print(f"  2. contains one of {pc.get('control_tokens')} (case-insensitive)")
        print("  3. the mark name appears as a **complete token** -- no letter or digit may touch it")
        print("     H3K4me3_GFP_peaks.broadPeak   ok")
        print("     H3K4me3GFP.broadPeak          no (G touches me3)")
        print("     rep1_H3K4me3_GFP.broadPeak    ok (underscores on both sides)")
        print("\nMerging the two replicates into one peak set is fine, no need to split by rep --")
        print("peaks only define where the tokens are; the signal is taken from the bedgraphs.")
        print("If you only have per-rep peak files, drop both in and the union is used.")
        sys.exit(0)
    print(f"peak directory: {d}   exists: {d.is_dir()}")
    files = resolve(root, pc, marks)
    print(f"{'mark':20s} {'files':>5s} {'peaks':>9s} {'cov Mb':>9s} {'med width':>9s}")
    missing = []
    for m in marks:
        fs = files[m]
        if not fs:
            missing.append(m)
            print(f"{m:20s} {0:4d} {'-':>9s} {'-':>9s} {'-':>7s}")
            continue
        import pandas as pd
        df = pd.concat([load_broadpeak(str(f), min_signal=pc.get("min_signal", 0.0),
                                       min_width=pc.get("min_width", 0),
                                       max_width=pc.get("max_width", 0))
                        for f in fs], ignore_index=True)
        print(f"{m:20s} {len(fs):4d} {len(df):9,} "
              f"{df['width'].sum()/1e6:9.1f} {int(df['width'].median()):7,}")
        for f in fs:
            print(f"    {f.name}")
    if missing:
        print("\nmarks with no file found: " + ", ".join(missing))
        print(f"the file name must contain the mark name and one of the control tokens "
              f"{pc.get('control_tokens')}; aliases go in peak_calling.aliases.")
