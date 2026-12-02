#!/usr/bin/env python
"""
export_track.py -- export log2FC as a bedgraph for viewing in IGV
--------------------------------------------------------------------------
What is exported is a **sparse track over peak positions**: one value per GFP peak, nothing outside peaks.
This is not a continuous genome-wide track -- V4's modelling unit is the peak, and where
there is no peak the model has no output. See "can it predict a genome-wide track" in the README.

Two sources:
  observed  the real log2((BEP+pc)/(GFP+pc)). No torch needed; exportable once tables are built.
            Export this and look at it in IGV first -- more informative than any metric.
  model     the model's prediction. Needs torch and a checkpoint.
            One peak is predicted from several anchors, averaged per peak here
            (the same convention as eval_v4.py).

Usage:
    # observed, H3K27ac's change under ZIM3
    python export_track.py --tokens outputs_v4/tokens_m1 --out tracks \
        --marks H3K27ac --beps BEP100_ZIM3

    # observed for every mark and BEP (26 x 9 = 234 files, use with care)
    python export_track.py --tokens outputs_v4/tokens_m1 --out tracks --all

    # model predictions, side by side with the observed values
    python export_track.py --tokens outputs_v4/tokens_m1 --out tracks \
        --source model --ckpt outputs_v4/run_m2/s3/best.pt \
        --marks H3K27ac --beps BEP100_ZIM3

Convert to bigwig (faster in IGV, needs the UCSC tools):
    bedGraphToBigWig track.bedgraph hg38.chrom.sizes track.bw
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


def dedup_intervals(starts: np.ndarray, ends: np.ndarray, vals: np.ndarray):
    """
    bedgraph does not allow overlapping intervals. One mark's broadPeaks usually do not
    overlap, but if marker_peakcalling/ holds several files (one per replicate, say), their
    union can. Overlapping intervals are merged here, averaging their values.
    """
    if len(starts) == 0:
        return starts, ends, vals
    order = np.argsort(starts, kind="stable")
    s, e, v = starts[order], ends[order], vals[order]
    out_s, out_e, out_v = [], [], []
    cs, ce, acc, n = s[0], e[0], float(v[0]), 1
    n_overlap = 0
    for i in range(1, len(s)):
        if s[i] < ce:                      # overlaps the current segment
            ce = max(ce, e[i])
            acc += float(v[i])
            n += 1
            n_overlap += 1
        else:
            out_s.append(cs); out_e.append(ce); out_v.append(acc / n)
            cs, ce, acc, n = s[i], e[i], float(v[i]), 1
    out_s.append(cs); out_e.append(ce); out_v.append(acc / n)
    return (np.asarray(out_s, dtype=np.int64),
            np.asarray(out_e, dtype=np.int64),
            np.asarray(out_v, dtype=np.float64), n_overlap)


def write_bedgraph(path: Path, rows: List[tuple], track_name: str,
                   description: str):
    """rows = [(chrom, start, end, value)], already grouped by chrom and sorted by start within a group."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f'track type=bedGraph name="{track_name}" '
                f'description="{description}" visibility=full '
                f'color=200,30,30 altColor=30,30,200 viewLimits=-2:2 '
                f'autoScale=off\n')
        for c, s, e, v in rows:
            f.write(f"{c}\t{s}\t{e}\t{v:.4f}\n")


def collect_observed(tokens_dir: Path, chroms: Sequence[str], mark_i: int,
                     bep_i: int):
    rows, n_ov = [], 0
    for c in chroms:
        p = tokens_dir / f"tokens_{c}.npz"
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=False)
        sel = z["peak_mark_id"] == mark_i
        if not sel.any():
            continue
        s, e, v, k = dedup_intervals(z["peak_start"][sel], z["peak_end"][sel],
                                     z["peak_Y"][sel, bep_i])
        n_ov += k
        rows += [(c, int(a), int(b), float(x)) for a, b, x in zip(s, e, v)]
    return rows, n_ov


def collect_model(tokens_dir: Path, chroms: Sequence[str], ckpt: str,
                  cfg: dict, meta: dict, device: Optional[str],
                  batch_size: int, workers: int):
    """Run the model and aggregate predictions per peak. -> {chrom: (n_peak, n_bep) predictions, covered}"""
    import torch
    from torch.utils.data import DataLoader

    from epiforge4.dataset_v4 import AnchorDataset
    from epiforge4.model_v4 import EpiForgeV4
    from train_v4 import ROLE_IDX, TorchAnchors, make_collate, recruit_mask

    tc = cfg.get("train_v4", {})
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    marks, beps = meta["marks"], meta["beps"]
    ds = AnchorDataset(str(tokens_dir), chroms,
                       max_tokens=tc.get("max_tokens", 520))
    ld = DataLoader(TorchAnchors(ds), batch_size=batch_size, shuffle=False,
                    num_workers=workers, collate_fn=make_collate())
    roles = torch.tensor([ROLE_IDX.get(meta["bep_roles"][b], 0) for b in beps],
                         dtype=torch.long)
    model = EpiForgeV4(
        n_feat=ds.n_feat, n_gene_feat=ds.n_gene_feat, n_marks=len(marks),
        n_bep=len(beps), d_model=tc.get("d_model", 256),
        nhead=tc.get("nhead", 8), n_layers=tc.get("n_layers", 4), dropout=0.0,
        d_max_bp=float(meta["d_max_bp"]),
        recruit_cols=recruit_mask(meta["peak_features"]),
        bep_role_idx=roles).to(dev)
    sd = torch.load(ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(sd["model"] if "model" in sd else sd)
    model.eval()

    acc = {c: np.zeros((ds.ct[c].n_peak, len(beps))) for c in ds.chroms}
    cnt = {c: np.zeros((ds.ct[c].n_peak, len(beps)), dtype=np.int64)
           for c in ds.chroms}
    with torch.no_grad():
        for b in ld:
            bt = {k: v.to(dev) for k, v in b.items()}
            pred = model(bt, need_gene=False)["pred"].cpu().numpy()
            pid = b["tok_pid"].numpy()
            msk = b["tok_mask"].numpy() > 0
            ci = b["chrom_id"].numpy()
            bi = b["bep"].numpy()
            for r in range(len(pid)):
                c = ds.chroms[ci[r]]
                s = msk[r]
                np.add.at(acc[c][:, bi[r]], pid[r][s], pred[r][s])
                np.add.at(cnt[c][:, bi[r]], pid[r][s], 1)
    out = {}
    for c in ds.chroms:
        p = np.full_like(acc[c], np.nan)
        cov = cnt[c] > 0
        p[cov] = acc[c][cov] / cnt[c][cov]
        out[c] = p
    return out, ds


def main():
    ap = argparse.ArgumentParser(description="export log2FC as a bedgraph")
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/config_v4.yaml")
    ap.add_argument("--source", default="observed",
                    choices=["observed", "model"])
    ap.add_argument("--ckpt", default=None, help="required with --source model")
    ap.add_argument("--marks", default=None, help="comma separated; defaults to all")
    ap.add_argument("--beps", default=None, help="comma separated; defaults to all")
    ap.add_argument("--chroms", default=None, help="comma separated; defaults to everything built")
    ap.add_argument("--all", action="store_true",
                    help="export every mark x every BEP (234 files)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    tokens = Path(a.tokens)
    meta = json.load(open(tokens / "meta.json"))
    marks, beps = meta["marks"], meta["beps"]
    built = sorted({p.stem.replace("tokens_", "")
                    for p in tokens.glob("tokens_*.npz")},
                   key=lambda c: (len(c), c))
    chroms = ([c.strip() for c in a.chroms.split(",")] if a.chroms else built)
    chroms = [c for c in chroms if c in built]
    if not chroms:
        print(f"no usable chromosomes. Built: {built}")
        return 1

    want_m = ([m.strip() for m in a.marks.split(",")] if a.marks
              else (marks if a.all else None))
    want_b = ([b.strip() for b in a.beps.split(",")] if a.beps
              else (beps if a.all else None))
    if want_m is None or want_b is None:
        print("specify --marks and --beps, or use --all to export everything.")
        print(f"\navailable marks ({len(marks)}): " + ", ".join(marks))
        print(f"\navailable BEPs ({len(beps)}): " + ", ".join(beps))
        return 1
    bad = [m for m in want_m if m not in marks] + \
          [b for b in want_b if b not in beps]
    if bad:
        print(f"unrecognised: {bad}")
        return 1

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pc = meta["pseudocount"]

    model_pred = None
    if a.source == "model":
        if not a.ckpt:
            print("--source model requires --ckpt")
            return 1
        import yaml
        cfg = yaml.safe_load(open(a.config, encoding="utf-8", errors="ignore"))
        print(f"running the model: {a.ckpt}")
        model_pred, ds = collect_model(tokens, chroms, a.ckpt, cfg, meta,
                                       a.device, a.batch_size, a.workers)

    n_files = 0
    total_ov = 0
    for m in want_m:
        mi = marks.index(m)
        for b in want_b:
            bi = beps.index(b)
            if a.source == "observed":
                rows, n_ov = collect_observed(tokens, chroms, mi, bi)
                total_ov += n_ov
                tag = "observed"
                desc = f"log2(({b}+{pc})/(GFP+{pc})) observed, {m}"
            else:
                rows = []
                for c in chroms:
                    if c not in model_pred:
                        continue
                    t = ds.ct[c]
                    sel = (t.peak_mark_id == mi) & \
                          np.isfinite(model_pred[c][:, bi])
                    if not sel.any():
                        continue
                    s, e, v, k = dedup_intervals(
                        t.peak_start[sel] if hasattr(t, "peak_start")
                        else np.load(tokens / f"tokens_{c}.npz")["peak_start"][sel],
                        t.peak_end[sel] if hasattr(t, "peak_end")
                        else np.load(tokens / f"tokens_{c}.npz")["peak_end"][sel],
                        model_pred[c][sel, bi])
                    total_ov += k
                    rows += [(c, int(x), int(y), float(z))
                             for x, y, z in zip(s, e, v)]
                tag = "pred"
                desc = f"V4 predicted log2FC, {m}, {b}"
            if not rows:
                continue
            fn = out / f"{m}_{b}_{tag}.bedgraph"
            write_bedgraph(fn, rows, f"{m}_{b}_{tag}", desc)
            n_files += 1
            vals = np.array([r[3] for r in rows])
            print(f"  {fn.name:52s} {len(rows):>8,} intervals  "
                  f"mean {vals.mean():+.3f}  5-95% "
                  f"{np.percentile(vals, 5):+.2f}~{np.percentile(vals, 95):+.2f}")

    print(f"\nwrote {n_files} bedgraphs -> {out}")
    if total_ov:
        print(f"note: {total_ov} overlapping peak regions were merged by averaging -- "
              f"bedgraph does not allow overlapping intervals.")
        print("      usually this means several files for one mark in marker_peakcalling/.")
    print("\nThis is a sparse track over peak positions: no values outside peaks, not a "
          "continuous genome-wide track.")
    print("Convert to bigwig: bedGraphToBigWig <file>.bedgraph "
          "<hg38.chrom.sizes> <file>.bw")
    return 0


if __name__ == "__main__":
    sys.exit(main())
