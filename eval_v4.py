#!/usr/bin/env python
"""
eval_v4.py -- evaluate on the test chromosomes and compare against the baselines item by item
--------------------------------------------------------------------------
Exactly the same convention as baseline.py: the model's predictions from several anchors
are aggregated per (peak, BEP) before metrics. Without that, "V4 beats the baseline" means nothing.

Besides metrics, three counterfactual checks are run:
  1. whether the prediction decays with distance (rho's parameterisation guarantees it, so
     this really tests whether the scale of Delta_recruit falls with distance, and how large tau fitted)
  2. whether the prediction is monotone in dose (scale the dose artificially and watch it)
  3. whether the direction matches the BEP's role (activators raise activating marks)
The counterfactual prediction (what happens with no recruitment) is Delta_background.

Usage:
    python eval_v4.py --config configs/config_v4.yaml \
        --tokens outputs_v4/tokens_m1 --ckpt outputs_v4/run_s2/best.pt \
        --out outputs_v4/run_s2/test --baseline outputs_v4/baseline_m1/metrics.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import torch
    from torch.utils.data import DataLoader
except Exception as e:                                   # noqa: BLE001
    print(f"PyTorch is required: {e}")
    sys.exit(2)

from baseline import ABLATIONS, ablate_columns
from epiforge4 import metrics as M
from epiforge4.dataset_v4 import AnchorDataset, collate
from epiforge4.model_v4 import EpiForgeV4, monotonicity_report
from train_v4 import (ROLE_IDX, TorchAnchors, evaluate_split, gfp_col_idx,
                      make_collate, recruit_mask)

logger = logging.getLogger(__name__)

ACTIVE_MARKS = {"H3K4me3", "H3K27ac", "H3K9ac", "ATAC", "H3K4me2",
                "H3K4me1", "H3K18ac", "H3K14ac"}
REPRESSIVE_MARKS = {"H3K27me3", "H3K9me3", "H3K9me2", "H4K20me3",
                    "H2AK119ub1"}


@torch.no_grad()
def counterfactuals(model, ds: AnchorDataset, loader, device, marks, beps,
                    dose_scales=(0.0, 0.5, 1.0, 2.0),
                    max_batches: int = 50) -> dict:
    """
    Re-run the forward pass with the dose multiplied by various factors and watch the
    prediction; also bin by distance to see the scale of Delta_recruit.
    """
    model.eval()
    bins = [0, 1_000, 5_000, 20_000, 50_000, np.inf]
    by_dist = {s: [[] for _ in bins[:-1]] for s in dose_scales}
    by_role_mark = {}      # (role, mark class) -> mean prediction
    rho_by_dist = [[] for _ in bins[:-1]]
    for nb, b in enumerate(loader):
        if nb >= max_batches:          # these are mean statistics; a few thousand samples suffice
            break
        bt = {k: v.to(device) for k, v in b.items()}
        msk = bt["tok_mask"] > 0
        # The binning must use the distance to the **nearest dCas9 site**. tok_dist is the
        # distance to the anchor, and 78% of anchors are TSSs -- which is why 20-50kb / >50kb used to be permanently empty.
        d = (bt["tok_dd"] if "tok_dd" in bt else bt["tok_dist"]).abs()
        base = model(bt, need_gene=False)
        for bi in range(len(bins) - 1):
            sel = msk & (d >= bins[bi]) & (d < bins[bi + 1])
            if sel.any():
                rho_by_dist[bi].append(base["rho"][sel].cpu().numpy())
        for s in dose_scales:
            bt2 = dict(bt)
            bt2["anchor_dose"] = bt["anchor_dose"] * s
            if "tok_dose" in bt:
                bt2["tok_dose"] = bt["tok_dose"] * s
            o = model(bt2, need_gene=False)
            for bi in range(len(bins) - 1):
                sel = msk & (d >= bins[bi]) & (d < bins[bi + 1])
                if sel.any():
                    by_dist[s][bi].append(o["pred"][sel].cpu().numpy())
        # direction check: by BEP role x mark class
        pred = base["pred"].cpu().numpy()
        mk = b["tok_mark"].numpy()
        bep_i = b["bep"].numpy()
        _nd = b["tok_dd"] if "tok_dd" in b else b["tok_dist"]
        near = (_nd.abs().numpy() <= 5000) & (b["tok_mask"].numpy() > 0)
        for r in range(len(bep_i)):
            role = model.bep_role_idx[bep_i[r]].item()
            for cls, names in (("active", ACTIVE_MARKS),
                               ("repressive", REPRESSIVE_MARKS)):
                ids = [i for i, m in enumerate(marks) if m in names]
                sel = near[r] & np.isin(mk[r], ids)
                if sel.any():
                    by_role_mark.setdefault((role, cls), []).append(
                        pred[r][sel].mean())

    def agg(lst):
        # Return None rather than nan for an empty bin: after the max_tokens truncation a
        # distant bin may hold no token at all (truncation keeps the nearest ones), which
        return float(np.concatenate(lst).mean()) if lst else None

    labels = ["peak/<1kb", "1-5kb", "5-20kb", "20-50kb", ">50kb"]
    return dict(
        dose_response={str(s): {labels[i]: agg(by_dist[s][i])
                                for i in range(len(labels))}
                       for s in dose_scales},
        rho_by_distance={labels[i]: agg(rho_by_dist[i])
                         for i in range(len(labels))},
        direction={f"role{r}_{c}": float(np.mean(v))
                   for (r, c), v in by_role_mark.items()},
    )


def main():
    ap = argparse.ArgumentParser(description="evaluate V4 and compare against the baselines")
    ap.add_argument("--config", default="configs/config_v4.yaml")
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default=None,
                    help="the metrics.json written by baseline.py, for the item-by-item comparison")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="must match the value used in training")
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-pred", action="store_true",
                    help="save per-sample prediction/label/distance/mark/BEP to "
                         "predictions.npz, for plotting.")
    ap.add_argument("--no-counterfactual", action="store_true")
    ap.add_argument("--ablate", default=None, choices=list(ABLATIONS),
                    help="must match training. If omitted it is read from the checkpoint")
    ap.add_argument("--cf-batches", type=int, default=50,
                    help="how many batches the counterfactual checks use (mean statistics, no need for all)")
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    cfg = yaml.safe_load(open(a.config, encoding="utf-8", errors="ignore"))
    tc = cfg.get("train_v4", {})
    meta = json.load(open(Path(a.tokens) / "meta.json"))
    built = sorted({p.stem.replace("tokens_", "")
                    for p in Path(a.tokens).glob("tokens_*.npz")},
                   key=lambda c: (len(c), c))
    want = meta["split"][f"{a.split}_chroms"]
    chroms = [c for c in want if c in built]
    if not chroms:
        print(f"none of the {a.split} chromosomes {want} have tables built (built: {built})")
        return 1
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    marks, beps, edges = meta["marks"], meta["beps"], meta["strata_edges"]
    site_classes = meta.get("site_classes") or []
    tss_bin_names = meta.get("tss_bin_names") or []

    max_tok = a.max_tokens or tc.get("max_tokens", 520)
    # The ablation must match training, or feature dimensions and weights do not fit.
    # The value recorded in the checkpoint wins; the command line is used only when the checkpoint lacks it.
    _ck_peek = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    abl = a.ablate or _ck_peek.get("ablate", "none")
    if a.ablate and _ck_peek.get("ablate") and a.ablate != _ck_peek["ablate"]:
        print(f"--ablate {a.ablate} disagrees with the checkpoint's "
              f"{_ck_peek['ablate']}; using the latter")
        abl = _ck_peek["ablate"]
    # Whether labels were centred across BEPs is read from the checkpoint too, for the same
    # reason as ablate: training on centred labels and evaluating on uncentred ones makes
    # the numbers incomparable, silently and without an error. Hence no manual switch.
    ctr = bool(_ck_peek.get("center_bep", False))
    print(f"labels centred across BEPs: {'yes' if ctr else 'no'} (per the checkpoint)")
    del _ck_peek
    all_feat = meta["peak_features"]
    keep_cols = ablate_columns(all_feat, abl) if abl != "none" else None
    feat_for_mask = ([n for n, k in zip(all_feat, keep_cols) if k]
                     if keep_cols is not None else all_feat)
    if abl != "none":
        print(f"ablation: {abl} ({len(feat_for_mask)}/{len(all_feat)} features)")
    # Reliability weights are read from the checkpoint -- they affect the loss only, not the
    # evaluation metrics, but printing them confirms which marks were downweighted in training
    _ck2 = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    mrel = _ck2.get("mark_reliability")
    mw = _ck2.get("mark_weight", "?")
    del _ck2
    ds = AnchorDataset(a.tokens, chroms, max_tokens=max_tok,
                       keep_cols=keep_cols,
                       mark_weight_mode="none" if mrel is None else "none",
                       mark_reliability=(np.asarray(mrel)
                                         if mrel is not None else None),
                       center_bep=ctr)
    ld = DataLoader(TorchAnchors(ds), batch_size=a.batch_size, shuffle=False,
                    num_workers=a.workers, collate_fn=make_collate())

    roles = torch.tensor([ROLE_IDX.get(meta["bep_roles"][b], 0) for b in beps],
                         dtype=torch.long)
    model = EpiForgeV4(
        n_feat=ds.n_feat, n_gene_feat=ds.n_gene_feat, n_marks=len(marks),
        n_bep=len(beps), d_model=tc.get("d_model", 256),
        nhead=tc.get("nhead", 8), n_layers=tc.get("n_layers", 4),
        dropout=0.0, d_max_bp=float(meta["d_max_bp"]),
        recruit_cols=recruit_mask(feat_for_mask),
        bep_role_idx=roles).to(dev)
    sd = torch.load(a.ckpt, map_location=dev, weights_only=False)
    _r = model.load_state_dict(sd["model"] if "model" in sd else sd,
                               strict=False)
    if _r.missing_keys or _r.unexpected_keys:
        logger.warning(f"weights do not match exactly: {len(_r.missing_keys)} missing, {len(_r.unexpected_keys)} unexpected")
    logger.info(f"loaded {a.ckpt}"
                + (f" (epoch {sd['epoch']}, val score {sd.get('score', float('nan')):.4f})"
                   if "epoch" in sd else ""))

    ev = evaluate_split(model, ds, ld, dev, marks, edges, len(beps),
                        return_raw=a.save_pred,
                        kind="s3", site_classes=site_classes,
                        tss_bin_names=tss_bin_names)

    if a.save_pred:
        # _raw must be popped before json.dump -- it holds numpy arrays, which json
        # cannot serialise.
        _raw = ev.pop("_raw", None)
        if _raw is None:
            print("warning: no _raw, return_raw did not take effect; predictions not saved")
        else:
            from pathlib import Path as _P
            _o = _P(a.out); _o.mkdir(parents=True, exist_ok=True)
            _pth = _o / "predictions.npz"
            np.savez_compressed(_pth, marks=np.asarray(marks),
                                beps=np.asarray(beps), **_raw)
            print(f"per-sample predictions written: {_pth} ({len(_raw['y']):,} samples)")

    lines = [f"EpiForge V4 -- {a.split} set evaluation ({', '.join(chroms)}, ablation {abl})",
             f"checkpoint: {a.ckpt}",
             f"peak token coverage {ev['coverage']*100:.1f}%"
             f" (a peak covered by no anchor is excluded from the metrics,"
             f" not counted as a prediction of 0)"]
    nc = ev.get("noise_ceiling", {})
    if nc:
        lines.append(f"R^2 ceiling from replicate noise: {nc['r2_max']:.3f}")
    lines += M.report_block("V4", ev)
    if mrel is not None:
        low = [(marks[i], float(v)) for i, v in enumerate(mrel) if v < 0.1]
        lines.append(f"\nmark weighting used in training: {mw}"
                     f" (weights sum to {float(np.sum(mrel)):.2f} / {len(mrel)})")
        if low:
            lines.append("  marks with weight < 0.1 (their labels barely took part in "
                         "training, so their predictions should not be read as results):")
            for nm, v in sorted(low, key=lambda x: x[1]):
                lines.append(f"    {nm:<20s} {v:.3f}")
    if "gene" in ev:
        lines.append(f"\ngene layer: " + M.fmt_row("RNA", ev["gene"]).strip())

    # -- comparison against the baselines -------------------------------------
    if a.baseline and os.path.exists(a.baseline):
        bl = json.load(open(a.baseline))
        lines.append("\n" + "=" * 78)
        lines.append("item-by-item comparison against the baselines (same aggregation)")
        lines.append("=" * 78)
        hdr = f"{'stratum':<14s}" + "".join(
            f"{n:>10s}" for n in bl["results"]) + f"{'V4':>10s}{'ceiling':>10s}"
        lines.append(hdr)
        rows = [("overall", "overall", None)]
        for k in ev.get("by_stratum", {}):
            rows.append((k, "by_stratum", k))
        if ev.get("by_site_class"):
            rows.append(("--site class--", None, None))
            for k in ev["by_site_class"]:
                rows.append((k, "by_site_class", k))
        if ev.get("by_tss_bin"):
            rows.append(("--site to TSS--", None, None))
            for k in ev["by_tss_bin"]:
                rows.append((k, "by_tss_bin", k))
        for label, where, key in rows:
            if where is None:
                lines.append(f"{label:<14s}")
                continue
            row = f"{label:<14s}"
            for n in bl["results"]:
                po = bl["results"][n].get("pooled", {})
                m = po.get("overall") if where == "overall" \
                    else po.get(where, {}).get(key)
                row += f"{m['r2']:>10.3f}" if m else f"{'-':>10s}"
            m4 = ev["overall"] if where == "overall" \
                else ev.get(where, {}).get(key)
            row += f"{m4['r2']:>10.3f}" if m4 else f"{'-':>10s}"
            row += f"{nc.get('r2_max', float('nan')):>10.3f}" \
                if where == "overall" else f"{'':>10s}"
            lines.append(row)
        lines.append("\nOnly a clear win over gbt in the peak and <1kb layers shows that "
                     "neighbourhood structure helps. The overall R^2 is dominated by the many distant samples.")

    # -- rho and the counterfactuals ------------------------------------------
    lines.append("\n" + "=" * 78)
    lines += monotonicity_report(model, beps)

    cf = {}
    if not a.no_counterfactual:
        logger.info("running the counterfactual checks ...")
        cf = counterfactuals(model, ds, ld, dev, marks, beps,
                             max_batches=a.cf_batches)
        def fmt(v, w=9):
            return f"{'no sample':>{w}s}" if v is None else f"{v:>{w}.4f}"

        lines.append("\nrho's actual values (means by distance bin):")
        for k, v in cf["rho_by_distance"].items():
            lines.append(f"  {k:<12s} {fmt(v, 8)}")
        lines.append("\ndose-response (mean prediction; dose x0 is the counterfactual 'no recruitment'):")
        scales = sorted(cf["dose_response"], key=float)
        lines.append(f"  {'stratum':<12s}" + "".join(f"{'x'+s:>9s}" for s in scales))
        for k in cf["rho_by_distance"]:
            lines.append(f"  {k:<12s}" + "".join(
                fmt(cf["dose_response"][s][k]) for s in scales))
        if any(v is None for v in cf["rho_by_distance"].values()):
            lines.append("  'no sample' = that distance bin holds no token, usually because "
                         "max_tokens truncated the distant ones (truncation keeps the "
                         "nearest), which is not the same as a value that could not be computed.")
        lines.append("\ndirection check (mean prediction within 5kb; role 1=activator 2=repressor):")
        for k, v in sorted(cf["direction"].items()):
            lines.append(f"  {k:<24s} {v:>8.4f}")
        lines.append("  Expected: an activator positive on active marks and negative on "
                     "repressive ones, a repressor the reverse. A wrong direction means the model did not learn the role, or it is not in the data.")

    lines.append("\n" + "=" * 78)
    lines.append("These checks cannot establish causality: with no time information, \"direct\""
                 " and \"secondary\" are only operational definitions. Validation needs control"
                 " experiments -- a non-targeting sgRNA with the same BEP, a dead effector domain, time points.")

    report = "\n".join(lines)
    print("\n" + report)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if abl == "none" else f"_{abl}"
    (out / f"report_{a.split}{tag}.txt").write_text(report, encoding="utf-8")
    with open(out / f"metrics_{a.split}{tag}.json", "w",
              encoding="utf-8") as f:
        ev.pop("_raw", None)
        json.dump(dict(split=a.split, chroms=chroms, ckpt=a.ckpt,
                       ablate=abl,
                       eval=ev, counterfactual=cf), f, indent=2, default=float)
    print(f"\nwritten: {out}/report_{a.split}{tag}.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
