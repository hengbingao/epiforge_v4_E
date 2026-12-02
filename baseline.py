#!/usr/bin/env python
"""
baseline.py -- M1's baseline models: the bar V4 has to clear
--------------------------------------------------------------------------
Using only a peak token's own static features (baseline signal, distance and dose to
dCas9, annotation, overlap with each mark), predict that peak's log2FC under that BEP.
No neighbourhood, no Transformer, no sequence.

Four baselines:
  zero    constant 0. How much of the FC variance "predicting nothing" already covers.
  median  per (BEP, mark) FC median on the training set. Captures the global offset only.
  ridge   standardisation + ridge regression, alpha chosen on the val chromosomes.
  gbt     HistGradientBoostingRegressor.

One model is fitted per BEP (not a BEP one-hot additive model):
this allows full BEP x feature interaction, a stricter baseline, and needs only n_peak rows of memory.

Splits are held out by chromosome, read from meta.json's split (M1 default test=chr8,chr18; val=chr9).

Report: overall / by distance stratum / by mark / by BEP, with R^2, Pearson, Spearman, MAE,
plus the R^2 ceiling set by replicate noise -- without that ceiling an R^2 cannot be read.

Usage:
    python baseline.py --config configs/config_v4.yaml \
        --tokens outputs_v4/tokens_m1 --out outputs_v4/baseline_m1
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from epiforge4 import metrics as M

logger = logging.getLogger(__name__)


# -- data loading -----------------------------------------------------------

# Features that share a denominator with the label. The label is log2((BEP+pc)/(GFP+pc)),
# while log_gfp / gfp_<mark> are log2(GFP+pc), which are mechanically anti-correlated:
# the higher the GFP signal, the smaller the log2FC the same absolute change produces
# (regression to the mean). A model can get a sizeable R^2 from that spurious correlation
# alone, and just as high far away as near -- which is not a recruitment effect. So the
# --ablate baseline_signal control must be run; the gap is what baseline chromatin really adds.
ABLATIONS = {
    "none": (),
    # every channel of "how strong this position is in GFP". The peaks are GFP-only
    # calls, so signalValue / qValue and log_gfp are the same information and all encode the selection bias.
    "baseline_signal": ("log_gfp", "gfp_", "prom_gfp_", "log_tpm_gfp",
                        "log_peak_signal", "peak_qvalue"),
    # stricter: also drop peak geometry and cross-mark overlap (computed on the same GFP peaks)
    "selection": ("log_gfp", "gfp_", "prom_gfp_", "log_tpm_gfp",
                  "log_peak_signal", "peak_qvalue",
                  "log_width", "parent_log_width", "seg_frac",
                  "ov_", "prom_ov_"),   # prom_ov_ does not start with ov_, so list it separately
    # on top of selection, also drop dCas9. The difference from selection = dCas9's real
    # contribution, and the only criterion for whether this is trainable at all.
    "selection_nodcas9": ("log_gfp", "gfp_", "prom_gfp_", "log_tpm_gfp",
                          "log_peak_signal", "peak_qvalue",
                          "log_width", "parent_log_width", "seg_frac",
                          "ov_", "prom_ov_",
                          "log_d_dcas9", "d_dcas9_sign", "dcas9_dose",
                          "n_dcas9_50kb", "in_dcas9_peak"),
    "dcas9": ("log_d_dcas9", "d_dcas9_sign", "dcas9_dose",
              "n_dcas9_50kb", "in_dcas9_peak"),
    "annot": ("frac_", "log_dist_tss", "tss_upstream", "hmm_"),
    "site_location": ("near_site_", "site_in_own_", "site_own_tss_",
                      "site_targets_this_gene"),
}


def ablate_columns(names: Sequence[str], which: str) -> np.ndarray:
    """-> boolean mask of the columns kept."""
    pats = ABLATIONS.get(which)
    if pats is None:
        raise ValueError(f"unknown --ablate: {which}; choices are {list(ABLATIONS)}")
    keep = np.ones(len(names), dtype=bool)
    for i, n in enumerate(names):
        if any(n == p or n.startswith(p) for p in pats):
            keep[i] = False
    return keep


def load_split(tokens_dir: str, chroms: Sequence[str], kind: str = "peak",
               center_bep: bool = False):
    """
    Concatenate several chromosomes' tables.
    -> dict(X, Y, Y1, Y2, mark_id, dist, chrom_id, site_class, tss_bin)
    site_class / tss_bin describe the nearest dCas9 site, used for stratified reports.
    """
    Xs, Ys, Y1s, Y2s, mids, ds, cids, scs, tbs = (
        [], [], [], [], [], [], [], [], [])
    for ci, c in enumerate(chroms):
        p = Path(tokens_dir) / f"tokens_{c}.npz"
        if not p.exists():
            logger.warning(f"{p} missing, skipping {c}")
            continue
        z = np.load(p, allow_pickle=False)
        X = z[f"{kind}_X"]
        if len(X) == 0:
            continue
        Xs.append(X)
        Ys.append(z[f"{kind}_Y"])
        Y1s.append(z[f"{kind}_Y1"])
        Y2s.append(z[f"{kind}_Y2"])
        if kind == "peak":
            mids.append(z["peak_mark_id"])
            ds.append(np.abs(z["peak_d_dcas9"]))
        else:
            mids.append(np.zeros(len(X), dtype=np.int64))
            # in gene_X, log_d_dcas9 is column 4 (index 3)
            ds.append(np.power(10.0, X[:, 3]) - 1.0)
            # keep expressed genes only -- line 80 of dataset_v4.py does the same; without
            # the same filter the baseline is computed on a different gene population and
            # the numbers are not comparable. Unexpressed genes' TPM ratios are mostly noise and dilute R^2.
            if "gene_expressed" in z:
                _ex = z["gene_expressed"].astype(bool)
                Xs[-1] = Xs[-1][_ex]
                Ys[-1], Y1s[-1], Y2s[-1] = Ys[-1][_ex], Y1s[-1][_ex], Y2s[-1][_ex]
                mids[-1], ds[-1] = mids[-1][_ex], ds[-1][_ex]
                _gex = _ex
        # tables built by older versions lack these two arrays; fall back to no stratification rather than erroring
        scs.append(z[f"{kind}_site_class"] if f"{kind}_site_class" in z
                   else np.full(len(X), -1, dtype=np.int64))
        tbs.append(z[f"{kind}_site_tss_bin"] if f"{kind}_site_tss_bin" in z
                   else np.full(len(X), -1, dtype=np.int64))
        if kind != "peak" and "gene_expressed" in z:
            scs[-1], tbs[-1] = scs[-1][_gex], tbs[-1][_gex]
        cids.append(np.full(len(Xs[-1]), ci, dtype=np.int64))
    if not Xs:
        return None
    if center_bep:
        # cross-BEP centring: y'[t,b] = y[t,b] - mean_b(y[t,:])
        #
        # Why: the site effect (selection bias / regression to the mean / GFP strength /
        # peak-calling traces) is **one and the same** across the 9 BEPs of a given
        # (peak, mark), so subtracting the cross-BEP mean removes the whole class at once,
        # instead of plugging feature channels one by one. What is left is how this BEP differs from the average BEP here.
        #
        # The cost: the 9 BEPs share one set of dCas9 sites, so the **common distance decay
        # is subtracted along with it**. What remains is a relative difference in locality,
        # not an absolute tau. This has to be kept in mind when reading the results.
        #
        # Y1/Y2 use their own cross-BEP means, so the noise ceiling matches the centred labels.
        def _center_over_bep(parts):
            a = np.concatenate(parts).astype(np.float64)
            return [a - a.mean(axis=1, keepdims=True)]
        Ys, Y1s, Y2s = (_center_over_bep(Ys), _center_over_bep(Y1s),
                        _center_over_bep(Y2s))
    return dict(X=np.concatenate(Xs), Y=np.concatenate(Ys),
                Y1=np.concatenate(Y1s), Y2=np.concatenate(Y2s),
                mark_id=np.concatenate(mids), dist=np.concatenate(ds),
                chrom_id=np.concatenate(cids),
                site_class=np.concatenate(scs), tss_bin=np.concatenate(tbs))


# -- models -----------------------------------------------------------------

class ZeroModel:
    name = "zero"

    def fit(self, X, y, mark_id, **kw):
        return self

    def predict(self, X, mark_id):
        return np.zeros(len(X), dtype=np.float64)


class MedianModel:
    """Per-mark FC median on the training set (already fitted per BEP)."""
    name = "median"

    def fit(self, X, y, mark_id, n_marks: int = 26, **kw):
        self.med = np.zeros(n_marks, dtype=np.float64)
        self.glob = float(np.median(y)) if len(y) else 0.0
        for m in range(n_marks):
            sel = mark_id == m
            self.med[m] = float(np.median(y[sel])) if sel.any() else self.glob
        return self

    def predict(self, X, mark_id):
        return self.med[np.clip(mark_id, 0, len(self.med) - 1)]


class RidgeModel:
    name = "ridge"

    def __init__(self, alphas: Sequence[float] = (1.0,)):
        self.alphas = list(alphas)

    def fit(self, X, y, mark_id, Xv=None, yv=None, mark_id_v=None, **kw):
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        self.sc = StandardScaler().fit(X)
        Xs = self.sc.transform(X)
        best, best_r2 = None, -np.inf
        for a in self.alphas:
            m = Ridge(alpha=a).fit(Xs, y)
            if Xv is None or len(Xv) == 0:
                best, best_r2 = m, np.inf
                self.alpha = a
                break
            r2 = M.r2(yv, m.predict(self.sc.transform(Xv)))
            if np.isfinite(r2) and r2 > best_r2:
                best, best_r2, self.alpha = m, r2, a
        self.m = best
        self.val_r2 = float(best_r2)
        return self

    def predict(self, X, mark_id):
        return self.m.predict(self.sc.transform(X))


class GBTModel:
    name = "gbt"

    def __init__(self, params: dict):
        self.params = dict(params)

    def fit(self, X, y, mark_id, Xv=None, yv=None, mark_id_v=None, **kw):
        from sklearn.ensemble import HistGradientBoostingRegressor
        p = dict(self.params)
        p.pop("validation_fraction", None)
        es = p.pop("early_stopping", True)
        # mark_id is fed in as one extra categorical feature
        Xf = np.column_stack([X, mark_id.astype(np.float32)])
        if es and Xv is not None and len(Xv):
            # sklearn's HGB does not accept an explicit validation set, so its own random
            # split is used -- but the split happens inside the training chromosomes only, never touching val/test.
            self.m = HistGradientBoostingRegressor(
                early_stopping=True, validation_fraction=0.1,
                random_state=0, **p).fit(Xf, y)
        else:
            self.m = HistGradientBoostingRegressor(
                early_stopping=False, random_state=0, **p).fit(Xf, y)
        return self

    def predict(self, X, mark_id):
        return self.m.predict(np.column_stack([X, mark_id.astype(np.float32)]))


def make_model(name: str, cfg: dict):
    bl = cfg["baseline"]
    if name == "zero":
        return ZeroModel()
    if name == "median":
        return MedianModel()
    if name == "ridge":
        return RidgeModel(bl.get("ridge_alphas", [1.0]))
    if name == "gbt":
        return GBTModel(bl.get("gbt", {}))
    raise ValueError(f"unknown baseline model: {name}")


# -- evaluation -------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="V4's M1 baselines")
    ap.add_argument("--config", default="configs/config_v4.yaml")
    ap.add_argument("--tokens", required=True, help="build_tokens.py's output directory")
    ap.add_argument("--out", default=None)
    ap.add_argument("--kind", default="peak", choices=["peak", "gene"])
    ap.add_argument("--models", default=None, help="comma separated, overrides the config")
    ap.add_argument("--max-train", type=int, default=None,
                    help="cap on training samples (per BEP), 0 = use all")
    ap.add_argument("--max-dist", type=float, default=0,
                    help="use only peaks whose distance to the nearest dCas9 site is <= this "
                         "(bp). 0 = use all. After lowering tokens.d_max_bp the baseline must "
                         "take the same limit, or its denominator is full of distant peaks the "
                         "model never predicts and the two are not comparable")
    ap.add_argument("--center-bep", action="store_true",
                    help="centre the labels across BEPs: y'[t,b] = y[t,b] - mean_b(y[t,:]). "
                         "The site effect is identical across the 9 BEPs, so subtracting it "
                         "removes the selection bias as a class. Note it also removes the shared distance decay.")
    ap.add_argument("--ablate", default="none", choices=list(ABLATIONS),
                    help="control with one feature group dropped. baseline_signal matters: "
                         "the GFP signal shares a denominator with the label and inflates R^2")
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    cfg = yaml.safe_load(open(a.config, encoding="utf-8", errors="ignore"))
    meta = json.load(open(Path(a.tokens) / "meta.json"))
    marks = meta["marks"]
    beps = meta["beps"]
    edges = meta["strata_edges"]
    # older tables lack these two, in which case no site stratification is done
    site_classes = meta.get("site_classes") or []
    tss_bin_names = meta.get("tss_bin_names") or []
    # built_chroms is inferred from the npz files actually present, not from meta.json:
    # a full build runs in batches and each batch overwrites meta.json, leaving only the last batch's chromosomes.
    built = sorted({p.stem.replace("tokens_", "")
                    for p in Path(a.tokens).glob("tokens_*.npz")},
                   key=lambda c: (len(c), c))
    if not built:
        print(f"no tokens_*.npz in {a.tokens}")
        return 1
    test_c = [c for c in meta["split"]["test_chroms"] if c in built]
    val_c = [c for c in meta["split"]["val_chroms"] if c in built]
    train_c = [c for c in built if c not in set(test_c) | set(val_c)]
    if not train_c:
        print(f"no training chromosomes. Built: {built}; "
              f"test={meta['split']['test_chroms']}, val={meta['split']['val_chroms']}")
        return 1
    print(f"train {train_c}  val {val_c}  test {test_c}")

    tr = load_split(a.tokens, train_c, a.kind, a.center_bep)
    va = load_split(a.tokens, val_c, a.kind, a.center_bep) if val_c else None
    te = load_split(a.tokens, test_c, a.kind, a.center_bep) if test_c else None
    if tr is None:
        print("the training set is empty")
        return 1

    if a.max_dist and a.max_dist > 0:
        n0 = len(tr["X"])
        for d in (tr, va, te):
            if d is None:
                continue
            keep = d["dist"] <= a.max_dist
            for k in ("X", "Y", "Y1", "Y2", "mark_id", "dist", "chrom_id",
                      "site_class", "tss_bin"):
                d[k] = d[k][keep]
        print(f"distance limit <= {a.max_dist:,.0f} bp: "
              f"training set {n0:,} -> {len(tr['X']):,} tokens"
              f" ({100*len(tr['X'])/max(n0,1):.1f}%)")
        if len(tr["X"]) < 100:
            print("too few samples after filtering")
            return 1

    feat_names = meta["peak_features" if a.kind == "peak" else "gene_features"]
    if len(feat_names) != tr["X"].shape[1]:
        logger.warning(f"{len(feat_names)} feature names in meta, "
                       f"X has {tr['X'].shape[1]} columns -- skipping the ablation")
    elif a.ablate != "none":
        keep = ablate_columns(feat_names, a.ablate)
        dropped = [n for n, k in zip(feat_names, keep) if not k]
        print(f"ablation --ablate {a.ablate}: dropping {len(dropped)} features"
              f" ({', '.join(dropped[:6])}{' ...' if len(dropped) > 6 else ''})")
        for d in (tr, va, te):
            if d is not None:
                d["X"] = d["X"][:, keep]
        feat_names = [n for n, k in zip(feat_names, keep) if k]

    print(f"{a.kind} tokens: train {len(tr['X']):,}  "
          f"val {0 if va is None else len(va['X']):,}  "
          f"test {0 if te is None else len(te['X']):,}  "
          f"features {tr['X'].shape[1]}")

    model_names = ([m.strip() for m in a.models.split(",")] if a.models
                   else cfg["baseline"]["models"])
    max_train = (a.max_train if a.max_train is not None
                 else cfg["baseline"].get("max_train_samples", 0))
    rng = np.random.default_rng(cfg["project"]["seed"])

    results: Dict[str, dict] = {}
    for name in model_names:
        t0 = time.time()
        results[name] = dict(per_bep={}, pooled={})
        pooled_y, pooled_p, pooled_m, pooled_d = [], [], [], []
        pooled_sc, pooled_tb = [], []
        for bi, bep in enumerate(beps):
            ytr = tr["Y"][:, bi].astype(np.float64)
            idx = np.arange(len(ytr))
            if max_train and max_train < len(idx):
                idx = rng.choice(idx, size=max_train, replace=False)
            mdl = make_model(name, cfg)
            mdl.fit(tr["X"][idx], ytr[idx], tr["mark_id"][idx],
                    n_marks=len(marks),
                    Xv=None if va is None else va["X"],
                    yv=None if va is None else va["Y"][:, bi].astype(np.float64),
                    mark_id_v=None if va is None else va["mark_id"])
            if te is None:
                continue
            yte = te["Y"][:, bi].astype(np.float64)
            pte = mdl.predict(te["X"], te["mark_id"])
            ev = M.evaluate(yte, pte, te["mark_id"], te["dist"], marks,
                            edges, site_class=te["site_class"],
                            site_class_names=site_classes,
                            tss_bin=te["tss_bin"],
                            tss_bin_names=tss_bin_names)
            ev["noise_ceiling"] = M.noise_ceiling(yte, te["Y1"][:, bi],
                                                te["Y2"][:, bi])
            if hasattr(mdl, "alpha"):
                ev["alpha"] = mdl.alpha
            results[name]["per_bep"][bep] = ev
            pooled_y.append(yte); pooled_p.append(pte)
            pooled_m.append(te["mark_id"]); pooled_d.append(te["dist"])
            pooled_sc.append(te["site_class"])
            pooled_tb.append(te["tss_bin"])
        if pooled_y:
            y = np.concatenate(pooled_y); p = np.concatenate(pooled_p)
            results[name]["pooled"] = M.evaluate(
                y, p, np.concatenate(pooled_m), np.concatenate(pooled_d),
                marks, edges, site_class=np.concatenate(pooled_sc),
                site_class_names=site_classes,
                tss_bin=np.concatenate(pooled_tb),
                tss_bin_names=tss_bin_names)
        results[name]["seconds"] = time.time() - t0
        logger.info(f"{name} done ({results[name]['seconds']:.0f}s)")

    # noise ceiling (all BEPs pooled)
    if te is not None:
        nc = M.noise_ceiling(te["Y"].ravel(), te["Y1"].ravel(), te["Y2"].ravel())
    else:
        nc = {}

    # -- report ---------------------------------------------------------------
    lines = []
    lines.append(f"EpiForge V4 -- M1 baselines ({a.kind} tokens, ablation {a.ablate}"
                 + (f", distance <= {a.max_dist:,.0f} bp" if a.max_dist else "")
                 + ")")
    lines.append(f"train {train_c}  val {val_c}  test {test_c}")
    lines.append(f"token counts: train {len(tr['X']):,}  test "
                 f"{0 if te is None else len(te['X']):,}  "
                 f"features {tr['X'].shape[1]}  BEPs {len(beps)}")
    if nc:
        lines.append(f"\nR^2 ceiling from replicate noise (test set, all BEPs pooled): "
                     f"{nc['r2_max']:.3f}")
        lines.append(f"  Var(label) = {nc['var_y']:.4f}, "
                     f"noise variance of the mean label = {nc['noise_var']:.4f}")
        lines.append("  The ceiling is optimistic: the denominator Var(label) contains noise too.")
    lines.append("\n" + "=" * 78)
    lines.append("test-set performance, all BEPs pooled")
    lines.append("=" * 78)
    for name in model_names:
        po = results[name].get("pooled")
        if not po:
            continue
        lines += M.report_block(name, po)
    lines.append("\n" + "=" * 78)
    lines.append("overall R^2 per BEP (test set)")
    lines.append("=" * 78)
    hdr = f"{'BEP':<20s}" + "".join(f"{n:>10s}" for n in model_names) + f"{'R2 ceil':>10s}"
    lines.append(hdr)
    for bep in beps:
        row = f"{bep:<20s}"
        for name in model_names:
            ev = results[name]["per_bep"].get(bep)
            row += f"{ev['overall']['r2']:>10.3f}" if ev else f"{'-':>10s}"
        ev0 = next((results[n]["per_bep"].get(bep) for n in model_names
                    if results[n]["per_bep"].get(bep)), None)
        row += (f"{ev0['noise_ceiling']['r2_max']:>10.3f}" if ev0 else f"{'-':>10s}")
        lines.append(row)

    lines.append("\nHow to read this:")
    lines.append(" * zero's R^2 is necessarily <= 0; its MAE and sd(y) show how large the labels themselves are.")
    lines.append(" * median captures only the (BEP, mark) global offset. A model that cannot beat it has learned no site specificity.")
    lines.append(" * gbt uses the same static features as V4. V4's token Transformer only "
                 "demonstrates that neighbourhood structure helps if it clearly beats gbt.")
    lines.append(" * in the strata, peak/<1kb is the evidence for a recruitment effect; "
                 "the >50kb layer is mostly background -- do not read them as one number.")

    report = "\n".join(lines)
    print("\n" + report)
    out = Path(a.out or os.path.join(cfg["logging"]["out_dir"], f"baseline_{a.kind}"))
    out.mkdir(parents=True, exist_ok=True)
    # The filename must carry kind: otherwise --kind gene overwrites the peak metrics.json,
    # and eval_v4.py --baseline later compares gene-layer numbers against the peak layer.
    tag = ("" if a.kind == "peak" else f"_{a.kind}")
    tag += ("" if a.ablate == "none" else f"_{a.ablate}")
    tag += ("" if not a.max_dist else f"_d{int(a.max_dist/1000)}kb")
    tag += ("_ctr" if a.center_bep else "")
    (out / f"report{tag}.txt").write_text(report, encoding="utf-8")
    with open(out / f"metrics{tag}.json", "w", encoding="utf-8") as f:
        json.dump(dict(kind=a.kind, ablate=a.ablate, n_features=len(feat_names),
                       train=train_c, val=val_c, test=test_c,
                       noise_ceiling=nc, results=results), f, indent=2,
                  default=float)
    print(f"\nwritten: {out}/report{tag}.txt  {out}/metrics{tag}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
