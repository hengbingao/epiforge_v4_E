#!/usr/bin/env python
"""
train_v4.py -- train V4
--------------------------------------------------------------------------
Stages (--stage):
  s1  baseline self-supervision: mask one mark's GFP baseline signal and predict it
      from the other marks and the position. Control data only, no perturbation data.
      Whether it helps is judged by whether initialising s2 from it improves the val
      score -- not by its own loss going down.
  s2  direct response: log2FC of the peak tokens. The main stage.

  s3  s2 plus the gene head (gene labels cover all expressed genes, not only within 50kb).
    python train_v4.py --config configs/config_v4.yaml \
        --tokens outputs_v4/tokens_m1 --stage s2 --out outputs_v4/run_s2

    # initialise s2 from the s1 weights
    python train_v4.py ... --stage s2 --init outputs_v4/run_s1/best.pt

Each epoch is evaluated on the val chromosomes under exactly the same convention as
baseline.py (metrics after aggregating by peak, see epiforge4/metrics.aggregate_by_peak).
The log is jsonl and can be fed straight to plot_runs.py.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
except Exception as e:                                   # noqa: BLE001
    print("PyTorch is required. This script cannot run without torch.")
    print(f"  import failed: {e}")
    print("  on Kaya: module load pytorch   or   pip install --user torch")
    sys.exit(2)

from baseline import ABLATIONS, ablate_columns
from epiforge4 import metrics as M
from epiforge4.dataset_v4 import AnchorDataset, collate, stratified_weights
from epiforge4.model_v4 import (EpiForgeV4, gene_loss, monotonicity_report,
                                peak_loss)

logger = logging.getLogger(__name__)
ROLE_IDX = {"control": 0, "activator": 1, "repressor": 2}


class TorchAnchors(Dataset):
    def __init__(self, ds: AnchorDataset):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i]


def make_collate(pad_to: Optional[int] = None):
    def f(batch):
        b = collate(batch, pad_to=pad_to)
        return {k: torch.from_numpy(v) for k, v in b.items()}
    return f


def recruit_mask(feat_names: List[str]) -> torch.Tensor:
    """
    Which features count as "recruitment information" -- the masked pass zeroes them to
    obtain Delta_background. Every column carrying dCas9 position/dose must be included,
    or Delta_background peeks at the recruitment and the counterfactual no longer holds.
    """
    pats = ("log_d_dcas9", "d_dcas9_sign", "dcas9_dose", "n_dcas9_50kb",
            "in_dcas9_peak")
    return torch.tensor([any(n == p or n.startswith(p) for p in pats)
                         for n in feat_names], dtype=torch.bool)


def gfp_col_idx(feat_names: List[str], marks: List[str]) -> torch.Tensor:
    """Column indices of gfp_<mark> for each mark (used by S1)."""
    idx = []
    for m in marks:
        want = f"gfp_{m}"
        idx.append(feat_names.index(want) if want in feat_names else 0)
    return torch.tensor(idx, dtype=torch.long)


@torch.no_grad()
def evaluate_split(model, ds: AnchorDataset, loader, device, marks, edges,
                   n_bep: int, kind: str = "peak",
                   site_classes=(), tss_bin_names=(),
                   return_raw: bool = False) -> dict:
    """
    Metrics after aggregating by peak -- the same convention as the baseline.
    A peak appearing in several anchors' neighbourhoods has its predictions averaged first.
    """
    model.eval()
    # one accumulator per chromosome and BEP
    acc = {c: np.zeros((ds.ct[c].n_peak, n_bep)) for c in ds.chroms}
    cnt = {c: np.zeros((ds.ct[c].n_peak, n_bep), dtype=np.int64)
           for c in ds.chroms}
    g_pred, g_true = [], []
    g_bep, g_y1, g_y2 = [], [], []
    g_gid, g_cid = [], []
    for b in loader:
        bt = {k: v.to(device) for k, v in b.items()}
        out = model(bt, need_gene=(kind != "peak"))
        pred = out["pred"].cpu().numpy()
        pid = b["tok_pid"].numpy()
        msk = b["tok_mask"].numpy() > 0
        ci = b["chrom_id"].numpy()
        bi = b["bep"].numpy()
        for r in range(len(pid)):
            c = ds.chroms[ci[r]]
            sel = msk[r]
            np.add.at(acc[c][:, bi[r]], pid[r][sel], pred[r][sel])
            np.add.at(cnt[c][:, bi[r]], pid[r][sel], 1)
        if kind != "peak":
            gm = b["gene_mask"].numpy() > 0
            if gm.any():
                g_pred.append(out["gene_pred"].cpu().numpy()[gm])
                g_true.append(b["gene_y"].numpy()[gm])
                _bb = (bi if gm.ndim == 1
                       else np.broadcast_to(bi[:, None], gm.shape))
                g_bep.append(_bb[gm].astype(np.int16))
                g_gid.append(b["gene_id"].numpy()[gm].astype(np.int32))
                _cc = (ci if gm.ndim == 1
                       else np.broadcast_to(ci[:, None], gm.shape))
                g_cid.append(_cc[gm].astype(np.int16))
                if "gene_y1" in b:
                    g_y1.append(b["gene_y1"].numpy()[gm])
                    g_y2.append(b["gene_y2"].numpy()[gm])

    ys, ps, mids, ds_, y1s, y2s, scs, tbs = [], [], [], [], [], [], [], []
    pids, cids = [], []
    bids = []
    n_total = n_cov = 0
    for c in ds.chroms:
        t = ds.ct[c]
        cov = cnt[c] > 0
        n_total += cov.size
        n_cov += int(cov.sum())
        p = np.zeros_like(acc[c])
        p[cov] = acc[c][cov] / cnt[c][cov]
        for bi in range(n_bep):
            s = cov[:, bi]
            if not s.any():
                continue
            ys.append(t.peak_Y[s, bi]); ps.append(p[s, bi])
            bids.append(np.full(int(s.sum()), bi, dtype=np.int16))
            pids.append(np.flatnonzero(s).astype(np.int32))
            cids.append(np.full(int(s.sum()),
                                 ds.chroms.index(c), dtype=np.int16))
            mids.append(t.peak_mark_id[s])
            ds_.append(np.abs(t.peak_d_dcas9[s]))
            y1s.append(t.peak_Y1[s, bi]); y2s.append(t.peak_Y2[s, bi])
            scs.append(t.peak_site_class[s]); tbs.append(t.peak_site_tss_bin[s])
    if not ys:
        return dict(overall=dict(n=0, r2=float("nan")), coverage=0.0)
    y = np.concatenate(ys); p = np.concatenate(ps)
    ev = M.evaluate(y, p, np.concatenate(mids), np.concatenate(ds_), marks,
                    edges, site_class=np.concatenate(scs),
                    site_class_names=site_classes,
                    tss_bin=np.concatenate(tbs), tss_bin_names=tss_bin_names)
    ev["noise_ceiling"] = M.noise_ceiling(y, np.concatenate(y1s),
                                          np.concatenate(y2s))
    if return_raw:
        # per-sample arrays for plotting. Only needed with --save-pred; no memory cost otherwise.
        ev["_raw"] = dict(
            y=y, pred=p, mark_id=np.concatenate(mids),
            dist=np.concatenate(ds_), y1=np.concatenate(y1s),
            y2=np.concatenate(y2s), bep_id=np.concatenate(bids),
            site_class=np.concatenate(scs), tss_bin=np.concatenate(tbs),
            pid=np.concatenate(pids),
            chrom_id=np.concatenate(cids))
        if g_pred:
            ev["_raw"]["gene_pred"] = np.concatenate(g_pred)
            ev["_raw"]["gene_y"] = np.concatenate(g_true)
            ev["_raw"]["gene_bep"] = np.concatenate(g_bep)
            ev["_raw"]["gene_gid"] = np.concatenate(g_gid)
            ev["_raw"]["gene_cid"] = np.concatenate(g_cid)
            if g_y1:
                ev["_raw"]["gene_y1"] = np.concatenate(g_y1)
                ev["_raw"]["gene_y2"] = np.concatenate(g_y2)
    ev["coverage"] = n_cov / max(n_total, 1)
    if g_pred:
        ev["gene"] = M.metrics(np.concatenate(g_true), np.concatenate(g_pred))
    return ev


def main():
    ap = argparse.ArgumentParser(description="train EpiForge V4")
    ap.add_argument("--config", default="configs/config_v4.yaml")
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="s2", choices=["s1", "s2", "s3"])
    ap.add_argument("--init", default=None,
                    help="load weights only (for a stage change such as s1 -> s2)")
    ap.add_argument("--resume", default=None,
                    help="full training restore: weights + optimizer + scheduler + epoch. "
                         "Use this after a job is killed by the time limit, not --init")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-steps", type=int, default=0,
                    help="maximum steps per epoch (for debugging)")
    ap.add_argument("--mark-weight", default=None,
                    choices=["none", "noise_ceiling", "snr"],
                    help="weight the loss by each mark's reliability (default noise_ceiling). "
                         "A noisy mark's peaks stay in the table as neighbourhood context, "
                         "only its label loss is pushed near zero -- a soft delete, with no "
                         "need to edit histone_marks or rebuild the tables")
    ap.add_argument("--center-bep", action="store_true",
                    help="centre the labels across BEPs, removing the site effect and GFP "
                         "noise shared by all 9 BEPs. Must match the baseline's --center-bep, "
                         "or the numbers are not comparable.")
    ap.add_argument("--freeze-encoder", action="store_true",
                    help="s3 only: freeze the shared encoder, the peak head and rho, and "
                         "train the gene side only (gene_in / agg_w / gene_tau / gene_head). "
                         "The gene head overfits by ep3; 15,022 gene tokens against 4.56M "
                         "parameters is a mismatch, and freezing cuts the effective count. "
                         "Side effect: the peak layer's output is bit-identical to s2.")
    ap.add_argument("--seed", type=int, default=0,
                    help="random seed. Re-running with a different seed is the only way to "
                         "estimate metric noise -- measure it before reporting any difference.")
    ap.add_argument("--ablate", default="none", choices=list(ABLATIONS),
                    help="drop a group of peak features and retrain. Same convention as "
                         "baseline.py, so it is directly comparable to the baseline under "
                         "the same ablation. baseline_signal matters: log_gfp/gfp_* share a "
                         "denominator with the label, and in M1 that shortcut was measured "
                         "to contribute 0.497 R^2 -- left in, the model learns it first")
    a = ap.parse_args()

    # Random seed. There was none before -- meaning not even reproducibility, let alone
    # error bars on "V4 beats GBT by 0.030".
    # Note: this makes initialisation and shuffling controlled, but cuDNN's convolutions
    # and reductions stay non-deterministic, so two runs of one seed are not bit-identical.
    import random as _random
    _random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    logger.info(f"random seed {a.seed}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    cfg = yaml.safe_load(open(a.config, encoding="utf-8", errors="ignore"))
    tc = cfg.get("train_v4", {})
    epochs = a.epochs or tc.get("epochs", 40)
    bs = a.batch_size or tc.get("batch_size", 16)
    lr = a.lr or tc.get("lr", 3e-4)
    max_tok = a.max_tokens or tc.get("max_tokens", 520)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    meta = json.load(open(Path(a.tokens) / "meta.json"))
    built = sorted({p.stem.replace("tokens_", "")
                    for p in Path(a.tokens).glob("tokens_*.npz")},
                   key=lambda c: (len(c), c))
    test_c = [c for c in meta["split"]["test_chroms"] if c in built]
    val_c = [c for c in meta["split"]["val_chroms"] if c in built]
    train_c = [c for c in built if c not in set(test_c) | set(val_c)]
    if not train_c or not val_c:
        print(f"split unusable. Built {built}, train {train_c}, val {val_c}")
        return 1
    logger.info(f"train {train_c}  val {val_c}  (test {test_c} is kept for the end, "
                f"untouched during training)")

    all_feat = meta["peak_features"]
    keep_cols = None
    if a.ablate != "none":
        keep_cols = ablate_columns(all_feat, a.ablate)
        dropped = [n for n, k in zip(all_feat, keep_cols) if not k]
        logger.info(f"ablation --ablate {a.ablate}: dropping {len(dropped)} features"
                    f" ({', '.join(dropped[:5])}"
                    f"{' ...' if len(dropped) > 5 else ''})")

    mw_mode = a.mark_weight or tc.get("mark_weight_mode", "noise_ceiling")
    tr_ds = AnchorDataset(a.tokens, train_c, max_tokens=max_tok,
                          keep_cols=keep_cols, mark_weight_mode=mw_mode,
                          reliability_floor=tc.get("reliability_floor", 0.02),
                          noise_floor=tc.get("noise_floor", 0.05),
                          center_bep=a.center_bep)
    va_ds = AnchorDataset(a.tokens, val_c, max_tokens=max_tok,
                          mark_scale=tr_ds.mark_scale, keep_cols=keep_cols,
                          mark_reliability=tr_ds.mark_reliability,
                          noise_floor=tc.get("noise_floor", 0.05),
                          center_bep=a.center_bep)
    for ln in tr_ds.reliability_report(meta["marks"]):
        logger.info(ln)

    # The feature names have to be filtered too, or recruit_mask and gfp_cols shift
    feat_names = ([n for n, k in zip(all_feat, keep_cols) if k]
                  if keep_cols is not None else all_feat)
    marks, beps, edges = meta["marks"], meta["beps"], meta["strata_edges"]
    site_classes = meta.get("site_classes") or []
    tss_bin_names = meta.get("tss_bin_names") or []
    roles = torch.tensor([ROLE_IDX.get(meta["bep_roles"][b], 0) for b in beps],
                         dtype=torch.long)
    model = EpiForgeV4(
        n_feat=tr_ds.n_feat, n_gene_feat=tr_ds.n_gene_feat,
        n_marks=len(marks), n_bep=len(beps),
        d_model=tc.get("d_model", 256), nhead=tc.get("nhead", 8),
        n_layers=tc.get("n_layers", 4), dropout=tc.get("dropout", 0.1),
        d_max_bp=float(meta["d_max_bp"]),
        recruit_cols=recruit_mask(feat_names), bep_role_idx=roles).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    logger.info(f"model parameters {n_par/1e6:.2f} M, device {dev}")

    if a.init:
        sd = torch.load(a.init, map_location=dev, weights_only=False)
        missing, unexpected = model.load_state_dict(
            sd["model"] if "model" in sd else sd, strict=False)
        logger.info(f"initialised from {a.init} ({len(missing)} missing, "
                    f"{len(unexpected)} unexpected)")

    sw = cfg["training"]["phase2"]["stratified"] if "training" in cfg else {}
    use_sampler = (sw.get("mode", "sampler") == "sampler") if sw else False
    if use_sampler:
        w = stratified_weights(tr_ds, sw.get("edges_bp", edges),
                               sw.get("weights", [1.0] * (len(edges) + 2)))
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                        num_samples=len(tr_ds), replacement=True)
        shuffle = False
    else:
        sampler, shuffle = None, True

    coll = make_collate()
    tr_ld = DataLoader(TorchAnchors(tr_ds), batch_size=bs, sampler=sampler,
                       shuffle=shuffle, num_workers=a.workers,
                       collate_fn=coll, drop_last=True)
    va_ld = DataLoader(TorchAnchors(va_ds), batch_size=bs, shuffle=False,
                       num_workers=a.workers, collate_fn=coll)

    # rho has only n_bep x 3 parameters and gradients 1-2 orders of magnitude smaller
    # than the Transformer body's (measured ~1e-4). On a shared lr, tau barely moves over
    # tens of epochs -- and tau is read as a result, so it gets its own, larger lr.
    rho_params = list(model.rho.parameters()) + [model.gene_tau, model.agg_w]
    if getattr(a, "freeze_encoder", False):
        if a.stage != "s3":
            sys.exit("--freeze-encoder only makes sense with --stage s3")
        GENE_MODS = ("gene_in", "agg_w", "gene_tau", "gene_head")
        n_tr = n_fz = 0
        for _nm, _p in model.named_parameters():
            _keep = _nm.split(".")[0] in GENE_MODS
            _p.requires_grad_(_keep)
            n_tr += _p.numel() if _keep else 0
            n_fz += 0 if _keep else _p.numel()
        logger.info(f"frozen encoder: trainable {n_tr:,} / frozen {n_fz:,} "
                    f"({n_tr/(n_tr+n_fz)*100:.1f}% trainable)")
        logger.info(f"  trainable modules: {', '.join(GENE_MODS)}")
        rho_params = [p for p in rho_params if p.requires_grad]
    rho_ids = {id(p) for p in rho_params}
    other = [p for p in model.parameters()
             if id(p) not in rho_ids and p.requires_grad]
    rho_mult = tc.get("rho_lr_mult", 50.0)
    _groups = [dict(params=other, lr=lr)]
    if rho_params:          # the rho group is empty when frozen, and AdamW rejects an empty group
        _groups.append(dict(params=rho_params, lr=lr * rho_mult,
                            weight_decay=0.0))
    opt = torch.optim.AdamW(_groups, lr=lr,
                            weight_decay=tc.get("weight_decay", 0.01))
    logger.info(f"rho parameters use a {rho_mult}x learning rate ({lr * rho_mult:.2e})")
    warm = tc.get("warmup_epochs", 3)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=([lr, lr * rho_mult] if rho_params else [lr]),
        total_steps=max(1, epochs * len(tr_ld)),
        pct_start=min(0.3, max(warm, 1) / max(epochs, 1)))
    gfp_cols = gfp_col_idx(feat_names, marks).to(dev)
    w_gene = tc.get("gene_loss_weight", 0.5)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "log.jsonl", "a", encoding="utf-8")
    best = -np.inf
    best_ep = -1
    start_ep = 0
    patience = tc.get("early_stopping_patience", 10)

    # -- resuming -------------------------------------------------------------
    # The cluster has job time limits, so a long run will be killed eventually. A resume
    # must carry optimizer and scheduler: with weights only, OneCycleLR restarts from
    # scratch and the whole learning-rate curve is misaligned.
    if a.resume:
        if not os.path.exists(a.resume):
            logger.warning(f"the file given to --resume does not exist: {a.resume}; starting fresh")
        else:
            ck = torch.load(a.resume, map_location=dev, weights_only=False)
            model.load_state_dict(ck["model"])
            if "optimizer" in ck:
                opt.load_state_dict(ck["optimizer"])
            if "scheduler" in ck:
                saved_total = ck.get("sched_total_steps")
                if saved_total and saved_total != len(tr_ld) * epochs:
                    logger.warning(
                        f"the scheduler's total_steps changed"
                        f" (checkpoint {saved_total} -> now {len(tr_ld) * epochs})."
                        f" Most likely --epochs or batch_size differs from last time -- "
                        f"the scheduler is not restored, so the lr re-anneals from this epoch.")
                else:
                    sched.load_state_dict(ck["scheduler"])
            start_ep = int(ck.get("epoch", -1)) + 1
            best = float(ck.get("best", -np.inf))
            best_ep = int(ck.get("best_ep", -1))
            if ck.get("ablate", "none") != a.ablate:
                logger.warning(
                    f"the checkpoint's ablation is {ck.get('ablate', 'none')}, now it is "
                    f"{a.ablate} -- different feature dimensions, so the weights do not fit. "
                    f"To change the ablation, train from scratch into a new --out directory.")
            if ck.get("stage") and ck["stage"] != a.stage:
                logger.warning(f"the checkpoint's stage is {ck['stage']}, now it is {a.stage}. "
                               f"A stage change should use --init, not --resume.")
            logger.info(f"resumed from {a.resume}: starting at epoch {start_ep}, "
                        f"best so far {best:.4f} (epoch {best_ep})")
            if start_ep >= epochs:
                logger.info(f"the checkpoint already reached epoch {start_ep}, "
                            f"not less than --epochs {epochs}; nothing to do. "
                            f"Raise --epochs to keep training.")
                return 0

    def save_ckpt(path: Path, ep: int):
        """
        Full checkpoint, written atomically. last.pt every epoch -- so a killed job has something to resume from.

        Write .tmp then rename: rename is atomic within one filesystem.
        Writing the target directly means a SIGKILL (slurm time limit) part-way through
        torch.save leaves a truncated last.pt, and the next --resume crashes on it.
        """
        tmp = path.with_name(path.name + ".tmp")
        torch.save(dict(
            model=model.state_dict(), optimizer=opt.state_dict(),
            scheduler=sched.state_dict(),
            sched_total_steps=len(tr_ld) * epochs,
            epoch=ep, best=best, best_ep=best_ep, stage=a.stage,
            ablate=a.ablate, center_bep=a.center_bep, seed=a.seed,
            freeze_encoder=getattr(a, 'freeze_encoder', False),
            mark_weight=mw_mode,
            mark_reliability=tr_ds.mark_reliability,
            config=cfg, meta_path=str(Path(a.tokens) / "meta.json")), tmp)
        os.replace(tmp, path)

    for ep in range(start_ep, epochs):
        model.train()
        t0 = time.time()
        tot, nb = 0.0, 0
        for step, b in enumerate(tr_ld):
            if a.limit_steps and step >= a.limit_steps:
                break
            bt = {k: v.to(dev) for k, v in b.items()}
            if a.stage == "s1":
                drop = torch.randint(0, len(marks), (bt["bep"].shape[0],),
                                     device=dev)
                pred, tgt = model.forward_s1(bt, gfp_cols, drop)
                loss = peak_loss(pred, tgt, torch.ones_like(tgt),
                                 bt["tok_mask"])
            else:
                o = model(bt, need_gene=(a.stage == "s3"))
                loss = peak_loss(o["pred"], bt["tok_y"], bt["tok_w"],
                                 bt["tok_mask"])
                if a.stage == "s3":
                    loss = loss + w_gene * gene_loss(
                        o["gene_pred"], bt["gene_y"], bt["gene_mask"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           tc.get("gradient_clip", 1.0))
            opt.step()
            sched.step()
            tot += float(loss.item()); nb += 1

        tr_loss = tot / max(nb, 1)
        if a.stage == "s1":
            rec = dict(epoch=ep, stage=a.stage, train_loss=tr_loss,
                       seconds=time.time() - t0)
            logger.info(f"ep {ep:3d}  s1 reconstruction loss {tr_loss:.4f}  "
                        f"({rec['seconds']:.0f}s)")
            score = -tr_loss
        else:
            ev = evaluate_split(model, va_ds, va_ld, dev, marks, edges,
                                len(beps), kind=a.stage,
                                site_classes=site_classes,
                                tss_bin_names=tss_bin_names)
            score = ev["overall"]["r2"]
            # s3 exists for the gene head, so the model is selected on gene-layer R^2.
            # It used to use the peak layer: once the gene head trains, the shared encoder
            # lets peak drop slightly, the score falls monotonically -> epoch 0 is always
            # chosen -> the gene head was never selected. Peak results still come from s2.
            if a.stage == "s3":
                _g = ev.get("gene") or {}
                _gr = _g.get("r2", float("nan"))
                if _gr == _gr:
                    score = _gr
            rec = dict(epoch=ep, stage=a.stage, train_loss=tr_loss,
                       val=ev, seconds=time.time() - t0)
            near = ev["by_stratum"].get("peak", {}).get("r2", float("nan"))
            far = ev["by_stratum"].get(">50kb", {}).get("r2", float("nan"))
            logger.info(
                f"ep {ep:3d}  loss {tr_loss:.4f}  val R^2 {score:.4f}  "
                f"(peak layer {near:.3f}  >50kb layer {far:.3f})  "
                f"coverage {ev['coverage']*100:.0f}%  ({rec['seconds']:.0f}s)")
        log_f.write(json.dumps(rec, default=float) + "\n")
        log_f.flush()

        improved = np.isfinite(score) and score > best
        if improved:
            best, best_ep = score, ep
        # last.pt every epoch: after a time-limit kill this is the only thing to resume from.
        # Overwritten in place, so it stays one copy (~54 MB) however many epochs run.
        save_ckpt(out / "last.pt", ep)
        if improved:
            save_ckpt(out / "best.pt", ep)
        # Optional: keep a numbered archive every N epochs. Default 0 = keep none.
        # last.pt + best.pt already cover resuming and taking the best, so numbered
        # archives only help when revisiting an intermediate state (and they accumulate).
        every = int(tc.get("save_every_n_epochs", 0) or 0)
        if every > 0 and (ep + 1) % every == 0:
            save_ckpt(out / f"epoch{ep:04d}.pt", ep)
        if not improved and ep - best_ep >= patience:
            logger.info(f"the val metric has not improved for {patience} epochs; stopping early")
            break

    log_f.close()
    print(f"\nbest epoch {best_ep}, val score {best:.4f} -> {out}/best.pt")
    if a.stage != "s1":
        for ln in monotonicity_report(model, beps):
            print(ln)
    print(f"\nthe test set has not been touched. Once the val result is confirmed, run:")
    print(f"  python eval_v4.py --config {a.config} --tokens {a.tokens} "
          f"--ckpt {out}/best.pt --out {out}/test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
