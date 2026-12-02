"""
dataset_v4.py -- the anchor-neighbourhood token-set dataset
--------------------------------------------------------------------------
One sample = (one anchor, one BEP).
An anchor's neighbourhood comes from the edges written by build_tokens.py: the
k nearest GFP peaks upstream and downstream per mark, within d_max.

Variable-length token sets -> padding + mask.
The batch contains:
  tok_x     (B, T, F)  static features of the peak tokens
  tok_mark  (B, T)     which mark each token belongs to (0-25)
  tok_dist  (B, T)     signed distance from the token to the anchor (bp)
  tok_mask  (B, T)     1 = real token, 0 = padding
  tok_y     (B, T)     label: that token's log2FC under that BEP
  tok_w     (B, T)     loss weight (per-mark sd scaling x noise weight)
  tok_pid   (B, T)     row index in the full table, for per-peak aggregation at eval
  bep       (B,)       BEP index
  anchor_*  (B,)       the anchor's dose and type
  gene_*               gene features and labels when the anchor is a TSS (masked to 0 otherwise)

Two things to keep in mind:
  1. The same peak appears in several anchors' neighbourhoods and is predicted
     several times during training -- that is fine (like overlapping windows),
     but **evaluation must aggregate per peak** first, otherwise the numbers are
     not comparable with the baseline. See metrics.aggregate_by_peak.
  2. Peaks covered by no anchor get no prediction; report them separately.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


class ChromTokens:
    """One chromosome's token table, read into memory from the npz."""

    def __init__(self, path: Path, center_bep: bool = False):
        z = np.load(path, allow_pickle=False)
        self.center_bep = center_bep
        self.peak_X = z["peak_X"]
        self.peak_Y = z["peak_Y"]
        self.peak_Y1 = z["peak_Y1"]
        self.peak_Y2 = z["peak_Y2"]
        self.peak_mark_id = z["peak_mark_id"]
        self.peak_d_dcas9 = z["peak_d_dcas9"]
        self.peak_dose = z["peak_dose"]
        # location of the nearest dCas9 site; used only in stratified reports,
        # never as model input (it is already in peak_X's near_site_* columns)
        n_pk = len(self.peak_X)
        self.peak_site_class = (z["peak_site_class"] if "peak_site_class" in z
                                else np.full(n_pk, -1, dtype=np.int64))
        self.peak_site_tss_bin = (z["peak_site_tss_bin"]
                                  if "peak_site_tss_bin" in z
                                  else np.full(n_pk, -1, dtype=np.int64))
        self.gene_X = z["gene_X"]
        self.gene_Y = z["gene_Y"]
        self.gene_Y1 = z["gene_Y1"]
        self.gene_Y2 = z["gene_Y2"]
        self.gene_expressed = z["gene_expressed"]
        self.gene_tss = z["gene_tss"]
        if center_bep:
            # cross-BEP centring: y'[t,b] = y[t,b] - mean_b(y[t,:])
            #
            # The position effect (selection bias / regression to the mean / GFP
            # strength / peak-calling artefacts) is one and the same component
            # across the 9 BEPs of a given (token, mark), so subtracting the
            # cross-BEP mean removes the whole class. It also happens to remove
            # the GFP measurement noise: the label is log2(BEP_b/GFP) and all 9
            # BEPs share that denominator.
            #
            # The cost: the 9 BEPs share one set of dCas9 sites, so **the common
            # distance decay is subtracted too**. The tau that rho learns is
            for _n in ("peak_Y", "peak_Y1", "peak_Y2",
                       "gene_Y", "gene_Y1", "gene_Y2"):
                _a = getattr(self, _n).astype(np.float32)
                if _a.ndim == 2 and _a.shape[1] > 1:
                    _a = _a - _a.mean(axis=1, keepdims=True)
                setattr(self, _n, _a)
        self.anchor_pos = z["anchor_pos"]
        self.anchor_type = z["anchor_type"]
        self.anchor_dose = z["anchor_dose"]
        e_a, e_p, e_d = z["edge_anchor"], z["edge_peak"], z["edge_dist"]
        # group by anchor: CSR-style offsets, so a neighbourhood is one slice
        n_anchor = len(self.anchor_pos)
        order = np.argsort(e_a, kind="stable")
        self.e_peak = e_p[order]
        self.e_dist = e_d[order]
        cnt = np.bincount(e_a, minlength=n_anchor)
        self.offs = np.zeros(n_anchor + 1, dtype=np.int64)
        np.cumsum(cnt, out=self.offs[1:])
        # when an anchor is a gene, the row index of that gene (aligned by TSS)
        self.anchor_gene = np.full(n_anchor, -1, dtype=np.int64)
        gsel = np.flatnonzero(self.gene_expressed.astype(bool))
        is_gene = self.anchor_type == 1
        n_g = int(is_gene.sum())
        if n_g and n_g <= len(gsel):
            # build_tokens appends the gene anchors in gene_expressed order
            self.anchor_gene[np.flatnonzero(is_gene)] = gsel[:n_g]

    @property
    def n_anchor(self) -> int:
        return len(self.anchor_pos)

    @property
    def n_peak(self) -> int:
        return len(self.peak_X)

    def neighbourhood(self, ai: int):
        a, b = self.offs[ai], self.offs[ai + 1]
        return self.e_peak[a:b], self.e_dist[a:b]


class AnchorDataset:
    """
    A set of anchors over several chromosomes. Does not subclass
    torch.utils.data.Dataset so it can be built and tested without torch;
    """

    def __init__(self, tokens_dir: str, chroms: Sequence[str],
                 max_tokens: int = 520, mark_scale: Optional[np.ndarray] = None,
                 noise_floor: float = 0.05, min_tokens: int = 4,
                 keep_cols: Optional[np.ndarray] = None,
                 mark_weight_mode: str = "noise_ceiling",
                 mark_reliability: Optional[np.ndarray] = None,
                 reliability_floor: float = 0.02,
                 center_bep: bool = False):
        """
        keep_cols: (n_feat,) boolean mask, keep only these peak feature columns.
        Used for feature ablation -- most importantly to drop log_gfp / gfp_*:
        the label is log2((BEP+pc)/(GFP+pc)), they share the denominator, and the
        model goes for that shortcut first (worth 0.497 of R2 as measured in M1).
        """
        self.keep_cols = keep_cols
        self.dir = Path(tokens_dir)
        self.meta = json.load(open(self.dir / "meta.json"))
        self.marks = self.meta["marks"]
        self.beps = self.meta["beps"]
        self.n_marks = len(self.marks)
        self.n_bep = len(self.beps)
        self.max_tokens = int(max_tokens)
        self.noise_floor = float(noise_floor)

        self.chroms: List[str] = []
        self.ct: Dict[str, ChromTokens] = {}
        for c in chroms:
            p = self.dir / f"tokens_{c}.npz"
            if not p.exists():
                logger.warning(f"{p} missing, skipping {c}")
                continue
            t = ChromTokens(p, center_bep=center_bep)
            if t.n_anchor == 0 or t.n_peak == 0:
                continue
            self.ct[c] = t
            self.chroms.append(c)
        if not self.chroms:
            raise RuntimeError(f"none of these chromosomes have data in {tokens_dir}: {list(chroms)}")

        # sample index: (chromosome, anchor, BEP). Anchors with tiny neighbourhoods are dropped.
        idx = []
        for ci, c in enumerate(self.chroms):
            t = self.ct[c]
            sizes = np.diff(t.offs)
            keep = np.flatnonzero(sizes >= min_tokens)
            for ai in keep:
                for bi in range(self.n_bep):
                    idx.append((ci, int(ai), bi))
        self.index = np.asarray(idx, dtype=np.int64)

        n_all = self.ct[self.chroms[0]].peak_X.shape[1]
        if keep_cols is not None:
            keep_cols = np.asarray(keep_cols, dtype=bool)
            if len(keep_cols) != n_all:
                raise ValueError(
                    f'keep_cols has length {len(keep_cols)} != n_features {n_all}')
            self.n_feat = int(keep_cols.sum())
        else:
            self.n_feat = n_all
        self.n_gene_feat = self.ct[self.chroms[0]].gene_X.shape[1]
        self.mark_scale = (mark_scale if mark_scale is not None
                           else self.compute_mark_scale())
        # reliability must come from the training split -- computing it on val or
        # test leaks that split's noise structure into the training weights
        self.mark_reliability = (
            mark_reliability if mark_reliability is not None
            else self.compute_mark_reliability(mark_weight_mode,
                                               reliability_floor))
        logger.info(f"AnchorDataset: {len(self.chroms)} chromosomes, "
                    f"{sum(t.n_anchor for t in self.ct.values()):,} anchors, "
                    f"{len(self.index):,} samples (anchor x BEP), "
                    f"{self.n_feat} token features")

    # -- per-mark label scale ----------------------------------------------

    def compute_mark_scale(self) -> np.ndarray:
        """
        Label standard deviation per mark. The loss is scaled by it, otherwise
        marks with a large label scale dominate the gradient -- the 25 marks

        Note this only handles scale, not reliability. Empirically the noisier
        marks have *smaller* label variance (H3K27me3 Var=0.117, ceiling -0.07;
        H3K4me3 Var=0.191, ceiling 0.40), so dividing by sd alone **rewards**
        noisy marks. Reliability is handled by compute_mark_reliability; multiply both.
        """
        s = np.ones(self.n_marks, dtype=np.float32)
        for mi in range(self.n_marks):
            vals = []
            for c in self.chroms:
                t = self.ct[c]
                sel = t.peak_mark_id == mi
                if sel.any():
                    vals.append(t.peak_Y[sel].ravel())
            if vals:
                v = np.concatenate(vals)
                sd = float(v.std())
                s[mi] = sd if sd > 1e-6 else 1.0
        return s

    def compute_mark_reliability(self, mode: str = "noise_ceiling",
                                 floor: float = 0.02) -> np.ndarray:
        """
        Per-mark reliability weight, estimated from the replicate noise.

        Goal: neither delete marks nor re-call peaks, while stopping noisy marks
        from dragging training down. The 26 marks share one encoder, and a mark
        whose labels are pure noise is not quietly ignored by the model -- it
        still contributes gradient and occupies capacity. Weighting by each
        mark's own explainable-variance fraction is a **soft delete**: the peaks
        stay in the table and still provide chromatin context as neighbourhood

        mode:
          none           all ones (old behaviour)
          noise_ceiling  weight = clip(R2_max, floor, 1), where R2_max = 1 - noise/var
                         is the explainable fraction of that mark's labels
          snr            weight = SNR/(1+SNR), gentler than noise_ceiling

        floor is not 0: zeroing a mark entirely means its output head never sees
        a gradient, its parameters can drift anywhere, and things like
        """
        rel = np.ones(self.n_marks, dtype=np.float32)
        if mode == "none":
            return rel
        for mi in range(self.n_marks):
            ys, y1s, y2s = [], [], []
            for c in self.chroms:
                t = self.ct[c]
                sel = t.peak_mark_id == mi
                if sel.any():
                    ys.append(t.peak_Y[sel].ravel())
                    y1s.append(t.peak_Y1[sel].ravel())
                    y2s.append(t.peak_Y2[sel].ravel())
            if not ys:
                continue
            y = np.concatenate(ys).astype(np.float64)
            d = (np.concatenate(y1s).astype(np.float64)
                 - np.concatenate(y2s).astype(np.float64))
            var_y = float(np.var(y))
            if var_y <= 0 or len(d) < 2:
                rel[mi] = floor
                continue
            nv = float(np.var(d)) / 4.0
            if mode == "snr":
                snr = max(var_y - nv, 0.0) / max(nv, 1e-12)
                rel[mi] = float(np.clip(snr / (1.0 + snr), floor, 1.0))
            else:
                r2max = 1.0 - nv / var_y
                rel[mi] = float(np.clip(r2max, floor, 1.0))
        return rel

    def reliability_report(self, marks: Sequence[str]) -> List[str]:
        """Print the per-mark weights -- this is what decides which marks actually train."""
        order = np.argsort(-self.mark_reliability)
        lines = ["per-mark reliability weights (from replicate noise, on the training split):",
                 f"  {'mark':<20s} {'weight':>7s} {'label sd':>9s}"]
        for mi in order:
            lines.append(f"  {marks[mi]:<20s} {self.mark_reliability[mi]:7.3f} "
                         f"{self.mark_scale[mi]:8.3f}")
        eff = float(self.mark_reliability.sum())
        lines.append(f"  weights sum to {eff:.2f} / {self.n_marks} -- "
                     f"equivalent to {eff:.1f} marks at full weight taking part in training.")
        return lines

    def noise_weight(self, c: str, pid: np.ndarray, bi: int) -> np.ndarray:
        """
        Noise weight: tokens whose replicates disagree get a lower weight.
        sigma^2(single) = (y1-y2)^2/2; this uses 1/(sigma^2 + floor), normalised to mean 1.
        Note this is **measurement noise**, not effect size -- large effects are not downweighted.
        """
        t = self.ct[c]
        d = t.peak_Y1[pid, bi] - t.peak_Y2[pid, bi]
        var = (d.astype(np.float64) ** 2) / 2.0
        w = 1.0 / (var + self.noise_floor)
        m = w.mean()
        return (w / m).astype(np.float32) if m > 0 else np.ones_like(w, dtype=np.float32)

    # -- fetching a sample --------------------------------------------------

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        ci, ai, bi = self.index[i]
        c = self.chroms[ci]
        t = self.ct[c]
        pid, dist = t.neighbourhood(ai)
        if len(pid) > self.max_tokens:
            # the edge table is already sorted by |distance|, so truncation keeps the nearest
            pid, dist = pid[:self.max_tokens], dist[:self.max_tokens]
        mark = t.peak_mark_id[pid]
        y = t.peak_Y[pid, bi]
        # three factors: per-token noise weight / that mark's label scale
        #                x that mark's reliability (noisy marks pushed near zero)
        w = (self.noise_weight(c, pid, bi) / self.mark_scale[mark]
             * self.mark_reliability[mark])
        gi = t.anchor_gene[ai]
        has_gene = gi >= 0
        return dict(
            tok_x=(t.peak_X[np.ix_(pid, np.flatnonzero(self.keep_cols))]
                   if self.keep_cols is not None else t.peak_X[pid]),
            tok_mark=mark, tok_dist=dist,
            # rho must use the distance and dose to the nearest dCas9 SITE,
            # not tok_dist (which is the distance to the anchor). 78% of anchors
            # are TSSs and 67% of those are >50 kb from every site, so tok_dist
            # would hand rho a full-strength decay factor where nothing is recruited.
            tok_dd=np.abs(t.peak_d_dcas9[pid]).astype(np.float32),
            tok_dose=t.peak_dose[pid].astype(np.float32),
            tok_y=y, tok_w=w, tok_pid=pid,
            bep=np.int64(bi),
            anchor_dose=np.float32(t.anchor_dose[ai]),
            anchor_type=np.int64(t.anchor_type[ai]),
            chrom_id=np.int64(ci),
            gene_x=(t.gene_X[gi] if has_gene
                    else np.zeros(self.n_gene_feat, dtype=np.float32)),
            gene_y=np.float32(t.gene_Y[gi, bi] if has_gene else 0.0),
            gene_mask=np.float32(1.0 if has_gene else 0.0),
            gene_id=np.int64(gi),
        )

    def distances_for_strata(self, c: str) -> np.ndarray:
        """For stratified evaluation: each peak's distance to the nearest dCas9 site (same quantity as the baseline)."""
        return np.abs(self.ct[c].peak_d_dcas9)


def collate(batch: List[dict], pad_to: Optional[int] = None) -> dict:
    """Variable-length token sets -> padding. Returns numpy; train_v4.py converts to tensors."""
    B = len(batch)
    T = pad_to or max(len(b["tok_mark"]) for b in batch)
    F = batch[0]["tok_x"].shape[1]
    out = dict(
        tok_x=np.zeros((B, T, F), dtype=np.float32),
        tok_mark=np.zeros((B, T), dtype=np.int64),
        tok_dist=np.zeros((B, T), dtype=np.float32),
        tok_dd=np.zeros((B, T), dtype=np.float32),
        tok_dose=np.zeros((B, T), dtype=np.float32),
        tok_y=np.zeros((B, T), dtype=np.float32),
        tok_w=np.zeros((B, T), dtype=np.float32),
        tok_pid=np.full((B, T), -1, dtype=np.int64),
        tok_mask=np.zeros((B, T), dtype=np.float32),
        bep=np.zeros(B, dtype=np.int64),
        anchor_dose=np.zeros(B, dtype=np.float32),
        anchor_type=np.zeros(B, dtype=np.int64),
        chrom_id=np.zeros(B, dtype=np.int64),
        gene_x=np.zeros((B, batch[0]["gene_x"].shape[0]), dtype=np.float32),
        gene_y=np.zeros(B, dtype=np.float32),
        gene_mask=np.zeros(B, dtype=np.float32),
        gene_id=np.full(B, -1, dtype=np.int64),
    )
    for i, b in enumerate(batch):
        n = min(len(b["tok_mark"]), T)
        out["tok_x"][i, :n] = b["tok_x"][:n]
        out["tok_mark"][i, :n] = b["tok_mark"][:n]
        out["tok_dist"][i, :n] = b["tok_dist"][:n]
        out["tok_dd"][i, :n] = b["tok_dd"][:n]
        out["tok_dose"][i, :n] = b["tok_dose"][:n]
        out["tok_y"][i, :n] = b["tok_y"][:n]
        out["tok_w"][i, :n] = b["tok_w"][:n]
        out["tok_pid"][i, :n] = b["tok_pid"][:n]
        out["tok_mask"][i, :n] = 1.0
        for k in ("bep", "anchor_dose", "anchor_type", "chrom_id",
                  "gene_y", "gene_mask", "gene_id"):
            out[k][i] = b[k]
        out["gene_x"][i] = b["gene_x"]
    return out


def stratified_weights(ds: AnchorDataset, edges: Sequence[int],
                       weights: Sequence[float]) -> np.ndarray:
    """
    Sampling weight per sample = the weight of the anchor's distance stratum
    (same definition as V3's sampler). Anchor-to-site distance: 0 for a dCas9
    """
    from .strata import distance_strata
    w = np.ones(len(ds.index), dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    for ci, c in enumerate(ds.chroms):
        t = ds.ct[c]
        # the anchor's own dCas9 distance: 0 for a dCas9 anchor; for a gene anchor take gene_X's log_d column
        d = np.zeros(t.n_anchor, dtype=np.float64)
        is_gene = t.anchor_type == 1
        if is_gene.any():
            gi = t.anchor_gene[is_gene]
            ok = gi >= 0
            dd = np.zeros(int(is_gene.sum()))
            # gene_X column 4 (index 3) is log10(|d|+1)
            dd[ok] = np.power(10.0, t.gene_X[gi[ok], 3]) - 1.0
            d[is_gene] = dd
        st = distance_strata(d, edges)
        sel = ds.index[:, 0] == ci
        w[sel] = weights[st[ds.index[sel, 1]]]
    return w
