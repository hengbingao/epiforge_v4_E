"""
model_v4.py -- token Transformer + FiLM + background/recruitment decomposition
--------------------------------------------------------------------------
                delta = delta_bg + rho(distance, dose) * delta_recruit

This decomposition is the core of V4 over V3. It does two things V3 could not:
  1. A readable counterfactual: delta_bg is the prediction for "same site, same
     BEP, nothing recruited". V3 had one black-box output and no way to ask.
  2. rho is constrained to fall monotonically with distance and rise with dose.
     Not learned-and-hoped-for: guaranteed by the parameterisation. So "does the
     prediction decay with distance" is no longer a test of the model (it passes
     by construction) but of **the data**: a huge fitted tau means no local effect.

The two forward passes share one encoder:
  masked pass: zero the recruitment features (dCas9 distance, dose, in-site flag) -> delta_bg
  full pass:   all features -> delta_recruit is that pass's output
final prediction = delta_bg + rho * delta_recruit.

The gate weights are not feature importances -- as in V3 the epigenomic vector
has a residual path. rho is readable (it multiplies only the recruitment term),
but delta_bg may still carry position information, so small rho alone proves little.

Needs torch. train_v4.py prints a clear message when it cannot be installed.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# -- log-spaced bins for relative distance ------------------------------------

def log_distance_bucket(dist: torch.Tensor, n_bucket: int = 32,
                        max_bp: float = 200_000.0) -> torch.Tensor:
    """
    signed distance -> bin index. n_bucket//2 bins per side, log-spaced, 0 in the middle.
    Log rather than linear: 100 bp near the site matters more than 10 kb far away.
    """
    half = n_bucket // 2
    a = dist.abs().clamp(min=1.0, max=max_bp)
    lg = torch.log(a) / math.log(max_bp)              # 0..1
    b = (lg * (half - 1)).long().clamp(0, half - 1)
    return torch.where(dist >= 0, half + b, half - 1 - b)


class FiLM(nn.Module):
    """BEP conditioning: a per-channel scale and shift."""

    def __init__(self, d_cond: int, d_model: int):
        super().__init__()
        self.to_gb = nn.Linear(d_cond, 2 * d_model)
        nn.init.zeros_(self.to_gb.weight)
        nn.init.zeros_(self.to_gb.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        g, b = self.to_gb(cond).chunk(2, dim=-1)
        return x * (1.0 + g.unsqueeze(1)) + b.unsqueeze(1)


class TokenLayer(nn.Module):
    """One layer: self-attention with a relative-distance bias, then an FFN, each followed by FiLM."""

    def __init__(self, d_model: int, nhead: int, d_cond: int,
                 dropout: float = 0.1):
        super().__init__()
        self.nhead = nhead
        self.d_head = d_model // nhead
        assert d_model % nhead == 0
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.n1 = nn.LayerNorm(d_model)
        self.n2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(4 * d_model, d_model))
        self.film1 = FiLM(d_cond, d_model)
        self.film2 = FiLM(d_cond, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cond, mask, rel_bias):
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.nhead, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.nhead, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.nhead, self.d_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = att + rel_bias                              # (B, H, T, T)
        att = att.masked_fill(mask[:, None, None, :] == 0, float("-inf"))
        att = att.softmax(dim=-1)
        att = torch.nan_to_num(att, nan=0.0)              # rows that are entirely masked
        o = (att @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.film1(self.proj(o), cond))
        x = x + self.drop(self.film2(self.ff(self.n2(x)), cond))
        return x


class Rho(nn.Module):
    """
    rho(distance, dose) in [0, 1): falls in |distance|, rises in dose.
    Guaranteed by the parameterisation, not learned from data:

        rho = sigmoid(gate_b) * exp(-|d| / tau_b) * (1 - exp(-softplus(w_b) * dose))

    tau_b = softplus(raw_tau_b) keeps it positive; each BEP has its own tau, gate
    and dose sensitivity. The fitted tau is itself a result: the effect decay length.
    """

    def __init__(self, n_bep: int, n_marks: int = 0,
                 init_tau_bp: float = 10_000.0):
        super().__init__()
        inv = math.log(math.expm1(init_tau_bp / 1000.0))      # tau is stored in kb
        self.raw_tau = nn.Parameter(torch.full((n_bep,), inv))
        self.gate = nn.Parameter(torch.zeros(n_bep))
        # k_{b,m} = softplus(raw_dose_b + u_b * v_m)
        # u and v start at 0 -> bit-identical to before, old checkpoints unaffected.
        # Low rank rather than a full n_bep x n_marks: only ~5.8 of the 26 marks
        # carry full weight, and a 0.02-weight mark with its own parameter fits noise.
        self.n_marks = int(n_marks)
        if n_marks > 0:
            # u stays 0 -> u*v = 0 at init, so the forward pass is unchanged;
            # v must be random, otherwise both factors have zero gradient at the
            # origin (a saddle point) and the optimiser can never move them.
            self.u = nn.Parameter(torch.zeros(n_bep))
            self.v = nn.Parameter(torch.randn(n_marks) * 0.1)
        self.raw_dose = nn.Parameter(torch.zeros(n_bep))

    def tau_bp(self) -> torch.Tensor:
        return F.softplus(self.raw_tau) * 1000.0

    def forward(self, dist: torch.Tensor, dose: torch.Tensor,
                bep: torch.Tensor,
                mark: Optional[torch.Tensor] = None) -> torch.Tensor:
        tau = self.tau_bp()[bep].unsqueeze(1)                 # (B, 1)
        g = torch.sigmoid(self.gate)[bep].unsqueeze(1)
        base = self.raw_dose[bep].unsqueeze(1)                # (B, 1)
        if mark is not None and getattr(self, "v", None) is not None:
            kd = F.softplus(base + self.u[bep].unsqueeze(1) * self.v[mark])
        else:
            kd = F.softplus(base)
        decay = torch.exp(-dist.abs() / tau.clamp(min=1.0))
        dz = dose.clamp(min=0)
        if dz.dim() == 1:                 # anchor level (B,) -> (B, 1)
            dz = dz.unsqueeze(1)
        dose_term = 1.0 - torch.exp(-kd * dz)
        return g * decay * dose_term


class EpiForgeV4(nn.Module):
    def __init__(self, n_feat: int, n_gene_feat: int, n_marks: int,
                 n_bep: int, n_roles: int = 3, d_model: int = 256,
                 nhead: int = 8, n_layers: int = 4, dropout: float = 0.1,
                 n_dist_bucket: int = 32, d_max_bp: float = 200_000.0,
                 recruit_cols: Optional[torch.Tensor] = None,
                 bep_role_idx: Optional[torch.Tensor] = None):
        """
        recruit_cols : (n_feat,) bool -- which features count as recruitment.
                       The masked pass zeroes them to obtain delta_bg.
        bep_role_idx : (n_bep,) long -- each BEP's role (activator/repressor).
                       The role is an **input**, so part of the activator/repressor
                       separation in the BEP embedding similarity is imposed rather
                       than discovered -- as in V3, say so when interpreting it.
        """
        super().__init__()
        self.n_marks = n_marks
        self.d_max_bp = d_max_bp
        self.n_dist_bucket = n_dist_bucket
        self.register_buffer(
            "recruit_cols",
            torch.zeros(n_feat, dtype=torch.bool) if recruit_cols is None
            else recruit_cols.bool())
        self.register_buffer(
            "bep_role_idx",
            torch.zeros(n_bep, dtype=torch.long) if bep_role_idx is None
            else bep_role_idx.long())

        self.tok_in = nn.Sequential(
            nn.LayerNorm(n_feat), nn.Linear(n_feat, d_model), nn.GELU(),
            nn.Linear(d_model, d_model))
        self.mark_emb = nn.Embedding(n_marks, d_model)
        self.dist_emb = nn.Embedding(n_dist_bucket, d_model)
        self.rel_bias = nn.Embedding(n_dist_bucket, nhead)
        nn.init.zeros_(self.rel_bias.weight)

        self.bep_emb = nn.Embedding(n_bep, d_model)
        self.role_emb = nn.Embedding(n_roles, 32)
        self.cond = nn.Sequential(
            nn.Linear(d_model + 32 + 1, d_model), nn.GELU(),
            nn.Linear(d_model, d_model))

        self.layers = nn.ModuleList([
            TokenLayer(d_model, nhead, d_model, dropout) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        # one peak-token head per mark
        self.head = nn.Parameter(torch.zeros(n_marks, d_model))
        self.head_b = nn.Parameter(torch.zeros(n_marks))
        nn.init.normal_(self.head, std=0.02)

        # n_marks=0 -> no u/v. Mark-specific dose sensitivity was tried: learnable,
        # but v anti-correlates across seeds (-0.04 / -0.45 / -0.36), so it is not
        # identifiable, and <1kb did not move. Use Rho(n_bep, n_marks) to redo it.
        self.rho = Rho(n_bep)

        # gene head: aggregate nearby tokens' predicted changes (distance-decayed) + baseline expression
        self.gene_in = nn.Sequential(
            nn.LayerNorm(n_gene_feat), nn.Linear(n_gene_feat, d_model), nn.GELU())
        self.agg_w = nn.Parameter(torch.zeros(n_marks))        # aggregation coefficient per mark
        self.gene_tau = nn.Parameter(torch.full((1,), math.log(math.expm1(10.0))))
        self.gene_head = nn.Sequential(
            nn.Linear(d_model + n_marks + 2, d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model, 1))

        # S1 self-supervision: reconstruct one mark's hidden baseline from the others
        self.recon_head = nn.Linear(d_model, n_marks)

    # -- encoding ----------------------------------------------------------

    def _cond(self, bep: torch.Tensor, dose: torch.Tensor) -> torch.Tensor:
        e = self.bep_emb(bep)
        r = self.role_emb(self.bep_role_idx[bep])
        return self.cond(torch.cat([e, r, dose.unsqueeze(-1)], dim=-1))

    def encode(self, tok_x, tok_mark, tok_dist, tok_mask, cond,
               mask_recruit: bool = False) -> torch.Tensor:
        if mask_recruit:
            tok_x = tok_x.masked_fill(self.recruit_cols.view(1, 1, -1), 0.0)
            tok_dist = torch.zeros_like(tok_dist)
        b = log_distance_bucket(tok_dist, self.n_dist_bucket, self.d_max_bp)
        x = self.tok_in(tok_x) + self.mark_emb(tok_mark) + self.dist_emb(b)
        if mask_recruit:
            # tok_dist is already zeroed -> all pairwise differences are 0, so the
            # bias is one constant vector; skip materialising the (B,T,T,H) tensor.
            mid = self.n_dist_bucket // 2
            rb = self.rel_bias.weight[mid].view(1, -1, 1, 1)
        else:
            # relative-distance bias: from the pairwise distance differences between tokens
            dd = tok_dist.unsqueeze(2) - tok_dist.unsqueeze(1)      # (B, T, T)
            rb = self.rel_bias(log_distance_bucket(
                dd, self.n_dist_bucket, self.d_max_bp))              # (B,T,T,H)
            rb = rb.permute(0, 3, 1, 2)
        for lyr in self.layers:
            x = lyr(x, cond, tok_mask, rb)
        return self.out_norm(x)

    def _token_out(self, h: torch.Tensor, tok_mark: torch.Tensor) -> torch.Tensor:
        w = self.head[tok_mark]                                      # (B, T, D)
        return (h * w).sum(-1) + self.head_b[tok_mark]

    # -- forward -----------------------------------------------------------

    def forward(self, batch: Dict[str, torch.Tensor],
                need_gene: bool = True) -> Dict[str, torch.Tensor]:
        cond = self._cond(batch["bep"], batch["anchor_dose"])
        h_bg = self.encode(batch["tok_x"], batch["tok_mark"], batch["tok_dist"],
                           batch["tok_mask"], cond, mask_recruit=True)
        h_full = self.encode(batch["tok_x"], batch["tok_mark"], batch["tok_dist"],
                             batch["tok_mask"], cond, mask_recruit=False)
        d_bg = self._token_out(h_bg, batch["tok_mark"])
        d_rec = self._token_out(h_full, batch["tok_mark"])
        # fall back to the old behaviour without tok_dd, so old checkpoints still evaluate
        _dd = batch.get("tok_dd", batch["tok_dist"])
        _ds = batch.get("tok_dose", batch["anchor_dose"])
        rho = self.rho(_dd, _ds, batch["bep"], batch.get("tok_mark"))
        pred = d_bg + rho * d_rec
        out = dict(pred=pred, delta_bg=d_bg, delta_rec=d_rec, rho=rho)
        if need_gene:
            out["gene_pred"] = self._gene(batch, pred, cond, rho)
        return out

    def _gene(self, batch, tok_pred: torch.Tensor,
              cond: torch.Tensor, rho: torch.Tensor = None) -> torch.Tensor:
        """
        gene change = MLP(baseline expression features, per-mark aggregate of nearby
        tokens' predicted changes, dose). Weights decay with token-to-anchor distance.
        """
        B, T = tok_pred.shape
        tau = F.softplus(self.gene_tau) * 1000.0
        w = torch.exp(-batch["tok_dist"].abs() / tau.clamp(min=1.0))
        w = w * batch["tok_mask"]
        contrib = tok_pred * w * F.softplus(self.agg_w)[batch["tok_mark"]]
        # aggregate per mark -> (B, n_marks)
        agg = torch.zeros(B, self.n_marks, device=tok_pred.device,
                          dtype=tok_pred.dtype)
        agg.scatter_add_(1, batch["tok_mark"], contrib)
        denom = torch.zeros_like(agg).scatter_add_(1, batch["tok_mark"], w)
        agg = agg / denom.clamp(min=1e-6)
        g = self.gene_in(batch["gene_x"])
        # For a gene anchor, anchor_dose is the nearest site's dose no matter how far
        # away: 67% of TSS anchors are >50 kb from every site yet carry a median dose
        # of 2.0. rho already combines distance and dose; use its masked mean instead.
        if rho is not None:
            m = batch["tok_mask"]
            _expo = (rho * m).sum(1) / m.sum(1).clamp(min=1e-6)
        else:
            _expo = batch["anchor_dose"]
        z = torch.cat([g + cond, agg, _expo.unsqueeze(-1),
                       batch["gene_mask"].unsqueeze(-1)], dim=-1)
        return self.gene_head(z).squeeze(-1)

    # -- S1: hide one mark's baseline signal, predict it from the others ------

    def forward_s1(self, batch: Dict[str, torch.Tensor],
                   gfp_cols: torch.Tensor, drop_mark: torch.Tensor
                   ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        gfp_cols  : (n_marks,) long -- column indices of gfp_<mark> inside tok_x
        drop_mark : (B,) long -- which mark's baseline signal to hide per sample
        -> (prediction, target), both on the hidden column.
        Uses GFP data only, no perturbation, so S1 can run on any cell type.
        """
        x = batch["tok_x"].clone()
        cols = gfp_cols[drop_mark]                                   # (B,)
        tgt = x.gather(2, cols.view(-1, 1, 1).expand(-1, x.shape[1], 1)).squeeze(-1)
        x.scatter_(2, cols.view(-1, 1, 1).expand(-1, x.shape[1], 1), 0.0)
        cond = self._cond(batch["bep"], batch["anchor_dose"])
        h = self.encode(x, batch["tok_mark"], batch["tok_dist"],
                        batch["tok_mask"], cond, mask_recruit=True)
        p = self.recon_head(h)                                       # (B, T, n_marks)
        pred = p.gather(2, drop_mark.view(-1, 1, 1)
                        .expand(-1, p.shape[1], 1)).squeeze(-1)
        return pred, tgt


# -- loss ---------------------------------------------------------------------

def peak_loss(pred: torch.Tensor, y: torch.Tensor, w: torch.Tensor,
              mask: torch.Tensor) -> torch.Tensor:
    """
    Weighted MSE. w already folds in the per-mark sd scaling (so deeply sequenced
    marks do not dominate) and the noise weight (noisy-replicate tokens downweighted).
    """
    se = (pred - y) ** 2 * w * mask
    n = (w * mask).sum().clamp(min=1e-6)
    return se.sum() / n


def gene_loss(pred: torch.Tensor, y: torch.Tensor,
              mask: torch.Tensor) -> torch.Tensor:
    se = (pred - y) ** 2 * mask
    return se.sum() / mask.sum().clamp(min=1e-6)


def monotonicity_report(model: EpiForgeV4, bep_names) -> list:
    """Print rho's fitted parameters -- tau is a result to read, not a hyperparameter."""
    with torch.no_grad():
        tau = model.rho.tau_bp().cpu().numpy()
        gate = torch.sigmoid(model.rho.gate).cpu().numpy()
        kd = F.softplus(model.rho.raw_dose).cpu().numpy()
    lines = ["fitted parameters of rho(distance, dose) -- tau is the effect decay length:",
             f"  {'BEP':<20s} {'tau (kb)':>10s} {'gate':>7s} {'dose sens.':>11s}"]
    for i, b in enumerate(bep_names):
        lines.append(f"  {b:<20s} {tau[i]/1000:9.1f} {gate[i]:7.3f} {kd[i]:11.3f}")
    v = getattr(model.rho, "v", None)
    if v is not None and float(v.abs().max()) > 1e-6:
        with torch.no_grad():
            kk = F.softplus(model.rho.raw_dose[:, None]
                            + model.rho.u[:, None] * model.rho.v[None, :])
        lines.append(f"  mark-specific dose sensitivity is on: "
                     f"range across marks {float(kk.min()):.3f}-{float(kk.max()):.3f}")
    tmax = float(tau.max()) / 1000.0
    if tmax > 20:
        lines.append(f"  tau peaks at {tmax:.0f} kb, far beyond the local scale of "
                     "recruitment -- delta_recruit and delta_bg may be inseparable.")
    else:
        lines.append(f"  tau is at most {tmax:.1f} kb, consistent with local dCas9 recruitment.")
    return lines
