"""
tokens.py -- building V4's element token tables
--------------------------------------------------------------------------
Produces four tables, written as npz per chromosome batch:

 peaks   one row = one GFP peak of one mark
         X (n, n_feat) static features / Y (n, n_bep) log2FC labels
         Y1, Y2 = each replicate's own log2FC, used for the measurement-noise ceiling
 genes   one row = one gene; X / Y as above (the label is the log2FC of TPM)
 anchors one row = one anchor (a dCas9 site or an expressed gene's TSS)
 edges   anchor -> peak token edges (signed distance), k per side per mark

Key constraints (each answering a problem V3 had):
 * peaks come only from the GFP (control) broadPeaks. Never from a BEP-treated
   sample, or the existence of the peak would leak the label. The cost: peaks
   that only appear after treatment are absent and need a separate analysis.
 * the split is held out by chromosome (chr8/chr18 test, chr9 val), not random sites.
 * bedgraphs hold raw counts, so depth-normalise by sum(value*bp) before the FC.
 * memory: the 52 GFP rasters stay resident; the 52 rasters of each treated BEP
   are loaded and released one BEP at a time. The 522 files are read once.

Does not need torch.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .annot import (SITE_CLASSES, TSS_BIN_NAMES, Annotation, strip_version,
                    tss_bins)
from .intervals import IntervalSet, load_broadpeak, subtract
from .raster import PrefixRaster, autosomes, load_chrom_sizes, load_rasters

logger = logging.getLogger(__name__)


# -- small config helpers ------------------------------------------------------

def mark_list(cfg: dict) -> List[str]:
    """25 histone marks + ATAC, in a fixed order (mark_id indexes it)."""
    return list(cfg["histone_marks"]) + [cfg.get("atac_name", "ATAC")]


def treat_beps(cfg: dict) -> List[str]:
    ctrl = cfg["control_bep"]
    return [b["name"] for b in cfg["beps"] if b["name"] != ctrl]


def bep_roles(cfg: dict) -> Dict[str, str]:
    return {b["name"]: b["role"] for b in cfg["beps"]}


def _layout(cfg: dict) -> dict:
    return cfg["data"]["layout"]


def bedgraph_path(cfg: dict, bep: str, mark: str, rep: int) -> str:
    root = cfg["data"]["source_cell"]["root"]
    lay = _layout(cfg)
    tpl = lay["atac"] if mark == cfg.get("atac_name", "ATAC") else lay["histone"]
    return os.path.join(root, tpl.format(bep=bep, mark=mark, rep=rep))


def rna_path(cfg: dict, bep: str, rep: int) -> str:
    return os.path.join(cfg["data"]["source_cell"]["root"],
                        _layout(cfg)["rna"].format(bep=bep, rep=rep))


def root_path(cfg: dict, key: str) -> str:
    return os.path.join(cfg["data"]["source_cell"]["root"], _layout(cfg)[key])


def all_bedgraph_paths(cfg: dict) -> List[str]:
    reps = _layout(cfg)["replicates"]
    beps = [b["name"] for b in cfg["beps"]]
    out = [bedgraph_path(cfg, b, m, r)
           for b in beps for m in mark_list(cfg) for r in reps]
    out += [root_path(cfg, "dcas9_chip"), root_path(cfg, "dcas9_input")]
    return out


# -- RNA ---------------------------------------------------------------------

def load_rna(cfg: dict, bep: str) -> pd.Series:
    """Mean TPM of the two replicates, indexed by version-stripped gene_id."""
    reps = _layout(cfg)["replicates"]
    series = []
    for r in reps:
        p = rna_path(cfg, bep, r)
        if not os.path.exists(p):
            logger.warning(f"RNA file missing: {p}")
            continue
        df = pd.read_csv(p, sep="\t")
        gid = df.columns[0]
        tpm = df.columns[1]
        s = df[[gid, tpm]].copy()
        s[gid] = s[gid].astype(str).map(strip_version)
        series.append(s.groupby(gid)[tpm].mean())
    if not series:
        return pd.Series(dtype=float)
    return pd.concat(series, axis=1).mean(axis=1)


def load_rna_reps(cfg: dict, bep: str) -> List[pd.Series]:
    out = []
    for r in _layout(cfg)["replicates"]:
        p = rna_path(cfg, bep, r)
        if not os.path.exists(p):
            out.append(pd.Series(dtype=float))
            continue
        df = pd.read_csv(p, sep="\t")
        gid, tpm = df.columns[0], df.columns[1]
        s = df[[gid, tpm]].copy()
        s[gid] = s[gid].astype(str).map(strip_version)
        out.append(s.groupby(gid)[tpm].mean())
    return out


# -- building ------------------------------------------------------------------

@dataclass
class BuildStats:
    chrom: str
    n_peak: int = 0
    n_gene: int = 0
    n_anchor: int = 0
    n_edge: int = 0
    per_mark: Dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0


class TokenBuilder:
    def __init__(self, cfg: dict, chroms: Sequence[str],
                 d_max: Optional[float] = None, n_workers: int = 8):
        self.cfg = cfg
        self.chroms = list(chroms)
        self.marks = mark_list(cfg)
        self.n_marks = len(self.marks)
        self.ctrl = cfg["control_bep"]
        self.beps = treat_beps(cfg)
        self.roles = bep_roles(cfg)
        self.reps = list(_layout(cfg)["replicates"])
        rc = cfg["raster"]
        self.bin_size = int(rc["bin_size"])
        self.norm_total = float(rc.get("norm_total") or 0.0)
        self.pc = float(rc.get("pseudocount", 1.0))
        tk = cfg["tokens"]
        self.d_max = float(d_max if d_max is not None else tk["d_max_bp"])
        self.k_up = int(tk["k_up"])
        self.k_down = int(tk["k_down"])
        self.min_tpm = float(tk["anchors"]["min_tpm"])
        self.n_workers = n_workers

        self.chrom_sizes = load_chrom_sizes(cfg["data"]["genome"]["chrom_sizes"])

        # annotation
        g = cfg["data"]["genome"]
        self.annot = Annotation(
            gtf_path=g["annotation_gtf"], cpg_bed=g.get("cpg_bed"),
            chromhmm_bed=root_path(cfg, "chromhmm"),
            chromhmm_states=cfg.get("chromatin_states", ()),
            keep_chroms=self.chroms,
            promoter_up=tk["promoter_up"], promoter_down=tk["promoter_down"])

        self.blacklist = IntervalSet.from_bed(g.get("blacklist"), merge=True,
                                             keep_chroms=self.chroms)
        self.peaks_by_mark = self._load_gfp_peaks()
        self.peak_sets = {m: IntervalSet(df[["chrom", "start", "end"]].copy(),
                                         merge=True)
                          for m, df in self.peaks_by_mark.items()}
        self.dcas9, self.dcas9_set = self._load_dcas9()
        self.gene_types = list(cfg.get("gene_types", []))

    # -- loading: GFP peaks / dCas9 ------------------------------------------

    @staticmethod
    def split_wide_peaks(df: pd.DataFrame, min_width: int, segment_bp: int,
                         max_segments: int) -> pd.DataFrame:
        """
        Split wide peaks into segments; narrow ones stay as one.
        New columns: parent_start / parent_end (the original peak), seg_i, n_seg.
        A segment inherits the peak's signal / qvalue (MACS2 gives one value per
        peak; the real signal inside a segment is computed from the bedgraph into
        """
        if df.empty:
            for c in ("parent_start", "parent_end", "seg_i", "n_seg"):
                df[c] = np.zeros(0, dtype=np.int64)
            return df
        s = df["start"].to_numpy(dtype=np.int64)
        e = df["end"].to_numpy(dtype=np.int64)
        w = e - s
        n_seg = np.where(w >= min_width,
                         np.minimum(np.ceil(w / segment_bp).astype(np.int64),
                                    max_segments),
                         1)
        n_seg = np.maximum(n_seg, 1)
        rep = np.repeat(np.arange(len(df)), n_seg)
        seg_i = np.concatenate([np.arange(k) for k in n_seg]) \
            if len(n_seg) else np.zeros(0, dtype=np.int64)
        ns_rep = n_seg[rep]
        ps, pe = s[rep], e[rep]
        # segment boundaries split the peak width evenly, so the ends cover it exactly and segments do not overlap
        pw = (pe - ps)
        new_s = ps + (pw * seg_i) // ns_rep
        new_e = ps + (pw * (seg_i + 1)) // ns_rep
        out = df.iloc[rep].reset_index(drop=True).copy()
        out["parent_start"] = ps
        out["parent_end"] = pe
        out["seg_i"] = seg_i
        out["n_seg"] = ns_rep
        out["start"] = new_s
        out["end"] = new_e
        out["width"] = new_e - new_s
        return out[out["width"] > 0].reset_index(drop=True)

    def _maybe_split(self, m: str, df: pd.DataFrame) -> pd.DataFrame:
        ps = (self.cfg["data"].get("peak_split") or {})
        if not ps.get("enabled", False):
            # fill these columns even when not splitting, so downstream code has one path
            df = df.copy()
            df["parent_start"] = df["start"]
            df["parent_end"] = df["end"]
            df["seg_i"] = 0
            df["n_seg"] = 1
            return df
        n0 = len(df)
        out = self.split_wide_peaks(df, int(ps.get("min_width", 3000)),
                                    int(ps.get("segment_bp", 1000)),
                                    int(ps.get("max_segments", 20)))
        if n0:
            n_split = int((out["n_seg"] > 1).sum())
            logger.info(f"{m:20s} peak splitting: {n0:,} peaks -> {len(out):,} tokens"
                        f" ({n_split:,} from wide peaks that were split)")
        return out

    def _load_gfp_peaks(self) -> Dict[str, pd.DataFrame]:
        from . import peakfiles
        pc = self.cfg["data"]["peak_calling"]
        root = self.cfg["data"]["source_cell"]["root"]
        files = peakfiles.resolve(root, pc, self.marks)
        out: Dict[str, pd.DataFrame] = {}
        for m in self.marks:
            fs = files.get(m, [])
            if not fs:
                logger.warning(f"{m}: no GFP broadPeak file found -- skipping this mark")
                out[m] = pd.DataFrame(columns=["chrom", "start", "end", "signal",
                                               "qvalue", "width"])
                continue
            dfs = [load_broadpeak(str(f), min_signal=pc.get("min_signal", 0.0),
                                  min_width=pc.get("min_width", 0),
                                  max_width=pc.get("max_width", 0),
                                  keep_chroms=self.chroms,
                                  min_qvalue=pc.get("min_qvalue", 0.0))
                   for f in fs]
            df = pd.concat(dfs, ignore_index=True) if dfs else dfs
            if pc.get("drop_blacklist", True):
                df = subtract(df, self.blacklist)
            n_raw = len(df)
            # keep the strongest fraction per mark, by that mark's own signalValue quantile.
            # Fairer than a global min_signal: MACS2's signalValue is on a different
            # scale for narrow peaks and broad domains, and an absolute threshold can cut some marks to a few dozen peaks.
            top = float(pc.get("keep_top_frac", 0.0) or 0.0)
            col = pc.get("filter_by", "qvalue")
            if col not in ("qvalue", "signal"):
                raise ValueError(f"peak_calling.filter_by must be qvalue "
                                 f"or signal, got {col!r}")
            if 0 < top < 1.0 and n_raw > 0:
                sig = df[col].to_numpy(dtype=np.float64)
                ok = np.isfinite(sig)
                if ok.any():
                    thr = np.nanpercentile(sig[ok], 100.0 * (1.0 - top))
                    df = df[~ok | (sig >= thr)].reset_index(drop=True)
            logger.info(f"{m:20s} {len(fs)} files, {len(df):>7,} peaks"
                        + (f" ({n_raw:,} before the quantile filter)" if len(df) != n_raw
                           else "")
                        + f" (restricted to {len(self.chroms)} chromosomes)")
            df = self._maybe_split(m, df)
            out[m] = df.sort_values(["chrom", "start"]).reset_index(drop=True)
        return out

    def _load_dcas9(self) -> Tuple[pd.DataFrame, IntervalSet]:
        """
        dCas9 sites. BED3 / broadPeak(9) / narrowPeak(10) are auto-detected.

        With 9 or 10 columns we gain three things:
          * qValue -> filter false-positive sites. This matters more than it looks:
            one false site makes nearby peaks count as "near" samples and directly
            pollutes what rho(distance) learns, with no way for the model to tell.
          * signalValue -> MACS2's fold enrichment (local lambda model), an
            independent estimate from our own ChIP/Input ratio; the model gets both.
          * summit (narrowPeak column 10) -> the actual binding point. dCas9 binds
            at a point, so a peak midpoint is off by hundreds of bp.
        """
        from .intervals import load_peaks_auto
        p = root_path(self.cfg, "dcas9_peaks")
        if not os.path.exists(p):
            logger.error(f"dCas9 peak file missing: {p}")
            return (pd.DataFrame(columns=["chrom", "start", "end", "dose",
                                          "summit", "macs2_signal",
                                          "macs2_qvalue"]),
                    IntervalSet())
        df = load_peaks_auto(p, keep_chroms=self.chroms)
        n_cols = int(df["n_cols"].iloc[0]) if len(df) else 3
        fmt = {3: "BED3", 9: "broadPeak", 10: "narrowPeak"}.get(n_cols, "?")
        df = df.rename(columns={"signal": "macs2_signal",
                                "qvalue": "macs2_qvalue"})
        tk = self.cfg["tokens"]
        n0 = len(df)
        lo_q = float(tk.get("dcas9_min_qvalue", 0.0) or 0.0)
        if lo_q > 0 and n0:
            keep = df["macs2_qvalue"].isna() | (df["macs2_qvalue"] >= lo_q)
            df = df[keep].reset_index(drop=True)
        top_q = float(tk.get("dcas9_keep_top_frac", 0.0) or 0.0)
        if 0 < top_q < 1.0 and len(df):
            q = df["macs2_qvalue"].to_numpy(dtype=np.float64)
            ok = np.isfinite(q)
            if ok.any():
                thr = np.nanpercentile(q[ok], 100.0 * (1.0 - top_q))
                df = df[~ok | (q >= thr)].reset_index(drop=True)
        df["dose"] = np.nan        # filled from ChIP/Input in build()
        msg = f"dCas9 sites: {len(df):,} ({fmt} format"
        if len(df) != n0:
            msg += f", quality filter {n0:,} -> {len(df):,}"
        msg += ", after restricting chromosomes)"
        logger.info(msg)
        if n_cols == 3:
            logger.info("  the dCas9 peaks are BED3 -- no qValue to filter false"
                        " positives with, and no summit for positioning.")
            logger.info("  switching to macs2 --call-summits narrowPeak would make"
                        " the distance to the site several hundred bp more precise,")
            logger.info("  which is exactly the scale rho(distance) resolves inside 1 kb.")
        elif n_cols == 9:
            logger.info("  broadPeak has no summit column, so the interval midpoint"
                        " is used. dCas9 binds at a point; narrowPeak"
                        " (--call-summits) positions it better.")
        if len(df):
            w = df["width"].to_numpy()
            logger.info(f"  site width 5/50/95% = "
                        f"{np.percentile(w, 5):.0f}/{np.percentile(w, 50):.0f}/"
                        f"{np.percentile(w, 95):.0f} bp")
            if np.isfinite(df["macs2_qvalue"]).any():
                q = df["macs2_qvalue"].to_numpy(dtype=np.float64)
                q = q[np.isfinite(q)]
                logger.info(f"  MACS2 qValue 5/50/95% = "
                            f"{np.percentile(q, 5):.1f}/"
                            f"{np.percentile(q, 50):.1f}/"
                            f"{np.percentile(q, 95):.1f}")
        return df, IntervalSet(df[["chrom", "start", "end"]].copy(), merge=True)

    # -- feature names --------------------------------------------------------

    def peak_feature_names(self) -> List[str]:
        names = ["log_gfp", "log_width", "log_peak_signal", "peak_qvalue",
                 "log_d_dcas9", "d_dcas9_sign", "dcas9_dose",
                 "n_dcas9_50kb", "in_dcas9_peak",
                 # when a peak is cut into bins, log_width becomes the segment width,
                 # so the model is told separately how wide the parent peak was and
                 # where the segment sits in it (domain edge vs centre may respond
                 "parent_log_width", "seg_frac", "n_seg"]
        names += self.annot.feature_names()
        names += [f"gfp_{m}" for m in self.marks]      # baseline signal of each mark over this interval
        names += [f"ov_{m}" for m in self.marks]       # overlap fraction with each mark's GFP peaks
        # Where the nearest dCas9 site itself falls (promoter/exon/intron/..., how far to the TSS).
        # This annotates the site, not the peak -- "recruitment happened at a
        # promoter" and "recruitment happened in an intron" should not act alike.
        names += [f"near_{n}" for n in self.annot.site_feature_names()]
        return names

    def gene_feature_names(self) -> List[str]:
        names = ["log_tpm_gfp", "log_gene_length", "strand_minus",
                 "log_d_dcas9", "d_dcas9_sign", "dcas9_dose", "n_dcas9_50kb"]
        names += self.annot.feature_names()
        names += [f"prom_gfp_{m}" for m in self.marks]
        names += [f"prom_ov_{m}" for m in self.marks]
        names += [f"gtype_{t}" for t in self.gene_types] + ["gtype_other"]
        # location of the nearest dCas9 site
        names += [f"near_{n}" for n in self.annot.site_feature_names()]
        # Where that dCas9 site sits relative to **this gene itself**. The near_*
        # features above describe where the site falls inside *some* gene (the
        # nearest one), which is often a different gene; for predicting RNA it is
        # this one that matters: dCas9 on the target's promoter vs inside a neighbour.
        names += ["site_in_own_promoter", "site_in_own_body",
                  "site_own_tss_log_dist", "site_own_tss_side",
                  "site_targets_this_gene"]
        return names

    def site_feature_names(self) -> List[str]:
        """Column names of the dCas9 site table's own features."""
        # macs2_* only have values when the peak file has 9/10 columns, else 0.
        # They and our own dose (ChIP/Input interval ratio) are two independent
        # enrichment estimates -- MACS2 uses a local lambda model and is more robust; the ratio is more direct.
        return (["dose", "log_width", "n_dcas9_50kb",
                 "log_macs2_signal", "macs2_qvalue"]
                + self.annot.site_feature_names()
                + self.annot.feature_names()
                + [f"gfp_{m}" for m in self.marks])

    # -- main flow -------------------------------------------------------------

    def build(self, out_dir: str) -> List[BuildStats]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()

        # 1. resident rasters: 26x2 for GFP + dCas9 ChIP/Input
        gfp_paths = [bedgraph_path(self.cfg, self.ctrl, m, r)
                     for m in self.marks for r in self.reps]
        dc_paths = [root_path(self.cfg, "dcas9_chip"), root_path(self.cfg, "dcas9_input")]
        base_r = load_rasters(gfp_paths + dc_paths, bin_size=self.bin_size,
                              norm_total=self.norm_total, keep_chroms=self.chroms,
                              n_workers=self.n_workers)
        chip = base_r[dc_paths[0]]
        inp = base_r[dc_paths[1]]

        # 2. dCas9 dose: log2((ChIP+pc)/(Input+pc)), over the peak intervals
        dc = self.dcas9
        if len(dc):
            dose = np.zeros(len(dc), dtype=np.float32)
            for chrom, g in dc.groupby("chrom", sort=False):
                s, e = g["start"].to_numpy(), g["end"].to_numpy()
                c = chip.mean_many(chrom, s, e)
                i = inp.mean_many(chrom, s, e)
                dose[g.index.to_numpy()] = np.log2((c + self.pc) / (i + self.pc))
            dc["dose"] = dose
            lo = float(self.cfg["tokens"].get("dcas9_min_dose", 0.0) or 0.0)
            if lo > 0:
                n0 = len(dc)
                dc = dc[dc["dose"] >= lo].reset_index(drop=True)
                logger.info(f"dCas9 sites filtered by dose >= {lo}: {n0:,} -> {len(dc):,}")
                self.dcas9 = dc
                self.dcas9_set = IntervalSet(dc[["chrom", "start", "end"]].copy(),
                                             merge=True)
            logger.info(f"dCas9 dose log2(ChIP/Input): "
                        f"median {np.median(dc['dose']):.2f}, "
                        f"5-95% {np.percentile(dc['dose'], 5):.2f}"
                        f"-{np.percentile(dc['dose'], 95):.2f}")

        # 2a. filter peaks by their actual GFP signal.
        # It has to happen here: after the GFP rasters are loaded and before the labels.
        self._filter_peaks_by_gfp(base_r)

        # 2b. where each dCas9 site itself falls (promoter/exon/intron/..., distance to TSS).
        # Must come after the dose and before the static tables -- peak and gene features both reference it.
        self._build_site_table(base_r)

        # 3. RNA (genome-wide, not per chromosome)
        rna_gfp = load_rna(self.cfg, self.ctrl)
        rna_bep = {b: load_rna(self.cfg, b) for b in self.beps}
        rna_gfp_reps = load_rna_reps(self.cfg, self.ctrl)
        rna_bep_reps = {b: load_rna_reps(self.cfg, b) for b in self.beps}
        logger.info(f"RNA: GFP has {len(rna_gfp):,} genes, "
                    f"{len(rna_bep)} treated BEPs")

        # 4. static tables per chromosome (features + anchors + edges); labels come in step 5
        tables = {c: self._static_tables(c, base_r) for c in self.chroms}

        # 5. labels: load that BEP's 52 rasters, compute, then release
        for bi, bep in enumerate(self.beps):
            paths = [bedgraph_path(self.cfg, bep, m, r)
                     for m in self.marks for r in self.reps]
            t1 = time.time()
            rr = load_rasters(paths, bin_size=self.bin_size,
                              norm_total=self.norm_total, keep_chroms=self.chroms,
                              n_workers=self.n_workers)
            for c in self.chroms:
                self._fill_peak_labels(tables[c], c, bi, bep, base_r, rr)
            del rr
            logger.info(f"[{bi+1}/{len(self.beps)}] {bep} labels done"
                        f" ({time.time() - t1:.0f}s)")

        # 6. gene labels + write to disk
        stats = []
        for c in self.chroms:
            T = tables[c]
            self._fill_gene_labels(T, rna_gfp, rna_bep, rna_gfp_reps, rna_bep_reps)
            stats.append(self._save(out, c, T))
        self._save_meta(out, stats)
        logger.info(f"table building finished in {time.time() - t0:.0f}s -> {out}")
        return stats

    # -- static tables ----------------------------------------------------------

    def _static_tables(self, chrom: str, base_r: Dict[str, PrefixRaster]) -> dict:
        t0 = time.time()
        # --- peak token ---
        frames = []
        for mi, m in enumerate(self.marks):
            df = self.peaks_by_mark[m]
            sub = df[df["chrom"] == chrom]
            if len(sub) == 0:
                continue
            sub = sub.copy()
            sub["mark_id"] = mi
            frames.append(sub[["chrom", "start", "end", "signal", "qvalue",
                               "width", "mark_id", "parent_start",
                               "parent_end", "seg_i", "n_seg"]])
        if frames:
            P = pd.concat(frames, ignore_index=True)
        else:
            P = pd.DataFrame(columns=["chrom", "start", "end", "signal",
                                      "qvalue", "width", "mark_id",
                                      "parent_start", "parent_end",
                                      "seg_i", "n_seg"])
        n = len(P)
        starts = P["start"].to_numpy(dtype=np.int64) if n else np.zeros(0, np.int64)
        ends = P["end"].to_numpy(dtype=np.int64) if n else np.zeros(0, np.int64)
        mark_id = P["mark_id"].to_numpy(dtype=np.int64) if n else np.zeros(0, np.int64)

        # baseline signal of each mark (mean of the two replicates) and the overlap fraction with each mark's peak set
        gfp_sig = np.zeros((n, self.n_marks), dtype=np.float32)
        ov = np.zeros((n, self.n_marks), dtype=np.float32)
        for mi, m in enumerate(self.marks):
            reps = [base_r[bedgraph_path(self.cfg, self.ctrl, m, r)]
                    for r in self.reps]
            vals = [r.mean_many(chrom, starts, ends) for r in reps]
            gfp_sig[:, mi] = np.mean(vals, axis=0) if vals else 0.0
            ov[:, mi] = self.peak_sets[m].overlap_frac(chrom, starts, ends)

        own = gfp_sig[np.arange(n), mark_id] if n else np.zeros(0, np.float32)
        d_dc, dose, n50, in_dc, site_row = self._dcas9_features(
            chrom, (starts + ends) // 2)
        annot_f = self.annot.features(chrom, starts, ends) if n else \
            np.zeros((0, len(self.annot.feature_names())), dtype=np.float32)
        # the nearest dCas9 site's own location features
        near_site = self._site_annot_rows(site_row)

        sig = P["signal"].to_numpy(dtype=np.float64) if n else np.zeros(0)
        qv = P["qvalue"].to_numpy(dtype=np.float64) if n else np.zeros(0)
        if n:
            p_s = P["parent_start"].to_numpy(dtype=np.int64)
            p_e = P["parent_end"].to_numpy(dtype=np.int64)
            seg_i = P["seg_i"].to_numpy(dtype=np.float64)
            n_sg = np.maximum(P["n_seg"].to_numpy(dtype=np.float64), 1.0)
            # relative position of the segment midpoint inside the parent peak: 0=start, 1=end, 0.5 when not split
            seg_frac = np.where(n_sg > 1, (seg_i + 0.5) / n_sg, 0.5)
            parent_lw = np.log10(np.maximum(p_e - p_s, 1))
        else:
            seg_frac = parent_lw = n_sg = np.zeros(0)
        Xp = np.column_stack([
            np.log2(own + self.pc),
            np.log10(np.maximum(ends - starts, 1)),
            np.log1p(np.nan_to_num(sig, nan=0.0)),
            np.nan_to_num(qv, nan=0.0),
            np.log10(np.abs(d_dc) + 1.0),
            np.sign(d_dc),
            dose, n50, in_dc,
            parent_lw, seg_frac, n_sg,
            annot_f, np.log2(gfp_sig + self.pc), ov, near_site,
        ]).astype(np.float32) if n else np.zeros(
            (0, len(self.peak_feature_names())), dtype=np.float32)

        # --- gene token ---
        # keep _gidx = the global row index into self.annot.genes. site_gene_row
        # stores global row indices, so "is the nearest gene this gene" needs the same numbering.
        G = (self.annot.genes[self.annot.genes["chrom"] == chrom]
             .reset_index(drop=False).rename(columns={"index": "_gidx"}))
        ng = len(G)
        tss = G["tss"].to_numpy(dtype=np.int64) if ng else np.zeros(0, np.int64)
        up, dn = self.annot.promoter_up, self.annot.promoter_down
        minus = (G["strand"] == "-").to_numpy() if ng else np.zeros(0, bool)
        ps = np.where(minus, tss - dn, tss - up)
        pe = np.where(minus, tss + up, tss + dn)
        ps = np.maximum(ps, 0)
        prom_sig = np.zeros((ng, self.n_marks), dtype=np.float32)
        prom_ov = np.zeros((ng, self.n_marks), dtype=np.float32)
        for mi, m in enumerate(self.marks):
            reps = [base_r[bedgraph_path(self.cfg, self.ctrl, m, r)]
                    for r in self.reps]
            vals = [r.mean_many(chrom, ps, pe) for r in reps]
            prom_sig[:, mi] = np.mean(vals, axis=0) if vals else 0.0
            prom_ov[:, mi] = self.peak_sets[m].overlap_frac(chrom, ps, pe)
        gd_dc, gdose, gn50, _, g_site_row = self._dcas9_features(chrom, tss)
        g_annot = self.annot.features(chrom, ps, pe) if ng else \
            np.zeros((0, len(self.annot.feature_names())), dtype=np.float32)
        g_near_site = self._site_annot_rows(g_site_row)
        g_own_site = self._site_vs_own_gene(chrom, G, tss, minus, ps, pe,
                                            g_site_row)
        gt = G["gene_type"].to_numpy() if ng else np.zeros(0, dtype=object)
        gt_oh = np.zeros((ng, len(self.gene_types) + 1), dtype=np.float32)
        for i, t in enumerate(self.gene_types):
            gt_oh[:, i] = (gt == t)
        gt_oh[:, -1] = ~np.isin(gt, self.gene_types) if ng else 0

        return dict(
            chrom=chrom,
            peak_df=P, peak_X=Xp, peak_starts=starts, peak_ends=ends,
            peak_mark_id=mark_id, peak_d_dcas9=d_dc, peak_dose=dose,
            peak_gfp_own=own, peak_site_row=site_row,
            peak_site_class=self._site_col(site_row, self.site_class,
                                           len(SITE_CLASSES) - 1),
            peak_site_tss_bin=self._site_col(site_row, self.site_tss_bin, 0),
            peak_Y=np.zeros((n, len(self.beps)), dtype=np.float32),
            peak_Y1=np.zeros((n, len(self.beps)), dtype=np.float32),
            peak_Y2=np.zeros((n, len(self.beps)), dtype=np.float32),
            gene_df=G, gene_tss=tss, gene_site_row=g_site_row,
            gene_site_class=self._site_col(g_site_row, self.site_class,
                                           len(SITE_CLASSES) - 1),
            gene_site_tss_bin=self._site_col(g_site_row, self.site_tss_bin, 0),
            gene_X_static=(gd_dc, gdose, gn50, minus, g_annot, prom_sig,
                           prom_ov, gt_oh, g_near_site, g_own_site),
            _t0=t0,
        )

    # -- reading the site features -----------------------------------------------

    def _site_annot_rows(self, site_row: np.ndarray) -> np.ndarray:
        """Take the nearest site's location features by row index; zero when there is no site (-1)."""
        nf = len(self.annot.site_feature_names())
        out = np.zeros((len(site_row), nf), dtype=np.float32)
        ok = site_row >= 0
        if ok.any():
            out[ok] = self.site_annot_X[site_row[ok]]
        return out

    @staticmethod
    def _site_col(site_row: np.ndarray, col: np.ndarray, fill) -> np.ndarray:
        out = np.full(len(site_row), fill, dtype=np.int64)
        ok = site_row >= 0
        if ok.any():
            out[ok] = col[site_row[ok]]
        return out

    def _site_vs_own_gene(self, chrom: str, G, tss, minus, ps, pe,
                          site_row: np.ndarray) -> np.ndarray:
        """
        Where the nearest dCas9 site sits relative to **this gene itself**.
        near_* describes where the site falls inside the *nearest* gene, which is
        often not this one; for RNA prediction "dCas9 on this gene's promoter" is the signal that matters.
        -> (ng, 5): inside this gene's promoter / inside its body / log distance to
                     its TSS / direction / whether the nearest gene is this gene
        """
        ng = len(G)
        out = np.zeros((ng, 5), dtype=np.float32)
        if ng == 0 or len(self.dcas9) == 0:
            return out
        ok = site_row >= 0
        if not ok.any():
            return out
        rows = site_row[ok]
        s = self.dcas9["start"].to_numpy(dtype=np.int64)[rows]
        e = self.dcas9["end"].to_numpy(dtype=np.int64)[rows]
        mid = (s + e) // 2
        g_start = G["start"].to_numpy(dtype=np.int64)[ok]
        g_end = G["end"].to_numpy(dtype=np.int64)[ok]
        in_prom = (mid >= ps[ok]) & (mid < pe[ok])
        in_body = (mid >= g_start) & (mid < g_end)
        raw = (mid - tss[ok]).astype(np.float64)
        signed = np.where(minus[ok], -raw, raw)       # negative = upstream, positive = downstream
        # is the nearest gene this gene (site_gene_row and _gidx are both global gene-table rows)
        gi_global = G["_gidx"].to_numpy(dtype=np.int64)[ok]
        same = (self.site_gene_row[rows] == gi_global).astype(np.float32)
        out[ok] = np.column_stack([
            in_prom.astype(np.float32), in_body.astype(np.float32),
            np.log10(np.abs(signed) + 1.0), np.sign(signed), same,
        ]).astype(np.float32)
        return out

    def _dcas9_features(self, chrom: str, pos: np.ndarray):
        """
        -> (signed distance, dose of the nearest site, number of sites within 50 kb,
            whether inside a site, global row index of the nearest site in self.dcas9).
        The last one is used to pull that site's own location features.
        """
        pos = np.asarray(pos, dtype=np.int64)
        n = len(pos)
        if n == 0:
            z = np.zeros(0, dtype=np.float32)
            return (np.zeros(0, dtype=np.float64), z, z, z,
                    np.zeros(0, dtype=np.int64))
        dc = self.dcas9
        sub = dc[dc["chrom"] == chrom]
        if len(sub) == 0:
            return (np.full(n, self.d_max * 10, dtype=np.float64),
                    np.zeros(n, np.float32), np.zeros(n, np.float32),
                    np.zeros(n, np.float32), np.full(n, -1, dtype=np.int64))
        # use the unmerged site table (it keeps dose), sorted by start for nearest-neighbour search.
        # Distances are measured to the summit: narrowPeak gives the real binding
        # point, while broadPeak/BED3 degrade the summit to the interval midpoint.
        # dCas9 binds at a point, so using interval edges would make "inside the
        # peak = distance 0" span the whole peak width -- hundreds of bp of error
        # for a 500 bp site, exactly the scale rho(distance) has to resolve.
        s = sub["start"].to_numpy(dtype=np.int64)
        e = sub["end"].to_numpy(dtype=np.int64)
        smt = (sub["summit"].to_numpy(dtype=np.int64) if "summit" in sub
               else (s + e) // 2)
        d_arr = sub["dose"].to_numpy(dtype=np.float64)
        gidx = sub.index.to_numpy(dtype=np.int64)
        order = np.argsort(smt)
        s, e, smt = s[order], e[order], smt[order]
        d_arr = np.nan_to_num(d_arr[order], nan=0.0)
        gidx = gidx[order]
        m = len(smt)
        j = np.searchsorted(smt, pos, side="right") - 1
        cand = np.stack([np.clip(j, 0, m - 1), np.clip(j + 1, 0, m - 1)], axis=1)
        dd = (pos[:, None] - smt[cand]).astype(np.float64)
        pick = np.argmin(np.abs(dd), axis=1)
        r = np.arange(n)
        best = cand[r, pick]
        dist = dd[r, pick].astype(np.float64)
        # number of sites within 50 kb. Must use smt: s was reordered by summit
        # and is no longer monotone, so searchsorted on it would be wrong.
        lo = np.searchsorted(smt, pos - 50000, side="left")
        hi = np.searchsorted(smt, pos + 50000, side="right")
        # "inside a site" is an interval test, not dist==0 -- the distance is now
        # the exact distance to the summit and is almost never exactly zero.
        in_pk = ((pos >= s[best]) & (pos < e[best])).astype(np.float32)
        return (dist, d_arr[best].astype(np.float32),
                (hi - lo).astype(np.float32), in_pk, gidx[best])

    # -- filter peaks by their actual GFP signal ---------------------------------

    def _filter_peaks_by_gfp(self, base_r: Dict[str, PrefixRaster]):
        """
        Filter each peak by its signal over the **GFP bedgraph**.

        When the broadPeaks were called on GFP and all BEPs merged, their
        signalValue and qValue carry treatment information and cannot be used to
        filter. The GFP bedgraph comes from control samples only, so it is the only clean basis.

        What gets dropped is mostly peaks with almost no GFP signal that appear
        only under some BEP. Their log2((BEP+pc)/(GFP+pc)) is a large positive
        number, and that large FC is precisely why the peak was called -- keeping
        them lets the model learn a shortcut only available if you know the outcome.
        """
        pcfg = self.cfg["data"]["peak_calling"]
        lo = float(pcfg.get("gfp_min_signal", 0.0) or 0.0)
        top = float(pcfg.get("gfp_keep_top_frac", 0.0) or 0.0)
        if lo <= 0 and not (0 < top < 1.0):
            return
        logger.info("filtering peaks by their actual GFP signal"
                    + (f" (absolute floor {lo})" if lo > 0 else "")
                    + (f" (keeping the top {100*top:.0f}% per mark)"
                       if 0 < top < 1.0 else ""))
        for m in self.marks:
            df = self.peaks_by_mark[m]
            if df.empty:
                continue
            n0 = len(df)
            gfp = np.zeros(n0, dtype=np.float64)
            for chrom, g in df.groupby("chrom", sort=False):
                rows = g.index.to_numpy()
                s = g["start"].to_numpy(dtype=np.int64)
                e = g["end"].to_numpy(dtype=np.int64)
                vals = [base_r[bedgraph_path(self.cfg, self.ctrl, m, r)]
                        .mean_many(chrom, s, e) for r in self.reps]
                gfp[rows] = np.mean(vals, axis=0) if vals else 0.0
            keep = np.ones(n0, dtype=bool)
            if lo > 0:
                keep &= gfp >= lo
            if 0 < top < 1.0:
                thr = np.quantile(gfp, 1.0 - top)
                keep &= gfp >= thr
            self.peaks_by_mark[m] = df[keep].reset_index(drop=True)
            q = np.percentile(gfp, [5, 50, 95]) if n0 else [0, 0, 0]
            logger.info(f"  {m:20s} {n0:>8,} -> {int(keep.sum()):>8,} "
                        f"({100*keep.mean():5.1f}%)   "
                        f"GFP signal 5/50/95% = {q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f}")
        # the peak set changed, so rebuild the IntervalSet used for ov_* features and edges
        self.peak_sets = {m: IntervalSet(df[["chrom", "start", "end"]].copy(),
                                         merge=True)
                          for m, df in self.peaks_by_mark.items()}

    # -- location table for the dCas9 sites themselves ---------------------------

    def _build_site_table(self, base_r: Dict[str, PrefixRaster]):
        """
        For each dCas9 site: which class it falls in (promoter/UTR5/exon/intron/
        UTR3/intergenic), the signed TSS distance relative to the gene's direction,
        the nearest gene, and each mark's baseline signal at the site. Stored in self.site_*, aligned with self.dcas9.
        """
        dc = self.dcas9
        n = len(dc)
        nf = len(self.site_feature_names())
        self.site_X = np.zeros((n, nf), dtype=np.float32)
        self.site_class = np.full(n, len(SITE_CLASSES) - 1, dtype=np.int64)
        self.site_tss_signed = np.zeros(n, dtype=np.float32)
        self.site_tss_bin = np.zeros(n, dtype=np.int64)
        self.site_gene_row = np.full(n, -1, dtype=np.int64)
        self.site_annot_X = np.zeros(
            (n, len(self.annot.site_feature_names())), dtype=np.float32)
        if n == 0:
            return
        for chrom, g in dc.groupby("chrom", sort=False):
            rows = g.index.to_numpy()
            s = g["start"].to_numpy(dtype=np.int64)
            e = g["end"].to_numpy(dtype=np.int64)
            # classify using a small window around the summit: narrowPeak gives the
            # real binding point, and classifying a wide peak that straddles a promoter boundary by its whole interval goes wrong
            smt = (g["summit"].to_numpy(dtype=np.int64) if "summit" in g
                   else (s + e) // 2)
            pack = self.annot.site_features(chrom, smt - 1, smt + 1)
            self.site_class[rows] = pack["class_id"]
            self.site_tss_signed[rows] = pack["tss_signed"].astype(np.float32)
            self.site_tss_bin[rows] = pack["tss_bin"]
            self.site_gene_row[rows] = pack["gene_row"]
            self.site_annot_X[rows] = pack["X"]
            gfp = np.zeros((len(rows), self.n_marks), dtype=np.float32)
            for mi, m in enumerate(self.marks):
                reps = [base_r[bedgraph_path(self.cfg, self.ctrl, m, r)]
                        for r in self.reps]
                vals = [r.mean_many(chrom, s, e) for r in reps]
                gfp[:, mi] = np.mean(vals, axis=0) if vals else 0.0
            _, _, n50, _, _ = self._dcas9_features(chrom, smt)
            self.site_X[rows] = np.column_stack([
                np.nan_to_num(g["dose"].to_numpy(dtype=np.float64), nan=0.0),
                np.log10(np.maximum(e - s, 1)),
                n50,
                np.log1p(np.nan_to_num(
                    g["macs2_signal"].to_numpy(dtype=np.float64), nan=0.0))
                if "macs2_signal" in g else np.zeros(len(rows)),
                np.nan_to_num(
                    g["macs2_qvalue"].to_numpy(dtype=np.float64), nan=0.0)
                if "macs2_qvalue" in g else np.zeros(len(rows)),
                pack["X"],
                self.annot.features(chrom, s, e),
                np.log2(gfp + self.pc),
            ]).astype(np.float32)
        cnt = np.bincount(self.site_class, minlength=len(SITE_CLASSES))
        logger.info("genomic location of the dCas9 sites:"
                    + "  ".join(f"{c}={int(v)}({100*v/max(n,1):.0f}%)"
                                for c, v in zip(SITE_CLASSES, cnt)))
        nb = np.bincount(self.site_tss_bin, minlength=len(TSS_BIN_NAMES))
        logger.info("signed distance from the dCas9 sites to the nearest TSS (relative to gene direction):"
                    + "  ".join(f"{c}={int(v)}"
                                for c, v in zip(TSS_BIN_NAMES, nb) if v))

    # -- labels ------------------------------------------------------------------

    def _fill_peak_labels(self, T: dict, chrom: str, bi: int, bep: str,
                          base_r: Dict[str, PrefixRaster],
                          bep_r: Dict[str, PrefixRaster]):
        n = len(T["peak_df"])
        if n == 0:
            return
        starts, ends, mark_id = T["peak_starts"], T["peak_ends"], T["peak_mark_id"]
        fc = np.zeros(n, dtype=np.float32)
        fc1 = np.zeros(n, dtype=np.float32)
        fc2 = np.zeros(n, dtype=np.float32)
        for mi, m in enumerate(self.marks):
            sel = mark_id == mi
            if not sel.any():
                continue
            s, e = starts[sel], ends[sel]
            # labels are computed only on that mark's own GFP peaks (sel already guarantees this)
            g_reps = [base_r[bedgraph_path(self.cfg, self.ctrl, m, r)]
                      .mean_many(chrom, s, e) for r in self.reps]
            b_reps = [bep_r[bedgraph_path(self.cfg, bep, m, r)]
                      .mean_many(chrom, s, e) for r in self.reps]
            g = np.mean(g_reps, axis=0)
            b = np.mean(b_reps, axis=0)
            fc[sel] = np.log2((b + self.pc) / (g + self.pc))
            # each replicate's own FC (rep i's BEP against rep i's GFP)
            for k, (gr, br) in enumerate(zip(g_reps, b_reps)):
                v = np.log2((br + self.pc) / (gr + self.pc))
                (fc1 if k == 0 else fc2)[sel] = v
        T["peak_Y"][:, bi] = fc
        T["peak_Y1"][:, bi] = fc1
        T["peak_Y2"][:, bi] = fc2

    def _fill_gene_labels(self, T: dict, rna_gfp: pd.Series,
                          rna_bep: Dict[str, pd.Series],
                          rna_gfp_reps: List[pd.Series],
                          rna_bep_reps: Dict[str, List[pd.Series]]):
        G = T["gene_df"]
        ng = len(G)
        gid = G["gene_id"] if ng else pd.Series(dtype=str)
        tpm_gfp = gid.map(rna_gfp).to_numpy(dtype=np.float64) if ng else np.zeros(0)
        tpm_gfp = np.nan_to_num(tpm_gfp, nan=0.0)
        Y = np.zeros((ng, len(self.beps)), dtype=np.float32)
        Y1 = np.zeros((ng, len(self.beps)), dtype=np.float32)
        Y2 = np.zeros((ng, len(self.beps)), dtype=np.float32)
        for bi, b in enumerate(self.beps):
            t = np.nan_to_num(gid.map(rna_bep[b]).to_numpy(dtype=np.float64),
                              nan=0.0) if ng else np.zeros(0)
            Y[:, bi] = np.log2((t + 1.0) / (tpm_gfp + 1.0))
            for k in range(2):
                gr = rna_gfp_reps[k] if k < len(rna_gfp_reps) else pd.Series(dtype=float)
                br = rna_bep_reps[b][k] if k < len(rna_bep_reps[b]) else pd.Series(dtype=float)
                gv = np.nan_to_num(gid.map(gr).to_numpy(dtype=np.float64), nan=0.0) \
                    if ng else np.zeros(0)
                bv = np.nan_to_num(gid.map(br).to_numpy(dtype=np.float64), nan=0.0) \
                    if ng else np.zeros(0)
                v = np.log2((bv + 1.0) / (gv + 1.0))
                (Y1 if k == 0 else Y2)[:, bi] = v
        (gd_dc, gdose, gn50, minus, g_annot, prom_sig, prom_ov, gt_oh,
         g_near_site, g_own_site) = T["gene_X_static"]
        length = (G["end"] - G["start"]).to_numpy(dtype=np.float64) if ng \
            else np.zeros(0)
        Xg = np.column_stack([
            np.log2(tpm_gfp + 1.0),
            np.log10(np.maximum(length, 1)),
            minus.astype(np.float32),
            np.log10(np.abs(gd_dc) + 1.0), np.sign(gd_dc), gdose, gn50,
            g_annot, np.log2(prom_sig + self.pc), prom_ov, gt_oh,
            g_near_site, g_own_site,
        ]).astype(np.float32) if ng else np.zeros(
            (0, len(self.gene_feature_names())), dtype=np.float32)
        T["gene_X"] = Xg
        T["gene_Y"] = Y
        T["gene_Y1"] = Y1
        T["gene_Y2"] = Y2
        T["gene_tpm_gfp"] = tpm_gfp.astype(np.float32)
        T["gene_expressed"] = (tpm_gfp >= self.min_tpm).astype(np.uint8)

    # -- anchors and edges ---------------------------------------------------------

    def _anchors_edges(self, T: dict):
        chrom = T["chrom"]
        tk = self.cfg["tokens"]["anchors"]
        pos_list, typ_list, dose_list = [], [], []
        if tk.get("dcas9_peaks", True):
            dc = self.dcas9
            sub = dc[dc["chrom"] == chrom]
            if len(sub):
                p = (sub["summit"].to_numpy(dtype=np.int64)
                     if "summit" in sub
                     else ((sub["start"] + sub["end"]) // 2)
                     .to_numpy(dtype=np.int64))
                pos_list.append(p)
                typ_list.append(np.zeros(len(p), dtype=np.int64))
                dose_list.append(np.nan_to_num(
                    sub["dose"].to_numpy(dtype=np.float32), nan=0.0))
        if tk.get("expressed_genes", True) and len(T["gene_df"]):
            sel = T["gene_expressed"].astype(bool)
            p = T["gene_tss"][sel]
            pos_list.append(p)
            typ_list.append(np.ones(len(p), dtype=np.int64))
            _, d, _, _, _ = self._dcas9_features(chrom, p)
            dose_list.append(d)
        if not pos_list:
            z64 = np.zeros(0, dtype=np.int64)
            z32 = np.zeros(0, dtype=np.float32)
            return (z64, z64, z32, z64, z64, np.zeros(0, dtype=np.float32))
        pos = np.concatenate(pos_list)
        typ = np.concatenate(typ_list)
        dose = np.concatenate(dose_list)

        # edges: k nearest peaks upstream and downstream, per mark
        mark_id = T["peak_mark_id"]
        starts, ends = T["peak_starts"], T["peak_ends"]
        e_a, e_p, e_d = [], [], []
        for mi in range(self.n_marks):
            rows = np.flatnonzero(mark_id == mi)
            if len(rows) == 0:
                continue
            iset = IntervalSet(pd.DataFrame({
                "chrom": chrom, "start": starts[rows], "end": ends[rows]}))
            a, li, d = iset.nearest_k(chrom, pos, self.k_up, self.k_down,
                                      d_max=self.d_max)
            if len(a) == 0:
                continue
            _, _, orig = iset.arrays(chrom)
            e_a.append(a)
            e_p.append(rows[orig[li]])
            e_d.append(d)
        if e_a:
            ea = np.concatenate(e_a).astype(np.int64)
            ep = np.concatenate(e_p).astype(np.int64)
            ed = np.concatenate(e_d).astype(np.float32)
            srt = np.lexsort((np.abs(ed), ea))
            ea, ep, ed = ea[srt], ep[srt], ed[srt]
        else:
            ea = ep = np.zeros(0, dtype=np.int64)
            ed = np.zeros(0, dtype=np.float32)
        return pos, typ, dose, ea, ep, ed

    # -- writing to disk -------------------------------------------------------

    def _site_slice(self, chrom: str) -> dict:
        """The dCas9 site table for this chromosome (with location annotation), for the npz and descriptive analysis."""
        dc = self.dcas9
        rows = dc.index.to_numpy()[(dc["chrom"] == chrom).to_numpy()] \
            if len(dc) else np.zeros(0, dtype=np.int64)
        gid = np.zeros(len(rows), dtype="U20")
        if len(rows):
            gr = self.site_gene_row[rows]
            ok = gr >= 0
            if ok.any():
                gid[ok] = (self.annot.genes["gene_id"]
                           .to_numpy().astype("U20")[gr[ok]])
        return dict(
            start=(dc["start"].to_numpy(dtype=np.int64)[rows] if len(rows)
                   else np.zeros(0, dtype=np.int64)),
            end=(dc["end"].to_numpy(dtype=np.int64)[rows] if len(rows)
                 else np.zeros(0, dtype=np.int64)),
            dose=(np.nan_to_num(dc["dose"].to_numpy(dtype=np.float32)[rows],
                                nan=0.0) if len(rows)
                  else np.zeros(0, dtype=np.float32)),
            **{"class": self.site_class[rows] if len(rows)
               else np.zeros(0, dtype=np.int64)},
            summit=(self.dcas9["summit"].to_numpy(dtype=np.int64)[rows]
                    if len(rows) and "summit" in self.dcas9
                    else np.zeros(len(rows), dtype=np.int64)),
            tss_signed=(self.site_tss_signed[rows] if len(rows)
                        else np.zeros(0, dtype=np.float32)),
            tss_bin=(self.site_tss_bin[rows] if len(rows)
                     else np.zeros(0, dtype=np.int64)),
            X=(self.site_X[rows] if len(rows)
               else np.zeros((0, len(self.site_feature_names())),
                             dtype=np.float32)),
            gene_id=gid,
        )

    def _save(self, out: Path, chrom: str, T: dict) -> BuildStats:
        a_pos, a_typ, a_dose, e_a, e_p, e_d = self._anchors_edges(T)
        P = T["peak_df"]
        G = T["gene_df"]
        sx = self._site_slice(chrom)
        np.savez_compressed(
            out / f"tokens_{chrom}.npz",
            peak_X=T["peak_X"], peak_Y=T["peak_Y"],
            peak_Y1=T["peak_Y1"], peak_Y2=T["peak_Y2"],
            peak_start=T["peak_starts"], peak_end=T["peak_ends"],
            peak_mark_id=T["peak_mark_id"],
            # used to merge segments back into the parent peak when splitting (export_track / post-hoc analysis)
            peak_parent_start=(P["parent_start"].to_numpy(dtype=np.int64)
                               if len(P) else np.zeros(0, dtype=np.int64)),
            peak_parent_end=(P["parent_end"].to_numpy(dtype=np.int64)
                             if len(P) else np.zeros(0, dtype=np.int64)),
            peak_seg_i=(P["seg_i"].to_numpy(dtype=np.int64)
                        if len(P) else np.zeros(0, dtype=np.int64)),
            peak_d_dcas9=T["peak_d_dcas9"].astype(np.float32),
            peak_dose=T["peak_dose"],
            gene_X=T["gene_X"], gene_Y=T["gene_Y"],
            gene_Y1=T["gene_Y1"], gene_Y2=T["gene_Y2"],
            gene_tss=T["gene_tss"], gene_tpm_gfp=T["gene_tpm_gfp"],
            gene_expressed=T["gene_expressed"],
            gene_id=(G["gene_id"].to_numpy().astype("U20") if len(G)
                     else np.zeros(0, dtype="U20")),
            anchor_pos=a_pos, anchor_type=a_typ, anchor_dose=a_dose,
            edge_anchor=e_a, edge_peak=e_p, edge_dist=e_d,
            # location of each token's nearest dCas9 site -- the stratified reports split on this
            peak_site_class=T["peak_site_class"],
            peak_site_tss_bin=T["peak_site_tss_bin"],
            gene_site_class=T["gene_site_class"],
            gene_site_tss_bin=T["gene_site_tss_bin"],
            # the dCas9 site table for this chromosome
            site_start=sx["start"], site_end=sx["end"], site_dose=sx["dose"],
            site_summit=sx["summit"],
            site_class=sx["class"], site_tss_signed=sx["tss_signed"],
            site_tss_bin=sx["tss_bin"], site_X=sx["X"],
            site_gene_id=sx["gene_id"],
        )
        per_mark = {m: int((T["peak_mark_id"] == i).sum())
                    for i, m in enumerate(self.marks)}
        st = BuildStats(chrom=chrom, n_peak=len(P), n_gene=len(G),
                        n_anchor=len(a_pos), n_edge=len(e_a), per_mark=per_mark,
                        seconds=time.time() - T["_t0"])
        logger.info(f"{chrom}: peak {st.n_peak:,}  gene {st.n_gene:,}  "
                    f"anchor {st.n_anchor:,}  edge {st.n_edge:,}  "
                    f" ({st.seconds:.0f}s)")
        return st

    def _save_meta(self, out: Path, stats: List[BuildStats]):
        meta = dict(
            version=self.cfg["project"]["version"],
            built_chroms=self.chroms,
            marks=self.marks,
            beps=self.beps,
            bep_roles={b: self.roles[b] for b in self.beps},
            control_bep=self.ctrl,
            peak_features=self.peak_feature_names(),
            gene_features=self.gene_feature_names(),
            site_features=self.site_feature_names(),
            site_classes=list(SITE_CLASSES),
            tss_bin_names=list(TSS_BIN_NAMES),
            site_class_counts={
                c: int((self.site_class == i).sum())
                for i, c in enumerate(SITE_CLASSES)},
            chromhmm_states=self.annot.state_names,
            gene_types=self.gene_types + ["other"],
            peak_split=(self.cfg["data"].get("peak_split") or
                        {"enabled": False}),
            d_max_bp=self.d_max, k_up=self.k_up, k_down=self.k_down,
            bin_size=self.bin_size, norm_total=self.norm_total,
            pseudocount=self.pc,
            split=self.cfg["split"],
            strata_edges=self.cfg["strata"]["edges_bp"],
            stats=[dict(chrom=s.chrom, n_peak=s.n_peak, n_gene=s.n_gene,
                        n_anchor=s.n_anchor, n_edge=s.n_edge,
                        per_mark=s.per_mark) for s in stats],
        )
        with open(out / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        logger.info(f"meta.json written: {len(meta['peak_features'])} peak features, "
                    f"{len(meta['gene_features'])} gene features")
