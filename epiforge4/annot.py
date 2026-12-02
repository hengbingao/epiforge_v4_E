"""
annot.py -- gene annotation (GTF), CpG islands, ChromHMM
--------------------------------------------------------------------------
Produces two kinds of thing:
 1. a gene table: gene_id (version stripped) / chrom / start / end / strand /
    gene_type / tss (TSS of the longest transcript, falling back to the gene
    start when there are no transcript rows)
 2. a set of IntervalSets: promoter / exon / utr5 / utr3 / gene_body / cpg /

GTF parsing keeps only the gene / transcript / exon / UTR features; gencode
v38 is about 1.5 GB in full, and this keeps the parsed form under a GB.
Does not need torch.
"""
from __future__ import annotations

import logging
import os
import re
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .intervals import IntervalSet

logger = logging.getLogger(__name__)

_KEEP_FEATURES = {"gene", "transcript", "exon", "UTR",
                  "five_prime_UTR", "three_prime_UTR"}

# A single class for a dCas9 site (or any interval), used in stratified reports.
# The order is the priority: a site can sit in both a promoter and the first
# exon, and promoter wins -- the literature is clearest about dCas9 effects at
# promoters, and folding them into "exon" would dilute the class that most
# deserves to be looked at on its own. Changing this order changes every
SITE_CLASSES = ["promoter", "UTR5", "exon", "intron", "UTR3", "intergenic"]
SITE_CLASS_SETS = ["promoter", "utr5", "exon", "intron", "utr3"]

# Signed TSS distance bins, relative to the gene's orientation. Negative = upstream.
TSS_BIN_EDGES = [-50000, -10000, -2000, -500, 500, 2000, 10000, 50000]
TSS_BIN_NAMES = ["<-50kb", "-50~-10kb", "-10~-2kb", "-2~-0.5kb",
                 "TSS±0.5kb", "+0.5~2kb", "+2~10kb", "+10~50kb", ">+50kb"]


def tss_bins(signed_dist) -> np.ndarray:
    """signed TSS distance -> bin index (0..8), matching TSS_BIN_NAMES."""
    d = np.asarray(signed_dist, dtype=np.float64)
    return np.searchsorted(np.asarray(TSS_BIN_EDGES, dtype=np.float64),
                           d, side="right").astype(np.int64)
_RE_GENE_ID = re.compile(r'gene_id "([^"]+)"')
_RE_GENE_TYPE = re.compile(r'gene_type "([^"]+)"')
_RE_TX_ID = re.compile(r'transcript_id "([^"]+)"')


def strip_version(gid: str) -> str:
    """ENSG00000123456.7 -> ENSG00000123456 (the RNA tsv IDs carry no version)"""
    return gid.split(".", 1)[0]


class Annotation:
    """GTF + CpG + ChromHMM together. Built only on the given chromosomes."""

    def __init__(self, gtf_path: str,
                 cpg_bed: Optional[str] = None,
                 chromhmm_bed: Optional[str] = None,
                 chromhmm_states: Sequence[str] = (),
                 keep_chroms: Optional[Sequence[str]] = None,
                 promoter_up: int = 2000, promoter_down: int = 500):
        self.keep = set(keep_chroms) if keep_chroms else None
        self.promoter_up = int(promoter_up)
        self.promoter_down = int(promoter_down)
        self.state_names: List[str] = list(chromhmm_states)

        self.genes = self._parse_gtf(gtf_path)
        self.sets: Dict[str, IntervalSet] = self._build_sets()
        self.sets["cpg"] = IntervalSet.from_bed(cpg_bed, merge=True,
                                                keep_chroms=keep_chroms) \
            if cpg_bed else IntervalSet()
        self.chromhmm = self._load_chromhmm(chromhmm_bed)
        logger.info(f"annotation loaded: {len(self.genes):,} genes, "
                    f"promoter {len(self.sets['promoter']):,}, "
                    f"exon {len(self.sets['exon']):,}, "
                    f"CpG {len(self.sets['cpg']):,}, "
                    f"ChromHMM states {len([k for k in self.chromhmm])}")

    # -- GTF -----------------------------------------------------------------

    def _parse_gtf(self, path: str) -> pd.DataFrame:
        cols = ["gene_id", "chrom", "start", "end", "strand", "gene_type", "tss"]
        if not path or not os.path.exists(path):
            logger.warning(f"GTF does not exist: {path} -- annotation features will be zero")
            self._exon = pd.DataFrame(columns=["chrom", "start", "end", "gene_id"])
            self._utr = self._exon.copy()
            return pd.DataFrame(columns=cols)
        logger.info(f"parsing GTF: {path}")
        df = pd.read_csv(
            path, sep="\t", header=None, comment="#",
            usecols=[0, 2, 3, 4, 6, 8],
            names=["chrom", "feature", "start", "end", "strand", "attr"],
            dtype={"chrom": str, "feature": str, "start": np.int64,
                   "end": np.int64, "strand": str, "attr": str},
            engine="c",
        )
        df = df[df["feature"].isin(_KEEP_FEATURES)]
        if self.keep is not None:
            df = df[df["chrom"].isin(self.keep)]
        df["start"] -= 1                       # GTF is 1-based closed -> 0-based half-open
        df["gene_id"] = (df["attr"].str.extract(_RE_GENE_ID, expand=False)
                         .map(strip_version, na_action="ignore"))
        df = df[df["gene_id"].notna()]

        gene_rows = df[df["feature"] == "gene"].copy()
        gene_rows["gene_type"] = gene_rows["attr"].str.extract(
            _RE_GENE_TYPE, expand=False).fillna("other")

        tx = df[df["feature"] == "transcript"]
        if len(tx):
            tx = tx.assign(_len=tx["end"] - tx["start"])
            # per gene, take the TSS of the longest transcript
            best = tx.loc[tx.groupby("gene_id")["_len"].idxmax(),
                          ["gene_id", "start", "end", "strand"]]
            best["tss"] = np.where(best["strand"] == "-", best["end"] - 1, best["start"])
            tss_map = best.set_index("gene_id")["tss"]
        else:
            logger.warning("no transcript rows in the GTF, TSS falls back to the gene start")
            tss_map = pd.Series(dtype=np.int64)

        genes = gene_rows[["gene_id", "chrom", "start", "end", "strand", "gene_type"]].copy()
        fallback = np.where(genes["strand"] == "-", genes["end"] - 1, genes["start"])
        genes["tss"] = genes["gene_id"].map(tss_map).fillna(
            pd.Series(fallback, index=genes.index)).astype(np.int64)
        genes = genes.drop_duplicates("gene_id").reset_index(drop=True)

        self._exon = df.loc[df["feature"] == "exon",
                            ["chrom", "start", "end", "gene_id"]].reset_index(drop=True)
        utr = df[df["feature"].isin({"UTR", "five_prime_UTR", "three_prime_UTR"})].copy()
        utr["which"] = np.select(
            [utr["feature"] == "five_prime_UTR", utr["feature"] == "three_prime_UTR"],
            ["utr5", "utr3"], default="unknown")
        self._utr = utr[["chrom", "start", "end", "gene_id", "which"]].reset_index(drop=True)
        return genes

    def _build_sets(self) -> Dict[str, IntervalSet]:
        g = self.genes
        out: Dict[str, IntervalSet] = {}
        if g.empty:
            for k in ("promoter", "exon", "utr5", "utr3", "gene_body"):
                out[k] = IntervalSet()
            return out
        # promoter: promoter_up upstream and promoter_down downstream of the TSS (by strand)
        up, dn = self.promoter_up, self.promoter_down
        ps = np.where(g["strand"] == "-", g["tss"] - dn, g["tss"] - up)
        pe = np.where(g["strand"] == "-", g["tss"] + up, g["tss"] + dn)
        out["promoter"] = IntervalSet(pd.DataFrame({
            "chrom": g["chrom"], "start": np.maximum(ps, 0), "end": pe}), merge=True)
        out["gene_body"] = IntervalSet(
            g[["chrom", "start", "end"]].copy(), merge=True)
        out["exon"] = IntervalSet(
            self._exon[["chrom", "start", "end"]].copy(), merge=True)
        # UTR: when the feature name does not distinguish 5'/3' (gencode uses "UTR"),
        # decide by whether it is closer to its gene's TSS than to its TES.
        u = self._utr
        if len(u):
            tss = self.genes.set_index("gene_id")["tss"]
            tes = self.genes.set_index("gene_id").apply(
                lambda r: r["start"] if r["strand"] == "-" else r["end"] - 1, axis=1)
            mid = (u["start"] + u["end"]) // 2
            d_tss = (mid - u["gene_id"].map(tss)).abs()
            d_tes = (mid - u["gene_id"].map(tes)).abs()
            inferred = np.where(d_tss <= d_tes, "utr5", "utr3")
            which = np.where(u["which"] == "unknown", inferred, u["which"])
            for k in ("utr5", "utr3"):
                sub = u[which == k]
                out[k] = IntervalSet(sub[["chrom", "start", "end"]].copy(), merge=True)
        else:
            out["utr5"] = out["utr3"] = IntervalSet()
        return out

    # -- ChromHMM ------------------------------------------------------------

    def _load_chromhmm(self, path: Optional[str]) -> Dict[str, IntervalSet]:
        if not path or not os.path.exists(path):
            if path:
                logger.warning(f"ChromHMM BED does not exist: {path}")
            return {}
        df = pd.read_csv(path, sep="\t", header=None, comment="#", usecols=[0, 1, 2, 3],
                         names=["chrom", "start", "end", "state"],
                         dtype={"chrom": str, "start": np.int64,
                                "end": np.int64, "state": str})
        if self.keep is not None:
            df = df[df["chrom"].isin(self.keep)]
        found = sorted(df["state"].unique())
        if self.state_names:
            unknown = [s for s in found if s not in self.state_names]
            if unknown:
                logger.warning(f"ChromHMM contains states not listed in the config: {unknown}")
            names = list(self.state_names)
        else:
            names = found
        self.state_names = names
        return {s: IntervalSet(df.loc[df["state"] == s,
                                      ["chrom", "start", "end"]].copy(), merge=True)
                for s in names}

    # -- token features ----------------------------------------------------

    def feature_names(self) -> List[str]:
        base = ["frac_promoter", "frac_exon", "frac_utr5", "frac_utr3",
                "frac_gene_body", "frac_intron", "frac_intergenic", "frac_cpg",
                "log_dist_tss", "tss_upstream"]
        return base + [f"hmm_{s}" for s in self.state_names]

    def features(self, chrom: str, starts: np.ndarray, ends: np.ndarray
                 ) -> np.ndarray:
        """-> (n, len(feature_names())) float32, annotation features of the intervals."""
        starts = np.asarray(starts, dtype=np.int64)
        ends = np.asarray(ends, dtype=np.int64)
        n = len(starts)
        f_prom = self.sets["promoter"].overlap_frac(chrom, starts, ends)
        f_exon = self.sets["exon"].overlap_frac(chrom, starts, ends)
        f_u5 = self.sets["utr5"].overlap_frac(chrom, starts, ends)
        f_u3 = self.sets["utr3"].overlap_frac(chrom, starts, ends)
        f_body = self.sets["gene_body"].overlap_frac(chrom, starts, ends)
        f_intron = np.clip(f_body - f_exon, 0, 1)
        f_inter = np.clip(1.0 - f_body, 0, 1)
        f_cpg = self.sets["cpg"].overlap_frac(chrom, starts, ends)
        mid = (starts + ends) // 2
        d_tss, up = self.dist_to_tss(chrom, mid)
        cols = [f_prom, f_exon, f_u5, f_u3, f_body, f_intron, f_inter, f_cpg,
                np.log10(np.minimum(np.abs(d_tss), 1e7) + 1.0).astype(np.float32),
                up.astype(np.float32)]
        for s in self.state_names:
            cols.append(self.chromhmm[s].overlap_frac(chrom, starts, ends)
                        if s in self.chromhmm else np.zeros(n, dtype=np.float32))
        return np.stack(cols, axis=1).astype(np.float32)

    # -- site classification and nearest gene ------------------------------

    def classify(self, chrom: str, starts: np.ndarray, ends: np.ndarray
                 ) -> np.ndarray:
        """
        A single class for an interval (dCas9 site, peak, ...) -> index into SITE_CLASSES.
        Decided by the interval midpoint (sites are usually a few hundred bp, and
        the midpoint is steadier than a coverage fraction); priority is the order of SITE_CLASSES.
        """
        starts = np.asarray(starts, dtype=np.int64)
        ends = np.asarray(ends, dtype=np.int64)
        n = len(starts)
        out = np.full(n, SITE_CLASSES.index("intergenic"), dtype=np.int64)
        if n == 0:
            return out
        mid = (starts + ends) // 2
        assigned = np.zeros(n, dtype=bool)
        for name in SITE_CLASS_SETS:
            if name == "intron":
                # intron = inside the gene body but not in an exon or UTR
                hit = (self.sets["gene_body"].covers(chrom, mid)
                       & ~self.sets["exon"].covers(chrom, mid)
                       & ~self.sets["utr5"].covers(chrom, mid)
                       & ~self.sets["utr3"].covers(chrom, mid))
            else:
                hit = self.sets[name].covers(chrom, mid)
            take = hit & ~assigned
            if take.any():
                out[take] = SITE_CLASSES.index(
                    {"promoter": "promoter", "utr5": "UTR5", "exon": "exon",
                     "intron": "intron", "utr3": "UTR3"}[name])
                assigned |= take
        return out

    def nearest_gene(self, chrom: str, pos: np.ndarray):
        """
        Nearest gene (by TSS) for each position -> (row index into self.genes,
        signed TSS distance relative to the gene's orientation).

        The sign is relative to the **gene's direction**, not to chromosome
        coordinates: negative = the site is upstream of the TSS, positive =
        downstream (gene-body side). Minus-strand genes run the other way, and
        """
        pos = np.asarray(pos, dtype=np.int64)
        n = len(pos)
        if n == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
        gi = np.flatnonzero((self.genes["chrom"] == chrom).to_numpy()) \
            if len(self.genes) else np.zeros(0, dtype=np.int64)
        if len(gi) == 0:
            return (np.full(n, -1, dtype=np.int64),
                    np.full(n, 1e7, dtype=np.float64))
        tss = self.genes["tss"].to_numpy(dtype=np.int64)[gi]
        strand = self.genes["strand"].to_numpy()[gi]
        order = np.argsort(tss)
        tss_s, gi_s, st_s = tss[order], gi[order], strand[order]
        i = np.clip(np.searchsorted(tss_s, pos), 0, len(tss_s) - 1)
        j = np.clip(i - 1, 0, len(tss_s) - 1)
        pick = np.where(np.abs(tss_s[i] - pos) <= np.abs(tss_s[j] - pos), i, j)
        raw = (pos - tss_s[pick]).astype(np.float64)
        signed = np.where(st_s[pick] == "-", -raw, raw)
        return gi_s[pick].astype(np.int64), signed

    def site_features(self, chrom: str, starts: np.ndarray, ends: np.ndarray):
        """
        The location feature bundle for a dCas9 site (or any interval).
        -> dict(class_id, tss_signed, tss_bin, gene_row, X)
        X is the numeric matrix the model consumes; the column names are in site_feature_names().
        """
        starts = np.asarray(starts, dtype=np.int64)
        ends = np.asarray(ends, dtype=np.int64)
        n = len(starts)
        cls = self.classify(chrom, starts, ends)
        mid = (starts + ends) // 2
        grow, signed = self.nearest_gene(chrom, mid)
        oh = np.zeros((n, len(SITE_CLASSES)), dtype=np.float32)
        if n:
            oh[np.arange(n), cls] = 1.0
        X = np.column_stack([
            oh,
            np.log10(np.abs(signed) + 1.0).astype(np.float32),
            np.sign(signed).astype(np.float32),
            self.sets["cpg"].overlap_frac(chrom, starts, ends),
            self.sets["promoter"].overlap_frac(chrom, starts, ends),
            self.sets["gene_body"].overlap_frac(chrom, starts, ends),
        ]).astype(np.float32) if n else np.zeros(
            (0, len(self.site_feature_names())), dtype=np.float32)
        return dict(class_id=cls, tss_signed=signed, tss_bin=tss_bins(signed),
                    gene_row=grow, X=X)

    @staticmethod
    def site_feature_names() -> List[str]:
        return ([f"site_{c}" for c in SITE_CLASSES]
                + ["site_log_dist_tss", "site_tss_side", "site_frac_cpg",
                   "site_frac_promoter", "site_frac_gene_body"])

    def dist_to_tss(self, chrom: str, pos: np.ndarray):
        """-> (signed distance to the nearest TSS, whether it is upstream 0/1)."""
        pos = np.asarray(pos, dtype=np.int64)
        n = len(pos)
        g = self.genes[self.genes["chrom"] == chrom]
        if g.empty or n == 0:
            return np.full(n, 1e7), np.zeros(n, dtype=np.float32)
        tss = np.sort(g["tss"].to_numpy(dtype=np.int64))
        i = np.clip(np.searchsorted(tss, pos), 0, len(tss) - 1)
        j = np.clip(i - 1, 0, len(tss) - 1)
        d = np.where(np.abs(tss[i] - pos) <= np.abs(tss[j] - pos),
                     pos - tss[i], pos - tss[j])
        return d.astype(np.float64), (d < 0).astype(np.float32)
