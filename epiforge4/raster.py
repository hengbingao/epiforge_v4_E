"""
raster.py -- 50bp raster + prefix sums, O(1) mean over any interval
--------------------------------------------------------------------------
Differences from V3's RasterSignal:
  1. V3 assigned `arr[bs:be] = value`, which is biased when the interval
     boundaries do not align to 50bp; V4 accumulates weighted by covered
     bases, so a bin holds the coverage-weighted mean of the values in it.
  2. V4 stores prefix sums, so an interval mean is two lookups and a
     subtraction, O(1) regardless of interval length. V3 had to slice and
     reshape, which is slow for long intervals.
  3. V4 normalises by depth: bedgraphs hold raw counts and the marks differ
     a lot in depth, so everything is scaled by sum(value * length) to

Does not need torch.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class PrefixRaster:
    """
    A rasterised, prefix-summed bedgraph.

    Internally: one cumsum array `C` per chromosome of length n_bins+1, with
    C[i] = sum(bin_value[0:i]) and bin_value in units of signal per bp.
    The mean over [start, end) is (C[be] - C[bs]) / (be - bs), at bin resolution.
    """

    __slots__ = ("bin_size", "_cum", "_nbin", "raw_total", "scale", "path")

    def __init__(self, path: Optional[str] = None, bin_size: int = 50,
                 norm_total: float = 0.0,
                 keep_chroms: Optional[Iterable[str]] = None):
        self.bin_size = int(bin_size)
        self._cum: Dict[str, np.ndarray] = {}
        self._nbin: Dict[str, int] = {}
        self.raw_total = 0.0      # sum(value * length), approximates sequencing depth
        self.scale = 1.0
        self.path = path
        if path is None:
            return
        if not os.path.exists(path):
            logger.warning(f"bedgraph does not exist: {path}")
            return
        keep = set(keep_chroms) if keep_chroms is not None else None
        try:
            df = pd.read_csv(
                path, sep="\t", header=None, comment="#",
                names=["chrom", "start", "end", "value"],
                dtype={"chrom": str, "start": np.int64,
                       "end": np.int64, "value": np.float64},
                engine="c",
            )
        except Exception as e:                      # noqa: BLE001
            logger.warning(f"failed to parse bedgraph {path}: {e}")
            return
        if df.empty:
            return
        # raw_total uses every chromosome so the depth factor does not depend on keep_chroms
        self.raw_total = float(((df["end"] - df["start"]) * df["value"]).sum())
        if norm_total and self.raw_total > 0:
            self.scale = float(norm_total) / self.raw_total
        if keep is not None:
            df = df[df["chrom"].isin(keep)]
            if df.empty:
                return
        for chrom, grp in df.groupby("chrom", sort=False):
            self._cum[chrom], self._nbin[chrom] = self._build_one(
                grp["start"].to_numpy(), grp["end"].to_numpy(),
                grp["value"].to_numpy() * self.scale)

    def _build_one(self, starts: np.ndarray, ends: np.ndarray,
                   values: np.ndarray):
        """Spread over bins weighted by covered bases, then prefix-sum. bin_value = signal per bp."""
        b = self.bin_size
        nbin = int(ends.max()) // b + 1
        acc = np.zeros(nbin, dtype=np.float64)      # sum(value*bp) per bin
        bs = starts // b
        be = (ends - 1) // b                        # bin holding the end (inclusive)
        single = bs == be
        # intervals that fall entirely inside one bin
        if single.any():
            np.add.at(acc, bs[single],
                      (ends[single] - starts[single]) * values[single])
        # intervals spanning bins: first bin, last bin, the whole middle
        multi = ~single
        if multi.any():
            s, e, v = starts[multi], ends[multi], values[multi]
            sb, eb = bs[multi], be[multi]
            np.add.at(acc, sb, ((sb + 1) * b - s) * v)
            np.add.at(acc, eb, (e - eb * b) * v)
            # the middle bins are fully covered; accumulate them with a difference array
            diff = np.zeros(nbin + 1, dtype=np.float64)
            mid_s, mid_e = sb + 1, eb               # [mid_s, mid_e)
            has_mid = mid_s < mid_e
            if has_mid.any():
                np.add.at(diff, mid_s[has_mid], v[has_mid] * b)
                np.add.at(diff, mid_e[has_mid], -v[has_mid] * b)
                acc += np.cumsum(diff[:-1])
        acc /= b                                    # -> bin mean of signal per bp
        cum = np.zeros(nbin + 1, dtype=np.float64)
        np.cumsum(acc, out=cum[1:])
        return cum, nbin

    # -- queries ----------------------------------------------------------------

    def mean(self, chrom: str, start: int, end: int) -> float:
        """Mean signal over [start, end) after depth normalisation, at bin resolution."""
        cum = self._cum.get(chrom)
        if cum is None or end <= start:
            return 0.0
        b = self.bin_size
        nbin = self._nbin[chrom]
        bs = max(0, int(start) // b)
        be = min(nbin, int(end - 1) // b + 1)
        if bs >= be:
            return 0.0
        return float((cum[be] - cum[bs]) / (be - bs))

    def mean_many(self, chrom: str, starts: np.ndarray,
                  ends: np.ndarray) -> np.ndarray:
        """Vectorised interval means, called per mark while building the tables."""
        n = len(starts)
        out = np.zeros(n, dtype=np.float32)
        cum = self._cum.get(chrom)
        if cum is None or n == 0:
            return out
        b = self.bin_size
        nbin = self._nbin[chrom]
        bs = np.clip(np.asarray(starts, dtype=np.int64) // b, 0, nbin)
        be = np.clip((np.asarray(ends, dtype=np.int64) - 1) // b + 1, 0, nbin)
        ok = be > bs
        if ok.any():
            out[ok] = ((cum[be[ok]] - cum[bs[ok]])
                       / (be[ok] - bs[ok])).astype(np.float32)
        return out

    def point(self, chrom: str, pos: int) -> float:
        return self.mean(chrom, int(pos), int(pos) + 1)

    @property
    def empty(self) -> bool:
        return len(self._cum) == 0

    @property
    def chroms(self) -> List[str]:
        return sorted(self._cum)

    def memory_mb(self) -> float:
        return sum(a.nbytes for a in self._cum.values()) / 1e6


# -- loading several files ----------------------------------------------------

def load_rasters(paths: Sequence[str], bin_size: int = 50,
                 norm_total: float = 0.0,
                 keep_chroms: Optional[Iterable[str]] = None,
                 n_workers: int = 8) -> Dict[str, PrefixRaster]:
    """Load several bedgraphs in parallel. Returns {path: PrefixRaster}."""
    from concurrent.futures import ThreadPoolExecutor
    uniq = list(dict.fromkeys(str(p) for p in paths))
    keep = list(keep_chroms) if keep_chroms is not None else None
    logger.info(f"loading {len(uniq)} bedgraphs"
                + (f" (keeping only {len(keep)} chromosomes)" if keep else "")
                + f", {n_workers} threads ...")

    def _one(p: str):
        return p, PrefixRaster(p, bin_size=bin_size, norm_total=norm_total,
                               keep_chroms=keep)

    out: Dict[str, PrefixRaster] = {}
    with ThreadPoolExecutor(max_workers=max(1, n_workers)) as ex:
        for p, r in ex.map(_one, uniq):
            out[p] = r
    mem = sum(r.memory_mb() for r in out.values())
    n_missing = sum(1 for r in out.values() if r.empty)
    logger.info(f"rasters loaded: {len(out)} files, {mem / 1024:.2f} GB in memory"
                + (f", {n_missing} empty/missing" if n_missing else ""))
    return out


def depth_report(rasters: Dict[str, PrefixRaster]) -> pd.DataFrame:
    """Raw depth and normalisation factor per file, to check the scaling is sane."""
    rows = [{"path": Path(p).name, "raw_total": r.raw_total,
             "scale": r.scale, "empty": r.empty}
            for p, r in rasters.items()]
    return pd.DataFrame(rows).sort_values("raw_total")


def load_chrom_sizes(path: str) -> Dict[str, int]:
    if not path or not os.path.exists(path):
        logger.warning(f"chrom.sizes does not exist: {path}")
        return {}
    df = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1],
                     names=["chrom", "size"], dtype={"chrom": str, "size": np.int64})
    return dict(zip(df["chrom"], df["size"]))


def autosomes(chrom_sizes: Dict[str, int]) -> List[str]:
    want = [f"chr{i}" for i in range(1, 23)]
    return [c for c in want if c in chrom_sizes] or want


# -- command-line self-check --------------------------------------------------

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description="rasterise one bedgraph, print its depth and a few interval means")
    ap.add_argument("bedgraph")
    ap.add_argument("--bin-size", type=int, default=50)
    ap.add_argument("--norm-total", type=float, default=1e9)
    ap.add_argument("--chroms", default=None, help="comma-separated, keep only these")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    keep = a.chroms.split(",") if a.chroms else None
    r = PrefixRaster(a.bedgraph, bin_size=a.bin_size,
                     norm_total=a.norm_total, keep_chroms=keep)
    print(f"raw_total(sum value*bp) = {r.raw_total:.4g}   scale = {r.scale:.4g}")
    print(f"{len(r.chroms)} chromosomes, {r.memory_mb():.1f} MB in memory")
    for c in r.chroms[:3]:
        n = r._nbin[c] * r.bin_size
        print(f"  {c}: about {n/1e6:.1f} Mb long, "
              f"whole-chromosome mean {r.mean(c, 0, n):.4g}")
