"""
intervals.py -- interval sets: nearest neighbour, signed distance, overlap fraction
--------------------------------------------------------------------------
Every V4 token is an interval (peak, gene, dCas9 site) and every feature comes
from interval relationships. Everything here is vectorised: group by chromosome

* IntervalSet.nearest(pos)        -> index of the nearest interval + signed distance
* IntervalSet.nearest_k(pos, k_up, k_down) -> k intervals on each side of the anchor
* IntervalSet.overlap_frac(s, e)  -> fraction of the query interval covered by the set
* IntervalSet.covers(pos)         -> whether a point falls inside an interval

Sign convention for distances (used everywhere): the position of **the interval
relative to the query point**. The query point is the reference (the anchor);
an interval upstream (to its left) is negative, downstream positive, and 0 when
Does not need torch.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def merge_intervals(starts: np.ndarray, ends: np.ndarray
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Merge overlapping intervals; returns sorted, disjoint (starts, ends)."""
    if len(starts) == 0:
        return (np.zeros(0, dtype=np.int64),) * 2
    order = np.argsort(starts, kind="stable")
    s, e = np.asarray(starts, dtype=np.int64)[order], np.asarray(ends, dtype=np.int64)[order]
    # vectorised: a new segment starts where start > the running maximum end
    running_max_end = np.maximum.accumulate(e)
    new_seg = np.empty(len(s), dtype=bool)
    new_seg[0] = True
    new_seg[1:] = s[1:] > running_max_end[:-1]
    gid = np.cumsum(new_seg) - 1
    out_s = s[new_seg]
    out_e = np.maximum.reduceat(e, np.flatnonzero(new_seg))
    assert len(out_s) == len(out_e) == gid[-1] + 1
    return out_s, out_e


class IntervalSet:
    """
    Intervals grouped by chromosome, optionally carrying numeric attributes (score, ...).
    Within a chromosome they are sorted by start; `merge=True` merges overlaps (attributes are dropped).
    """

    def __init__(self, df: Optional[pd.DataFrame] = None, merge: bool = False,
                 attrs: Sequence[str] = ()):
        """df needs chrom/start/end; attrs lists the numeric columns to keep."""
        self._s: Dict[str, np.ndarray] = {}
        self._e: Dict[str, np.ndarray] = {}
        self._a: Dict[str, Dict[str, np.ndarray]] = {}
        self._idx: Dict[str, np.ndarray] = {}   # back to the original df row index
        self.attrs = list(attrs)
        self.merged = merge
        if df is None or len(df) == 0:
            return
        df = df.reset_index(drop=False).rename(columns={"index": "_row"})
        for chrom, g in df.groupby("chrom", sort=False):
            s = g["start"].to_numpy(dtype=np.int64)
            e = g["end"].to_numpy(dtype=np.int64)
            if merge:
                s, e = merge_intervals(s, e)
                self._s[chrom], self._e[chrom] = s, e
                self._idx[chrom] = np.arange(len(s), dtype=np.int64)
                self._a[chrom] = {}
                continue
            order = np.argsort(s, kind="stable")
            self._s[chrom], self._e[chrom] = s[order], e[order]
            self._idx[chrom] = g["_row"].to_numpy(dtype=np.int64)[order]
            self._a[chrom] = {k: g[k].to_numpy()[order] for k in self.attrs}

    # -- construction --------------------------------------------------------

    @classmethod
    def from_bed(cls, path: str, merge: bool = True,
                 keep_chroms: Optional[Sequence[str]] = None) -> "IntervalSet":
        if not path or not os.path.exists(path):
            logger.warning(f"BED does not exist: {path}")
            return cls()
        df = pd.read_csv(path, sep="\t", header=None, comment="#", usecols=[0, 1, 2],
                         names=["chrom", "start", "end"],
                         dtype={"chrom": str, "start": np.int64, "end": np.int64})
        if keep_chroms is not None:
            df = df[df["chrom"].isin(set(keep_chroms))]
        return cls(df, merge=merge)

    @property
    def chroms(self) -> List[str]:
        return sorted(self._s)

    def __len__(self) -> int:
        return int(sum(len(v) for v in self._s.values()))

    def n_on(self, chrom: str) -> int:
        return len(self._s.get(chrom, ()))

    def arrays(self, chrom: str):
        """-> (starts, ends, original df row index); empty arrays for an unknown chromosome."""
        if chrom not in self._s:
            z = np.zeros(0, dtype=np.int64)
            return z, z, z
        return self._s[chrom], self._e[chrom], self._idx[chrom]

    def attr(self, chrom: str, name: str) -> np.ndarray:
        return self._a.get(chrom, {}).get(name, np.zeros(self.n_on(chrom)))

    # -- queries ---------------------------------------------------------------

    def covers(self, chrom: str, pos: np.ndarray) -> np.ndarray:
        """Whether a point falls inside an interval. With overlapping intervals it
        decides by the nearest left edge, so it is only exact for merge=True sets; use overlap_frac otherwise."""
        pos = np.asarray(pos, dtype=np.int64)
        out = np.zeros(len(pos), dtype=bool)
        if chrom not in self._s or len(pos) == 0:
            return out
        s, e = self._s[chrom], self._e[chrom]
        i = np.searchsorted(s, pos, side="right") - 1
        ok = i >= 0
        out[ok] = e[i[ok]] > pos[ok]
        return out

    def nearest(self, chrom: str, pos: np.ndarray
                ) -> Tuple[np.ndarray, np.ndarray]:
        """
        -> (local index within the chromosome, signed distance).
        The distance is the interval relative to pos: negative to the left of pos, positive to the right, 0 when pos is inside.
        An empty set returns (-1, +inf).
        """
        pos = np.asarray(pos, dtype=np.int64)
        n = len(pos)
        if chrom not in self._s or self.n_on(chrom) == 0 or n == 0:
            return (np.full(n, -1, dtype=np.int64),
                    np.full(n, np.inf, dtype=np.float64))
        s, e = self._s[chrom], self._e[chrom]
        m = len(s)
        # candidate 1: the last interval whose start <= pos; candidate 2: the next one
        j = np.searchsorted(s, pos, side="right") - 1
        cand = np.stack([np.clip(j, 0, m - 1), np.clip(j + 1, 0, m - 1)], axis=1)
        # interval relative to pos: to the right (pos < start) -> positive; to the left -> negative; covering pos -> 0
        cs, ce = s[cand], e[cand]
        d = np.where(pos[:, None] < cs, cs - pos[:, None],
                     np.where(pos[:, None] >= ce, (ce - 1) - pos[:, None], 0))
        pick = np.argmin(np.abs(d), axis=1)
        r = np.arange(n)
        return cand[r, pick].astype(np.int64), d[r, pick].astype(np.float64)

    def nearest_k(self, chrom: str, pos: np.ndarray, k_up: int, k_down: int,
                  d_max: Optional[float] = None):
        """
        Take the nearest intervals on each side of the anchor. k_up upstream
        (midpoint < anchor, negative distance), k_down downstream (positive).
        -> (anchor_row, local_idx, signed_dist), three flattened arrays of equal
        length, sorted by (anchor, |distance|). anchor_row indexes into pos.
        """
        pos = np.asarray(pos, dtype=np.int64)
        empty = (np.zeros(0, dtype=np.int64),) * 2 + (np.zeros(0, dtype=np.float64),)
        if chrom not in self._s or self.n_on(chrom) == 0 or len(pos) == 0:
            return empty
        s, e = self._s[chrom], self._e[chrom]
        m = len(s)
        # order by interval midpoint, then take k on each side
        mid = (s + e) // 2
        order = np.argsort(mid, kind="stable")
        mid_sorted = mid[order]
        ins = np.searchsorted(mid_sorted, pos, side="left")
        rows, idxs = [], []
        for off in range(1, k_up + 1):            # upstream (midpoint < pos)
            j = ins - off
            ok = j >= 0
            rows.append(np.flatnonzero(ok)); idxs.append(order[j[ok]])
        for off in range(0, k_down):              # downstream (midpoint >= pos)
            j = ins + off
            ok = j < m
            rows.append(np.flatnonzero(ok)); idxs.append(order[j[ok]])
        if not rows:
            return empty
        ar = np.concatenate(rows).astype(np.int64)
        li = np.concatenate(idxs).astype(np.int64)
        if len(ar) == 0:
            return empty
        p = pos[ar]
        cs, ce = s[li], e[li]
        d = np.where(p < cs, cs - p,
                     np.where(p >= ce, (ce - 1) - p, 0)).astype(np.float64)
        if d_max is not None:
            keep = np.abs(d) <= d_max
            ar, li, d = ar[keep], li[keep], d[keep]
        # the same interval can be picked from both sides of one anchor; deduplicate
        if len(ar):
            key = ar.astype(np.int64) * (m + 1) + li
            _, uniq = np.unique(key, return_index=True)
            uniq.sort()
            ar, li, d = ar[uniq], li[uniq], d[uniq]
        srt = np.lexsort((np.abs(d), ar))
        return ar[srt], li[srt], d[srt]

    def overlap_frac(self, chrom: str, starts: np.ndarray, ends: np.ndarray
                     ) -> np.ndarray:
        """
        Fraction of the query interval [start, end) covered by the set, 0-1.
        Requires a merged set (disjoint intervals), otherwise overlaps are double counted.
        Implementation: prefix sums of covered length over the merged intervals, then two searchsorted calls.
        """
        starts = np.asarray(starts, dtype=np.int64)
        ends = np.asarray(ends, dtype=np.int64)
        out = np.zeros(len(starts), dtype=np.float32)
        if chrom not in self._s or len(starts) == 0:
            return out
        s, e = self._s[chrom], self._e[chrom]
        if not self.merged:
            s, e = merge_intervals(s, e)
        cum = np.zeros(len(s) + 1, dtype=np.int64)
        np.cumsum(e - s, out=cum[1:])

        def covered_upto(x: np.ndarray) -> np.ndarray:
            """Number of covered bases in [0, x)."""
            i = np.searchsorted(s, x, side="right") - 1   # the last start <= x
            res = np.where(i >= 0, cum[np.maximum(i, 0)], 0)
            partial = np.where(i >= 0,
                               np.clip(x - s[np.maximum(i, 0)], 0,
                                       e[np.maximum(i, 0)] - s[np.maximum(i, 0)]),
                               0)
            return res + partial

        width = np.maximum(ends - starts, 1)
        cov = covered_upto(ends) - covered_upto(starts)
        return np.clip(cov / width, 0.0, 1.0).astype(np.float32)


# -- broadPeak ---------------------------------------------------------------

BROADPEAK_COLS = ["chrom", "start", "end", "name", "score", "strand",
                  "signalValue", "pValue", "qValue"]


def load_broadpeak(path: str, min_signal: float = 0.0,
                   min_width: int = 0, max_width: int = 0,
                   keep_chroms: Optional[Sequence[str]] = None,
                   min_qvalue: float = 0.0) -> pd.DataFrame:
    """
    The 9 columns of a MACS2 broad peak. Returns chrom/start/end/signal/qvalue/width.

    signal = column 7, signalValue (fold enrichment)
    qvalue = column 9 (-log10 q) -- prefer this for filtering: its dynamic range
             is an order of magnitude wider than fold enrichment and it has an
             absolute meaning (1.3 ~ FDR 5%, 2.0 ~ 1%), so it is comparable across marks.

    With too few columns it degrades to BED3 (signal/qvalue set to NaN, treated
    as passing any filter, and the feature is marked missing while building).
    """
    if not path or not os.path.exists(path):
        return pd.DataFrame(columns=["chrom", "start", "end", "signal",
                                     "qvalue", "width"])
    try:
        df = pd.read_csv(path, sep="\t", header=None, comment="#",
                         usecols=[0, 1, 2, 6, 8],
                         names=["chrom", "start", "end", "signal", "qvalue"],
                         dtype={"chrom": str, "start": np.int64, "end": np.int64,
                                "signal": np.float64, "qvalue": np.float64})
    except (ValueError, IndexError):
        df = pd.read_csv(path, sep="\t", header=None, comment="#", usecols=[0, 1, 2],
                         names=["chrom", "start", "end"],
                         dtype={"chrom": str, "start": np.int64, "end": np.int64})
        df["signal"] = np.nan
        df["qvalue"] = np.nan
        logger.warning(f"{os.path.basename(path)} is not a 9-column broadPeak, "
                       "the peak score features will be missing")
    if keep_chroms is not None:
        df = df[df["chrom"].isin(set(keep_chroms))]
    df["width"] = df["end"] - df["start"]
    if min_signal > 0:
        df = df[df["signal"].isna() | (df["signal"] >= min_signal)]
    if min_qvalue > 0:
        # MACS2 yields NaN for the BED3-degraded case; treat NaN as passing rather than silently dropping everything
        df = df[df["qvalue"].isna() | (df["qvalue"] >= min_qvalue)]
    if min_width > 0:
        df = df[df["width"] >= min_width]
    if max_width and max_width > 0:
        df = df[df["width"] <= max_width]
    return df.reset_index(drop=True)


def load_peaks_auto(path: str, keep_chroms: Optional[Sequence[str]] = None
                    ) -> pd.DataFrame:
    """
    Auto-detects BED3 / broadPeak (9 columns) / narrowPeak (10 columns).
    Returns chrom/start/end/signal/qvalue/width/summit/n_cols.

    summit is an **absolute coordinate**: narrowPeak's column 10 is an offset
    from start, and this adds start back. Without a summit column it falls back to the midpoint.

    Why summits matter: dCas9 binds at a point (20 nt sgRNA + PAM), not over a
    domain. Using a peak midpoint on a 500 bp peak can be two or three hundred
    bp off the true binding site -- and rho(distance) has to resolve decay inside 1 kb.
    So the dCas9 ChIP should be called with macs2 --call-summits (narrow), not --broad.
    """
    empty = pd.DataFrame(columns=["chrom", "start", "end", "signal",
                                  "qvalue", "width", "summit", "n_cols"])
    if not path or not os.path.exists(path):
        return empty
    base = dict(sep="\t", header=None, comment="#",
                dtype={0: str, 1: np.int64, 2: np.int64})
    df, n_cols = None, 0
    # narrowPeak: column 7 signalValue, column 9 qValue, column 10 summit offset
    for cols, names, nc in (
            ([0, 1, 2, 6, 8, 9], ["chrom", "start", "end", "signal",
                                  "qvalue", "summit_off"], 10),
            ([0, 1, 2, 6, 8], ["chrom", "start", "end", "signal",
                               "qvalue"], 9),
            ([0, 1, 2], ["chrom", "start", "end"], 3)):
        try:
            df = pd.read_csv(path, usecols=cols, names=names, **base)
            n_cols = nc
            break
        except (ValueError, IndexError):
            continue
    if df is None or df.empty:
        return empty
    if "signal" not in df:
        df["signal"] = np.nan
    if "qvalue" not in df:
        df["qvalue"] = np.nan
    if "summit_off" in df:
        # MACS2 writes -1 when there is no summit
        off = pd.to_numeric(df["summit_off"], errors="coerce")
        df["summit"] = np.where(off.notna() & (off >= 0),
                                df["start"] + off.fillna(0).astype(np.int64),
                                (df["start"] + df["end"]) // 2)
        df = df.drop(columns=["summit_off"])
    else:
        df["summit"] = (df["start"] + df["end"]) // 2
    df["width"] = df["end"] - df["start"]
    df["n_cols"] = n_cols
    if keep_chroms is not None:
        df = df[df["chrom"].isin(set(keep_chroms))]
    return df.reset_index(drop=True)


def subtract(df: pd.DataFrame, blacklist: IntervalSet,
             max_overlap: float = 0.5) -> pd.DataFrame:
    """Drop intervals overlapping the blacklist by more than max_overlap."""
    if df.empty or len(blacklist) == 0:
        return df
    keep = np.ones(len(df), dtype=bool)
    for chrom, g in df.groupby("chrom", sort=False):
        f = blacklist.overlap_frac(chrom, g["start"].to_numpy(), g["end"].to_numpy())
        keep[g.index.to_numpy()] = f <= max_overlap
    return df[keep].reset_index(drop=True)
