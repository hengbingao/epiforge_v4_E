"""
strata.py -- distance strata (same definition as V3's data/strata.py so the
--------------------------------------------------------------------------
0 = inside a dCas9 site (distance 0), then (0,e0], (e0,e1], ..., (e_last, inf).
Default bins: peak | <1kb | 1-5kb | 5-20kb | 20-50kb | >50kb
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

DEFAULT_EDGES = [1000, 5000, 20000, 50000]


def _fmt_bp(e: int) -> str:
    return f"{e // 1000}kb" if e % 1000 == 0 else f"{e}bp"


def strata_names(edges: Sequence[int]) -> List[str]:
    edges = [int(e) for e in edges]
    names = ["peak", f"<{_fmt_bp(edges[0])}"]
    for a, b in zip(edges[:-1], edges[1:]):
        names.append(f"{a // 1000}-{b // 1000}kb"
                     if a % 1000 == 0 and b % 1000 == 0 else f"{a}-{b}bp")
    names.append(f">{_fmt_bp(edges[-1])}")
    return names


def distance_strata(dist, edges: Sequence[int] = DEFAULT_EDGES) -> np.ndarray:
    d = np.abs(np.asarray(dist, dtype=np.float64))
    s = 1 + np.searchsorted(np.asarray(edges, dtype=np.float64), d, side="left")
    s[d <= 0] = 0
    return s.astype(np.int64)
