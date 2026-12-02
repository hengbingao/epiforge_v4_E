# -*- coding: utf-8 -*-
"""Single source of truth for mark / BEP names.

Each figure module used to look for mark_names.npy / bep_names.npy in the
current directory, so running from elsewhere produced mark0 / BEP0. The names
are already in predictions.npz (the `marks` and `beps` string arrays); read them there.
"""
from __future__ import annotations
import glob
import os
import numpy as np


def _pick(z, want):
    for k in z.files:
        if want in k.lower() and z[k].dtype.kind in "US":
            return [str(x) for x in z[k]]
    return None


def resolve_names(pred_glob: str, tokens_dir: str | None = None):
    """-> (marks, beps). Either may be None if not found; the caller falls back."""
    marks = beps = None
    for p in sorted(glob.glob(pred_glob)):
        try:
            z = np.load(p, allow_pickle=False)
        except Exception:
            continue
        marks = marks or _pick(z, "mark")
        beps = beps or _pick(z, "bep")
        if marks and beps:
            return marks, beps
    if tokens_dir:
        for f in sorted(glob.glob(os.path.join(tokens_dir, "tokens_*.npz"))):
            try:
                z = np.load(f, allow_pickle=False)
            except Exception:
                continue
            marks = marks or _pick(z, "mark")
            beps = beps or _pick(z, "bep")
            if marks and beps:
                break
    return marks, beps


def short(name: str) -> str:
    """BEP100_ZIM3 -> ZIM3"""
    return name.split("_", 1)[-1]


# Fixed column order for marks: active -> Pol II -> arginine methylation -> repressive -> ATAC.
# Fixed rather than sorted by value, so figures can be compared side by side.
MARK_ORDER = [
    "H3K4me3", "H3K4me2", "H2BK20ac", "H3K27ac", "H3K9ac", "H3K14ac",
    "H3K18ac", "H4K8ac", "H4K5ac", "H4K16ac", "H4K20ac", "H3K36me3",
    "Pol_II_Ser2P", "Total_RNA_Pol_II", "H3R17me2a", "H3R8me2a",
    "H4R3me2s", "H3S10ph", "H3K4me1", "H4K20me1", "H3K36me2",
    "H2AK119ub1", "H3K27me1", "H3K27me2", "H3K27me3", "H3K9me2",
    "H3K9me3", "H4K20me3", "ATAC",
]
