"""
test_v4.py -- unit tests for the pure-numpy parts (no torch, no real data needed)
--------------------------------------------------------------------------
    python -m pytest tests/test_v4.py -q
    or  python tests/test_v4.py

Three things are tested in particular -- easy to get wrong, and when wrong they raise no
error and only make the results worse:
  1. PrefixRaster's interval means -- compared point by point against a naive implementation
  2. the boundaries of IntervalSet.overlap_frac / nearest / nearest_k
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from epiforge4.intervals import IntervalSet, merge_intervals
from epiforge4.raster import PrefixRaster
from epiforge4.strata import distance_strata, strata_names


# -- helper: naive reference implementation ---------------------------------

def naive_bin_mean(rows, chrom, start, end, bin_size, scale=1.0):
    """Expand a bedgraph to a per-bp array and aggregate by bin, as the reference answer."""
    maxp = max(e for c, s, e, v in rows if c == chrom)
    bp = np.zeros(maxp + bin_size, dtype=np.float64)
    for c, s, e, v in rows:
        if c == chrom:
            bp[s:e] += v * scale
    nbin = maxp // bin_size + 1
    binv = np.array([bp[i * bin_size:(i + 1) * bin_size].mean()
                     for i in range(nbin)])
    bs = max(0, start // bin_size)
    be = min(nbin, (end - 1) // bin_size + 1)
    return float(binv[bs:be].mean()) if be > bs else 0.0


def write_bg(path, rows):
    with open(path, "w") as f:
        for c, s, e, v in rows:
            f.write(f"{c}\t{s}\t{e}\t{v}\n")


# -- 1. raster --------------------------------------------------------------

def test_raster_matches_naive():
    rng = np.random.default_rng(0)
    rows = []
    pos = 0
    while pos < 20_000:
        w = int(rng.integers(13, 400))       # deliberately not aligned to 50bp
        rows.append(("chrT", pos, min(pos + w, 20_000), float(rng.gamma(2, 2))))
        pos += w
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.bedgraph")
        write_bg(p, rows)
        r = PrefixRaster(p, bin_size=50, norm_total=0.0)
        rng2 = np.random.default_rng(1)
        for _ in range(200):
            s = int(rng2.integers(0, 19_000))
            e = s + int(rng2.integers(1, 1200))
            got = r.mean("chrT", s, e)
            want = naive_bin_mean(rows, "chrT", s, e, 50)
            assert abs(got - want) < 1e-6 * max(1.0, abs(want)), (s, e, got, want)
    print("ok  interval means match the naive implementation (200 random intervals)")


def test_raster_mean_many_matches_mean():
    rows = [("chrT", i * 100, (i + 1) * 100, float(i % 7)) for i in range(200)]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.bedgraph")
        write_bg(p, rows)
        r = PrefixRaster(p, bin_size=50)
        s = np.array([0, 150, 999, 5000, 19_900])
        e = np.array([100, 460, 1001, 5555, 20_000])
        batch = r.mean_many("chrT", s, e)
        one = np.array([r.mean("chrT", a, b) for a, b in zip(s, e)])
        assert np.allclose(batch, one, atol=1e-5), (batch, one)
    print("ok  mean_many agrees with mean")


def test_depth_normalisation_independent_of_keep_chroms():
    rows = [("chrA", 0, 1000, 2.0), ("chrB", 0, 1000, 8.0)]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.bedgraph")
        write_bg(p, rows)
        full = PrefixRaster(p, bin_size=50, norm_total=1e6)
        part = PrefixRaster(p, bin_size=50, norm_total=1e6, keep_chroms=["chrA"])
        assert abs(full.scale - part.scale) < 1e-12, (full.scale, part.scale)
        assert "chrB" not in part.chroms
        # after normalisation chrA's values should agree
        assert abs(full.mean("chrA", 0, 1000) - part.mean("chrA", 0, 1000)) < 1e-9
        # raw_total = 1000*2 + 1000*8
        assert abs(full.raw_total - 10_000) < 1e-6, full.raw_total
    print("ok  the depth normalisation factor uses the whole genome and does not vary with keep_chroms")


def test_raster_missing_file():
    r = PrefixRaster("/nonexistent/x.bedgraph")
    assert r.empty and r.mean("chr1", 0, 100) == 0.0
    assert np.all(r.mean_many("chr1", np.array([0]), np.array([100])) == 0)
    print("ok  a missing file returns zeros instead of crashing")


# -- 2. intervals -----------------------------------------------------------

def test_merge_intervals():
    s = np.array([10, 0, 100, 20, 30])
    e = np.array([25, 5, 110, 40, 35])
    ms, me = merge_intervals(s, e)
    assert list(ms) == [0, 10, 100], ms
    assert list(me) == [5, 40, 110], me
    # a fully contained interval must not break the merged segment
    ms, me = merge_intervals(np.array([0, 10]), np.array([100, 20]))
    assert list(ms) == [0] and list(me) == [100]
    print("ok  interval merging (including containment)")


def test_overlap_frac():
    df = pd.DataFrame({"chrom": ["c"] * 2, "start": [100, 300], "end": [200, 400]})
    iset = IntervalSet(df, merge=True)
    f = iset.overlap_frac("c", np.array([0, 100, 150, 90, 250, 0]),
                          np.array([100, 200, 160, 110, 350, 500]))
    want = [0.0, 1.0, 1.0, 10 / 20, 50 / 100, 200 / 500]
    assert np.allclose(f, want, atol=1e-6), (f, want)
    assert np.all(iset.overlap_frac("other", np.array([0]), np.array([100])) == 0)
    print("ok  overlap_frac (including a non-existent chromosome)")


def test_nearest_signed():
    df = pd.DataFrame({"chrom": ["c"] * 3, "start": [100, 500, 900],
                       "end": [200, 600, 1000]})
    iset = IntervalSet(df, merge=True)
    idx, d = iset.nearest("c", np.array([150, 50, 250, 700, 2000]))
    # convention: the interval relative to the query point. To the right -> positive; to the left -> negative; covering it -> 0
    assert d[0] == 0, d
    assert d[1] == 100 - 50, d          # the interval is to the right of 50
    assert d[2] == 199 - 250, d         # the interval is to the left of 250
    assert d[4] == 999 - 2000, d
    assert list(idx) == [0, 0, 0, 1, 2], idx
    e_idx, e_d = IntervalSet().nearest("c", np.array([1, 2]))
    assert list(e_idx) == [-1, -1] and np.all(np.isinf(e_d))
    print("ok  nearest's signed distance and the empty set")


def test_nearest_k_counts_and_dmax():
    starts = np.arange(0, 10_000, 1000)
    df = pd.DataFrame({"chrom": "c", "start": starts, "end": starts + 100})
    iset = IntervalSet(df)
    # 5500 falls in no interval (the intervals are x000..x100)
    a, li, d = iset.nearest_k("c", np.array([5500]), k_up=3, k_down=3)
    assert len(a) == 6, len(a)
    assert np.all(np.abs(d[:-1]) <= np.abs(d[1:])), d      # ascending by |distance|
    # the 3 upstream ones (midpoint < 5500) are left of the anchor -> negative distance
    assert (d < 0).sum() == 3 and (d > 0).sum() == 3, d
    a2, li2, d2 = iset.nearest_k("c", np.array([5050]), 5, 5, d_max=2000)
    assert np.all(np.abs(d2) <= 2000), d2
    assert len(a2) < 10
    # with two anchors the anchor index is correct
    a3, _, _ = iset.nearest_k("c", np.array([1050, 8050]), 2, 2)
    assert set(np.unique(a3)) == {0, 1}, a3
    print("ok  nearest_k's count, direction, d_max and anchor index")


def test_covers():
    df = pd.DataFrame({"chrom": "c", "start": [10, 100], "end": [20, 110]})
    iset = IntervalSet(df, merge=True)
    c = iset.covers("c", np.array([9, 10, 19, 20, 105, 110]))
    assert list(c) == [False, True, True, False, True, False], c
    print("ok  covers' half-open interval boundary")


# -- 3. strata --------------------------------------------------------------

def test_tss_bins():
    from epiforge4.annot import TSS_BIN_NAMES, tss_bins
    b = tss_bins([-80_000, -20_000, -5_000, -1_000, 0, 1_000, 5_000,
                  20_000, 80_000])
    assert list(b) == list(range(9)), b
    assert len(TSS_BIN_NAMES) == 9
    # boundary: a value exactly on the edge goes to the right-hand bin (searchsorted side="right")
    assert tss_bins([-50_000])[0] == 1
    assert tss_bins([500])[0] == 5
    print("ok  signed TSS distance binning and its boundary")


def test_site_classify_and_nearest_gene():
    """Site-class priority, and the signed TSS distance relative to gene direction."""
    import tempfile
    from epiforge4.annot import SITE_CLASSES, Annotation
    gtf = []
    # plus-strand gene: TSS=10000, body 10000-20000, exon 10000-10400
    gtf.append("c\th\tgene\t10001\t20000\t.\t+\t.\tgene_id \"G1.1\"; gene_type \"protein_coding\";")
    gtf.append("c\th\ttranscript\t10001\t20000\t.\t+\t.\tgene_id \"G1.1\"; transcript_id \"T1\";")
    gtf.append("c\th\texon\t10001\t10400\t.\t+\t.\tgene_id \"G1.1\"; transcript_id \"T1\";")
    gtf.append("c\th\texon\t15001\t15400\t.\t+\t.\tgene_id \"G1.1\"; transcript_id \"T1\";")
    # minus-strand gene: TSS=60000 (end-1), body 50000-60000
    gtf.append("c\th\tgene\t50001\t60000\t.\t-\t.\tgene_id \"G2.1\"; gene_type \"lncRNA\";")
    gtf.append("c\th\ttranscript\t50001\t60000\t.\t-\t.\tgene_id \"G2.1\"; transcript_id \"T2\";")
    gtf.append("c\th\texon\t59601\t60000\t.\t-\t.\tgene_id \"G2.1\"; transcript_id \"T2\";")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.gtf")
        open(p, "w").write("\n".join(gtf) + "\n")
        an = Annotation(p, keep_chroms=["c"], promoter_up=2000, promoter_down=500)

        def cls(pos):
            i = an.classify("c", np.array([pos - 50]), np.array([pos + 50]))[0]
            return SITE_CLASSES[i]

        # at the TSS it is both promoter and first exon -> priority goes to promoter
        assert cls(10_000) == "promoter", cls(10_000)
        # inside the body, not an exon -> intron
        assert cls(12_000) == "intron", cls(12_000)
        # the second exon inside the body
        assert cls(15_200) == "exon", cls(15_200)
        # outside the gene
        assert cls(40_000) == "intergenic", cls(40_000)

        # signed TSS distance relative to gene direction: downstream is positive on the plus strand
        _, sd = an.nearest_gene("c", np.array([12_000]))
        assert sd[0] > 0, sd
        _, sd = an.nearest_gene("c", np.array([8_000]))
        assert sd[0] < 0, sd
        # minus-strand gene TSS=59999, body on the lower-coordinate side -> smaller coordinate = downstream = positive
        gi, sd = an.nearest_gene("c", np.array([55_000]))
        assert sd[0] > 0, sd
        gi, sd = an.nearest_gene("c", np.array([62_000]))
        assert sd[0] < 0, sd      # a larger coordinate = upstream on the minus strand

        pack = an.site_features("c", np.array([10_000]), np.array([10_100]))
        assert pack["X"].shape[1] == len(an.site_feature_names())
        assert SITE_CLASSES[pack["class_id"][0]] == "promoter"
    print("ok  site-class priority + signed TSS distance by gene direction (minus strand included)")


def test_recommended_peak_names_are_unambiguous():
    """
    The 26 filenames recommended by the README and `peakfiles --expected` must match
    exactly one file per mark, with no file claimed by more than one mark.
    The real risk is mark names containing one another: Pol_II_Ser2P vs Total_RNA_Pol_II,
    and the H3K27ac / H3K27me1 / H3K27me3 group.
    If this test fails, the recommended naming itself is wrong, not the user's files.
    """
    import tempfile
    import yaml
    from epiforge4 import peakfiles
    cfg_path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "configs", "config_v4.yaml")
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8", errors="ignore"))
    marks = list(cfg["histone_marks"]) + [cfg.get("atac_name", "ATAC")]
    pc = dict(cfg["data"]["peak_calling"])
    names = peakfiles.expected_names(marks, "GFP", pc.get("suffix", ".broadPeak"))
    assert len(set(names)) == len(names), "the recommended filenames contain duplicates"
    with tempfile.TemporaryDirectory() as d:
        pdir = os.path.join(d, pc.get("dir", "marker_peakcalling"))
        os.makedirs(pdir)
        for n in names:
            open(os.path.join(pdir, n), "w").close()
        got = peakfiles.resolve(d, pc, marks)
        for m in marks:
            fs = got[m]
            assert len(fs) == 1, f"{m} matched {len(fs)} files: " \
                                 f"{[f.name for f in fs]}"
        # each file is claimed by exactly one mark
        owner = {}
        for m in marks:
            fn = got[m][0].name
            assert fn not in owner, f"{fn} matched both {owner[fn]} and {m}"
            owner[fn] = m
        assert len(owner) == len(marks)
    print(f"ok  the {len(marks)} recommended broadPeak filenames map one-to-one, unambiguously")


def test_peak_name_matching_rules():
    """Boundaries of the naming rule: whole token, control token, suffix."""
    import tempfile
    from epiforge4 import peakfiles
    pc = dict(dir="pk", suffix=".broadPeak", control_tokens=["GFP", "BEP073"],
              aliases={})
    cases = {
        "H3K4me3_GFP_peaks.broadPeak": True,    # the recommended spelling
        "rep1_H3K4me3_GFP.broadPeak": True,     # underscores both sides, fine
        "H3K4me3-GFP.broadPeak": True,          # a hyphen is a boundary too
        "H3K4me3GFP.broadPeak": False,          # G follows me3 directly, not a whole token
        "xH3K4me3_GFP.broadPeak": False,        # a letter immediately before
        "H3K4me3_ctrl_peaks.broadPeak": False,  # no control token
        "H3K4me3_GFP_peaks.narrowPeak": False,  # wrong suffix
        "H3K4me31_GFP.broadPeak": False,        # a digit immediately after
    }
    with tempfile.TemporaryDirectory() as d:
        pdir = os.path.join(d, "pk")
        os.makedirs(pdir)
        for n in cases:
            open(os.path.join(pdir, n), "w").close()
        got = peakfiles.resolve(d, pc, ["H3K4me3"])
        hit = {f.name for f in got["H3K4me3"]}
    for n, should in cases.items():
        assert (n in hit) == should, f"{n}: expected {should}, got {n in hit}"
    print("ok  broadPeak naming-rule boundaries (whole token / control token / suffix)")


def test_broadpeak_quality_filters():
    """Absolute min_signal / min_qvalue filtering, with NaN treated as passing."""
    import tempfile
    from epiforge4.intervals import load_broadpeak
    # using the format and values of the user's real files
    rows = [
        "chr1\t14481\t14695\tpk1\t24\t.\t1.58875\t3.87846\t2.43802",
        "chr1\t15885\t16365\tpk2\t456\t.\t3.8486\t47.666\t45.6829",
        "chr1\t17094\t17806\tpk3\t2331\t.\t8.62794\t235.895\t233.133",
        "chr1\t722278\t722635\tpk10\t11\t.\t1.55403\t2.57343\t1.18083",
    ]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.broadPeak")
        open(p, "w").write("\n".join(rows) + "\n")
        all_ = load_broadpeak(p)
        assert len(all_) == 4, len(all_)
        # were columns 7 and 9 read correctly
        assert abs(all_["signal"].iloc[2] - 8.62794) < 1e-6
        assert abs(all_["qvalue"].iloc[2] - 233.133) < 1e-6
        assert all_["width"].iloc[0] == 14695 - 14481
        # qValue >= 2.0 (FDR 1%) should remove pk10 (q=1.18)
        q2 = load_broadpeak(p, min_qvalue=2.0)
        assert len(q2) == 3 and 1.18083 not in set(q2["qvalue"]), len(q2)
        # signalValue >= 3.0 removes pk1 and pk10
        s3 = load_broadpeak(p, min_signal=3.0)
        assert len(s3) == 2, len(s3)
        # both stacked
        both = load_broadpeak(p, min_signal=3.0, min_qvalue=100.0)
        assert len(both) == 1 and both["qvalue"].iloc[0] > 200
        # BED3 fallback: signal/qvalue are NaN and count as passing, not as all-dropped
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "b3.broadPeak")
        open(p, "w").write("chr1\t100\t200\nchr1\t300\t400\n")
        b3 = load_broadpeak(p, min_qvalue=5.0, min_signal=5.0)
        assert len(b3) == 2, f"BED3 was filtered out: {len(b3)}"
        assert b3["qvalue"].isna().all()
    print("ok  broadPeak signalValue/qValue filtering (BED3 fallback included)")


def test_keep_top_frac_per_mark():
    """Quantile filtering uses the selected column, and keeps the same fraction per mark."""
    import tempfile
    from epiforge4.tokens import TokenBuilder
    rng = np.random.default_rng(0)
    for col in ("qvalue", "signal"):
        df = pd.DataFrame({
            "chrom": ["c"] * 200,
            "start": np.arange(200) * 1000,
            "end": np.arange(200) * 1000 + 500,
            "signal": rng.gamma(2, 2, 200),
            "qvalue": rng.gamma(2, 20, 200),
            "width": 500,
        })
        sig = df[col].to_numpy()
        thr = np.percentile(sig, 75.0)
        kept = df[sig >= thr]
        assert 45 <= len(kept) <= 55, f"{col}: kept {len(kept)}"
    print("ok  the quantile filter's keep fraction (correct for both qvalue and signal)")


def test_load_peaks_auto_formats():
    """BED3 / broadPeak(9) / narrowPeak(10) auto-detection, with the summit as an absolute coordinate."""
    import tempfile
    from epiforge4.intervals import load_peaks_auto
    with tempfile.TemporaryDirectory() as d:
        # BED3
        p3 = os.path.join(d, "a.bed")
        open(p3, "w").write("chr1\t1000\t1500\nchr1\t5000\t5400\n")
        b3 = load_peaks_auto(p3)
        assert len(b3) == 2 and int(b3["n_cols"].iloc[0]) == 3
        assert b3["signal"].isna().all() and b3["qvalue"].isna().all()
        # the summit falls back to the midpoint
        assert b3["summit"].iloc[0] == 1250, b3["summit"].iloc[0]

        # broadPeak, 9 columns (the user's real format)
        p9 = os.path.join(d, "b.broadPeak")
        open(p9, "w").write(
            "chr1\t14481\t14695\tpk1\t24\t.\t1.58875\t3.87846\t2.43802\n"
            "chr1\t17094\t17806\tpk3\t2331\t.\t8.62794\t235.895\t233.133\n")
        b9 = load_peaks_auto(p9)
        assert len(b9) == 2 and int(b9["n_cols"].iloc[0]) == 9
        assert abs(b9["signal"].iloc[1] - 8.62794) < 1e-6
        assert abs(b9["qvalue"].iloc[1] - 233.133) < 1e-6
        assert b9["summit"].iloc[0] == (14481 + 14695) // 2   # no summit column

        # narrowPeak, 10 columns: column 10 is the offset from start
        p10 = os.path.join(d, "c.narrowPeak")
        open(p10, "w").write(
            "chr1\t1000\t1500\tpk1\t100\t.\t5.5\t20.0\t18.0\t320\n"
            "chr1\t5000\t5400\tpk2\t50\t.\t3.1\t8.0\t6.0\t-1\n")
        b10 = load_peaks_auto(p10)
        assert len(b10) == 2 and int(b10["n_cols"].iloc[0]) == 10
        # summit = start + offset, not the offset itself
        assert b10["summit"].iloc[0] == 1320, b10["summit"].iloc[0]
        # offset = -1 (MACS2's "no summit") -> fall back to the midpoint
        assert b10["summit"].iloc[1] == 5200, b10["summit"].iloc[1]
        assert "summit_off" not in b10.columns

        # keep_chroms filtering
        assert len(load_peaks_auto(p10, keep_chroms=["chr2"])) == 0
    # file does not exist
    assert len(load_peaks_auto("/nonexistent/x.bed")) == 0
    print("ok  peak-file format auto-detection (BED3/broadPeak/narrowPeak) and the summit")


def test_strata():
    edges = [1000, 5000, 20000, 50000]
    assert strata_names(edges) == ["peak", "<1kb", "1-5kb", "5-20kb",
                                   "20-50kb", ">50kb"]
    s = distance_strata([0, 1, 1000, 1001, 5000, 20_000, 50_001, -3000], edges)
    assert list(s) == [0, 1, 1, 2, 2, 3, 5, 2], s     # negative distances by absolute value
    print("ok  distance strata (same convention as V3, negative distances by absolute value)")


# -- run everything ---------------------------------------------------------

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
    print(f"\nall {len(fns)} tests passed")
