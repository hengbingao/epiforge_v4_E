#!/usr/bin/env python
"""
make_synthetic.py -- build a small synthetic dataset with the same structure as the real data
--------------------------------------------------------------------------
One purpose only: get build_tokens.py -> baseline.py running end to end in an environment
without the HPC data, and verify that an injected signal is recovered by the baseline models.
It does not simulate real biology.

The injected structure (to check the pipeline is wired correctly):
  * peaks near each dCas9 site have their signal changed by exp(-d/tau);
  * repressors lower activating marks (H3K4me3/H3K27ac/ATAC) and raise H3K27me3;
    activators do the reverse;
  * distant peaks carry noise only.
If the baseline gets a clearly positive R^2 in the peak/<1kb layer and near 0 at >50kb,
the distance features, dose features and labels are aligned correctly.

Usage:
    python tests/make_synthetic.py --out /tmp/synth --config configs/config_v4.yaml
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import yaml

CHROMS = {"chr1": 4_000_000, "chr2": 3_000_000,     # train
          "chr9": 2_000_000,                        # val
          "chr8": 3_000_000, "chr18": 2_000_000}    # test
ACTIVE = {"H3K4me3", "H3K27ac", "H3K9ac", "ATAC", "H3K4me2", "H3K4me1"}
REPRESSIVE = {"H3K27me3", "H3K9me3", "H3K9me2", "H4K20me3", "H2AK119ub1"}


def write_bedgraph(path: Path, rows, scale: float = 1.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for c, s, e, v in rows:
            f.write(f"{c}\t{s}\t{e}\t{v * scale:.4f}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/config_v4.yaml")
    ap.add_argument("--n-peaks", type=int, default=400, help="per mark per chromosome")
    ap.add_argument("--n-dcas9", type=int, default=40, help="per chromosome")
    ap.add_argument("--n-genes", type=int, default=150, help="per chromosome")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8", errors="ignore"))
    marks = list(cfg["histone_marks"]) + [cfg.get("atac_name", "ATAC")]
    beps = [b["name"] for b in cfg["beps"]]
    roles = {b["name"]: b["role"] for b in cfg["beps"]}
    ctrl = cfg["control_bep"]
    rng = np.random.default_rng(a.seed)

    out = Path(a.out)
    root = out / "HEK293T"
    gdir = out / "genome"
    for d in (root, gdir):
        d.mkdir(parents=True, exist_ok=True)

    # -- genome files ---------------------------------------------------------
    with open(gdir / "hg38.chrom.sizes", "w") as f:
        for c, n in CHROMS.items():
            f.write(f"{c}\t{n}\n")
    with open(gdir / "blacklist.bed", "w") as f:
        for c in CHROMS:
            f.write(f"{c}\t1000\t2000\n")        # a short blacklist segment
    with open(gdir / "cpg.bed", "w") as f:
        for c, n in CHROMS.items():
            for s in rng.integers(0, n - 2000, size=120):
                f.write(f"{c}\t{s}\t{s + 900}\n")

    # -- GTF -----------------------------------------------------------------
    gtypes = cfg["gene_types"]
    gene_ids = []
    genes_by_chrom = {c: [] for c in CHROMS}   # (tss, start, end, strand)
    with open(gdir / "mini.gtf", "w") as f:
        gi = 0
        for c, n in CHROMS.items():
            starts = np.sort(rng.integers(5000, n - 50_000, size=a.n_genes))
            for s in starts:
                gi += 1
                gid = f"ENSG{gi:011d}"
                gene_ids.append(gid)
                length = int(rng.integers(3000, 40000))
                e = min(s + length, n - 1)
                strand = "+" if rng.random() < 0.5 else "-"
                gt = gtypes[rng.integers(0, len(gtypes))]
                attr = f'gene_id "{gid}.1"; gene_type "{gt}"; '
                f.write(f"{c}\thav\tgene\t{s+1}\t{e}\t.\t{strand}\t.\t{attr}\n")
                f.write(f"{c}\thav\ttranscript\t{s+1}\t{e}\t.\t{strand}\t.\t"
                        f'{attr}transcript_id "{gid}T.1";\n')
                # 3 exons
                for k in range(3):
                    es = s + k * (length // 3)
                    ee = min(es + 400, e)
                    f.write(f"{c}\thav\texon\t{es+1}\t{ee}\t.\t{strand}\t.\t"
                            f'{attr}transcript_id "{gid}T.1";\n')
                tss = s if strand == "+" else e - 1
                genes_by_chrom[c].append((int(tss), int(s), int(e), strand))
                u_s = s if strand == "+" else e - 300
                f.write(f"{c}\thav\tUTR\t{u_s+1}\t{u_s+300}\t.\t{strand}\t.\t"
                        f'{attr}transcript_id "{gid}T.1";\n')

    # dCas9 sites
    dcas9 = {}
    with open(root / "dcas9" / "dCas9_peaks.bed", "w") if False else open(os.devnull, "w"):
        pass
    (root / "dcas9").mkdir(parents=True, exist_ok=True)
    # Site placement is controlled explicitly: some land on gene promoters, some inside gene
    # bodies, the rest at random (mostly intergenic). Real sgRNA libraries have such design
    # preferences too, and only with enough samples per class does "does class matter" have a control group.
    site_kind = {}          # 0=promoter 1=gene_body 2=random
    with open(root / "dcas9" / "dCas9_peaks.bed", "w") as f:
        for c, n in CHROMS.items():
            gl = genes_by_chrom[c]
            k_prom = int(a.n_dcas9 * 0.35)
            k_body = int(a.n_dcas9 * 0.30)
            k_rand = a.n_dcas9 - k_prom - k_body
            pos, kinds = [], []
            if gl:
                for gi_ in rng.choice(len(gl), size=min(k_prom, len(gl)),
                                      replace=False):
                    tss = gl[gi_][0]
                    pos.append(int(np.clip(tss + rng.integers(-300, 300),
                                           1000, n - 1000)))
                    kinds.append(0)
                for gi_ in rng.choice(len(gl), size=min(k_body, len(gl)),
                                      replace=False):
                    _, gs, ge, _ = gl[gi_]
                    if ge - gs > 3000:
                        pos.append(int(rng.integers(gs + 1500, ge - 200)))
                        kinds.append(1)
            for _ in range(k_rand):
                pos.append(int(rng.integers(20_000, n - 20_000)))
                kinds.append(2)
            pos = np.asarray(pos, dtype=np.int64)
            kinds = np.asarray(kinds, dtype=np.int64)
            order = np.argsort(pos)
            pos, kinds = pos[order], kinds[order]
            # drop sites too close together, so their effects do not overlap and pollute the group comparison
            keep = np.ones(len(pos), dtype=bool)
            keep[1:] = np.diff(pos) > 2000
            pos, kinds = pos[keep], kinds[keep]
            dcas9[c] = pos
            site_kind[c] = kinds
            for p in pos:
                f.write(f"{c}\t{p - 250}\t{p + 250}\n")

    # dCas9 ChIP / Input: ChIP is enriched at the sites, with a different dose per site
    dose = {c: rng.uniform(1.0, 6.0, size=len(p)) for c, p in dcas9.items()}
    chip_rows, inp_rows = [], []
    for c, n in CHROMS.items():
        step = 500
        edges = np.arange(0, n, step)
        base = rng.gamma(2.0, 1.0, size=len(edges))
        enr = np.zeros(len(edges))
        for p, d in zip(dcas9[c], dose[c]):
            k = p // step
            lo, hi = max(0, k - 2), min(len(edges), k + 3)
            enr[lo:hi] += d * 8.0
        for i, s in enumerate(edges):
            chip_rows.append((c, int(s), int(min(s + step, n)), base[i] + enr[i]))
            inp_rows.append((c, int(s), int(min(s + step, n)), base[i]))
    write_bedgraph(root / "dcas9" / "dCas9_ChIP.bedgraph", chip_rows)
    write_bedgraph(root / "dcas9" / "Input.bedgraph", inp_rows)

    # ChromHMM
    states = cfg["chromatin_states"]
    with open(root / "chromhmm" / "chromhmm_states.bed", "w") if False else open(os.devnull, "w"):
        pass
    (root / "chromhmm").mkdir(parents=True, exist_ok=True)
    with open(root / "chromhmm" / "chromhmm_states.bed", "w") as f:
        for c, n in CHROMS.items():
            pos = 0
            while pos < n:
                w = int(rng.integers(2000, 20000))
                st = states[rng.integers(0, len(states))]
                f.write(f"{c}\t{pos}\t{min(pos + w, n)}\t{st}\n")
                pos += w

    # -- peaks and signal -----------------------------------------------------
    peaks = {}       # mark -> {chrom: (starts, ends)}
    pk_dir = root / "marker_peakcalling"
    pk_dir.mkdir(parents=True, exist_ok=True)
    for m in marks:
        peaks[m] = {}
        with open(pk_dir / f"{m}_GFP_peaks.broadPeak", "w") as f:
            for c, n in CHROMS.items():
                s = np.sort(rng.integers(1000, n - 5000, size=a.n_peaks))
                s = np.unique(s // 1000 * 1000)
                w = rng.integers(600, 4000, size=len(s))
                e = np.minimum(s + w, n - 1)
                keep = np.ones(len(s), dtype=bool)
                keep[1:] = s[1:] > e[:-1]          # non-overlapping
                s, e = s[keep], e[keep]
                peaks[m][c] = (s, e)
                sig = rng.gamma(3.0, 2.0, size=len(s))
                for i in range(len(s)):
                    f.write(f"{c}\t{s[i]}\t{e[i]}\tpk{i}\t{int(min(1000, sig[i]*50))}"
                            f"\t.\t{sig[i]:.3f}\t-1\t{rng.uniform(2, 50):.3f}\n")

    tau = 15000.0
    # Injected site-class effect: a promoter site's effect is SITE_BOOST times the others'.
    # This exists to test whether dcas9_sites.py and the stratified reports detect it --
    # it is not a biological hypothesis.
    SITE_BOOST = {0: 2.0, 1: 1.0, 2: 1.0}
    boost = {c: np.array([SITE_BOOST[k] for k in site_kind[c]])
             for c in CHROMS}
    # The true baseline strength of each (mark, chrom, peak), shared across BEPs and replicates.
    # It must be shared: otherwise log2(BEP/GFP) is the ratio of two independent random
    # numbers, the FC is all noise, and the model gets an inflated R^2 from log_gfp's mechanical correlation with the denominator.
    base_by = {m: {c: rng.gamma(4.0, 3.0, size=len(peaks[m][c][0])) + 1.0
                   for c in CHROMS} for m in marks}
    for bep in beps:
        role = roles[bep]
        if role == "control":
            amp = 0.0
        elif role == "activator":
            amp = 1.0
        else:
            amp = -1.0
        for m in marks:
            # the mark's direction: repressors lower ACTIVE and raise REPRESSIVE
            if m in ACTIVE:
                direction = amp
            elif m in REPRESSIVE:
                direction = -amp
            else:
                direction = 0.3 * amp
            depth = rng.uniform(0.5, 4.0)     # depths differ a lot between files, testing the normalisation
            for rep in (1, 2):
                rows = []
                for c, n in CHROMS.items():
                    s, e = peaks[m][c]
                    mid = (s + e) // 2
                    base = base_by[m][c]
                    d = np.min(np.abs(mid[:, None] - dcas9[c][None, :]), axis=1)
                    near = np.argmin(np.abs(mid[:, None] - dcas9[c][None, :]), axis=1)
                    eff = (direction * dose[c][near] * boost[c][near]
                           * 0.25 * np.exp(-d / tau))
                    val = base * np.exp2(eff) * np.exp(rng.normal(0, 0.12, len(s)))
                    # fill a low background outside the peaks
                    cursor = 0
                    for i in range(len(s)):
                        if s[i] > cursor:
                            rows.append((c, cursor, int(s[i]),
                                         float(rng.gamma(1.2, 0.4))))
                        rows.append((c, int(s[i]), int(e[i]), float(val[i])))
                        cursor = int(e[i])
                    if cursor < n:
                        rows.append((c, cursor, n, float(rng.gamma(1.2, 0.4))))
                sub = "atac" if m == cfg.get("atac_name", "ATAC") else "histone"
                fn = "ATAC" if sub == "atac" else m
                write_bedgraph(root / bep / sub / f"{fn}_rep{rep}.bedgraph",
                               rows, scale=depth)

    # -- RNA -----------------------------------------------------------------
    (root / "rna").mkdir(parents=True, exist_ok=True)
    base_tpm = rng.lognormal(1.0, 1.5, size=len(gene_ids))
    # Each gene's response strength is fixed (shared across replicates), or the FC becomes pure noise again
    gene_resp = rng.uniform(0, 0.4, size=len(gene_ids))
    # Give RNA the site-class effect too: a gene's response is scaled by its nearest dCas9
    # site's boost and by distance decay. That gives sections 3 and 4 a signal to detect.
    _gi = 0
    for c in CHROMS:
        for (tss, gs, ge, strand) in genes_by_chrom[c]:
            d = np.abs(dcas9[c] - tss)
            j = int(np.argmin(d))
            gene_resp[_gi] *= (boost[c][j] * np.exp(-d[j] / 30000.0))
            _gi += 1
    for bep in beps:
        role = roles[bep]
        amp = 0.0 if role == "control" else (1.0 if role == "activator" else -1.0)
        for rep in (1, 2):
            with open(root / "rna" / f"RNA_{bep}_rep{rep}.tsv", "w") as f:
                f.write("gene_id\tTPM\n")
                for gid, t, g in zip(gene_ids, base_tpm, gene_resp):
                    v = t * np.exp2(amp * g) * np.exp(rng.normal(0, 0.2))
                    f.write(f"{gid}\t{v:.4f}\n")

    # -- rewrite the paths in the config --------------------------------------
    cfg["data"]["source_cell"]["root"] = str(root)
    cfg["data"]["genome"]["chrom_sizes"] = str(gdir / "hg38.chrom.sizes")
    cfg["data"]["genome"]["annotation_gtf"] = str(gdir / "mini.gtf")
    cfg["data"]["genome"]["blacklist"] = str(gdir / "blacklist.bed")
    cfg["data"]["genome"]["cpg_bed"] = str(gdir / "cpg.bed")
    cfg["logging"]["out_dir"] = str(out / "outputs")
    cfg_path = out / "config_synth.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w", encoding="utf-8"),
                   allow_unicode=True, sort_keys=False)

    n_bg = len(beps) * len(marks) * 2 + 2
    print(f"synthetic data written to {out}")
    print(f"  {n_bg} bedgraphs, chromosomes {list(CHROMS)}, "
          f"{len(marks)} marks, {len(beps)} BEPs")
    print(f"  config: {cfg_path}")
    print(f"\ncommands to run:")
    print(f"  python build_tokens.py --config {cfg_path} "
          f"--chroms chr8,chr9,chr18 --out {out}/tokens --workers 8")
    print(f"  python baseline.py --config {cfg_path} --tokens {out}/tokens "
          f"--out {out}/baseline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
