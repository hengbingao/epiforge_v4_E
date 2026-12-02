# Results

Test split: chr8 + chr18, never used during training. Labels centred across
BEPs. Ablation `selection` (38 of 96 features). Three random seeds.

---

## 1. Performance

| Layer | Metric | Noise ceiling | Fraction of ceiling | Baseline |
|---|---|---|---|---|
| peak, `<1kb` | R2 = 0.414 ± 0.005 | 0.476 | 86% | GBT 0.380, +0.041 (5.1 sd) |
| peak, 1-5kb | R2 = 0.277 ± 0.005 | 0.362 | 77% | GBT 0.220, +0.056 (10.5 sd) |
| peak, 5-20kb | R2 = 0.188 ± 0.003 | 0.243 | 77% | GBT 0.149, +0.039 (14.9 sd) |
| gene (within BEP) | R2 = 0.106 ± 0.006 | 0.478 | 22% | GBT 0.138, tied (-0.6 sd) |

**Which estimator.** The gene-layer R2 has to be computed within a single
BEP. Pooled across BEPs it reads 0.130, inflated by 16% (the peak-layer
Pearson r is inflated by 23%: 0.749 pooled vs 0.580 within BEP). Centring
forces the 9 values at a position to sum to zero, and a model that has
learned the per-BEP offsets can exploit that constraint.

**Detection floor.** Six runs of the same model give `<1kb` R2 =
0.4165 ± 0.0117. Any change below **+0.035** is undetectable; for the gene
layer the floor is about **+0.020**.

---

## 2. Identifiability of rho

`rho = sigmoid(gate_b) * exp(-|d| / tau_b) * (1 - exp(-k_b * dose))`

After fixing the distance passed to rho (see "Things that are easy to get
wrong" in the README):

| BEP | tau (kb), three seeds | gate |
|---|---|---|
| FOG1 | 0.5 / 0.5 / 0.4 | 0.73-0.99 |
| REST | 2.0 / 1.9 / 1.6 | 0.60-0.99 |
| SAP30 | 2.9 / 2.8 / 2.4 | 0.88-1.00 |
| HDAC4 | 3.6 / 3.2 / 3.1 | 0.58-0.99 |
| RCOR1 | 3.5 / 2.9 / 3.4 | 0.56-0.99 |
| p65HSF1 | 5.3 / 5.1 / 4.3 | 0.95-1.00 |
| SREBF2ddr | 5.1 / 4.9 / 3.7 | 0.97-1.00 |
| ZIM3 | 5.4 / 5.2 / 5.3 | 1.00 |
| KLF11ddr | 5.8 / 5.5 / 5.2 | 0.30-0.43 |

Rho now decays with distance as it should: 0.17 -> 0.08 -> 0.012 -> 0.002
(`<1kb` / 1-5kb / 5-20kb / 20-50kb).

**All four direction checks pass, in all three seeds** (the two repressor
rows used to be noise or the wrong sign):

```
activator -> active marks      +0.050 / +0.074 / +0.063
activator -> repressive marks  -0.048 / -0.030 / -0.025
repressor -> active marks      -0.015 / -0.025 / -0.015
repressor -> repressive marks  +0.003 / +0.007 / +0.002
```

---

## 3. Matched recruitment effect (fig14, no model involved)

Peaks near a dCas9 site (<1 kb) and far from any site (>50 kb) are matched on
**mark x log_gfp decile x log_width tertile x promoter x frac_cpg tertile**,
standardised to the near-site population, with errors from a
leave-one-chromosome-out jackknife.

Matching is necessary: unmatched, the near-site peaks have log_gfp higher by
0.864 and a promoter fraction of 54% vs 18%, and SAP30's sign flips. After
matching every covariate has |SMD| < 0.1 and 84% of the near-site samples are
retained.

Per BEP (averaged over marks; 8 of 9 significant):

```
SREBF2ddr  +0.106 ± 0.006   p65HSF1 +0.072 ± 0.007
REST       +0.016 ± 0.004   RCOR1   +0.004 ± 0.004 (n.s.)
KLF11ddr   -0.016 ± 0.003   ZIM3    -0.043 ± 0.004
FOG1       -0.044 ± 0.009   HDAC4   -0.044 ± 0.004
SAP30      -0.051 ± 0.004
```

Broken down per mark the effects are 3-5x larger (averaging over all marks
dilutes the signal). **All 24 directional predictions are correct:**

- HDAC4 / SAP30: all six acetylations significantly negative (t = -4.0 to -14.2)
- SREBF2ddr / p65HSF1: all six acetylations significantly positive (t = +3.5 to +21.0)
- ZIM3: H3K9me3 +0.236, H4K20me3 +0.367 (KRAB establishing heterochromatin)

**Two findings worth discussing.** ZIM3's H4K20me3 (+0.367) is larger than
the upstream H3K9me3 (+0.236) and is the largest effect in the table. ZIM3's
acetylation response is split: H3K27ac -0.068 and H3K9ac -0.083, but
H3K14ac +0.048 and H4K5ac +0.030, all significant.

**Limitation.** H3K27me3 is measured near only ~3% of sites, so its cells are
underpowered; a null there cannot be read as absence of effect.

---

## 4. Agreement between model and measurement

Running the fig14 matching procedure on the model's predictions instead of
the observed labels gives a model-side 9 x 26 matrix:

```
model prediction  vs test-set truth (same estimator)   r = 0.890
training-set measurement vs test-set truth (baseline)  r = 0.775
model prediction  vs all-chromosome measurement        r = 0.873
```

The model beats the degenerate per-(BEP, mark)-constant baseline by +0.096,
but a mark-level bootstrap gives a 95% CI of [-0.005, +0.179] -- it **touches
zero**. With only 10 marks to resample this test is underpowered, so
"exceeds the baseline" cannot be claimed from it.

The objection "maybe the model just emits one constant per (BEP, mark)" is
answered instead by the **within-cell R2**: a constant predictor scores
exactly 0 inside a cell, whereas the model reaches 0.414 at `<1kb`. That
evidence is far stronger than the matrix comparison.

---

## 5. Tried and found ineffective

| Change | Outcome | Why |
|---|---|---|
| mark-specific dose sensitivity `k_{b,m}` | R2 unchanged; `v` anti-correlated across seeds (-0.04 / -0.45 / -0.36) | rho multiplies delta_recruit, which is itself unidentifiable; adding parameters to it only fits something with no unique solution. Empirically the mark specificity of dose is real (positive in 24/24 marks, median r = 0.35, range 0.059-0.638) but the model cannot recover it |
| fixing the distance passed to rho | identifiability improved a lot, R2 unchanged (-0.4 se) | the peak layer already used the right distance; the affected anchors were TSSs, far from any site, where rho should be near zero anyway |
| gene head's dose input replaced by the masked mean of rho | R2 unchanged (-0.5 se) | the old `anchor_dose` was contaminated, but `gene_X` carries the distance too, so the MLP could compensate |
| frozen encoder vs full s3 training | frozen is +0.019 higher within BEP (3.0 se) | full training degrades the peak layer. **The frozen version is the one used** |
| promoter sequence (4-mer / 6-mer) | residual R2 only 0.005 above the shuffled control; 2 of 9 BEPs significant | the measured chromatin (26 baseline marks, 11 chromHMM states, frac_cpg) already carries what sequence would say. 6-mers gained nothing over 4-mers, so this is not a "features too coarse" problem |

**The gene layer sitting at 0.11 is set by the data and the biology, not by
tuning.** Three independent lines: a linear combination of all marks within
TSS +/-5 kb caps out at 0.081; fixing rho changes nothing; freezing or not
changes nothing.

---

## 6. Known open problems

- **The `>50kb` stratum once exceeded its own noise ceiling** (0.281 vs
  0.253). An estimator mismatch was ruled out; it is still unexplained. After
  the rho fix that stratum sits at 0.274, still right against the ceiling.
- **No non-targeting sgRNA control.** The current "secondary response" mixes
  in the global effect of simply expressing the BEP, and the two cannot be
  separated. Reviewers will ask, and the control is cheap.
- **RCOR1 and KLF11ddr have poor replicate quality** (peak-layer ceilings
  0.111 and 0.016); their results should not be weighted like the others. On
  the RNA side the two weak ones are different (FOG1 0.271, SAP30 0.308) --
  CUT&Tag and RNA-seq batch problems are independent.
- **H3K27me3 carries a training weight of only 0.105** although it is the
  core target of ZIM3 and KLF11. Broad-domain marks need re-calling before
  they can contribute.

---

## 7. Next steps, by expected return

1. **Non-targeting sgRNA with the same BEP.** One control turns
   delta_background from a free parameter into a measured quantity and
   answers the largest objection directly.
2. **Make the BEP representation a function of descriptors** (domain family,
   catalytic annotation, low-dimensional components of the 400 x gene RNA
   matrix) so the model can generalise to the hundreds of BEPs that have only
   transcriptional data. Evaluate leave-one-BEP-out: the centred labels are
   exactly the right target because the baseline is zero, so any R2 > 0 is
   genuine BEP-level generalisation. With n = 9 this is underpowered; run it
   once the epigenomic data for 40 BEPs is in.
3. **A time course.** This is the only thing that can actually define
   "direct vs secondary". The current distance stratification is an
   operational definition and the Methods must say so.
