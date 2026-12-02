# EpiForge V4

Predicts the histone-modification / ATAC / transcription changes caused by a
dCas9-SunTag-recruited epigenetic modifier protein (BEP) at an arbitrary
genomic site. Trained on HEK293T: 9 BEPs, 26 marks.

Final numbers and the list of things that were tried and did not work:
[`docs/RESULTS.md`](docs/RESULTS.md).

---

## Layout

```
build_tokens.py      (1) build the token tables (heaviest step, batched + resumable)
baseline.py          (2) gradient-boosted-tree baseline
train_v4.py          (3) train s1 / s2 / s3
eval_v4.py           (4) evaluate on the test split; --save-pred stores per-sample predictions
make_figures.py      (5) all figures + a self-contained index.html

epiforge4/           library
  intervals.py         interval sets, nearest-neighbour queries
  raster.py            bedgraph -> prefix-sum rasters
  peakfiles.py         narrowPeak / broadPeak / BED readers
  annot.py             GTF annotation, chromHMM states
  tokens.py            all of the table-building logic (largest module)
  dataset_v4.py        anchor-neighbourhood dataset + collate
  strata.py            distance strata
  model_v4.py          model: encoder + rho + peak head + gene head + self-supervised head
  metrics.py           R2, noise ceiling, stratified metrics
  figures/             one module per figure; names.py owns mark/BEP naming

tools/               diagnostics and one-off scripts, not part of the main pipeline
slurm/               cluster scripts, run 01 -> 05 in order
configs/             config_v4.yaml (paths, splits, hyperparameters)
tests/
```

The CLI scripts live at the repository root rather than under `scripts/`:
the slurm jobs, hand-typed commands and ad-hoc analysis snippets all assume
the project root as the working directory, so moving them would complicate
`sys.path` for very little gain.

---

## Running the pipeline

```bash
mkdir -p logs
sbatch slurm/01_build_tokens.slurm     # ~8 h, 4 batches, resumable
sbatch slurm/02_baseline.slurm         # ~2 h
sbatch slurm/03_train_s2.slurm         # ~4 h (3 seeds)
sbatch slurm/04_train_s3.slurm         # ~2 h (3 seeds)
sbatch slurm/05_figures.slurm          # ~20 min
```

Shared settings live in `slurm/_common.sh` and can be overridden from the
environment:

```bash
TAG=gfp sbatch slurm/02_baseline.slurm
EF4_ROOT=/some/other/path sbatch slurm/03_train_s2.slurm
```

Figures can also be made directly:

```bash
python make_figures.py --list                 # list the available figures
python make_figures.py --only arch,per_mark
EF4_TRACEBACK=1 python make_figures.py        # full traceback when a figure fails
```

### Existing output directories

Earlier runs were named `run_rhofix_seed*` (s2) and `run_s3expo_seed*` (s3).
The new scripts use `run_s2_seed*` / `run_s3_seed*`; symlinks make the old
results usable as they are:

```bash
cd outputs_v4
for i in 0 1 2; do
  ln -sfn run_rhofix_seed$i  run_s2_seed$i
  ln -sfn run_s3expo_seed$i  run_s3_seed$i
done
```

---

## The three training stages

| Stage | What it learns | Data | Model selection |
|---|---|---|---|
| s1 | masked reconstruction: hide one mark's GFP baseline, predict it from the other marks + position | control only | reconstruction loss |
| s2 | log2FC of each peak token (main stage) | perturbation | near-distance-weighted peak R2 |
| s3 | gene head; with `--freeze-encoder` only the gene head trains | perturbation + all expressed genes | gene R2 |

The paper uses the peak layer from s2 and the gene layer from the frozen s3.
The frozen run's peak layer is bit-identical to s2, so both layers come from
a single checkpoint.

---

## Things that are easy to get wrong

**There are two label versions and they must not be mixed.** Centring
(`--center-bep`, `y - mean_BEP(y)`) removes the site effect and raises the
noise ceiling from 0.134 to 0.201; it is the version used for training and
for all performance numbers. The uncentred labels keep the true log2FC and
are only used where the absolute effect size matters (the mark x BEP heatmap).
**After cross-BEP centring any site-level constant has exactly zero main
effect** -- dCas9 dose, "was this measured here" indicators and site sequence
features can only act through an interaction with BEP.

**Pooling across BEPs inflates correlations.** Centring makes the 9 values at
a position sum to zero, and a model that has learned the per-BEP offsets can
exploit that constraint. Peak-layer Pearson r is 0.749 pooled but 0.580
within BEP, a 23% difference. **Report every correlation and R2 within BEP.**

**Rho must be given the distance to the dCas9 site.** Anchors come in two
kinds: dCas9 sites (22%) and expressed-gene TSSs (78%). `tok_dist` is the
distance to the *anchor*, which for a TSS anchor is not the distance to a
site. An earlier version fed the wrong one, which made tau diverge to
30-60 kb and broke the direction check. After the fix tau is 0.4-5.8 kb and
nearly identical across seeds. `tok_dd` / `tok_dose` in `dataset_v4.py` exist
for this.

**Detection floor.** Running the same model six times gives an `<1kb` R2 with
sd = 0.0117. **Any change smaller than +0.035 is undetectable**; for the gene
layer the floor is about +0.020. Ask whether a proposed change could plausibly
clear that line before spending a day on it.

**The `selection` ablation drops 58 features.** All of them encode, directly
or indirectly, "how strong is this site in GFP". Without the ablation the GBT
reaches 0.372 while the noise ceiling is only 0.134. Training and evaluation
must use the same `--ablate`; eval reads it back from the checkpoint.

---

## Dependencies

See `requirements.txt`; on the cluster use `conda activate epiforge`.
`--export=NONE` strips `LANG`, so the slurm scripts must set
`PYTHONIOENCODING=utf-8` and `PYTHONUTF8=1`.
