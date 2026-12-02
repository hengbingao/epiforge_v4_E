#!/bin/bash --login
#SBATCH --job-name=ef4_build
#SBATCH --partition=ll
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --export=NONE
#SBATCH --output=logs/01_build_%j.log
#SBATCH --error=logs/01_build_%j.err
# =============================================================================
# Build the token tables genome-wide (chr1-22), in 4 batches, resumable.
#
# Why batches: the rasters are loaded per chromosome set, so doing the whole
# genome at once peaks around 50 GB and losing the job halfway wastes two
# hours. Batching keeps the peak an order of magnitude lower and chromosomes
# that are already built are skipped.
# Batches are balanced by total bases (Mb): 689 / 702 / 799 / 683.
# chrX is excluded -- the HEK293T X chromatin state is unusual and confounds.
# Split: test = chr8 + chr18, val = chr9, the rest train (set in the config).
# =============================================================================
source "$(dirname "$0")/_common.sh"

MIN_QVALUE=${MIN_QVALUE:-2.0}
BATCHES=(
  "chr1,chr2,chr3"
  "chr4,chr5,chr6,chr7"
  "chr8,chr9,chr10,chr11,chr12,chr13"
  "chr14,chr15,chr16,chr17,chr18,chr19,chr20,chr21,chr22"
)

for i in "${!BATCHES[@]}"; do
  echo; echo "=== batch $((i+1))/4: ${BATCHES[$i]} ==="
  time python build_tokens.py --config "$CFG" --out "$TOK" \
      --chroms "${BATCHES[$i]}" --d-max "$DMAX" --min-qvalue "$MIN_QVALUE"
done

echo; echo "=== label diagnostics (the noise ceiling is reported here) ==="
python tools/diagnose_labels.py --tokens "$TOK" --out "outputs_v4/diag_$TAG"
echo "=== dCas9 site description ==="
python tools/dcas9_sites.py --tokens "$TOK" --out "outputs_v4/sites_$TAG"
