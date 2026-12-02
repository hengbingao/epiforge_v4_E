#!/bin/bash --login
#SBATCH --job-name=ef4_base
#SBATCH --partition=ll
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=200G
#SBATCH --time=4:00:00
#SBATCH --export=NONE
#SBATCH --output=logs/02_base_%j.log
#SBATCH --error=logs/02_base_%j.err
# =============================================================================
# Gradient-boosted-tree baseline. Without it the model's R2 is a lone number
# that says nothing.
#
# The three ablations:
#   baseline_signal   drop the columns that directly encode "how strong is
#                     this site in GFP"
#   selection         also drop peak geometry and cross-mark overlap, which
#                     carry the same selection structure
#   selection_nodcas9 on top of selection, also drop the dCas9 distance/dose;
#                     its gap to `selection` is the real contribution of the
#                     dCas9 information
# The paper uses `selection`, matching the model.
# =============================================================================
source "$(dirname "$0")/_common.sh"
OUT=outputs_v4/baseline_$TAG

for AB in baseline_signal selection; do
  echo; echo "=== baseline: $AB (peak layer) ==="
  python baseline.py --config "$CFG" --tokens "$TOK" --out "$OUT" \
      --max-dist "$DMAX" --ablate "$AB" $CTR
done
echo; echo "=== baseline: selection (gene layer) ==="
python baseline.py --config "$CFG" --tokens "$TOK" --out "$OUT" \
    --kind gene --ablate selection $CTR
echo; echo "=== sanity check: how much is lost without dCas9 features ==="
python baseline.py --config "$CFG" --tokens "$TOK" --out "$OUT" \
    --max-dist "$DMAX" --ablate selection_nodcas9 --models gbt $CTR
