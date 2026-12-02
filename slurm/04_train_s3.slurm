#!/bin/bash --login
#SBATCH --job-name=ef4_s3
#SBATCH --partition=medical
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=8:00:00
#SBATCH --export=NONE
#SBATCH --output=logs/04_s3_%j.log
#SBATCH --error=logs/04_s3_%j.err
# =============================================================================
# s3: the gene layer. The encoder is frozen and only the gene head trains.
#
# Why frozen:
#   1) full training degrades the peak layer (<1kb drops from 0.414 to 0.395)
#   2) the frozen run's peak layer is bit-identical to s2, so both layers in
#      the paper come from one checkpoint
#   3) 110 s per epoch instead of 220 s, and a much steadier validation curve
# The two are statistically indistinguishable in accuracy, so frozen wins.
# Each seed uses its own s2 encoder, so the error bars include encoder variation.
# =============================================================================
source "$(dirname "$0")/_common.sh"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader

for SEED in 0 1 2; do
  SRC=outputs_v4/run_s2_seed$SEED/s2/best.pt
  RUN=outputs_v4/run_s3_seed$SEED
  test -s "$SRC" || { echo "missing $SRC -- run 03_train_s2.slurm first"; exit 1; }
  if [ -s "$RUN/s3/best.pt" ]; then
    echo "=== seed $SEED already has best.pt, skipping training ==="
  else
    echo; echo "=== seed $SEED: training s3 (frozen encoder) ==="
    time python train_v4.py --config "$CFG" --tokens "$TOK" --stage s3 \
        --out "$RUN/s3" --ablate "$ABLATE" $CTR --seed "$SEED" \
        --init "$SRC" --freeze-encoder
  fi
  if [ ! -s "$RUN/s3/test/predictions.npz" ]; then
    echo "=== seed $SEED: test-set evaluation ==="
    python eval_v4.py --config "$CFG" --tokens "$TOK" \
        --ckpt "$RUN/s3/best.pt" --out "$RUN/s3/test" --save-pred
  fi
done

echo; echo "============================================================"
echo "Gene layer (within BEP -- pooling across BEPs is inflated by the"
echo "sum-to-zero constraint that centring imposes)"
echo "============================================================"
python3 - <<'PYEOF'
import numpy as np, glob
A = []
for f in sorted(glob.glob("outputs_v4/run_s3_seed*/s3/test/predictions.npz")):
    z = np.load(f, allow_pickle=False)
    if "gene_pred" not in z.files:
        continue
    y, p, b = z["gene_y"], z["gene_pred"], z["gene_bep"]
    q = [1 - np.mean((y[s] - p[s]) ** 2) / y[s].var()
         for s in (b == bb for bb in np.unique(b))
         if s.sum() >= 50 and y[s].std() > 1e-9]
    r = [np.corrcoef(y[s], p[s])[0, 1]
         for s in (b == bb for bb in np.unique(b))
         if s.sum() >= 50 and y[s].std() > 1e-9 and p[s].std() > 1e-9]
    if q:
        A.append((np.mean(q), np.mean(r)))
A = np.array(A)
if len(A):
    print(f"  R2 {A[:,0].mean():.4f} +/- "
          f"{A[:,0].std(ddof=1) if len(A) > 1 else 0:.4f}"
          f"    r {A[:,1].mean():.4f}    seeds {len(A)}")
    print("  per seed: " + "  ".join(f"{x:.4f}" for x in A[:, 0]))
    print("  reference: noise ceiling 0.478 (within BEP), GBT 0.138 (pooled)")
PYEOF
