#!/bin/bash --login
#SBATCH --job-name=ef4_s2
#SBATCH --partition=medical
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --export=NONE
#SBATCH --output=logs/03_s2_%j.log
#SBATCH --error=logs/03_s2_%j.err
# =============================================================================
# s2: the main peak-layer model, three random seeds.
#
# Why three seeds are mandatory: six runs of the same model give an `<1kb` R2
# between 0.396 and 0.430, sd = 0.0117. Any "improvement" below +0.035 is
# therefore undetectable. Never compare single runs without error bars.
# ~70 min each; runs with a best.pt are skipped, so this is resumable.
# =============================================================================
source "$(dirname "$0")/_common.sh"

python3 -c "
import sys; sys.path.insert(0,'.')
import inspect, epiforge4.dataset_v4 as ds, epiforge4.model_v4 as m
assert 'tok_dd' in inspect.getsource(ds.AnchorDataset.__getitem__), 'tok_dd missing'
assert 'tok_dd' in inspect.getsource(m.EpiForgeV4.forward), 'rho does not use tok_dd'
print('check passed: rho uses the token-level dCas9 distance and dose')"

nvidia-smi --query-gpu=name,memory.free --format=csv,noheader

for SEED in 0 1 2; do
  RUN=outputs_v4/run_s2_seed$SEED
  if [ -s "$RUN/s2/best.pt" ]; then
    echo "=== seed $SEED already has best.pt, skipping training ==="
  else
    echo; echo "=== seed $SEED: training s2 ==="
    time python train_v4.py --config "$CFG" --tokens "$TOK" --stage s2 \
        --out "$RUN/s2" --ablate "$ABLATE" $CTR --seed "$SEED"
  fi
  if [ ! -s "$RUN/s2/test/predictions.npz" ]; then
    echo "=== seed $SEED: test-set evaluation ==="
    python eval_v4.py --config "$CFG" --tokens "$TOK" \
        --ckpt "$RUN/s2/best.pt" --out "$RUN/s2/test" \
        --baseline "$BL" --save-pred
  fi
done

echo; echo "============================================================"
python3 - <<'PYEOF'
import numpy as np, glob, json, os
EDGES = [0, 1000, 5000, 20000, 50000, np.inf]
NAMES = ["<1kb", "1-5kb", "5-20kb", "20-50kb", ">50kb"]
gbt = {}
for bl in glob.glob("outputs_v4/baseline_*/metrics_selection_d20kb_ctr.json"):
    try:
        pl = json.load(open(bl))["results"]["gbt"]["pooled"]
        gbt = {k: v["r2"] for k, v in pl["by_stratum"].items()}
        break
    except Exception:
        pass
res = {n: [] for n in NAMES}
for p in sorted(glob.glob("outputs_v4/run_s2_seed*/s2/test/predictions.npz")):
    z = np.load(p, allow_pickle=False)
    y, pr, d = z["y"], z["pred"], z["dist"]
    for i, nm in enumerate(NAMES):
        s = (d >= EDGES[i]) & (d < EDGES[i + 1])
        if s.sum() >= 50:
            res[nm].append(1 - np.sum((y[s] - pr[s]) ** 2)
                           / np.sum((y[s] - y[s].mean()) ** 2))
print(f"  {'stratum':<9}{'GBT':>8}{'V4 mean':>10}{'sd':>8}{'seeds':>7}"
      f"{'V4-GBT':>9}{'diff/sd':>9}")
for nm in NAMES:
    v = np.array(res[nm])
    if not len(v):
        continue
    g = gbt.get(nm, np.nan)
    sd = v.std(ddof=1) if len(v) > 1 else np.nan
    d_ = v.mean() - g
    print(f"  {nm:<9}{g:>8.3f}{v.mean():>10.3f}{sd:>8.4f}{len(v):>7}"
          f"{d_:>+9.3f}{d_/sd if sd == sd and sd > 0 else np.nan:>9.1f}")
print("\n  per-seed <1kb: " + "  ".join(f"{x:.4f}" for x in res["<1kb"]))
print("  'diff/sd' must exceed 3 before claiming an improvement.")
PYEOF
