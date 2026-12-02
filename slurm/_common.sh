# Shared environment for every slurm script. Use: source "$(dirname "$0")/_common.sh"
set -euo pipefail

source activate
conda activate epiforge

# --export=NONE strips LANG; without these the UTF-8 output raises
export PYTHONIOENCODING=utf-8
export PYTHONUTF8=1
export LANG=${LANG:-C.UTF-8}

: "${EF4_ROOT:=/group/ll010/hgao/epimodifier/CUTnTag/singleepimod_comprehensive_CT/AI_train_v4/AI_train_v4}"
cd "$EF4_ROOT"

CFG=${CFG:-configs/config_v4.yaml}
TAG=${TAG:-all}
TOK=${TOK:-outputs_v4/tokens_$TAG}
ABLATE=${ABLATE:-selection}
CTR=${CTR:---center-bep}
DMAX=${DMAX:-20000}
BL=${BL:-outputs_v4/baseline_$TAG/metrics_${ABLATE}_d20kb_ctr.json}

echo "root     $EF4_ROOT"
echo "tokens   $TOK"
echo "ablation $ABLATE   centred ${CTR:-no}"
