#!/bin/bash --login
#SBATCH --job-name=ef4_figs
#SBATCH --partition=ll
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=2:00:00
#SBATCH --export=NONE
#SBATCH --output=logs/05_figs_%j.log
#SBATCH --error=logs/05_figs_%j.err
# =============================================================================
# Every figure plus a self-contained index.html.
# A failing figure does not stop the others; the ones that failed are listed
# at the end.
# =============================================================================
source "$(dirname "$0")/_common.sh"

python make_figures.py \
    --run outputs_v4/run_s2_seed0 --stage s2 \
    --tokens "$TOK" --baseline "$BL" \
    --peak-pred "outputs_v4/run_s2_seed*/s2/test/predictions.npz" \
    --gene-pred "outputs_v4/run_s3_seed*/s3/test/predictions.npz" \
    --out outputs_v4/figures \
    --report-txt "outputs_v4/run_s2_seed0/s2/test/report_test_*.txt,outputs_v4/run_s3_seed0/s3/test/report_test_*.txt"
