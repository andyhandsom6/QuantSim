#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
output=${1:-rerun_results}
sim_python=${QUANTSIM_SIM_PYTHON:-python3}
regression_python=${QUANTSIM_REGRESSION_PYTHON:-python3}
db="$root/data/CSI2000-MDA-2022-2025.sqlite3"
model=${QUANTSIM_MODEL_DIR:-$root/model}
inputs="$root/analysis/inputs"
code="$root/analysis/code"

if [[ -e "$output/similarity" || -e "$output/regression" ]]; then
    printf 'Choose a results directory without existing similarity or regression results.\n' >&2
    exit 2
fi

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}

if [[ ! -s "$db" ]]; then
    "$sim_python" scripts/restore_corpus.py
fi
"$sim_python" scripts/fetch_model.py "$model"

mkdir -p "$output"
"$sim_python" -u "$code/run_experiment.py" --database "$db" --model-dir "$model" \
    --cache "$output/cache/bge" --output "$output/similarity" --workers "${QUANTSIM_CPU_WORKERS:-8}" \
    --chunk-tokens 254 --max-windows 0 --batch-size 128 --dtype bfloat16
"$sim_python" -u "$code/verify_results.py" --database "$db" --results "$output/similarity"
"$sim_python" -u "$code/check_precision.py" --database "$db" --model-dir "$model" \
    --cache "$output/cache/precision" --output "$output/similarity/precision_check.csv"
"$regression_python" -u "$code/regress_revenue.py" \
    --snapshot "$inputs/eastmoney_annual_2022-2025.json.gz" --confirmations "$inputs/revenue_confirmations.csv" \
    --scores "$output/similarity" --output "$output/regression"
