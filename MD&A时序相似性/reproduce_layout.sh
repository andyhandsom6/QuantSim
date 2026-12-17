#!/bin/sh
set -eu

if [ "$#" -ne 4 ]; then
    printf 'Usage: %s ORIGINAL_DB LAYOUT_DB MODEL_DIR OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

project=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
original_db=$1
layout_db=$2
model_dir=$3
output=$4
scores="$output/similarity"
regression="$output/regression"
similarity_python=${QUANTSIM_SIM_PYTHON:-python3}
regression_python=${QUANTSIM_REGRESSION_PYTHON:-python3}

if [ -e "$scores" ] || [ -e "$regression" ]; then
    printf 'Choose an output directory without existing similarity or regression results.\n' >&2
    exit 2
fi

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}

"$similarity_python" -u "$project/run_experiment.py" \
    --database "$original_db" --layout-database "$layout_db" --model-dir "$model_dir" \
    --cache "$output/cache/embeddings" --output "$scores" \
    --workers 5 --chunk-tokens 254 --max-windows 0 --batch-size 128 --dtype bfloat16
"$similarity_python" -u "$project/verify_results.py" \
    --database "$original_db" --layout-database "$layout_db" --results "$scores"
"$similarity_python" -u "$project/check_precision.py" \
    --database "$original_db" --layout-database "$layout_db" --model-dir "$model_dir" \
    --cache "$output/cache/precision" --output "$scores/precision_check.csv"
"$regression_python" -u "$project/回归/regress_revenue.py" \
    --snapshot "$project/回归/eastmoney_annual_2022-2025.json.gz" \
    --scores "$scores" --output "$regression"
