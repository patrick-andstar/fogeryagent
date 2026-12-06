#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$(realpath "$0")")/.."
source ../ext_eval_env.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0
python_bin="$PWD/../envs/forgeryvcr/bin/python"

mkdir -p results/fast_probe
exec 9>results/fast_probe/gpu.lock
flock 9

rc=0
for suite in "$@"; do
    root="datasets/fast_probe/$suite"
    result="results/fast_probe/$suite"
    if [[ ! -f "$root/.suite_complete.json" ]]; then
        echo "Missing exported manifest for $suite"
        rc=1
        continue
    fi
    if [[ ! -f "$result/forgeryvcr.done" ]]; then
        echo "$(date -Is) ForgeryVCR $suite"
        if "$python_bin" -u ext_eval/run_suite_pipeline.py --suite-root "$root/832x" \
            --output-dir "$result/forgeryvcr" --exp-name "fast_probe_$suite" \
            --disable-disk-gate --bootstrap-n 0; then
            touch "$result/forgeryvcr.done"
        else
            rc=1
        fi
    fi
    if [[ ! -f "$result/trufor/per_sample.jsonl" ]]; then
        echo "$(date -Is) TruFor $suite"
        "$python_bin" -u ext_eval/fast_probe_trufor.py "$suite" || rc=1
    fi
done
exit "$rc"
