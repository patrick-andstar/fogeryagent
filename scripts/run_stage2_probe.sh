#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$(realpath "$0")")/.."
source ../ext_eval_env.sh
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python_bin="$PWD/../envs/forgeryvcr/bin/python"
export PATH="$(dirname "$python_bin"):$PATH"
root=results/fast_probe_stage2
export EVAL_DATA_ROOT="$PWD/datasets/fast_probe/opensdid_partial/832x"

mkdir -p "$root"
exec 9>results/fast_probe/gpu.lock
flock 9

"$python_bin" -u ext_eval/run_stage2_probe.py opensdid

for arm in rgb ela ela_npp ela_npp_fft; do
    dir="$root/opensdid_partial/$arm"
    if [[ ! -f "$dir/eval.done" ]]; then
        echo "Running SAM2 and extended evaluation for $arm"
        "$python_bin" eval/inference.py --model_path "$PWD/weights/ForgeryVCR/GRPO" \
            --output_dir "$dir" --datasets opensdid_partial_au opensdid_partial_tp --skip_agent --use_sam2
        "$python_bin" ext_eval/run_extended_eval.py --results_dir "$dir" \
            --manifest "$root/opensdid_partial/manifest.json" --mask_dir "$dir/pred_masks" \
            --meta_manifest datasets/fast_probe/opensdid_partial/meta_manifest.jsonl \
            --output_dir "$dir/extended_eval" --bootstrap_n 0
        touch "$dir/eval.done"
    fi
done

if [[ ! -f "$root/magicbrush_turn1/samples.json" ]]; then
    "$python_bin" -u ext_eval/run_stage2_probe.py sam2
fi
