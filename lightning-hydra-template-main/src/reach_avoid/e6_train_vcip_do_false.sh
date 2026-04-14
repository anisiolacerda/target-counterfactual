#!/bin/bash
# E6 — VCIP inference-network ablation (q(z|H,Y) instead of q(z|H,Y,a)).
#
# Trains 5 seeds × 4 confounding levels = 20 VCIP models with
# `model.inference.do=False`, which removes a_s from the inference network's
# LSTM input (see inference_model.py:143-145). This is the architectural
# ablation E6 wants — it is NOT the same as the existing VCIP_ablation
# directory, which only zeroes out auxiliary loss weights with do=True.
#
# Usage on the remote (vast.ai instance with /root/VCIP/ checked out):
#     conda activate vcip   # or:   source /root/vcip_env/bin/activate
#     cd /root/VCIP
#     bash /root/e6_train_vcip_do_false.sh false 0
#
# Args:
#     $1  test  — true|false (whether to also run the test pass; default false)
#     $2  gpu   — CUDA device id (default 0)
#
# Output: my_outputs/cancer_sim_cont/22/coeff_${gamma}/VCIP_e6_do_false/
#         (one directory per model.name; seeds and gammas live inside)
#
# Wall-clock estimate: ~10–15 min per (seed, gamma) on RTX 3090,
# so ~3.5–5.0 hours total for 20 runs.

set -euo pipefail

eval "$(conda shell.bash hook)" 2>/dev/null || true
conda activate vcip 2>/dev/null || source /root/vcip_env/bin/activate

test=${1:-false}
gpu=${2:-0}
gammas=(1 2 3 4)
seeds=(10 101 1010 10101 101010)

start_time=$(date +%s)
echo "[E6] starting full cross-gamma VCIP do=False training at $(date)"
echo "[E6] gammas: ${gammas[*]}"
echo "[E6] seeds:  ${seeds[*]}"
echo "[E6] gpu:    ${gpu}"
echo "[E6] test:   ${test}"

for gamma in "${gammas[@]}"; do
    for seed in "${seeds[@]}"; do
        run_start=$(date +%s)
        echo
        echo "[E6] gamma=${gamma} seed=${seed} starting at $(date)"

        CUDA_VISIBLE_DEVICES=${gpu} python runnables/train_vae.py \
            +dataset=cancer_sim_cont \
            +model=vcip \
            +model/hparams/cancer=${gamma}* \
            exp.seed=${seed} \
            exp.epochs=100 \
            dataset.coeff=${gamma} \
            model.inference.do=False \
            model.name=VCIP_e6_do_false \
            exp.test=${test} \
            exp.rank=False

        run_end=$(date +%s)
        elapsed=$((run_end - run_start))
        total=$((run_end - start_time))
        echo "[E6] gamma=${gamma} seed=${seed} done in ${elapsed}s (total ${total}s)"
    done
done

end_time=$(date +%s)
echo
echo "[E6] all 20 runs complete in $((end_time - start_time))s"
