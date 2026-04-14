#!/bin/bash
# E4 — Minimum-viable second-domain replication on glucose-insulin simulator.
#
# Trains CRN, CT, RMSN, ACTIN on the glucose simulator at γ=4 using 5 seeds
# each. VCIP is already trained at this point (existing checkpoints under
# glucose_sim_models/glucose_sim/22/coeff_4/VCIP/). Total: 20 new trainings.
#
# Each baseline has its own entry point:
#   CRN    -> runnables/train_enc_dec.py  (shared with VCIP)
#   CT     -> runnables/train_multi.py
#   RMSN   -> runnables/train_rmsn.py
#   ACTIN  -> runnables/train_actin.py
#
# Hparams for glucose γ=4 were cloned from the corresponding cancer configs
# at src/vendor/VCIP/configs/baselines/{crn,ct,rmsn,actin}_hparams/glucose*/4.yaml
#
# Assumes the glucose data has been generated once already (pickle files
# under /root/glucose_experiment/glucose_data/gamma_4/) and the VCIP_DIR
# symlink glucose_data -> ../glucose_experiment/glucose_data exists.
#
# Usage on remote:
#     conda activate vcip || source /root/vcip_env/bin/activate
#     cd /root/VCIP
#     bash /root/e4_train_glucose_baselines.sh false 0
#
# Args:
#     $1  test  — true|false   (default false; skip test pass)
#     $2  gpu   — cuda device   (default 0)

set -uo pipefail

source /root/vcip_env/bin/activate 2>/dev/null || true
cd /root/VCIP

test=${1:-false}
gpu=${2:-0}
gamma=4
seeds=(10 101 1010 10101 101010)

date +%s > /root/e4_sweep.start
echo "[E4] starting 4-baseline glucose γ=4 sweep at $(date)"

run_baseline() {
    local baseline=$1
    local entry=$2
    local hparams_group=$3
    for seed in "${seeds[@]}"; do
        t0=$(date +%s)
        echo
        echo "[E4] ${baseline} seed=${seed} start $(date)"
        CUDA_VISIBLE_DEVICES=${gpu} python ${entry} \
            +dataset=glucose_sim \
            +baselines=${baseline} \
            +baselines/${hparams_group}=4x \
            exp.seed=${seed} \
            exp.global_seed=22 \
            dataset.gamma=${gamma} \
            exp.mode=train \
            exp.sam=True \
            exp.logging=False \
            exp.test=${test} \
            2>&1 | tail -3
        t1=$(date +%s)
        echo "[E4] ${baseline} seed=${seed} done in $((t1 - t0))s"
    done
}

# CRN uses train_enc_dec.py (same as VCIP glucose)
run_baseline crn runnables/train_enc_dec.py crn_hparams/glucose_sim

# CT uses train_multi.py
run_baseline ct runnables/train_multi.py ct_hparams/glucose_sim

# RMSN uses train_rmsn.py
run_baseline rmsn runnables/train_rmsn.py rmsn_hparams/glucose_sim

# ACTIN uses train_actin.py and has dir "glucose" (not "glucose_sim")
run_baseline actin runnables/train_actin.py actin_hparams/glucose

date +%s > /root/e4_sweep.end
echo
echo "[E4] full sweep complete at $(date)"
