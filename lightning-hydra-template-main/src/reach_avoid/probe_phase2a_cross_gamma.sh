#!/bin/bash
# Phase 2a (full): 5 baselines x gamma={1,2,3} x seeds={10,101,1010,10101,101010}
# Total: 75 runs (seed=10 x gamma={1,2,3} already done, but re-running for consistency)
# Estimated wall time: ~7-8 hours on 1x RTX 3090
set -e
source /root/vcip_env/bin/activate
cd /root/VCIP
OUT=/root/phase2a_out_v2
mkdir -p $OUT

echo "=== Phase 2a full: cross-gamma, all seeds ==="
echo "Start: $(date)"

SEEDS=(10 101 1010 10101 101010)

for GAMMA in 1 2 3; do
    for SEED in "${SEEDS[@]}"; do
        echo ""
        echo "========== gamma=$GAMMA seed=$SEED =========="

        echo "[g=$GAMMA s=$SEED] VCIP"
        python /root/probe_action_invariance_v1a.py \
            --gamma $GAMMA --seed $SEED --max-patients 100 --n-pairs 50 \
            --out-dir $OUT 2>&1 | grep -E 'rho_signed=|KL_mean|wrote'

        echo "[g=$GAMMA s=$SEED] CRN"
        python /root/probe_action_invariance_v1b_crn.py \
            --gamma $GAMMA --seed $SEED --max-patients 100 --n-pairs 50 \
            --out-dir $OUT 2>&1 | grep -E 'rho_signed=|delta_y_mean|wrote'

        echo "[g=$GAMMA s=$SEED] CT"
        python /root/probe_action_invariance_v1b_ct.py \
            --gamma $GAMMA --seed $SEED --max-patients 100 --n-pairs 50 \
            --out-dir $OUT 2>&1 | grep -E 'rho_signed=|delta_y_mean|wrote'

        echo "[g=$GAMMA s=$SEED] RMSN"
        python /root/probe_action_invariance_v1b_rmsn.py \
            --gamma $GAMMA --seed $SEED --max-patients 100 --n-pairs 50 \
            --out-dir $OUT 2>&1 | grep -E 'rho_signed=|delta_y_mean|wrote'

        echo "[g=$GAMMA s=$SEED] ACTIN"
        python /root/probe_action_invariance_v1b_actin.py \
            --gamma $GAMMA --seed $SEED --max-patients 100 --n-pairs 50 \
            --out-dir $OUT 2>&1 | grep -E 'rho_signed=|delta_y_mean|wrote'
    done
done

echo ""
echo "=== Phase 2a full complete: $(date) ==="
ls $OUT | wc -l
