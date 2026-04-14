#!/bin/bash
set -e
source /root/vcip_env/bin/activate
cd /root/VCIP
date +%s > /root/e6_sweep.start
echo 'E6 sweep starting' $(date)
for seed in 101 1010 10101 101010; do
    run_start=$(date +%s)
    echo '---'
    echo "seed=${seed} start $(date)"
    CUDA_VISIBLE_DEVICES=0 python runnables/train_vae.py \
        +dataset=cancer_sim_cont \
        +model=vcip \
        +model/hparams/cancer=4* \
        exp.seed=${seed} \
        exp.epochs=100 \
        dataset.coeff=4 \
        model.inference.do=False \
        model.name=VCIP_e6_do_false \
        exp.test=false \
        exp.rank=False
    run_end=$(date +%s)
    echo "seed=${seed} done in $((run_end - run_start))s"
done
date +%s > /root/e6_sweep.end
echo 'E6 sweep complete' $(date)
