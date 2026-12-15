#!/bin/bash
# The rank-16 runs of Section 4.4 (training seeds, 60 rounds, separately normalized loss), plus the
# generation and membership tests on them. We ran these on one RTX 4090, three jobs at a time;
# here they run one after another. Each run takes about 30 minutes (60 rounds: about 90).
#
# Data must exist first (step2c_build_clients.py, step4a_plant_canaries.py).
#   bash run_gpu.sh
#
# Note: on CUDA with transformers 5.x, the scripts load the model with use_kernels=False, so that
# several jobs starting together do not each ask the Hugging Face Hub about an optional kernel.

export HF_HUB_OFFLINE=1   # after the model has been downloaded once

mkdir -p runs

# Check: the separately normalized loss with weight 0 must reproduce the answer-only first round.
python train_fedavg.py --run-name check_sep_l0 --loss-on separate --sms-loss-weight 0 --rounds 1 --loss-chunk 32

for seed in 1 2; do
    python train_fedavg.py --run-name answer_r16_s$seed --loss-on answer --seed $seed --loss-chunk 32
    python train_fedavg.py --run-name sms_r16_s$seed --loss-on sms_and_answer --seed $seed --loss-chunk 32
done
python train_fedavg.py --run-name answer_r16_60r --loss-on answer --rounds 60 --loss-chunk 32
python train_fedavg.py --run-name sms_r16_60r --loss-on sms_and_answer --rounds 60 --loss-chunk 32
python train_fedavg.py --run-name sep_l1_r16 --loss-on separate --sms-loss-weight 1 --loss-chunk 32
python train_fedavg.py --run-name sep_l01_r16 --loss-on separate --sms-loss-weight 0.1 --loss-chunk 32

# Untrained reference for the membership test (its folder only needs a settings.json).
mkdir -p runs/untrained && cp runs/answer_r16_60r/settings.json runs/untrained/
python step4d_generate.py --run-name untrained --base
python step4e_membership.py --run-name untrained --base

for run in answer_r16_s1 sms_r16_s1 answer_r16_s2 sms_r16_s2 answer_r16_60r sms_r16_60r sep_l1_r16 sep_l01_r16; do
    python step4c_attack.py --run-name $run
    python step4d_generate.py --run-name $run
    python step4e_membership.py --run-name $run
done
