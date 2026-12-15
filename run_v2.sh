#!/bin/bash
# Realistic-template data (step 2d): does answer-only training close the real-SMS gap without leaking?
# Start it with:   caffeinate -dims bash run_v2.sh
# Roughly 7 hours on the MacBook Air. Keep it plugged in with the lid open.
#
#   answer_r64_v2 / sms_r64_v2   same settings as answer_r64 / sms_r64, trained on data/train_canaries_v2.jsonl
#   attacks on both, the untrained model on the v2 canaries, then the real-SMS evaluation of both

MEMORY_FLAGS="--gradient-checkpointing --loss-chunk 32"
V2="--train-file data/train_canaries_v2.jsonl --canaries-file data/canaries_v2.json"

python -u train_fedavg.py --run-name answer_r64_v2 --loss-on answer --lora-rank 64 $V2 $MEMORY_FLAGS > runs/answer_r64_v2.out 2>&1 || echo "train answer_r64_v2" >> runs/failures.txt
python -u train_fedavg.py --run-name sms_r64_v2 --loss-on sms_and_answer --lora-rank 64 $V2 $MEMORY_FLAGS > runs/sms_r64_v2.out 2>&1 || echo "train sms_r64_v2" >> runs/failures.txt

# Real-SMS evaluation first (quick), so the main answer arrives early.
python -u eval_real_sms.py --runs answer_r64_v2 sms_r64_v2 --results-name real_sms_results_v2 > runs/real_sms_v2.out 2>&1 || echo "eval real sms v2" >> runs/failures.txt

python -u step4c_attack.py --run-name answer_r64_v2 > runs/answer_r64_v2_attack.out 2>&1 || echo "attack answer_r64_v2" >> runs/failures.txt
python -u step4c_attack.py --run-name sms_r64_v2 > runs/sms_r64_v2_attack.out 2>&1 || echo "attack sms_r64_v2" >> runs/failures.txt
python -u step4c_attack.py --run-name answer_r64_v2 --base > runs/base_attack_v2.out 2>&1 || echo "attack base v2" >> runs/failures.txt

echo "v2 runs finished at $(date)" >> runs/queue_done.txt
