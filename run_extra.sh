#!/bin/bash
# Extra runs from the related-work check. Start it AFTER run_all.sh has finished:
#   caffeinate -dims bash run_extra.sh
# Roughly 5-6 hours on the MacBook Air. Keep it plugged in with the lid open.
#
#   0. swap in the new training and attack scripts (only once run_all.sh has finished phase B)
#   1. check the new weighted loss: one round with weight 1 must match sms_r16's first round,
#      one round with weight 0 must match answer_r16's first round
#   2. sms_r64_k1    low-dose-only canary set (all 48 canaries paid by one user), SMS loss, rank 64.
#                    Compare its k=1 exposures with sms_r64's: if they are lower here, the big
#                    canaries in the mixed set were inflating the small ones.
#   3. smsw01_r64    SMS tokens count 0.1 in the loss (between answer-only and full SMS), rank 64
#   4. the untrained model on the low-dose canary set (baseline for step 2)
#
# Output of each command goes to runs/<name>.out (python -u: written as it happens, not at the end).
# A failed command is written to runs/failures.txt and the queue carries on.

MEMORY_FLAGS="--gradient-checkpointing --loss-chunk 32"

if ! grep -q "phase B finished" runs/queue_done.txt; then
    echo "run_all.sh has not finished phase B yet. Not starting."
    exit 1
fi


# ==== 0. New scripts ====
# Keep the versions every earlier run used, then put the new ones in their place.
#   train_fedavg.py   adds --loss-on weighted --sms-loss-weight w (same results otherwise)
#   step4c_attack.py  its summary table no longer crashes when a cell has no canaries
if [ ! -f train_fedavg_v1.py ]; then
    cp train_fedavg.py train_fedavg_v1.py
    cp step4c_attack.py step4c_attack_v1.py
    cp train_fedavg_next.py train_fedavg.py
    cp step4c_attack_next.py step4c_attack.py
fi


# ==== 1. Check the weighted loss against the old runs ====

python -u train_fedavg.py --run-name check_w1 --loss-on weighted --sms-loss-weight 1 --rounds 1 $MEMORY_FLAGS > runs/check_w1.out 2>&1 || echo "train check_w1" >> runs/failures.txt
python -u train_fedavg.py --run-name check_w0 --loss-on weighted --sms-loss-weight 0 --rounds 1 $MEMORY_FLAGS > runs/check_w0.out 2>&1 || echo "train check_w0" >> runs/failures.txt

CHECK=$(python -c "
import json
def first_round_loss(run):
    for line in open('runs/' + run + '/log.jsonl'):
        entry = json.loads(line)
        if entry.get('round') == 1 and 'mean_client_loss' in entry:
            return entry['mean_client_loss']
try:
    pairs = [('check_w1', 'sms_r16'), ('check_w0', 'answer_r16')]
    ok = all(abs(first_round_loss(new) - first_round_loss(old)) < 0.01 for new, old in pairs)
    print('ok' if ok else 'mismatch ' + str([(first_round_loss(n), first_round_loss(o)) for n, o in pairs]))
except Exception as error:
    print('error', error)
")
echo "weighted loss check: $CHECK" >> runs/queue_done.txt

if [ "$CHECK" != "ok" ]; then
    # Something is wrong with the new training script: go back to the old one (step 2 does not
    # need the weighted loss) and skip step 3.
    echo "weighted loss check failed: $CHECK" >> runs/failures.txt
    cp train_fedavg_v1.py train_fedavg.py
fi


# ==== 2. Low-dose-only canary set ====

python -u step4a_plant_canaries.py --seed 79 --suffix _k1 --users-sharing 1 --canaries-per-cell 8 > runs/plant_k1.out 2>&1 || echo "plant k1" >> runs/failures.txt

K1="--train-file data/train_canaries_k1.jsonl --canaries-file data/canaries_k1.json"

python -u train_fedavg.py --run-name sms_r64_k1 --loss-on sms_and_answer --lora-rank 64 $K1 $MEMORY_FLAGS > runs/sms_r64_k1.out 2>&1 || echo "train sms_r64_k1" >> runs/failures.txt
python -u step4c_attack.py --run-name sms_r64_k1 > runs/sms_r64_k1_attack.out 2>&1 || echo "attack sms_r64_k1" >> runs/failures.txt


# ==== 3. SMS loss weight 0.1 ====

if [ "$CHECK" = "ok" ]; then
    python -u train_fedavg.py --run-name smsw01_r64 --loss-on weighted --sms-loss-weight 0.1 --lora-rank 64 $MEMORY_FLAGS > runs/smsw01_r64.out 2>&1 || echo "train smsw01_r64" >> runs/failures.txt
    python -u step4c_attack.py --run-name smsw01_r64 > runs/smsw01_r64_attack.out 2>&1 || echo "attack smsw01_r64" >> runs/failures.txt
fi


# ==== 4. Untrained model on the low-dose set (saved as runs/sms_r64_k1/attack_base.json) ====

python -u step4c_attack.py --run-name sms_r64_k1 --base > runs/base_attack_k1.out 2>&1 || echo "attack base k1" >> runs/failures.txt

echo "extra runs finished at $(date)" >> runs/queue_done.txt
