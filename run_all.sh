#!/bin/bash
# All phases, one after another. Roughly 18-19 hours on the MacBook Air.
# Start it with:   caffeinate -dims bash run_all.sh
#
#   Phase A  LoRA rank, both loss settings             (canary set 1)
#   Phase C  replicates on a second canary set          (canary set 2)
#   Phase B  clipping and noise (DP-FedAvg)             (canary set 1)
# C runs before B because B's clip threshold is measured from C's sms_r16_s2 run.
#
# Each command's output goes to runs/<name>.out. If a command fails, its name is written to
# runs/failures.txt and the queue carries on with the next one.

MEMORY_FLAGS="--gradient-checkpointing --loss-chunk 32"

mkdir -p runs

# The first answer-only run used the data from before the VPA fix. Keep it, under a new name.
if [ -d runs/answer_r16 ] && [ ! -d runs/answer_r16_before_vpa_fix ]; then
    mv runs/answer_r16 runs/answer_r16_before_vpa_fix
fi


# ==== Phase A: LoRA rank (canary set 1) ====

# 1. Answer-only, rank 16, on the fixed data.
python train_fedavg.py --run-name answer_r16 --loss-on answer $MEMORY_FLAGS > runs/answer_r16.out 2>&1 || echo "train answer_r16" >> runs/failures.txt
python step4c_attack.py --run-name answer_r16 > runs/answer_r16_attack.out 2>&1 || echo "attack answer_r16" >> runs/failures.txt

# The untrained model, once for canary set 1 (1000 fakes): the baseline for every set-1 run.
python step4c_attack.py --run-name answer_r16 --base > runs/base_attack.out 2>&1 || echo "attack base" >> runs/failures.txt

# sms_r16 was attacked with 100 fakes. Attack it again with 1000, like every other run.
python step4c_attack.py --run-name sms_r16 > runs/sms_r16_attack.out 2>&1 || echo "attack sms_r16" >> runs/failures.txt

# 2. SMS + answer, rank 4.
python train_fedavg.py --run-name sms_r4 --loss-on sms_and_answer --lora-rank 4 $MEMORY_FLAGS > runs/sms_r4.out 2>&1 || echo "train sms_r4" >> runs/failures.txt
python step4c_attack.py --run-name sms_r4 > runs/sms_r4_attack.out 2>&1 || echo "attack sms_r4" >> runs/failures.txt

# 3. SMS + answer, rank 64.
python train_fedavg.py --run-name sms_r64 --loss-on sms_and_answer --lora-rank 64 $MEMORY_FLAGS > runs/sms_r64.out 2>&1 || echo "train sms_r64" >> runs/failures.txt
python step4c_attack.py --run-name sms_r64 > runs/sms_r64_attack.out 2>&1 || echo "attack sms_r64" >> runs/failures.txt

# 4. Answer-only, rank 64.
python train_fedavg.py --run-name answer_r64 --loss-on answer --lora-rank 64 $MEMORY_FLAGS > runs/answer_r64.out 2>&1 || echo "train answer_r64" >> runs/failures.txt
python step4c_attack.py --run-name answer_r64 > runs/answer_r64_attack.out 2>&1 || echo "attack answer_r64" >> runs/failures.txt

echo "phase A finished at $(date)" >> runs/queue_done.txt


# ==== Phase C: replicates on a second canary set ====

# 48 new canaries in new places. Evaluation files are left unchanged.
python step4a_plant_canaries.py --seed 78 --suffix _s2 > runs/plant_s2.out 2>&1 || echo "plant s2" >> runs/failures.txt

SET2="--train-file data/train_canaries_s2.jsonl --canaries-file data/canaries_s2.json"

python train_fedavg.py --run-name answer_r16_s2 --loss-on answer $SET2 $MEMORY_FLAGS > runs/answer_r16_s2.out 2>&1 || echo "train answer_r16_s2" >> runs/failures.txt
python step4c_attack.py --run-name answer_r16_s2 > runs/answer_r16_s2_attack.out 2>&1 || echo "attack answer_r16_s2" >> runs/failures.txt

# Baseline for canary set 2 (saved in runs/answer_r16_s2/attack_base.json).
python step4c_attack.py --run-name answer_r16_s2 --base > runs/base_attack_s2.out 2>&1 || echo "attack base s2" >> runs/failures.txt

python train_fedavg.py --run-name sms_r16_s2 --loss-on sms_and_answer $SET2 $MEMORY_FLAGS > runs/sms_r16_s2.out 2>&1 || echo "train sms_r16_s2" >> runs/failures.txt
python step4c_attack.py --run-name sms_r16_s2 > runs/sms_r16_s2_attack.out 2>&1 || echo "attack sms_r16_s2" >> runs/failures.txt

echo "phase C finished at $(date)" >> runs/queue_done.txt


# ==== Phase B: clipping and noise (canary set 1, SMS + answer, rank 16) ====

# Clip threshold = the typical size of one user's update in sms_r16_s2 (median over rounds of
# each round's median). Same settings, so the same scale of update.
CLIP=$(python -c "
import json
sizes = []
for line in open('runs/sms_r16_s2/log.jsonl'):
    entry = json.loads(line)
    if entry.get('update_norm_median'):
        sizes.append(entry['update_norm_median'])
sizes.sort()
print(sizes[len(sizes) // 2])
")
echo "clip threshold: $CLIP" > runs/dp_clip.txt

# Clipping only: no user can move the model further than a typical update. No noise.
python train_fedavg.py --run-name sms_r16_clip --loss-on sms_and_answer --dp-clip $CLIP --dp-noise 0 $MEMORY_FLAGS > runs/sms_r16_clip.out 2>&1 || echo "train sms_r16_clip" >> runs/failures.txt
python step4c_attack.py --run-name sms_r16_clip > runs/sms_r16_clip_attack.out 2>&1 || echo "attack sms_r16_clip" >> runs/failures.txt

# Clipping + noise. With 10 users per round and 3.8M LoRA numbers, noise multiplier 0.005 is roughly
# where noise matches the signal; 0.02 is about 4x the signal.
python train_fedavg.py --run-name sms_r16_dp0005 --loss-on sms_and_answer --dp-clip $CLIP --dp-noise 0.005 $MEMORY_FLAGS > runs/sms_r16_dp0005.out 2>&1 || echo "train sms_r16_dp0005" >> runs/failures.txt
python step4c_attack.py --run-name sms_r16_dp0005 > runs/sms_r16_dp0005_attack.out 2>&1 || echo "attack sms_r16_dp0005" >> runs/failures.txt

python train_fedavg.py --run-name sms_r16_dp002 --loss-on sms_and_answer --dp-clip $CLIP --dp-noise 0.02 $MEMORY_FLAGS > runs/sms_r16_dp002.out 2>&1 || echo "train sms_r16_dp002" >> runs/failures.txt
python step4c_attack.py --run-name sms_r16_dp002 > runs/sms_r16_dp002_attack.out 2>&1 || echo "attack sms_r16_dp002" >> runs/failures.txt

echo "phase B finished at $(date)" >> runs/queue_done.txt
