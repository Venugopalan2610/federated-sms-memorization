#!/bin/bash
# Generation test (step 4d) on the Mac models: does the model WRITE the secret after "VPA"?
# Start it with:   caffeinate -dims bash run_gen.sh
# About 5-10 minutes per model on the MacBook Air; about an hour in total.

python step4d_generate.py --run-name answer_r16 --base > runs/untrained_gen.out 2>&1
python step4d_generate.py --run-name answer_r64_v2 --base > runs/untrained_v2_gen.out 2>&1

for run in sms_r64 answer_r64 sms_r16 answer_r16 smsw01_r64 sms_r64_v2 answer_r64_v2; do
    echo "$(date +%H:%M) $run"
    python step4d_generate.py --run-name $run > runs/${run}_gen.out 2>&1
done

echo "done $(date +%H:%M)" > runs/gen_done.txt
