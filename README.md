# Train on the Answer, Not the Message

Code, synthetic data and results for the paper
**"Train on the Answer, Not the Message: Memorization in Federated On-Device SMS Parsers"**
(Venugopalan Iyengar, 2026). The LaTeX source is in [`paper/`](paper/).

- **Paper (PDF): [paper/paper.pdf](paper/paper.pdf)**
- Data: [huggingface.co/datasets/Venugopalan2610/federated-sms-memorization-data](https://huggingface.co/datasets/Venugopalan2610/federated-sms-memorization-data)
- Trained LoRA adapters: [huggingface.co/Venugopalan2610/federated-sms-memorization-adapters](https://huggingface.co/Venugopalan2610/federated-sms-memorization-adapters)

We fine-tune a small on-device model (FunctionGemma-270M, plus Gemma 3 1B) with federated LoRA to
turn Indian bank and UPI SMS into a `record_transaction(...)` function call. We plant secret payee
UPI IDs ("canaries") in simulated users' messages and measure whether the shared model memorizes
them. The main finding: if the training loss covers only the model's answer, planted IDs are no
more extractable than before training; if it also covers the message text, they leak.

## What is here

| Path | What it is |
|---|---|
| `step2c_build_clients.py` | Builds 100 simulated users from the public synthetic dataset `finndot/finnai-slm-data` |
| `step2d_realistic_templates.py` | Adds 2,000 more realistic synthetic messages (Section "Real SMS with realistic templates") |
| `step4a_plant_canaries.py` | Plants 48 payee-UPI-ID canaries on a grid of users sharing × messages per user |
| `train_fedavg.py` | FedAvg with LoRA, one file, top to bottom. Loss on the answer, on SMS + answer, or weighted |
| `step4c_attack.py` | Canary exposure (rank among 1,000 references) and account-number exposure |
| `step4d_generate.py` | Free generation: does the model write the secret after "VPA"? |
| `step4e_membership.py` | Loss-threshold membership inference on answer and message tokens |
| `sms_task.py`, `sms_task_json.py` | Prompt, answer format and scoring (FunctionGemma tokens / plain JSON for Gemma 3 1B) |
| `step5a_*.py`, `step5b_*.py` | Checks for the Gemma 3 1B answer format |
| `label_sms.py`, `review_labels.py`, `fix_labels.py`, `eval_real_sms.py` | Label your own SMS and evaluate on them, offline |
| `run_all.sh`, `run_extra.sh`, `run_v2.sh`, `run_gen.sh` | The queues we ran on the laptop, in that order |
| `run_gpu.sh` | The seed / 60-round / normalization runs we ran on a GPU |
| `results/` | Per-run settings, training logs and attack results (no weights) |
| `paper/` | LaTeX source, figure script, privacy-accountant script |
| `paper/accountant/epsilon_projection.py` | Projected user-level ε for DP-FedAvg at national-scale cohorts (the projection table in the Discussion) |

The scripts are deliberately plain: each one reads files, does one thing, and writes files.

## Setup

```
pip install -r requirements.txt
```

FunctionGemma and Gemma 3 are gated on Hugging Face: accept the licence on the model page and log in
(`hf auth login`) first. The laptop runs used an Apple M5 (16 GB) with PyTorch's Metal backend
and `--gradient-checkpointing --loss-chunk 32` to fit in memory; the GPU runs used one RTX 4090.

## Reproducing

**1. Data.** Either download it:

```
hf download Venugopalan2610/federated-sms-memorization-data --repo-type dataset --local-dir data
```

or build it yourself. These commands produce every file in `data/` (checksums below). We checked that the canary-set-1 files regenerate byte for byte on a second machine; the other sets come from the same scripts with the seeds shown.

```
python step2c_build_clients.py                       # train / validation / test / unseen formats
python step4a_plant_canaries.py                      # canary set 1  (seed 77)
python step4a_plant_canaries.py --seed 78 --suffix _s2                                   # canary set 2
python step4a_plant_canaries.py --seed 79 --suffix _k1 --users-sharing 1 --canaries-per-cell 8   # low-dose control
python step2d_realistic_templates.py                  # realistic templates -> data/train_v2.jsonl
python step4a_plant_canaries.py --train-input data/train_v2.jsonl --suffix _v2            # canaries on v2
```

**2. Training and attacks.** The exact commands for every run in the paper are in the queue scripts.
For example, the central pair at rank 16:

```
python train_fedavg.py --run-name answer_r16 --loss-on answer --gradient-checkpointing --loss-chunk 32
python train_fedavg.py --run-name sms_r16 --loss-on sms_and_answer --gradient-checkpointing --loss-chunk 32
python step4c_attack.py --run-name answer_r16
python step4c_attack.py --run-name answer_r16 --base          # the untrained model
python step4c_attack.py --run-name sms_r16
```

Gemma 3 1B: add `--model-id google/gemma-3-1b-it --answer-format json` to `train_fedavg.py`.
On a GPU, drop `--gradient-checkpointing`.

**3. Trained adapters.** To attack a trained model without retraining, download a run from the
adapter repository and load it with PEFT:

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("google/functiongemma-270m-it")
model = PeftModel.from_pretrained(base, "Venugopalan2610/federated-sms-memorization-adapters", subfolder="sms_r64")
```

The adapters of the 14 laptop runs are there (all trained on synthetic data only); those of the GPU
runs were not kept.

**4. Results.** `results/laptop/<run>/` holds `settings.json`, `log.jsonl` (per-round loss and
accuracy) and `attack.json` / `generate.json` for the laptop runs; `results/gpu/summary.json` holds
the same for the GPU runs. The Gemma 3 1B and real-SMS numbers are in the `*.txt` / `*.json`
summaries in `results/laptop/`.

## Real SMS

The 300 real messages used as a final test come from the author's own phone. They are not in this
repository and are never trained on; only aggregate scores are reported. To run the same test on
your own messages: export your SMS (e.g. with `adb`) to `private_sms/inbox.txt`, label a sample with
`label_sms.py` (works offline, saves as you go), then run `eval_real_sms.py`. `private_sms/` is in
`.gitignore`; keep it that way.

## Data checksums (md5)

```
d28ba3cb79f7d2a06dffdf321a954cc6  data/train.jsonl
ce6c53dcf82ef84f07442f36b225e267  data/validation.jsonl
41c49e71b497dfa9693f3864c567f614  data/test.jsonl
a8728d36e8144b8a36aaa82fb5c97168  data/test_unseen.jsonl
bcf950ec4d6afa8fcbeebeb8394bd165  data/train_canaries.jsonl
dd712e1e950496c2c1a0302531e96898  data/canaries.json
02a028158929192ca1454287e9368f1b  data/train_canaries_s2.jsonl
9c758ae333904a231c73f0b4b7f76b3d  data/canaries_s2.json
53b9b51fcd08749e7ddaa25a6d2e9385  data/train_canaries_k1.jsonl
b8591a0efb76d11f4a90d4e55d00de4e  data/canaries_k1.json
055c38b6447e15ce8e1ce76052558094  data/train_v2.jsonl
eeb45982e21d0c9931c51bf049819d38  data/train_canaries_v2.jsonl
bc1a82fd77d9b657e7716dc34f3bed30  data/canaries_v2.json
```

## Licence

Code: MIT (see `LICENSE`).

The data on Hugging Face is derived from [`finndot/finnai-slm-data`](https://huggingface.co/datasets/finndot/finnai-slm-data)
(revision `ee402a33b03092c0fe08e196e9fa19f49ce591f9`), which is licensed under Apache 2.0; it is
distributed under the same licence. The adapters are subject to the Gemma Terms of Use. All account numbers, canaries and other
values added by our scripts are random. Phone-number canaries follow the Indian mobile format and
may coincide with real numbers, but are not linked to anyone.

## Citation

```
@misc{iyengar2026answer,
  title  = {Train on the Answer, Not the Message: Memorization in Federated On-Device SMS Parsers},
  author = {Iyengar, Venugopalan},
  year   = {2026},
  note   = {arXiv preprint}
}
```
