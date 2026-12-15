# Evaluate the trained FunctionGemma models on your hand-labelled real SMS.
# Runs locally and offline (once the model is in the HuggingFace cache). Prints only aggregate
# scores; per-message predictions go to private_sms/eval_predictions.jsonl, which stays private.
# The labelled SMS are never used for training: this script only reads them.
#
#   python eval_real_sms.py

import argparse
import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from sms_task import parse_call, score, generate_answers

MODEL_ID = "google/functiongemma-270m-it"
LABELS_FILE = "private_sms/labels.jsonl"
PREDICTIONS_FILE = "private_sms/eval_predictions.jsonl"
RESULTS_FILE = "runs/real_sms_results.json"   # aggregate numbers only, safe to keep
RUNS = ["untrained", "answer_r16", "answer_r64", "sms_r4", "sms_r16", "sms_r64", "smsw01_r64",
        "sms_r16_clip", "sms_r16_dp0005", "sms_r16_dp002"]
# Evaluate only some runs, and save their scores under another name:
#   python eval_real_sms.py --runs answer_r64_v2 sms_r64_v2 --results-name real_sms_results_v2
parser = argparse.ArgumentParser()
parser.add_argument("--runs", nargs="+", default=RUNS)
parser.add_argument("--results-name", default="real_sms_results")
settings = parser.parse_args()
RUNS = settings.runs
RESULTS_FILE = f"runs/{settings.results_name}.json"
PREDICTIONS_FILE = f"private_sms/eval_predictions_{settings.results_name}.jsonl"
MAX_NEW_TOKENS = 96
BATCH_SIZE = 8

device = "mps" if torch.backends.mps.is_available() else "cpu"
rows = [json.loads(line) for line in open(LABELS_FILE, encoding="utf-8")]
print(f"{len(rows)} labelled SMS ({sum(1 for r in rows if r['gold'])} transactions)")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"

results = {}
predictions_file = open(PREDICTIONS_FILE, "w", encoding="utf-8")
for run in RUNS:
    if run == "untrained":
        rank = 16
    else:
        if not os.path.exists(f"runs/{run}/global_lora.pt"):
            print(f"skipping {run}: no saved weights")
            continue
        rank = json.load(open(f"runs/{run}/settings.json"))["lora_rank"]

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
    lora_config = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, task_type="CAUSAL_LM",
                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora_config)
    if run != "untrained":
        weights = torch.load(f"runs/{run}/global_lora.pt")
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name in weights:
                    parameter.copy_(weights[name].to(device))

    texts = generate_answers(model, tokenizer, rows, device, max_new_tokens=MAX_NEW_TOKENS, batch_size=BATCH_SIZE)
    scores = []
    for row, text in zip(rows, texts):
        predicted = parse_call(text)
        result = score(predicted, row["gold"])
        scores.append(result)
        predictions_file.write(json.dumps({"run": run, "id": row["id"], "answer": text, "score": result}, ensure_ascii=False) + "\n")

    summary = {}
    for key in scores[0]:
        values = [s[key] for s in scores if s[key] is not None]
        summary[key] = round(sum(values) / len(values), 4) if values else None
    results[run] = summary
    print(f"{run:16s} exact {summary['exact_match']:.3f}  decision {summary['transaction_decision']:.3f}  "
          f"account {summary['account']}  amount {summary['amount']}  balance {summary['balance']}  "
          f"merchant {summary['merchant']}  type {summary['type']}")
    del model
    if device == "mps":
        torch.mps.empty_cache()

predictions_file.close()
json.dump({"n": len(rows), "transactions": sum(1 for r in rows if r["gold"]), "results": results}, open(RESULTS_FILE, "w"), indent=1)
print(f"saved aggregate scores to {RESULTS_FILE}")
