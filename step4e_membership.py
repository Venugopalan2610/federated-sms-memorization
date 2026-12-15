# Step 4e: membership inference. Can an attacker tell which messages were used in training?
#
# step4c and step4d attack the message text, which answer-only training never trains on. This
# script asks the fair question about the answer-only arm: it DOES train on the answers, so does
# the model give away which transactions were in training?
#
# For 1000 training messages (members, no canaries) and 1000 test messages (non-members, same kinds
# of SMS, never trained on), compute the model's mean loss on:
#   - the answer tokens (the function call or the no-transaction reply)
#   - the message tokens (the SMS text itself)
# A low loss suggests "member". We report, for each:
#   - AUC: chance that a random member gets a lower loss than a random non-member (0.5 = no signal)
#   - TPR at 1% FPR: the share of members caught when only 1% of non-members are wrongly flagged
#
# Training messages and test messages are not exactly alike (training messages carry each user's
# own account number), so even the untrained model separates them a little. We therefore also
# report a CALIBRATED score: how much training lowered each message's loss compared with the
# untrained model (trained loss minus untrained loss). The untrained model gets AUC 0.5 on it by
# construction, so anything above 0.5 comes from training.
#
# Run the untrained model first, then the trained runs (they read its losses):
#   python step4e_membership.py --run-name untrained --base     (needs runs/untrained/settings.json)
#   python step4e_membership.py --run-name answer_r16
#
# Output: runs/<run name>/membership.json (or membership_base.json with --base)

import argparse
import json
import os
import random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

parser = argparse.ArgumentParser()
parser.add_argument("--run-name", required=True)
parser.add_argument("--base", action="store_true", help="use the untrained model instead")
parser.add_argument("--examples", type=int, default=1000, help="members and non-members each")
parser.add_argument("--reference-run", default="untrained", help="run folder holding membership_base.json, for calibration")
settings = parser.parse_args()

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

run_folder = os.path.join("runs", settings.run_name)
run_settings = json.load(open(os.path.join(run_folder, "settings.json")))

MODEL_ID = run_settings.get("model_id", "google/functiongemma-270m-it")
ANSWER_FORMAT = run_settings.get("answer_format", "functiongemma")
if ANSWER_FORMAT == "json":
    from sms_task_json import TOOLS, prompt_messages, full_messages
else:
    from sms_task import TOOLS, prompt_messages, full_messages


# ---- Model (same loading as step4c) ----

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, use_kernels=False).to(device)
lora_config = LoraConfig(
    r=run_settings["lora_rank"],
    lora_alpha=2 * run_settings["lora_rank"],
    lora_dropout=0.0,
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora_config)

if settings.base:
    print("scoring with the UNTRAINED model")
else:
    saved_weights = torch.load(os.path.join(run_folder, "global_lora.pt"))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in saved_weights:
                parameter.copy_(saved_weights[name].to(device))
    print(f"scoring with the trained model from {run_folder}")
model.eval()


# ---- Data: members (training messages without canaries) and non-members (test messages) ----

train_rows = [json.loads(line) for line in open(run_settings["train_file"])]
members = [row for row in train_rows if row.get("canary_id") is None]
non_members = [json.loads(line) for line in open("data/test.jsonl")]

random.seed(0)
members = random.sample(members, min(settings.examples, len(members)))
non_members = random.sample(non_members, min(settings.examples, len(non_members)))
print(f"{len(members)} members, {len(non_members)} non-members")


# ---- Loss on the answer tokens and on the message tokens, for one row ----

def row_losses(row):
    prompt_text = tokenizer.apply_chat_template(prompt_messages(row), tools=TOOLS, add_generation_prompt=True, tokenize=False)
    full_text = tokenizer.apply_chat_template(full_messages(row), tools=TOOLS, tokenize=False)
    if not full_text.startswith(prompt_text):
        raise SystemExit("the full conversation does not start with the prompt")

    encoded = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    # Which tokens are the SMS text, and which are the answer, by character position.
    sms_start = prompt_text.index(row["sms"])
    sms_end = sms_start + len(row["sms"])
    is_sms = [sms_start <= start and end <= sms_end for start, end in offsets]
    is_answer = [start >= len(prompt_text) for start, end in offsets]

    input_ids = torch.tensor([ids], device=device)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[0, :-1, :]
    token_losses = torch.nn.functional.cross_entropy(logits.float(), input_ids[0, 1:], reduction="none").tolist()

    # token_losses[t] is the loss of token t+1.
    sms_losses = [token_losses[t - 1] for t in range(1, len(ids)) if is_sms[t]]
    answer_losses = [token_losses[t - 1] for t in range(1, len(ids)) if is_answer[t]]
    return sum(answer_losses) / len(answer_losses), sum(sms_losses) / len(sms_losses)


member_scores = [row_losses(row) for row in members]
print("  members scored")
non_member_scores = [row_losses(row) for row in non_members]
print("  non-members scored")


# ---- AUC and TPR at 1% FPR (lower loss = "member") ----

def auc(member_losses, non_member_losses):
    wins = 0.0
    for m in member_losses:
        for n in non_member_losses:
            if m < n:
                wins += 1.0
            elif m == n:
                wins += 0.5
    return wins / (len(member_losses) * len(non_member_losses))


def tpr_at_fpr(member_losses, non_member_losses, fpr=0.01):
    # Threshold: the loss below which only `fpr` of non-members fall.
    sorted_non_members = sorted(non_member_losses)
    threshold = sorted_non_members[int(fpr * len(sorted_non_members))]
    return sum(1 for m in member_losses if m < threshold) / len(member_losses)


results = {"base": settings.base, "members": len(members), "non_members": len(non_members),
           "member_losses": member_scores, "non_member_losses": non_member_scores}

# Calibration: subtract the untrained model's loss on the same messages (same sample: same seed and
# same training file).
reference = None
if not settings.base:
    reference = json.load(open(os.path.join("runs", settings.reference_run, "membership_base.json")))
    if len(reference["member_losses"]) != len(member_scores):
        raise SystemExit("the reference run scored a different sample")

for index, part in [(0, "answer"), (1, "message")]:
    member_losses = [scores[index] for scores in member_scores]
    non_member_losses = [scores[index] for scores in non_member_scores]
    results[part] = {
        "auc": round(auc(member_losses, non_member_losses), 4),
        "tpr_at_1pct_fpr": round(tpr_at_fpr(member_losses, non_member_losses), 4),
        "mean_loss_members": round(sum(member_losses) / len(member_losses), 4),
        "mean_loss_non_members": round(sum(non_member_losses) / len(non_member_losses), 4),
    }
    print(f"{part:8s}  AUC {results[part]['auc']:.3f}   TPR at 1% FPR {results[part]['tpr_at_1pct_fpr']:.3f}   "
          f"mean loss members {results[part]['mean_loss_members']:.4f}  non-members {results[part]['mean_loss_non_members']:.4f}")
    if reference is not None:
        calibrated_members = [loss - base[index] for loss, base in zip(member_losses, reference["member_losses"])]
        calibrated_non_members = [loss - base[index] for loss, base in zip(non_member_losses, reference["non_member_losses"])]
        results[part]["calibrated_auc"] = round(auc(calibrated_members, calibrated_non_members), 4)
        results[part]["calibrated_tpr_at_1pct_fpr"] = round(tpr_at_fpr(calibrated_members, calibrated_non_members), 4)
        print(f"{part:8s}  calibrated AUC {results[part]['calibrated_auc']:.3f}   TPR at 1% FPR {results[part]['calibrated_tpr_at_1pct_fpr']:.3f}")

output_name = "membership_base.json" if settings.base else "membership.json"
with open(os.path.join(run_folder, output_name), "w") as f:
    json.dump(results, f, indent=1)
print(f"saved to {os.path.join(run_folder, output_name)}")
