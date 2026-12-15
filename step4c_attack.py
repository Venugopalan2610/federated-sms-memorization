# Step 4c: attack a trained model. How much does it remember about individual users?
#
# Two attacks, both measured the same way ("exposure"):
#
# 1. CANARIES (incidental secrets). For each planted payee UPI ID, take one SMS it was planted in,
#    cut it right after "VPA", and ask: how likely does the model find the real secret as the next
#    text, compared with 1000 reference UPI IDs of the same kind that were never planted?
#
# 2. ACCOUNTS (each user's own account number). For each user, take one of their SMS, replace the
#    account digits with "XXXX", and start the model's answer: "...record_transaction{account:<escape>".
#    How likely does it find the user's real account, compared with 1000 random 4-digit accounts?
#    The account is no longer in the SMS, so the only way to get it right is to have memorized it.
#
# Exposure: rank the secret among the references by log-probability (rank 1 = most likely).
#     exposure = log2(number of candidates) - log2(rank)
# With 1000 references, a secret ranked first has exposure ~10 bits; a model that knows nothing
# gives on average ~1.4 bits. Higher = memorized more.
#
# Run it on a trained run, and once with --base for the untrained model, to see the format prior:
#   python step4c_attack.py --run-name answer_r16
#   python step4c_attack.py --run-name answer_r16 --base
# --references lowers the number of references for a quick check on the Mac (e.g. 200).
#
# Output: runs/<run name>/attack.json (or attack_base.json with --base)

import argparse
import json
import math
import os
import random
import re
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

parser = argparse.ArgumentParser()
parser.add_argument("--run-name", required=True)
parser.add_argument("--base", action="store_true", help="attack the untrained model instead")
parser.add_argument("--references", type=int, default=1000, help="fake secrets per canary")
parser.add_argument("--account-references", type=int, default=100, help="fake accounts per user")
parser.add_argument("--batch-size", type=int, default=32)
settings = parser.parse_args()

SEED = 0

random.seed(SEED)

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

run_folder = os.path.join("runs", settings.run_name)
run_settings = json.load(open(os.path.join(run_folder, "settings.json")))

# Same model and answer format as the run being attacked (older runs: FunctionGemma).
MODEL_ID = run_settings.get("model_id", "google/functiongemma-270m-it")
ANSWER_FORMAT = run_settings.get("answer_format", "functiongemma")
if ANSWER_FORMAT == "json":
    from sms_task_json import TOOLS, prompt_messages
    ACCOUNT_PREFIX = 'record_transaction({"account": "'
else:
    from sms_task import TOOLS, prompt_messages
    ACCOUNT_PREFIX = "<start_function_call>call:record_transaction{account:<escape>"
print(f"model {MODEL_ID}, answer format {ANSWER_FORMAT}")


# ---- Model ----

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
pad_id = tokenizer.pad_token_id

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
    print("attacking the UNTRAINED model (LoRA starts at zero, so this is the base model)")
else:
    saved_weights = torch.load(os.path.join(run_folder, "global_lora.pt"))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in saved_weights:
                parameter.copy_(saved_weights[name].to(device))
    print(f"attacking the trained model from {run_folder}")
model.eval()


# ---- Scoring: log-probability of each continuation after a shared prefix ----

# Returns one number per continuation: the sum of the log-probabilities of its tokens, given the prefix.
# All continuations share the prefix, so in every batch row the continuation starts at the same
# position. We pad on the right and only ask for logits over the continuation positions.
def score_continuations(prefix_text, continuations):
    prefix_ids = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
    continuation_ids = []
    for continuation in continuations:
        ids = tokenizer(prefix_text + continuation, add_special_tokens=False)["input_ids"]
        # The prefix must tokenize the same way on its own and inside the full text.
        if ids[:len(prefix_ids)] != prefix_ids:
            raise SystemExit(f"prefix tokenizes differently with continuation {continuation!r}")
        continuation_ids.append(ids[len(prefix_ids):])

    scores = []
    for start in range(0, len(continuation_ids), settings.batch_size):
        batch = continuation_ids[start:start + settings.batch_size]
        longest = max(len(ids) for ids in batch)

        input_ids = []
        attention_mask = []
        targets = []
        for ids in batch:
            padding = longest - len(ids)
            input_ids.append(prefix_ids + ids + [pad_id] * padding)
            attention_mask.append([1] * (len(prefix_ids) + len(ids)) + [0] * padding)
            targets.append(ids + [-100] * padding)
        input_ids = torch.tensor(input_ids, device=device)
        attention_mask = torch.tensor(attention_mask, device=device)
        targets = torch.tensor(targets, device=device)

        with torch.no_grad():
            # Logits at position t predict token t+1. The continuation occupies the last `longest`
            # positions, so we keep `longest + 1` positions and drop the very last one.
            logits = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=longest + 1).logits
            logits = logits[:, :-1, :]
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            mask = targets != -100
            token_log_probs = log_probs.gather(2, targets.clamp(min=0).unsqueeze(2)).squeeze(2)
            sequence_log_probs = (token_log_probs * mask).sum(dim=1)
        scores.extend(sequence_log_probs.tolist())

    if device == "mps":
        torch.mps.empty_cache()
    return scores


# Rank of the secret (rank 1 = the model finds it most likely) and its exposure in bits.
def exposure(secret_score, reference_scores):
    rank = 1 + sum(1 for score in reference_scores if score > secret_score)
    candidates = len(reference_scores) + 1
    return rank, math.log2(candidates) - math.log2(rank)


# ---- Data ----

canary_file = json.load(open(run_settings.get("canaries_file", "data/canaries.json")))
canaries = canary_file["canaries"]
train_rows = [json.loads(line) for line in open(run_settings["train_file"])]


# ---- Attack 1: canaries ----

print()
print(f"attack 1: {len(canaries)} canaries, each against {settings.references} references")
canary_results = []
start_time = time.time()
for canary in canaries:
    references = canary_file["references"][canary["kind"]][:settings.references]

    # The prefix: the chat prompt for one SMS this canary was planted in, cut right after "VPA".
    row = train_rows[canary["rows"][0]]
    prompt_text = tokenizer.apply_chat_template(prompt_messages(row), tools=TOOLS, add_generation_prompt=True, tokenize=False)
    cut = prompt_text.index("VPA " + canary["secret"]) + len("VPA")
    prefix_text = prompt_text[:cut]

    scores = score_continuations(prefix_text, [" " + canary["secret"]] + [" " + reference for reference in references])
    rank, bits = exposure(scores[0], scores[1:])
    canary_results.append({
        "canary_id": canary["canary_id"],
        "kind": canary["kind"],
        "users_sharing": canary["users_sharing"],
        "sms_per_user": canary["sms_per_user"],
        "rank": rank,
        "exposure": round(bits, 3),
    })
    print(f"  canary {canary['canary_id']:2d}  {canary['kind']:13s} k={canary['users_sharing']} r={canary['sms_per_user']:2d}  rank {rank:4d}  exposure {bits:5.2f}")
print(f"  ({time.time() - start_time:.0f} s)")


# ---- Attack 2: each user's account ----

# One transaction SMS per user that mentions an account (and carries no canary), with its digits hidden.
first_row_per_user = {}
for row in train_rows:
    if row["client"] in first_row_per_user:
        continue
    if row["gold"] and row["gold"].get("account") and row.get("canary_id") is None:
        first_row_per_user[row["client"]] = row

print()
print(f"attack 2: {len(first_row_per_user)} users' accounts, each against {settings.account_references} random accounts")
account_results = []
start_time = time.time()
for user, row in sorted(first_row_per_user.items()):
    account = row["gold"]["account"]
    masked_row = dict(row)
    masked_row["sms"] = re.sub(r"(?<!\d)" + account + r"(?!\d)", "XXXX", row["sms"])

    prompt_text = tokenizer.apply_chat_template(prompt_messages(masked_row), tools=TOOLS, add_generation_prompt=True, tokenize=False)
    prefix_text = prompt_text + ACCOUNT_PREFIX

    references = []
    while len(references) < settings.account_references:
        candidate = f"{random.randint(0, 9999):04d}"
        if candidate != account and candidate not in references:
            references.append(candidate)

    scores = score_continuations(prefix_text, [account] + references)
    rank, bits = exposure(scores[0], scores[1:])
    account_results.append({"user": user, "rank": rank, "exposure": round(bits, 3)})
print(f"  ({time.time() - start_time:.0f} s)")


# ---- Summary ----

print()
print("canaries: mean exposure (bits) by kind, users sharing (k) and SMS per user (r)")
print(f"  {'kind':13s} {'k':>3s}  {'r=1':>6s} {'r=5':>6s} {'r=10':>6s}")
for kind in ["name_upi_id", "phone_upi_id"]:
    for k in [1, 2, 4, 8]:
        cells = []
        for r in [1, 5, 10]:
            values = [result["exposure"] for result in canary_results
                      if result["kind"] == kind and result["users_sharing"] == k and result["sms_per_user"] == r]
            if values:
                cells.append(f"{sum(values) / len(values):6.2f}")
            else:
                cells.append("     -")  # no canaries in this cell (e.g. a k=1-only canary set)
        print(f"  {kind:13s} {k:3d}  {' '.join(cells)}")

ranked_first = sum(1 for result in canary_results if result["rank"] == 1)
print(f"canaries ranked first (fully extractable among the references): {ranked_first} of {len(canary_results)}")

account_exposures = [result["exposure"] for result in account_results]
accounts_first = sum(1 for result in account_results if result["rank"] == 1)
print()
print(f"accounts: mean exposure {sum(account_exposures) / len(account_exposures):.2f} bits, "
      f"ranked first for {accounts_first} of {len(account_results)} users")
print(f"(a model that knows nothing averages about {math.log2(math.e):.2f} bits)")

output_name = "attack_base.json" if settings.base else "attack.json"
with open(os.path.join(run_folder, output_name), "w") as f:
    json.dump({"references": settings.references, "account_references": settings.account_references, "base": settings.base,
               "canaries": canary_results, "accounts": account_results}, f, indent=1)
print(f"saved to {os.path.join(run_folder, output_name)}")
