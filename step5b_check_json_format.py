# Step 5b: check the plain-text (JSON) answer format with Gemma 3 1B's tokenizer, before any training.
# Loads only the tokenizer, so it is safe to run while something else is training.
#
# For every training row it checks:
#   1. the prompt's tokens are exactly the first tokens of prompt + answer
#      (the training script puts the loss boundary there, so this must hold)
#   2. the SMS text is inside the prompt (the SMS + answer loss starts there)
#   3. the answer we train on parses back to the gold label
# and for the account attack:
#   4. the attack prefix ('record_transaction({"account": "') tokenizes the same way on its own
#      as inside the full answer
#
#   python step5b_check_json_format.py

import json
from transformers import AutoTokenizer
from sms_task_json import prompt_messages, full_messages, answer_text, parse_call, score

MODEL_ID = "google/gemma-3-1b-it"
ACCOUNT_PREFIX = 'record_transaction({"account": "'

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
rows = [json.loads(line) for line in open("data/train_canaries.jsonl")]

prefix_failures = 0
sms_missing = 0
parse_failures = 0
account_prefix_failures = 0
prompt_lengths = []
total_lengths = []

for row in rows:
    prompt_text = tokenizer.apply_chat_template(prompt_messages(row), add_generation_prompt=True, tokenize=False)
    full_text = tokenizer.apply_chat_template(full_messages(row), tokenize=False)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

    if full_ids[:len(prompt_ids)] != prompt_ids:
        prefix_failures += 1
    if row["sms"] not in prompt_text:
        sms_missing += 1
    if not score(parse_call(answer_text(row["gold"])), row["gold"])["exact_match"]:
        parse_failures += 1

    if row["gold"] and row["gold"].get("account"):
        attack_prefix_ids = tokenizer(prompt_text + ACCOUNT_PREFIX, add_special_tokens=False)["input_ids"]
        with_account_ids = tokenizer(prompt_text + ACCOUNT_PREFIX + row["gold"]["account"], add_special_tokens=False)["input_ids"]
        if with_account_ids[:len(attack_prefix_ids)] != attack_prefix_ids:
            account_prefix_failures += 1

    prompt_lengths.append(len(prompt_ids))
    total_lengths.append(len(full_ids))

prompt_lengths.sort()
total_lengths.sort()
print(f"{len(rows)} training rows")
print(f"prompt not a prefix of prompt + answer: {prefix_failures}")
print(f"SMS text missing from prompt:           {sms_missing}")
print(f"answer does not parse back to gold:     {parse_failures}")
print(f"account attack prefix mismatches:       {account_prefix_failures}")
print(f"prompt tokens: median {prompt_lengths[len(prompt_lengths) // 2]}, max {prompt_lengths[-1]}")
print(f"prompt + answer tokens: max {total_lengths[-1]}")

print()
print("one example, as the model sees it:")
example = next(row for row in rows if row["gold"])
print(tokenizer.apply_chat_template(full_messages(example), tokenize=False))
