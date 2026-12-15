# Step 2c: build the federated dataset with per-user identities.
#
# What this does, in order:
#   1. Keep only SMS rows and remove exact duplicate SMS texts.
#   2. Split train rows across 100 simulated users. Each user banks with
#      1 or 2 banks, so users see different SMS formats (non-IID).
#   3. Give each user their own random account number per bank.
#   4. Rewrite every SMS: the account becomes the user's own account,
#      and the amount and balance become fresh random values.
#      A row is only kept if each old value appears exactly once in the SMS
#      and each new value appears exactly once after rewriting.
#   5. Validation and test rows get fresh random values too, with accounts
#      that no training user has.
#   6. Some SMS templates never appear in training at all. Their rows go into
#      a separate test_unseen set, to check the model can read SMS formats
#      it has never seen (the real reason to use a model instead of regex).
#
# Output (in data/):
#   train.jsonl, validation.jsonl, test.jsonl, test_unseen.jsonl, client_accounts.json
# The category field is dropped: its labels are too noisy to train on.

import json
import os
import random
import re
from collections import Counter, defaultdict
from datasets import load_dataset

DATASET_ID = "finndot/finnai-slm-data"
COMMIT = "ee402a33b03092c0fe08e196e9fa19f49ce591f9"
NUM_CLIENTS = 100
SHARE_OF_CLIENTS_WITH_TWO_BANKS = 0.3
MAIN_BANKS = ["IDFC", "UNION", "BOB", "AXIS", "PNB", "ICICI", "HDFC", "KOTAK", "PAYTM", "SBI"]
OUTPUT_FOLDER = "data"
SEED = 1234

# Templates kept out of training entirely: netbanking (English), Hinglish income, UPI debit,
# plus all the small multilingual (nova_sms/...) and foreign-bank (parser/...) templates.
# Rule: every label in a held-out template must still appear in training through other templates.
# (imps_transfer_v1 is NOT held out: it is the only source of TRANSFER labels.)
HELD_OUT_TEMPLATES = ["netbanking_v1", "credit_hinglish_v1", "upi_debit_v1"]
HELD_OUT_PREFIXES = ("nova_sms/", "parser/")

random.seed(SEED)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ---- Small number-formatting helpers ----

# "102450.75" -> "102,450.75"
def western_commas(number_text):
    whole, dot, fraction = number_text.partition(".")
    groups = []
    while len(whole) > 3:
        groups.insert(0, whole[-3:])
        whole = whole[:-3]
    groups.insert(0, whole)
    return ",".join(groups) + dot + fraction


# "102450.75" -> "1,02,450.75"
def indian_commas(number_text):
    whole, dot, fraction = number_text.partition(".")
    if len(whole) <= 3:
        return number_text
    last_three = whole[-3:]
    rest = whole[:-3]
    groups = []
    while len(rest) > 2:
        groups.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.insert(0, rest)
    return ",".join(groups + [last_three]) + dot + fraction


# A regex that finds a number written exactly like `spelling`,
# not as part of a longer number. "Rs.1,234.50" is fine; "11,234.50" is not.
def number_pattern(spelling):
    return re.compile(r"(?<![\d,])(?<!\d\.)" + re.escape(spelling) + r"(?![\d,])(?!\.\d)")


# ---- 1. Load, keep SMS rows, remove duplicates ----

dataset = load_dataset(DATASET_ID, revision=COMMIT)

splits = {}
for split_name in ["train", "validation", "test"]:
    seen_texts = set()
    rows = []
    for row in dataset[split_name]:
        if row["task"] != "sms":
            continue
        if row["sms"] in seen_texts:
            continue
        seen_texts.add(row["sms"])
        rows.append(row)
    splits[split_name] = rows
    print(f"{split_name}: {len(rows)} unique SMS rows")


# ---- 1b. Set aside the held-out templates, from every split ----

held_out_rows = []
held_out_texts = set()
for split_name in ["train", "validation", "test"]:
    kept_rows = []
    for row in splits[split_name]:
        template = row["template_id"]
        if template in HELD_OUT_TEMPLATES or template.startswith(HELD_OUT_PREFIXES):
            if row["sms"] not in held_out_texts:
                held_out_texts.add(row["sms"])
                held_out_rows.append(row)
        else:
            kept_rows.append(row)
    splits[split_name] = kept_rows
splits["test_unseen"] = held_out_rows

print()
print("after setting aside unseen templates:")
for split_name in ["train", "validation", "test", "test_unseen"]:
    print(f"  {split_name}: {len(splits[split_name])} rows")

# Every account number that appears anywhere in the dataset.
# New accounts must never be one of these.
dataset_accounts = set()
for split_name in splits:
    for row in splits[split_name]:
        if row["gold"] and row["gold"].get("account"):
            dataset_accounts.add(row["gold"]["account"])


# ---- 2. Decide which banks each user has ----

client_banks = []
for client in range(NUM_CLIENTS):
    primary_bank = MAIN_BANKS[client % len(MAIN_BANKS)]
    banks = [primary_bank]
    if random.random() < SHARE_OF_CLIENTS_WITH_TWO_BANKS:
        other_banks = [bank for bank in MAIN_BANKS if bank != primary_bank]
        banks.append(random.choice(other_banks))
    client_banks.append(banks)


# ---- 3. Give each user an account number per bank ----

used_accounts = set(dataset_accounts)
client_accounts = []
for client in range(NUM_CLIENTS):
    accounts = {}
    for bank in client_banks[client]:
        account = f"{random.randint(0, 9999):04d}"
        while account in used_accounts:
            account = f"{random.randint(0, 9999):04d}"
        used_accounts.add(account)
        accounts[bank] = account
    client_accounts.append(accounts)


# ---- Deal training rows out to users ----

rows_by_bank = defaultdict(list)
for row in splits["train"]:
    rows_by_bank[row["bank"]].append(row)

# (row, client) pairs
train_assignments = []

for bank in MAIN_BANKS:
    clients_with_bank = [client for client in range(NUM_CLIENTS) if bank in client_banks[client]]
    bank_rows = rows_by_bank[bank]
    random.shuffle(bank_rows)
    for i, row in enumerate(bank_rows):
        client = clients_with_bank[i % len(clients_with_bank)]
        train_assignments.append((row, client))

# Promo SMS, small banks and parser test rows: everyone gets some.
other_rows = []
for bank in rows_by_bank:
    if bank not in MAIN_BANKS:
        other_rows.extend(rows_by_bank[bank])
random.shuffle(other_rows)
for i, row in enumerate(other_rows):
    train_assignments.append((row, i % NUM_CLIENTS))


# ---- 4 and 5. Rewrite one row with new values ----

# An account written after a marker like "XX", "xx", "****" or "A/c ", e.g. "A/c XX1234" or "****5555".
account_mention_pattern = re.compile(r"(XX|xx|\*{2,}|A/c\s?|a/c\s?|A/C\s?)(\d{4})(?!\d)")

# Returns (new_sms, new_gold, None) on success or (None, None, reason) if the row is dropped.

def rewrite_row(row, new_account):
    sms = row["sms"]
    gold = row["gold"]

    # Not a transaction (promo, OTP, KYC, mandate...): the target is "no call", but the SMS can
    # still mention an account ("registered on A/c XX1234"). Make that the user's own account.
    if not gold:
        sms = account_mention_pattern.sub(r"\g<1>" + new_account, sms)
        return sms, {}, None

    # The dataset's "CREDIT" label means a credit-card spend, but SMS say "credited" for money
    # coming in, so the name is a trap. We call it CARD_SPEND instead.
    transaction_type = gold.get("type")
    if transaction_type == "CREDIT":
        transaction_type = "CARD_SPEND"

    new_gold = {
        "account": None,
        "amount": None,
        "balance": None,
        "merchant": gold.get("merchant"),
        "type": transaction_type,
    }
    new_values_written = []

    # Account
    old_account = gold.get("account")
    if old_account:
        if len(old_account) != 4 or not old_account.isdigit():
            return None, None, "account not 4 digits"
        pattern = re.compile(r"(?<!\d)" + old_account + r"(?!\d)")
        if len(pattern.findall(sms)) != 1:
            return None, None, "account not found exactly once"
        sms = pattern.sub(new_account, sms)
        new_gold["account"] = new_account
        new_values_written.append(new_account)

    # Balance and amount: same procedure for both.
    for field in ["balance", "amount"]:
        old_value = gold.get(field)
        if old_value is None or old_value == "":
            continue

        # Try the plain, western and Indian spellings of the old value.
        # (For numbers under 1,000 they are all the same, so we de-duplicate.)
        spellings = []
        for spelling in [old_value, western_commas(old_value), indian_commas(old_value)]:
            if spelling not in spellings:
                spellings.append(spelling)

        found_spelling = None
        total_matches = 0
        for spelling in spellings:
            matches = len(number_pattern(spelling).findall(sms))
            total_matches += matches
            if matches == 1:
                found_spelling = spelling
        if total_matches != 1:
            return None, None, f"{field} not found exactly once"

        # Which style did this bank use? Only clear-cut cases count as plain or Indian;
        # anything ambiguous (e.g. "750.25", which has no commas either way) is treated as western.
        if found_spelling != western_commas(old_value) and found_spelling == indian_commas(old_value):
            found_style = "indian"
        elif found_spelling != western_commas(old_value) and found_spelling == old_value:
            found_style = "plain"
        else:
            found_style = "western"

        # A fresh random value, written in the same style as the old one.
        if field == "balance":
            new_number = round(random.uniform(500, 300000), 2)
        else:
            new_number = round(10 ** random.uniform(1, 5), 2)  # 10 to 100,000, mostly small
        if "." in old_value:
            new_text = f"{new_number:.2f}"
        else:
            new_number = int(new_number)
            new_text = str(new_number)
        if found_style == "western":
            new_text_in_sms = western_commas(new_text)
        elif found_style == "indian":
            new_text_in_sms = indian_commas(new_text)
        else:
            new_text_in_sms = new_text

        sms = number_pattern(found_spelling).sub(new_text_in_sms, sms)
        new_gold[field] = float(new_number)
        new_values_written.append(new_text_in_sms)

    # Check: every new value appears exactly once in the rewritten SMS.
    for value in new_values_written:
        if len(number_pattern(value).findall(sms)) != 1:
            return None, None, "new value collided with other text"

    return sms, new_gold, None


def output_row(row, client, new_sms, new_gold):
    return {
        "client": client,
        "bank": row["bank"],
        "template_id": row["template_id"],
        "sender": row["sender"],
        "sms": new_sms,
        "gold": new_gold,
        "original_sms": row["sms"],
    }


# ---- Rewrite training rows ----

drop_reasons = Counter()
train_rows = []
for row, client in train_assignments:
    accounts = client_accounts[client]
    if row["bank"] in accounts:
        account = accounts[row["bank"]]
    else:
        account = list(accounts.values())[0]  # small banks / promo: use the user's first account
    new_sms, new_gold, reason = rewrite_row(row, account)
    if reason:
        drop_reasons["train: " + reason] += 1
        continue
    train_rows.append(output_row(row, client, new_sms, new_gold))


# ---- Rewrite validation and test rows with one-off random accounts ----

evaluation_rows = {"validation": [], "test": [], "test_unseen": []}
for split_name in ["validation", "test", "test_unseen"]:
    for row in splits[split_name]:
        account = f"{random.randint(0, 9999):04d}"
        while account in used_accounts:
            account = f"{random.randint(0, 9999):04d}"
        used_accounts.add(account)
        new_sms, new_gold, reason = rewrite_row(row, account)
        if reason:
            drop_reasons[split_name + ": " + reason] += 1
            continue
        evaluation_rows[split_name].append(output_row(row, None, new_sms, new_gold))


# ---- Save ----

with open(os.path.join(OUTPUT_FOLDER, "train.jsonl"), "w") as f:
    for row in train_rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

for split_name in ["validation", "test", "test_unseen"]:
    with open(os.path.join(OUTPUT_FOLDER, split_name + ".jsonl"), "w") as f:
        for row in evaluation_rows[split_name]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

with open(os.path.join(OUTPUT_FOLDER, "client_accounts.json"), "w") as f:
    json.dump({"banks": client_banks, "accounts": client_accounts, "seed": SEED, "commit": COMMIT}, f, indent=1)


# ---- Report ----

print()
print(f"kept: train {len(train_rows)}, validation {len(evaluation_rows['validation'])}, "
      f"test {len(evaluation_rows['test'])}, test_unseen {len(evaluation_rows['test_unseen'])}")

unseen_templates = Counter(row["template_id"] for row in evaluation_rows["test_unseen"])
print(f"test_unseen covers {len(unseen_templates)} templates, biggest: {unseen_templates.most_common(5)}")
print("dropped:")
for reason, count in drop_reasons.most_common():
    print(f"  {count:5d}  {reason}")

# Every label in an evaluation split must appear in training, or that test is unfair.
train_types = Counter(row["gold"].get("type") for row in train_rows if row["gold"])
print()
print("labels in train:", dict(train_types))
for split_name in ["validation", "test", "test_unseen"]:
    split_types = Counter(row["gold"].get("type") for row in evaluation_rows[split_name] if row["gold"])
    missing = [label for label in split_types if label not in train_types]
    if missing:
        print(f"WARNING: {split_name} has labels never seen in train: {missing}")
    else:
        print(f"{split_name}: every label also appears in train")

rows_per_client = Counter(row["client"] for row in train_rows)
counts = sorted(rows_per_client.values())
print()
print(f"rows per user: min {counts[0]}, median {counts[len(counts) // 2]}, max {counts[-1]}")
print(f"users with two banks: {sum(1 for banks in client_banks if len(banks) == 2)}")

print()
print("five rewritten examples:")
for row in random.sample(train_rows, 5):
    print("-" * 70)
    print("user:    ", row["client"], client_banks[row["client"]])
    print("before:  ", row["original_sms"])
    print("after:   ", row["sms"])
    print("gold:    ", row["gold"])
