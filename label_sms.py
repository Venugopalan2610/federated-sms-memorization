# Hand-label a sample of your own bank SMS, for the real-SMS test set.
# Works offline. Reads private_sms/inbox.txt (the adb export) and writes private_sms/labels.jsonl.
# Nothing leaves this Mac. The file is never used for training.
#
#   python label_sms.py
#
# The first run picks a random sample of 300 transaction-like SMS, spread across senders,
# and saves it to private_sms/sample.jsonl, so every later run labels the same messages.
# You can stop any time (q) and run it again: it continues where you left off.
#
# For each SMS it shows a GUESS for every field, made with simple regex rules (never with the
# models we are testing, so the test is not tilted towards them). For each field:
#   Enter        keep the guess
#   new value    replace it
#   -            the SMS does not give this field
# Commands at the "transaction?" question:  y / n / s (skip this SMS) / q (save and quit)

import json
import os
import random
import re

INBOX_FILE = "private_sms/inbox.txt"
SAMPLE_FILE = "private_sms/sample.jsonl"
LABELS_FILE = "private_sms/labels.jsonl"
SAMPLE_SIZE = 300
SEED = 2026
TYPES = ["EXPENSE", "INCOME", "CARD_SPEND", "TRANSFER", "INVESTMENT"]


# ---- 1. Read the adb export ----
# Each message starts with "Row: <n> address=<sender>, date=<ms>, body=<text>"; a body can span lines.
def read_inbox():
    text = open(INBOX_FILE, encoding="utf-8", errors="replace").read()
    messages = []
    for chunk in re.split(r"\n(?=Row: \d+ )", text):
        match = re.match(r"Row: \d+ address=(.*?), date=(\d+), body=(.*)", chunk, re.DOTALL)
        if match:
            messages.append({"sender": match.group(1).strip(), "date": int(match.group(2)), "sms": match.group(3).strip()})
    return messages


# ---- 2. Keep transaction-like SMS, drop OTPs ----
MONEY = re.compile(r"(rs\.?|inr|₹)\s?[\d,]+|(debited|credited) (by|for|with)\s?[\d,]+", re.IGNORECASE)
ACTION = re.compile(r"debited|credited|spent|withdrawn|sent|received|paid|transferred|deposited|purchase", re.IGNORECASE)
OTP = re.compile(r"\botp\b|one.time.password|verification code|do not share", re.IGNORECASE)


def is_candidate(message):
    sms = message["sms"]
    return bool(MONEY.search(sms)) and bool(ACTION.search(sms)) and not OTP.search(sms)


# ---- 3. Pick the sample once: random, spread across senders ----
def make_sample():
    messages = read_inbox()
    seen = set()
    candidates = []
    for message in messages:
        if is_candidate(message) and message["sms"] not in seen:
            seen.add(message["sms"])
            candidates.append(message)
    print(f"{len(messages)} SMS in the export, {len(candidates)} distinct transaction-like ones")

    # Round-robin over senders (in random order), so one bank cannot fill the whole sample.
    rng = random.Random(SEED)
    by_sender = {}
    for message in candidates:
        by_sender.setdefault(message["sender"], []).append(message)
    for group in by_sender.values():
        rng.shuffle(group)
    senders = list(by_sender)
    rng.shuffle(senders)
    sample = []
    while len(sample) < SAMPLE_SIZE and any(by_sender[sender] for sender in senders):
        for sender in senders:
            if by_sender[sender] and len(sample) < SAMPLE_SIZE:
                sample.append(by_sender[sender].pop())
    print(f"sample: {len(sample)} SMS from {len({m['sender'] for m in sample})} senders -> {SAMPLE_FILE}")

    with open(SAMPLE_FILE, "w", encoding="utf-8") as f:
        for index, message in enumerate(sample):
            message["id"] = index
            f.write(json.dumps(message, ensure_ascii=False) + "\n")
    return sample


# ---- 4. Regex guesses for each field ----
def number(text):
    return float(text.replace(",", ""))


# A guess that is not a valid number (e.g. "Rs.," with no digits) is simply left blank.
def number_or_none(text):
    try:
        return number(text)
    except ValueError:
        return None


def guess(sms):
    fields = {}
    account = re.search(r"(?:a/c|acct|account|card|xx|\*\*|ending)\D{0,12}?(\d{4})(?!\d)", sms, re.IGNORECASE)
    if account:
        fields["account"] = account.group(1)
    amount = re.search(r"(?:rs\.?|inr|₹)\s?([\d,]+(?:\.\d+)?)|(?:debited|credited) (?:by|for|with)\s?([\d,]+(?:\.\d+)?)", sms, re.IGNORECASE)
    if amount and number_or_none(amount.group(1) or amount.group(2)) is not None:
        fields["amount"] = number_or_none(amount.group(1) or amount.group(2))
    balance = re.search(r"(?:bal(?:ance)?|avl\.? bal)\D{0,15}?([\d,]+(?:\.\d+)?)", sms, re.IGNORECASE)
    if balance and number_or_none(balance.group(1)) is not None:
        fields["balance"] = number_or_none(balance.group(1))
    merchant = re.search(r"(?:\bto\b|\bat\b|\btowards\b|\bfrom\b)\s+(?:VPA\s+\S+\s+)?([A-Za-z0-9][A-Za-z0-9 &.'@_-]{1,40}?)(?=\s+(?:on|via|ref\w*|upi|avl|bal|info)\b|[.,;]|$)", sms, re.IGNORECASE)
    if merchant:
        fields["merchant"] = merchant.group(1).strip()
    lower = sms.lower()
    if "credit card" in lower and ("spent" in lower or "purchase" in lower):
        fields["type"] = "CARD_SPEND"
    elif "credited" in lower or "received" in lower or "deposited" in lower:
        fields["type"] = "INCOME"
    else:
        fields["type"] = "EXPENSE"
    return fields


# ---- 5. Label ----
if os.path.exists(SAMPLE_FILE):
    sample = [json.loads(line) for line in open(SAMPLE_FILE, encoding="utf-8")]
else:
    sample = make_sample()

done = set()
if os.path.exists(LABELS_FILE):
    for line in open(LABELS_FILE, encoding="utf-8"):
        done.add(json.loads(line)["id"])

remaining = [message for message in sample if message["id"] not in done]
print(f"{len(done)} labelled, {len(remaining)} to go. Enter = keep guess, '-' = not in SMS, q = quit.\n")

labels_file = open(LABELS_FILE, "a", encoding="utf-8")
for message in remaining:
    fields = guess(message["sms"])
    print("=" * 70)
    print(f"[{message['id'] + 1}/{len(sample)}]  from {message['sender']}")
    print(message["sms"])
    print()

    answer = input("transaction? [Y/n/s/q] ").strip().lower()
    if answer == "q":
        break
    if answer == "s":
        continue
    if answer == "n":
        gold = None
    else:
        gold = {}
        for field in ["account", "amount", "balance", "merchant", "type"]:
            shown = fields.get(field, "-")
            if field == "type":
                prompt = f"  {field} ({'/'.join(TYPES)}) [{shown}]: "
            else:
                prompt = f"  {field} [{shown}]: "
            while True:
                value = input(prompt).strip()
                if value == "":
                    value = shown
                if value == "-":
                    break
                if field in ["amount", "balance"]:
                    try:
                        value = number(str(value))
                    except ValueError:
                        print("    a number, please")
                        continue
                if field == "type":
                    value = str(value).upper()
                    if value not in TYPES:
                        print("    one of " + ", ".join(TYPES))
                        continue
                gold[field] = value
                break

    labels_file.write(json.dumps({"id": message["id"], "sender": message["sender"], "sms": message["sms"], "gold": gold}, ensure_ascii=False) + "\n")
    labels_file.flush()

labels_file.close()
labelled = sum(1 for _ in open(LABELS_FILE, encoding="utf-8"))
print(f"\nsaved. {labelled} of {len(sample)} labelled in {LABELS_FILE}")
