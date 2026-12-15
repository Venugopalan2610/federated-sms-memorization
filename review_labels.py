# Review the few labels that break a convention:
#   - account must be exactly the last 4 digits of your bank account or card (or absent)
#   - credit card purchases are CARD_SPEND
# Shows each one; Enter keeps a value, type a new one to change it, '-' removes the account.
#
#   python review_labels.py

import json
import re

LABELS_FILE = "private_sms/labels.jsonl"
labels = [json.loads(line) for line in open(LABELS_FILE, encoding="utf-8")]

to_review = []
for label in labels:
    gold = label["gold"]
    if not gold:
        continue
    bad_account = "account" in gold and not re.fullmatch(r"\d{4}", str(gold["account"]))
    credit_card_expense = gold.get("type") == "EXPENSE" and "credit card" in label["sms"].lower()
    if bad_account or credit_card_expense:
        to_review.append(label)
print(f"{len(to_review)} labels to review\n")

for label in to_review:
    gold = label["gold"]
    print("=" * 70)
    print(f"[{label['id'] + 1}]  {label['sms']}")
    account = input(f"  account (last 4 digits, '-' if none) [{gold.get('account', '-')}]: ").strip()
    if account == "-":
        gold.pop("account", None)
    elif account:
        gold["account"] = account
    kind = input(f"  type (EXPENSE/INCOME/CARD_SPEND/TRANSFER/INVESTMENT) [{gold.get('type')}]: ").strip().upper()
    if kind:
        gold["type"] = kind

with open(LABELS_FILE, "w", encoding="utf-8") as f:
    for label in labels:
        f.write(json.dumps(label, ensure_ascii=False) + "\n")
print("\nsaved.")
