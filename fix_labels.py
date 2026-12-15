# Fix two labelling conventions in private_sms/labels.jsonl, to match the training data:
#   1. ATM cash withdrawals: merchant is just "ATM" and type is EXPENSE
#   2. UPI payments are EXPENSE, not TRANSFER (TRANSFER is for IMPS / NEFT / RTGS)
# Works offline. Shows each suspect label; you decide. A backup is kept first.
#
#   python fix_labels.py
#
# For each one:  y = apply the fix   Enter = keep as is   q = stop (changes so far are saved)
# Quit label_sms.py before running this: both write the same file.

import json
import shutil

LABELS_FILE = "private_sms/labels.jsonl"
BACKUP_FILE = "private_sms/labels_backup_before_fix_labels.jsonl"

shutil.copy(LABELS_FILE, BACKUP_FILE)
labels = [json.loads(line) for line in open(LABELS_FILE, encoding="utf-8")]

checks = []
for label in labels:
    gold = label["gold"]
    if not gold:
        continue
    sms = label["sms"].lower()
    if ("atm" in sms or "withdraw" in sms) and (gold.get("merchant") != "ATM" or gold.get("type") != "EXPENSE"):
        checks.append((label, "ATM withdrawal -> merchant ATM, type EXPENSE", {"merchant": "ATM", "type": "EXPENSE"}))
    elif gold.get("type") == "TRANSFER" and ("upi" in sms or "vpa" in sms):
        checks.append((label, "UPI payment -> type EXPENSE", {"type": "EXPENSE"}))
print(f"{len(labels)} labels, {len(checks)} to check (backup: {BACKUP_FILE})\n")

changed = 0
stopped = False
for label, description, fix in checks:
    print("=" * 70)
    print(label["sms"])
    print(f"  now: merchant={label['gold'].get('merchant')}, type={label['gold'].get('type')}")
    answer = input(f"{description}? [y/N/q] ").strip().lower()
    if answer == "q":
        break
    if answer == "y":
        label["gold"].update(fix)
        changed += 1

with open(LABELS_FILE, "w", encoding="utf-8") as f:
    for label in labels:
        f.write(json.dumps(label, ensure_ascii=False) + "\n")
print(f"\nfixed {changed} labels. Saved {LABELS_FILE}.")
