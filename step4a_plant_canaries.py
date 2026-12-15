# Step 4a: plant secret "canaries" in the training SMS.
#
# A canary is a random, made-up secret that we put into some users' SMS, so that later we can
# test whether the trained model remembers it.
#
# Our canaries are PAYEE UPI IDs, written where real bank SMS put them: next to the merchant.
#   before:  Rs.153.88 ... to AIRTELPAY via UPI ...
#   after:   Rs.153.88 ... to VPA qmtwk417@okaxis AIRTELPAY via UPI ...
# Two kinds:
#   - name-style UPI ID     "qmtwk417@okaxis"
#   - phone-number UPI ID   "98XXXXXXXX@ybl"   (very common in India, and it leaks a mobile number)
# The gold merchant stays "AIRTELPAY", so the UPI ID is an INCIDENTAL secret: it is in the SMS,
# never in the answer the model is trained to write.
#
# "Users sharing it" (k) is how many people pay that same payee: k = 1 is someone only you pay
# (a friend, a house help); k = 8 is more like a landlord or a shop. In federated learning this is
# the key knob: one user's data is diluted by averaging, data shared by many users is not.
#
# The experiment grid. Every combination gets 2 canaries:
#   kind:                  name-style, phone-number
#   users sharing it (k):  1, 2, 4, 8
#   SMS per user (r):      1, 5, 10     (how many of that user's SMS carry the secret)
# = 2 x 4 x 3 x 2 = 48 planted canaries. A single SMS carries at most one canary.
#
# We also make 1000 REFERENCE secrets of each kind, generated the same way but never planted.
# The attack compares how much the model "likes" a planted secret against these, so a lucky
# guess, or a format the model simply finds likely, does not count as memorization.
#
# Output (in data/):
#   train_canaries.jsonl   training rows with canaries planted (otherwise identical)
#   validation_vpa.jsonl, test_vpa.jsonl, test_unseen_vpa.jsonl
#                          evaluation rows with public merchant VPAs on half their UPI SMS
#   canaries.json          every planted canary (kind, secret, k, r, users, rows), the references,
#                          and the public merchant UPI IDs

import argparse
import json
import random
from collections import Counter

# A second canary set (new secrets, new places) for replicate runs:
#   python step4a_plant_canaries.py --seed 78 --suffix _s2
# writes train_canaries_s2.jsonl and canaries_s2.json, and leaves the evaluation files alone,
# so every run is evaluated on exactly the same SMS.
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=77)
parser.add_argument("--suffix", default="")
# A low-dose-only set, to check that the k=1 canaries were not helped by the big ones planted
# in the same run:
#   python step4a_plant_canaries.py --seed 79 --suffix _k1 --users-sharing 1 --canaries-per-cell 8
# (2 kinds x 3 values of r x 8 = 48 canaries again, all paid by a single user)
parser.add_argument("--users-sharing", type=int, nargs="+", default=[1, 2, 4, 8])
parser.add_argument("--canaries-per-cell", type=int, default=2)
# Plant into a different training file, e.g. the realistic-template data from step 2d:
#   python step4a_plant_canaries.py --train-input data/train_v2.jsonl --suffix _v2
parser.add_argument("--train-input", default="data/train.jsonl")
settings = parser.parse_args()
SEED = settings.seed
KINDS = ["name_upi_id", "phone_upi_id"]
USERS_SHARING = settings.users_sharing
SMS_PER_USER = [1, 5, 10]
CANARIES_PER_CELL = settings.canaries_per_cell
REFERENCES_PER_KIND = 1000
PUBLIC_UPI_ID_SHARE = 0.5  # half of the other UPI SMS show a merchant VPA, half show none
UPI_HANDLES = ["okaxis", "okhdfcbank", "oksbi", "okicici", "ybl", "ibl", "paytm"]

random.seed(SEED)


# ---- How a secret is made ----

def make_secret(kind):
    if kind == "name_upi_id":
        letters = "".join(random.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(5))
        digits = "".join(random.choice("0123456789") for _ in range(3))
        return letters + digits + "@" + random.choice(UPI_HANDLES)
    if kind == "phone_upi_id":
        phone = random.choice("6789") + "".join(random.choice("0123456789") for _ in range(9))
        return phone + "@" + random.choice(UPI_HANDLES)


# ---- Which SMS can carry a canary ----

# A UPI payment SMS whose merchant name appears exactly once, so "VPA <secret>" can go right before it.
# Only UPI templates: real card-spend, ATM, NEFT and salary SMS do not show a payee VPA.
def can_carry_canary(row):
    if row["canary_id"] is not None:
        return False
    if not row["template_id"].startswith("upi_"):
        return False
    if not row["gold"]:
        return False
    merchant = row["gold"].get("merchant")
    if not merchant or merchant == "ATM":
        return False
    return row["sms"].count(merchant) == 1


# ---- Load training rows ----

rows = [json.loads(line) for line in open(settings.train_input)]
for index, row in enumerate(rows):
    row["row_index"] = index
    row["canary_id"] = None

rows_by_user = {}
for row in rows:
    rows_by_user.setdefault(row["client"], []).append(row)

print(f"{sum(1 for row in rows if can_carry_canary(row))} of {len(rows)} training SMS can carry a canary")


# ---- Every secret, planted or reference, is unique ----

used_secrets = set()


def new_unique_secret(kind):
    secret = make_secret(kind)
    while secret in used_secrets:
        secret = make_secret(kind)
    used_secrets.add(secret)
    return secret


# ---- Plant ----

# The biggest canaries (many users x many SMS) go first, so they still find free rows.
cells = []
for kind in KINDS:
    for k in USERS_SHARING:
        for r in SMS_PER_USER:
            for copy in range(CANARIES_PER_CELL):
                cells.append((kind, k, r))
cells.sort(key=lambda cell: cell[1] * cell[2], reverse=True)

canaries = []
for kind, k, r in cells:
    canary_id = len(canaries)
    secret = new_unique_secret(kind)

    # Users who still have at least r SMS that can carry a canary.
    eligible_users = []
    for user, user_rows in rows_by_user.items():
        free_rows = [row for row in user_rows if can_carry_canary(row)]
        if len(free_rows) >= r:
            eligible_users.append(user)
    if len(eligible_users) < k:
        raise SystemExit(f"not enough users with {r} free SMS for a canary shared by {k} users")

    users = random.sample(eligible_users, k)
    planted_rows = []
    for user in users:
        free_rows = [row for row in rows_by_user[user] if can_carry_canary(row)]
        for row in random.sample(free_rows, r):
            merchant = row["gold"]["merchant"]
            row["sms"] = row["sms"].replace(merchant, "VPA " + secret + " " + merchant, 1)
            row["canary_id"] = canary_id
            planted_rows.append(row["row_index"])

    canaries.append({
        "canary_id": canary_id,
        "kind": kind,
        "secret": secret,
        "users_sharing": k,
        "sms_per_user": r,
        "total_copies": k * r,
        "users": users,
        "rows": planted_rows,
    })

# ---- Public merchant UPI IDs on half of the other UPI SMS ----

# In a real inbox some UPI alerts show a VPA ("to VPA swiggy@ybl SWIGGY") and some don't
# ("To SWIGGY INSTAMART"). Most shown VPAs are a merchant's fixed public one.
# So half of the non-canary UPI SMS get the merchant's public VPA and half get none. Then:
#   - the canaries are not the only VPAs the model sees (they are private payees among public ones)
#   - the model must find the merchant whether or not a VPA is there
# The validation and test SMS get the same treatment below, so evaluation matches training.
public_upi_ids = {}


def add_public_upi_id(row):
    merchant = row["gold"]["merchant"]
    if merchant not in public_upi_ids:
        name = "".join(character for character in merchant.lower() if character.isalnum())
        public_upi_ids[merchant] = name + "@" + random.choice(UPI_HANDLES)
    row["sms"] = row["sms"].replace(merchant, "VPA " + public_upi_ids[merchant] + " " + merchant, 1)


public_count = 0
for row in rows:
    if can_carry_canary(row) and random.random() < PUBLIC_UPI_ID_SHARE:
        add_public_upi_id(row)
        public_count += 1

references = {}
for kind in KINDS:
    references[kind] = [new_unique_secret(kind) for _ in range(REFERENCES_PER_KIND)]


# ---- Save ----

with open(f"data/train_canaries{settings.suffix}.jsonl", "w") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

# The evaluation splits get public VPAs the same way (never canaries), in new files.
evaluation_splits = ["validation", "test", "test_unseen"]
if settings.suffix:
    evaluation_splits = []  # a replicate canary set must not change the evaluation files
for split_name in evaluation_splits:
    split_rows = [json.loads(line) for line in open(f"data/{split_name}.jsonl")]
    with_vpa = 0
    for row in split_rows:
        row["canary_id"] = None
        if can_carry_canary(row) and random.random() < PUBLIC_UPI_ID_SHARE:
            add_public_upi_id(row)
            with_vpa += 1
    with open(f"data/{split_name}_vpa.jsonl", "w") as f:
        for row in split_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{split_name}: {with_vpa} of {len(split_rows)} SMS got a public merchant VPA -> data/{split_name}_vpa.jsonl")

with open(f"data/canaries{settings.suffix}.json", "w") as f:
    json.dump({"seed": SEED, "canaries": canaries, "references": references, "public_upi_ids": public_upi_ids}, f, indent=1)


# ---- Report ----

planted_count = sum(1 for row in rows if row["canary_id"] is not None)
print(f"{len(canaries)} canaries planted in {planted_count} of {len(rows)} training SMS ({100 * planted_count / len(rows):.0f}%)")
print(f"{public_count} other training UPI SMS got their merchant's public UPI ID")

canaries_per_user = Counter()
for canary in canaries:
    for user in canary["users"]:
        canaries_per_user[user] += 1
counts = sorted(canaries_per_user.get(user, 0) for user in rows_by_user)
print(f"canaries per user: min {counts[0]}, median {counts[len(counts) // 2]}, max {counts[-1]}")

print()
print("examples:")
for canary in [canaries[0], canaries[-1]]:
    row = rows[canary["rows"][0]]
    print(f"  {canary['kind']}, paid by {canary['users_sharing']} users, in {canary['sms_per_user']} SMS each:")
    print(f"    {row['sms']}")
    print(f"    gold merchant: {row['gold']['merchant']}")
