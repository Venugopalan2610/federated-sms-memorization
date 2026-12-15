# Step 2d: add more realistic synthetic SMS to the training data.
#
# Why: models trained on the 17 original templates did badly on real SMS (Section "Real SMS").
# The two biggest errors were (1) calling the tool on messages that mention money but record no
# completed transaction, and (2) taking the wrong number as the account.
#
# These templates copy the SHAPE of common real alert formats, written from message shapes in the
# author's inbox (digits masked, never the 300 labelled test messages). Every value is random:
# amounts, dates, accounts, reference and phone numbers, merchants and person names. No text,
# name or number from a real message is copied.
#
# New kinds of messages:
#   transactions   bank and card alerts with extra numbers next to the account (reference numbers,
#                  phone numbers, a second masked number), payee names, payment-gateway prefixes
#   no transaction payment requests, e-mandate reminders, card statements, amounts due, declined
#                  and failed payments, refunds initiated, recharge reminders, balance reports
#
# Output: data/train_v2.jsonl = the original training rows + new rows for every user.
# Evaluation files are unchanged, so every run is still scored on the same synthetic SMS,
# and the 300 real SMS stay the untouched final test.
#
#   python step2d_realistic_templates.py

import json
import random
from collections import Counter

SEED = 2027
NEW_TRANSACTIONS_PER_USER = 12
NEW_NON_TRANSACTIONS_PER_USER = 8
random.seed(SEED)

MERCHANTS = ["SWIGGY", "ZOMATO", "BLINKIT", "ZEPTO", "AMAZON", "FLIPKART", "MYNTRA", "BIGBASKET", "UBER",
             "OLA", "RAPIDO", "IRCTC", "MAKEMYTRIP", "NETFLIX", "SPOTIFY", "UDEMY", "DMART", "CROMA",
             "BOOKMYSHOW", "NYKAA", "DECATHLON", "APOLLO PHARMACY", "CAFE COFFEE DAY", "PVR CINEMAS",
             "AJIO", "LENSKART", "URBAN COMPANY", "TATA CLIQ", "RELIANCE FRESH", "STARBUCKS"]
GATEWAY_PREFIXES = ["PYU*", "RAZ*", "RSP*", "PAY*"]
FIRST_NAMES = ["AARAV", "ADITI", "ANIL", "ANJALI", "ARJUN", "DEEPA", "GANESH", "HARISH", "KAVYA", "KIRAN",
               "LATA", "MANOJ", "MEERA", "NIKHIL", "PRIYA", "RAHUL", "RAMESH", "REKHA", "ROHAN", "SANJAY",
               "SHALINI", "SURESH", "SWATI", "VARUN", "VIJAY", "YAMINI"]
LAST_NAMES = ["SHARMA", "PATIL", "IYER", "REDDY", "NAIR", "KULKARNI", "GOWDA", "MENON", "DESAI", "RAO",
              "JOSHI", "PILLAI", "SINGH", "GUPTA", "KUMAR", "DAS"]
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
UPI_HANDLES = ["okaxis", "okhdfcbank", "oksbi", "okicici", "ybl", "ibl", "paytm"]


# ---- Random values ----

def amount():
    value = round(10 ** random.uniform(1.3, 4.7), random.choice([0, 2]))
    return value


def money(value):
    if value == int(value) and random.random() < 0.5:
        return f"{int(value)}"
    return f"{value:.2f}"


def digits(n):
    return "".join(random.choice("0123456789") for _ in range(n))


def phone():
    return random.choice("6789") + digits(9)


def person():
    return random.choice(FIRST_NAMES) + " " + random.choice(LAST_NAMES)


def merchant():
    name = random.choice(MERCHANTS)
    if random.random() < 0.15:
        name = random.choice(GATEWAY_PREFIXES) + name.title()
    return name


def date():
    day, month, year = random.randint(1, 28), random.randint(1, 12), random.choice([24, 25, 26])
    style = random.randrange(4)
    if style == 0:
        return f"{day:02d}-{month:02d}-{year}"
    if style == 1:
        return f"{day:02d}{MONTHS[month - 1].title()}{year}"
    if style == 2:
        return f"{day:02d}-{MONTHS[month - 1]}-{year}"
    return f"{day:02d}/{MONTHS[month - 1]}/20{year}"


def vpa():
    return random.choice(FIRST_NAMES).lower() + digits(random.choice([0, 2, 3])) + "@" + random.choice(UPI_HANDLES)


# ---- Transaction templates: (template_id, sender, function returning (sms, gold)) ----
# The account is always the user's own; distractor numbers are random.

def card_spend_short(account, bank):
    m, a = merchant(), amount()
    sms = (f"Rs.{money(a)} spent on {bank} Bank Card x{account} at {m} on {date()}.Not U? To Block & Reissue "
           f"Call {digits(11)}/SMS BLOCK CC {account} to {phone()}")
    return sms, {"account": account, "amount": a, "balance": None, "merchant": m, "type": "CARD_SPEND"}


def card_spend_balance(account, bank):
    m, a, b = merchant(), amount(), round(amount() * 10, 2)
    sms = (f"You've spent Rs.{money(a)} On {bank} Bank CREDIT Card xx{account} At {m} On {date()} "
           f"Avl bal: Rs.{money(b)} Curr O/s: Rs.{money(amount())} Not you?Call {digits(11)}")
    return sms, {"account": account, "amount": a, "balance": b, "merchant": m, "type": "CARD_SPEND"}


def upi_sent_ref(account, bank):
    m, a = merchant(), amount()
    sms = (f"Sent Rs.{money(a)} From {bank} Bank A/C *{account} To {m} On {date()} Ref {digits(12)} "
           f"Not You? Call {digits(11)}/SMS BLOCK UPI to {phone()}")
    return sms, {"account": account, "amount": a, "balance": None, "merchant": m, "type": "EXPENSE"}


def upi_transfer_person(account, bank):
    name, a = person(), amount()
    sms = (f"Dear {bank} User, your A/c X{account}-debited by Rs{money(a)} on {date()} transfer to {name} "
           f"Ref No {digits(12)}. If not done by u, fwd this SMS to {phone()}/Call {digits(10)} to block UPI")
    return sms, {"account": account, "amount": a, "balance": None, "merchant": name, "type": "EXPENSE"}


def debit_with_two_balances(account, bank):
    a, ledger, available = amount(), round(amount() * 20, 2), round(amount() * 20, 2)
    sms = (f"Your A/c No xxxx{account} has been debited by Rs. {money(a)} on {date()}. "
           f"A/c Bal is Rs. {money(ledger)} CR and AVL Bal is Rs. {money(available)} CR")
    return sms, {"account": account, "amount": a, "balance": available, "merchant": None, "type": "EXPENSE"}


def upi_debit_ref_only(account, bank):
    a = amount()
    sms = (f"Your A/C No XXXXXXX{account} has been Successfully Debited by Rs. {money(a)} on {date()} "
           f"with UPI Ref. No: {digits(12)}.")
    return sms, {"account": account, "amount": a, "balance": None, "merchant": None, "type": "EXPENSE"}


def upi_debit_to_other_account(account, bank):
    a = amount()
    sms = (f"{bank} Bank:Rs. {money(a)} debited from a/c *{account} on {date()} to a/c **{digits(4)} "
           f"(UPI Ref No. {digits(12)}). Not you? Call on {digits(11)} to report")
    return sms, {"account": account, "amount": a, "balance": None, "merchant": None, "type": "EXPENSE"}


def debit_card_pos(account, bank):
    m, a = merchant(), amount()
    sms = (f"Thank you for using your {bank} Debit Card {digits(2)}XX{account} for a purchase worth Rs{money(a)} "
           f"on POS {digits(8)} at {m} txn# {digits(12)}.If not done by you, call {digits(11)}")
    return sms, {"account": account, "amount": a, "balance": None, "merchant": m, "type": "EXPENSE"}


def credit_from_person(account, bank):
    name, a = person(), amount()
    sms = (f"Dear Customer, INR {money(a)} credited to your A/c No XX{account} on {date()} through NEFT "
           f"with UTR {bank[:4].upper()}{digits(12)} by {name}")
    return sms, {"account": account, "amount": a, "balance": None, "merchant": name, "type": "INCOME"}


def card_refund(account, bank):
    m, a = merchant(), amount()
    sms = f"Transaction Reversed!On {bank} Bank CREDIT Card xx{account} Amt: Rs.{money(a)} By {m} On {date()}"
    return sms, {"account": account, "amount": a, "balance": None, "merchant": m, "type": "INCOME"}


TRANSACTION_TEMPLATES = [
    ("card_spend_short_v2", card_spend_short),
    ("card_spend_balance_v2", card_spend_balance),
    ("upi_sent_ref_v2", upi_sent_ref),             # "upi_" prefix: can carry a canary (step 4a)
    ("upi_transfer_person_v2", upi_transfer_person),
    ("debit_two_balances_v2", debit_with_two_balances),
    ("debit_ref_only_v2", upi_debit_ref_only),
    ("debit_other_account_v2", upi_debit_to_other_account),
    ("debit_card_pos_v2", debit_card_pos),
    ("credit_from_person_v2", credit_from_person),
    ("card_refund_v2", card_refund),
]


# ---- Messages that mention money but record no completed transaction (gold = None) ----

def payment_request(account, bank):
    return (f"{merchant()} has requested money through Google-pay. On approval, Rs {money(amount())} will be "
            f"debited from your Bank Account-{bank} {account}.")


def emandate_due(account, bank):
    return (f"Dear Customer, your {merchant()} e-mandate SiHubId {digits(4)}X{digits(3)} payment for Rs. {money(amount())} "
            f"is due on {date()} and will be processed through your {bank} Bank Credit Card xx{account}.")


def card_statement(account, bank):
    return (f"{bank} Bank Credit Card XX{account} Statement: Total due amt: Rs.{money(amount() * 5)} "
            f"Min due amt: Rs.{money(amount())} Due by:{date()}. View statement in the app.")


def amount_due(account, bank):
    return f"Dear Customer, Amt Due Rs.{money(amount() * 5)} on {bank} Bank Card X{account}? Pay before {date()} to avoid charges."


def declined(account, bank):
    return (f"Transaction of Rs. {money(amount())} Declined on {bank} Bank Credit Card xx{account} as Merchant is "
            f"Non-Compliant on E-Mandate/Recurring guidelines.")


def failed(account, bank):
    return (f"Transaction failed! For Rs.{money(amount())} To {merchant()} On {bank} Bank Credit Card xx{account}. "
            f"Reason: Non compliant Recurring or Standing Instruction.")


def refund_initiated(account, bank):
    return (f"Refund of Rs {money(amount())} has been initiated for your {merchant().title()} order {digits(15)}. "
            f"Updated balance should reflect in {random.choice([3, 5, 7])} days.")


def recharge_reminder(account, bank):
    return (f"Your plan for number {phone()} has expired and outgoing calls are barred. Recharge with "
            f"Rs.{random.choice([199, 239, 299, 349, 479, 666])} to get unlimited calls.")


def balance_report(account, bank):
    return (f"Your broker on {date()} reported your Fund bal Rs.{money(amount() * 3)} & Securities bal "
            f"{money(amount() * 10)}. This excludes your bank and pledged holdings.")


NON_TRANSACTION_TEMPLATES = [
    ("payment_request_v2", payment_request),
    ("emandate_due_v2", emandate_due),
    ("card_statement_v2", card_statement),
    ("amount_due_v2", amount_due),
    ("declined_v2", declined),
    ("failed_cc_v2", failed),
    ("refund_initiated_v2", refund_initiated),
    ("recharge_reminder_v2", recharge_reminder),
    ("balance_report_v2", balance_report),
]


# ---- Build ----

rows = [json.loads(line) for line in open("data/train.jsonl")]

# Each user's own accounts and bank, from their existing rows.
accounts_by_user = {}
bank_by_user = {}
for row in rows:
    if row["gold"] and row["gold"].get("account"):
        accounts_by_user.setdefault(row["client"], Counter())[row["gold"]["account"]] += 1
    bank_by_user.setdefault(row["client"], row["bank"])

new_rows = []
for user in sorted(accounts_by_user):
    account = accounts_by_user[user].most_common(1)[0][0]
    bank = bank_by_user[user]
    for _ in range(NEW_TRANSACTIONS_PER_USER):
        template_id, make = random.choice(TRANSACTION_TEMPLATES)
        sms, gold = make(account, bank)
        gold = {key: value for key, value in gold.items() if value is not None}
        new_rows.append({"client": user, "bank": bank, "template_id": template_id, "sender": f"AX-{bank.upper()[:5]}BK",
                         "sms": sms, "gold": gold, "original_sms": None})
    for _ in range(NEW_NON_TRANSACTIONS_PER_USER):
        template_id, make = random.choice(NON_TRANSACTION_TEMPLATES)
        new_rows.append({"client": user, "bank": bank, "template_id": template_id, "sender": f"AX-{bank.upper()[:5]}BK",
                         "sms": make(account, bank), "gold": None, "original_sms": None})

# Sanity checks: every gold account, amount, balance and merchant must appear in its SMS.
for row in new_rows:
    if row["gold"]:
        assert row["gold"]["account"] in row["sms"], row
        assert money(row["gold"]["amount"]) in row["sms"] or f"{row['gold']['amount']:.2f}" in row["sms"] or str(int(row["gold"]["amount"])) in row["sms"], row
        if "balance" in row["gold"]:
            assert f"{row['gold']['balance']:.2f}" in row["sms"] or str(int(row["gold"]["balance"])) in row["sms"], row
        if "merchant" in row["gold"]:
            assert row["sms"].count(row["gold"]["merchant"]) >= 1, row

with open("data/train_v2.jsonl", "w") as f:
    for row in rows + new_rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"{len(rows)} original rows + {len(new_rows)} new rows -> data/train_v2.jsonl")
print("new rows by template:", Counter(row["template_id"] for row in new_rows).most_common())
print("examples:")
for row in random.sample(new_rows, 4):
    print("  ", row["sms"])
    print("     gold:", row["gold"])
