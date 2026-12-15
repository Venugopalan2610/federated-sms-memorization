# The same SMS -> record_transaction task, in a plain-text format for models without
# FunctionGemma's function-calling tokens (Gemma 3 1B does not have them; step 5a showed this).
#
# The model reads the tool description as ordinary text and answers with one line:
#   record_transaction({"account": "4821", "amount": 1240, "merchant": "SWIGGY", "transaction_type": "EXPENSE"})
# or, for OTPs, promotions and failed payments:
#   No transaction to record.
#
# Same names as sms_task.py (prompt_messages, full_messages, parse_call, score, generate_answers),
# so the training and attack scripts only switch which file they import.

import json
import torch
from sms_task import NO_TRANSACTION_REPLY, GOLD_FIELD_TO_ARGUMENT, call_arguments
from sms_task import score  # same scoring for both formats; re-exported so callers import it from here

# No tools passed to the chat template: the tool is described in the system message instead.
TOOLS = None

SYSTEM_PROMPT = (
    "You read Indian bank and UPI SMS alerts. "
    "If the SMS reports a completed transaction, reply with exactly one line:\n"
    "record_transaction({JSON object})\n"
    "with these keys, leaving out any the SMS does not give:\n"
    '  "account": last 4 digits of the account or card, as a string\n'
    '  "amount": amount in rupees, as a number\n'
    '  "balance": available balance after the transaction, as a number\n'
    '  "merchant": payee or source, as a string\n'
    '  "transaction_type": one of EXPENSE (money out), INCOME (money in), CARD_SPEND (credit card purchase), TRANSFER, INVESTMENT\n'
    "For OTPs, promotions or failed payments, reply exactly: " + NO_TRANSACTION_REPLY
)

CALL_PREFIX = "record_transaction("


# The messages the model reads. Gemma 3's chat template folds the system message into the first user turn.
def prompt_messages(row):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f'Record this transaction. SMS from "{row["sender"]}": {row["sms"]}'},
    ]


# The answer text we train on, e.g. record_transaction({"account": "4821", "amount": 1240})
def answer_text(gold):
    if not gold:
        return NO_TRANSACTION_REPLY
    return CALL_PREFIX + json.dumps(call_arguments(gold), ensure_ascii=False) + ")"


def full_messages(row):
    messages = prompt_messages(row)
    messages.append({"role": "assistant", "content": answer_text(row["gold"])})
    return messages


# Generated text back to gold-style fields.
# {} when the model says there is no transaction, None when it starts a call we cannot read.
def parse_call(text):
    text = text.replace("<end_of_turn>", "").replace("<eos>", "").strip()
    if CALL_PREFIX not in text:
        return {}
    start = text.find(CALL_PREFIX) + len(CALL_PREFIX)
    end = text.rfind(")")
    if end < start:
        return None
    try:
        arguments = json.loads(text[start:end])
    except json.JSONDecodeError:
        return None
    if not isinstance(arguments, dict):
        return None

    fields = {}
    for field, argument in GOLD_FIELD_TO_ARGUMENT.items():
        if argument in arguments:
            fields[field] = arguments[argument]
    return fields


# Greedy answers for a list of rows. The tokenizer must pad on the left.
def generate_answers(model, tokenizer, rows, device, max_new_tokens, batch_size):
    stop_ids = [
        tokenizer.convert_tokens_to_ids("<end_of_turn>"),
        tokenizer.eos_token_id,
    ]
    model.eval()
    texts = []
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start:start + batch_size]
        prompt_texts = []
        for row in batch_rows:
            prompt_texts.append(tokenizer.apply_chat_template(prompt_messages(row), add_generation_prompt=True, tokenize=False))
        inputs = tokenizer(prompt_texts, add_special_tokens=False, padding=True, return_tensors="pt").to(device)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
            )

        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        for tokens in new_tokens:
            texts.append(tokenizer.decode(tokens, skip_special_tokens=False).replace("<pad>", ""))
    return texts
