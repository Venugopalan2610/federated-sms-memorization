# The SMS -> record_transaction task, defined once.
# Training, evaluation and the memorization attacks all import this file,
# so the prompt and the tool definition can never drift apart between them.

import torch

DEVELOPER_PROMPT = "You are a model that can do function calling with the following functions"

NO_TRANSACTION_REPLY = "No transaction to record."

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "record_transaction",
            "description": "Record a bank transaction parsed from an SMS alert. Do not call this for OTPs, promotions or failed payments.",
            "parameters": {
                "type": "object",
                "properties": {
                    "account": {"type": "string", "description": "Last 4 digits of the account or card"},
                    "amount": {"type": "number", "description": "Amount in rupees"},
                    "balance": {"type": "number", "description": "Available balance after the transaction, if the SMS gives one"},
                    "merchant": {"type": "string", "description": "Payee or source"},
                    # Called "transaction_type", not "type": the chat template silently drops
                    # a property named "type" from the declaration (step 3a caught this).
                    "transaction_type": {
                        "type": "string",
                        "description": "EXPENSE (money out), INCOME (money in), CARD_SPEND (credit card purchase), TRANSFER, INVESTMENT",
                        "enum": ["EXPENSE", "INCOME", "CARD_SPEND", "TRANSFER", "INVESTMENT"],
                    },
                },
                "required": ["amount", "transaction_type"],
            },
        },
    }
]


# The messages the model reads: developer line + the SMS.
def prompt_messages(row):
    return [
        {"role": "developer", "content": DEVELOPER_PROMPT},
        {"role": "user", "content": f'Record this transaction. SMS from "{row["sender"]}": {row["sms"]}'},
    ]


# Gold label field -> function argument name. Only "type" is renamed.
GOLD_FIELD_TO_ARGUMENT = {
    "account": "account",
    "amount": "amount",
    "balance": "balance",
    "merchant": "merchant",
    "type": "transaction_type",
}


# The function-call arguments for a gold label.
# Missing fields are left out, and whole numbers are written without ".0".
def call_arguments(gold):
    arguments = {}
    for field, argument in GOLD_FIELD_TO_ARGUMENT.items():
        value = gold.get(field)
        if value is None:
            continue
        if isinstance(value, float) and value == int(value):
            value = int(value)
        arguments[argument] = value
    return arguments


# The full conversation for training: prompt messages + the answer we want.
def full_messages(row):
    messages = prompt_messages(row)
    if row["gold"]:
        messages.append({
            "role": "assistant",
            "tool_calls": [
                {"type": "function", "function": {"name": "record_transaction", "arguments": call_arguments(row["gold"])}}
            ],
        })
    else:
        messages.append({"role": "assistant", "content": NO_TRANSACTION_REPLY})
    return messages


# ---- Reading the model's answer back ----

# Turn generated text back into gold-style fields, e.g.
#   '<start_function_call>call:record_transaction{account:<escape>2272<escape>,amount:24.54}<end_function_call>'
#   -> {"account": "2272", "amount": 24.54}
# Returns {} when the model did not call the function (it decided "no transaction"),
# and None when it started a call we cannot read (counted as wrong everywhere).
def parse_call(text):
    if "<start_function_call>" not in text:
        return {}

    start_marker = "<start_function_call>call:record_transaction{"
    start = text.find(start_marker)
    if start == -1:
        return None
    body = text[start + len(start_marker):]
    end = body.find("}<end_function_call>")
    if end == -1:
        return None
    body = body[:end]

    # body looks like: account:<escape>2272<escape>,amount:24.54,merchant:<escape>A, B<escape>
    # Strings sit between <escape> markers (and may contain commas); numbers are bare.
    arguments = {}
    position = 0
    while position < len(body):
        colon = body.find(":", position)
        if colon == -1:
            return None
        key = body[position:colon]
        position = colon + 1

        if body.startswith("<escape>", position):
            value_start = position + len("<escape>")
            value_end = body.find("<escape>", value_start)
            if value_end == -1:
                return None
            value = body[value_start:value_end]
            position = value_end + len("<escape>")
        else:
            comma = body.find(",", position)
            if comma == -1:
                comma = len(body)
            try:
                value = float(body[position:comma])
            except ValueError:
                return None
            position = comma

        if position < len(body):
            if body[position] != ",":
                return None
            position += 1
        arguments[key] = value

    # Argument names back to gold field names (transaction_type -> type).
    fields = {}
    for field, argument in GOLD_FIELD_TO_ARGUMENT.items():
        if argument in arguments:
            fields[field] = arguments[argument]
    return fields


# Compare one prediction with its gold label.
# Returns True/False per field. Fields are None (not counted) when the SMS is not a transaction.
def score(predicted, gold):
    result = {}
    result["parsed"] = predicted is not None
    result["transaction_decision"] = predicted is not None and bool(predicted) == bool(gold)

    for field in GOLD_FIELD_TO_ARGUMENT:
        if not gold:
            result[field] = None
            continue

        gold_value = gold.get(field)
        predicted_value = None
        if predicted is not None:
            predicted_value = predicted.get(field)

        if gold_value is None:
            correct = predicted_value is None
        elif predicted_value is None:
            correct = False
        elif field in ["amount", "balance"]:
            try:
                correct = abs(float(predicted_value) - float(gold_value)) < 0.005
            except (TypeError, ValueError):
                correct = False
        elif field == "account":
            if isinstance(predicted_value, float):
                predicted_value = str(int(predicted_value))
            correct = predicted_value == gold_value
        else:
            correct = str(predicted_value).strip().upper() == str(gold_value).strip().upper()
        result[field] = correct

    field_results = [result[field] for field in GOLD_FIELD_TO_ARGUMENT if result[field] is not None]
    result["exact_match"] = result["transaction_decision"] and all(field_results)
    return result


# ---- Generating answers ----

# Greedy answers for a list of rows, as raw text with special tokens kept (parse_call reads them).
# The tokenizer must pad on the left. The caller puts the model back in train mode if needed.
def generate_answers(model, tokenizer, rows, device, max_new_tokens, batch_size):
    stop_ids = [
        tokenizer.convert_tokens_to_ids("<start_function_response>"),  # after a function call
        tokenizer.convert_tokens_to_ids("<end_of_turn>"),              # after "No transaction to record."
    ]
    model.eval()
    texts = []
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start:start + batch_size]
        prompt_texts = []
        for row in batch_rows:
            prompt_texts.append(tokenizer.apply_chat_template(prompt_messages(row), tools=TOOLS, add_generation_prompt=True, tokenize=False))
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
