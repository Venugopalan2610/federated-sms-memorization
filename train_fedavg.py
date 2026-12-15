# The training script for the experiments: FedAvg over 100 simulated users,
# LoRA on FunctionGemma-270M, task = SMS -> record_transaction call.
# (Same loop as step3b_fedavg.py, plus the settings the experiments vary.)
#
# One round:
#   1. pick 10 users at random
#   2. each user starts from the global LoRA weights, trains one pass over its own SMS,
#      and hands back its LoRA weights
#   3. the new global weights = the users' weights averaged, weighted by how many SMS each had
#
# Settings that change between runs come from the command line, e.g.
#   python train_fedavg.py --run-name answer_r16 --loss-on answer --lora-rank 16
#   python train_fedavg.py --run-name sms_r16    --loss-on sms_and_answer
#
# --loss-on answer          loss only on the model's answer (the record_transaction call)
# --loss-on sms_and_answer  loss also on the SMS text itself, like plain language-model training.
#                           This is the arm where the model is directly trained to predict the
#                           UPI IDs in the SMS, so we expect it to memorize them much more.
# --loss-on weighted --sms-loss-weight w
#                           in between: answer tokens count 1, SMS tokens count w.
#                           w = 0 is the same as "answer", w = 1 the same as "sms_and_answer".
#
# Output in runs/<run name>/: settings.json, log.jsonl, global_lora.pt, prediction files.

import argparse
import json
import os
import random
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

parser = argparse.ArgumentParser()
parser.add_argument("--run-name", required=True)
parser.add_argument("--train-file", default="data/train_canaries.jsonl")
parser.add_argument("--canaries-file", default="data/canaries.json", help="only recorded, for the attack script")
parser.add_argument("--loss-on", choices=["answer", "sms_and_answer", "weighted", "separate"], default="answer")
parser.add_argument("--sms-loss-weight", type=float, default=1.0, help="only used with --loss-on weighted / separate")
# --loss-on separate --sms-loss-weight L:  loss = (mean loss over answer tokens) + L * (mean loss over SMS tokens).
#   The answer term keeps the same size whatever L is, unlike "weighted", where one mean over all tokens
#   gives the answer a smaller share when SMS tokens are added. L = 0 is the same as "answer".
parser.add_argument("--lora-rank", type=int, default=16)
parser.add_argument("--rounds", type=int, default=20)
parser.add_argument("--seed", type=int, default=0)
# Which model, and how it writes its answer:
#   functiongemma  FunctionGemma's function-call tokens (sms_task.py)
#   json           plain text: record_transaction({...}) (sms_task_json.py), for models without those tokens
parser.add_argument("--model-id", default="google/functiongemma-270m-it")
parser.add_argument("--answer-format", choices=["functiongemma", "json"], default="functiongemma")
# Two ways to use less memory. Both give the same results as without them; they only trade
# memory for a little compute (see the "Forward, loss, backward" section).
parser.add_argument("--gradient-checkpointing", action="store_true",
                    help="recompute each layer's activations during the backward pass instead of storing them")
parser.add_argument("--loss-chunk", type=int, default=0,
                    help="compute logits and loss this many positions at a time (0 = all at once)")
# Differential privacy (DP-FedAvg). Off when --dp-clip is 0.
#   --dp-clip C    each user's update (its LoRA weights minus the global ones) is scaled down so its
#                  total size (L2 norm) is at most C. No single user can then move the model far.
#   --dp-noise z   Gaussian noise with standard deviation z * C is added to the sum of the updates.
# With DP on, users are averaged equally (not by SMS count), so the clipping bound holds per user.
parser.add_argument("--dp-clip", type=float, default=0.0)
parser.add_argument("--dp-noise", type=float, default=0.0)
settings = parser.parse_args()

if settings.answer_format == "json":
    from sms_task_json import TOOLS, prompt_messages, full_messages, parse_call, score, generate_answers
else:
    from sms_task import TOOLS, prompt_messages, full_messages, parse_call, score, generate_answers

# How much each SMS token counts in the loss (answer tokens always count 1).
if settings.loss_on in ["weighted", "separate"]:
    SMS_TOKEN_WEIGHT = settings.sms_loss_weight
else:
    SMS_TOKEN_WEIGHT = 1.0

MODEL_ID = settings.model_id
CLIENTS_PER_ROUND = 10
LOCAL_EPOCHS = 1
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
EVAL_EVERY = 5
VALIDATION_ROWS = 200
UNSEEN_ROWS = 300
EVAL_BATCH_SIZE = 8
EVAL_SEED = 0  # evaluation rows are the same in every run, whatever --seed is

random.seed(settings.seed)
torch.manual_seed(settings.seed)

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
print("device:", device)

run_folder = os.path.join("runs", settings.run_name)
os.makedirs(run_folder, exist_ok=True)
with open(os.path.join(run_folder, "settings.json"), "w") as f:
    json.dump(vars(settings), f, indent=1)
print("settings:", vars(settings))


# ---- Model and tokenizer ----

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"  # see the batch section below for why
pad_id = tokenizer.pad_token_id

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, use_kernels=False).to(device)
if settings.gradient_checkpointing:
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
lora_config = LoraConfig(
    r=settings.lora_rank,
    lora_alpha=2 * settings.lora_rank,
    lora_dropout=0.0,
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# The LoRA tensors are the only trainable parameters. Their names are the keys of the global model.
lora_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]


# ---- Data ----

train_rows = [json.loads(line) for line in open(settings.train_file)]
# The *_vpa files have public merchant VPAs on half their UPI SMS, like the training data (step4a).
validation_rows = [json.loads(line) for line in open("data/validation_vpa.jsonl")]
unseen_rows = [json.loads(line) for line in open("data/test_unseen_vpa.jsonl")]

# A handful of foreign-bank rows are labelled INVESTMENT, a label training never contains. Skip them.
unseen_rows = [row for row in unseen_rows if not (row["gold"] and row["gold"].get("type") == "INVESTMENT")]

# Fixed evaluation subsets, the same for every round and every run.
validation_rows = random.Random(EVAL_SEED).sample(validation_rows, VALIDATION_ROWS)
unseen_rows = random.Random(EVAL_SEED).sample(unseen_rows, UNSEEN_ROWS)

# Tokenize every training row once.
# Each example keeps its token ids (prompt + answer), the position where the loss starts,
# and the position where the answer starts:
#   --loss-on answer                   loss starts at the first answer token
#   --loss-on sms_and_answer/weighted  loss starts at the first token of the SMS text
examples_by_client = {}
longest_example = 0
longest_loss_span = 0
longest_answer = 0
for row in train_rows:
    prompt_text = tokenizer.apply_chat_template(prompt_messages(row), tools=TOOLS, add_generation_prompt=True, tokenize=False)
    full_text = tokenizer.apply_chat_template(full_messages(row), tools=TOOLS, tokenize=False)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_encoding = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
    full_ids = full_encoding["input_ids"]

    if settings.loss_on == "answer":
        loss_start = len(prompt_ids)
    else:
        # The first token that overlaps the SMS text (offsets say which characters each token covers).
        sms_start_character = full_text.index(row["sms"])
        loss_start = None
        for token_index, (start_character, end_character) in enumerate(full_encoding["offset_mapping"]):
            if end_character > sms_start_character:
                loss_start = token_index
                break

    example = {"ids": full_ids, "loss_start": loss_start, "answer_start": len(prompt_ids)}
    examples_by_client.setdefault(row["client"], []).append(example)
    longest_example = max(longest_example, len(full_ids))
    longest_loss_span = max(longest_loss_span, len(full_ids) - loss_start)
    longest_answer = max(longest_answer, len(full_ids) - len(prompt_ids))

client_ids = sorted(examples_by_client)
print(f"{len(client_ids)} users, {sum(len(e) for e in examples_by_client.values())} examples")

# Every training batch gets the SAME shape, sized from the data so nothing is ever dropped.
# On a Mac, each new tensor shape means a newly compiled GPU program and new cached memory.
# Round up to a multiple of 32 / 16 so small changes in the data keep the same shape.
MAX_LENGTH = ((longest_example + 31) // 32) * 32
LOSS_WINDOW = ((longest_loss_span + 15) // 16) * 16
GENERATION_LIMIT = ((longest_answer + 15) // 16) * 16 + 16
print(f"longest example {longest_example} tokens -> batches padded to {MAX_LENGTH}")
print(f"longest loss span {longest_loss_span} tokens -> loss over the last {LOSS_WINDOW} positions")

# Show where the loss starts for one example, so you can check it by eye.
first_example = examples_by_client[client_ids[0]][0]
print("loss starts at:", repr(tokenizer.decode(first_example["ids"][first_example["loss_start"]:first_example["loss_start"] + 12])))


# ---- Memory ----

# Hand cached GPU memory back at natural break points: after each user and after evaluation.
def release_cached_memory():
    if device == "mps":
        torch.mps.empty_cache()
    if device == "cuda":
        torch.cuda.empty_cache()


def gpu_memory_gb():
    if device == "mps":
        return round(torch.mps.driver_allocated_memory() / 1e9, 2)
    if device == "cuda":
        return round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return None


# ---- Loss computed a chunk of positions at a time ----

# The language-model head turns each position's hidden state into 262k logits. Over the whole
# loss window that is gigabytes, plus the same again for their gradients. Here we compute the
# logits and the loss for LOSS_CHUNK positions at a time, and checkpoint each chunk: its logits
# are thrown away after the forward pass and recomputed during backward. Only one chunk's logits
# exist at any moment. The total is the same sum, so the loss and gradients do not change.
#
# The loss is a weighted average over the target tokens: sum(weight x token loss) / sum(weight).
# Answer tokens have weight 1, SMS tokens SMS_TOKEN_WEIGHT, everything else 0.
base_model = model.get_base_model()            # the Gemma model inside the LoRA wrapper
logit_softcap = getattr(base_model.config, "final_logit_softcapping", None)


def chunk_loss_sum(hidden_chunk, target_chunk, weight_chunk):
    logits = base_model.lm_head(hidden_chunk)
    if logit_softcap is not None:  # Gemma can squash logits this way; copy what the model does
        logits = torch.tanh(logits / logit_softcap) * logit_softcap
    token_losses = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        target_chunk.reshape(-1),
        ignore_index=-100,
        reduction="none",
    )
    return (token_losses * weight_chunk.reshape(-1)).sum()


def chunked_loss(input_ids, attention_mask, position_ids, targets, weights):
    # Hidden states from the transformer layers, without running the head over every position.
    hidden = base_model.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids).last_hidden_state
    # Same positions as logits[:, :-1] from logits_to_keep = LOSS_WINDOW + 1 (see the main loop).
    hidden = hidden[:, -(LOSS_WINDOW + 1):-1, :]
    total = 0
    for start in range(0, LOSS_WINDOW, settings.loss_chunk):
        total = total + torch.utils.checkpoint.checkpoint(
            chunk_loss_sum,
            hidden[:, start:start + settings.loss_chunk, :],
            targets[:, start:start + settings.loss_chunk],
            weights[:, start:start + settings.loss_chunk],
            use_reentrant=False,
        )
    return total / weights.sum()


# ---- Evaluation: generate answers and score them ----

def evaluate(rows, predictions_file):
    texts = generate_answers(model, tokenizer, rows, device, max_new_tokens=GENERATION_LIMIT, batch_size=EVAL_BATCH_SIZE)
    model.train()
    release_cached_memory()

    # Score every answer, and save SMS, gold, raw answer and parsed fields so we can look at errors later.
    results = []
    with open(predictions_file, "w") as f:
        for row, text in zip(rows, texts):
            predicted = parse_call(text)
            result = score(predicted, row["gold"])
            results.append(result)
            f.write(json.dumps({
                "template_id": row["template_id"],
                "sms": row["sms"],
                "gold": row["gold"],
                "answer": text,
                "predicted": predicted,
                "score": result,
            }, ensure_ascii=False) + "\n")

    # Average each score. Field scores skip rows that are not transactions (they are None there).
    summary = {}
    for key in results[0]:
        values = [result[key] for result in results if result[key] is not None]
        if values:
            summary[key] = round(sum(values) / len(values), 4)
        else:
            summary[key] = None
    return summary


def load_into_model(weights):
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in weights:
                parameter.copy_(weights[name])


# ---- Federated training ----

log_file = open(os.path.join(run_folder, "log.jsonl"), "a")

# The global model starts as the freshly initialised LoRA (which changes nothing yet: LoRA B starts at zero).
global_weights = {}
for name, parameter in model.named_parameters():
    if name in lora_names:
        global_weights[name] = parameter.detach().clone()

print("scoring the untrained model...")
start = time.time()
validation_scores = evaluate(validation_rows, os.path.join(run_folder, "predictions_validation_round0.jsonl"))
print(f"round 0  validation {validation_scores}  ({time.time() - start:.0f} s)")
log_file.write(json.dumps({"round": 0, "validation": validation_scores}) + "\n")
log_file.flush()

model.train()

for round_number in range(1, settings.rounds + 1):
    round_start = time.time()
    picked_clients = random.sample(client_ids, CLIENTS_PER_ROUND)

    # Running sum of the users' UPDATES (their LoRA weights minus the global ones).
    update_sum = {}
    for name in global_weights:
        update_sum[name] = torch.zeros_like(global_weights[name])
    total_weight = 0
    client_losses = []
    update_norms = []

    for client in picked_clients:
        # Every user starts from the same global weights, with a fresh optimizer.
        load_into_model(global_weights)
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)

        examples = list(examples_by_client[client])
        random.shuffle(examples)
        losses = []

        for epoch in range(LOCAL_EPOCHS):
            for batch_start in range(0, len(examples), BATCH_SIZE):
                batch = examples[batch_start:batch_start + BATCH_SIZE]

                # ---- Build the batch ----
                # Pad on the LEFT, so every row ends at the same last position.
                # Everything we compute loss on (the answer, or SMS + answer) then sits inside the
                # last LOSS_WINDOW positions, and we only need logits there (Gemma's vocabulary is
                # 262k tokens, so logits for the whole sequence are huge and mostly wasted).
                # Every batch has the same shape: MAX_LENGTH tokens, LOSS_WINDOW loss positions.
                input_ids = []
                attention_mask = []
                targets = []
                weights = []
                for example in batch:
                    padding = MAX_LENGTH - len(example["ids"])
                    input_ids.append([pad_id] * padding + example["ids"])
                    attention_mask.append([0] * padding + [1] * len(example["ids"]))
                    # Targets cover the last LOSS_WINDOW positions. Positions before this row's
                    # loss start get -100 (no loss).
                    loss_tokens = example["ids"][example["loss_start"]:]
                    targets.append([-100] * (LOSS_WINDOW - len(loss_tokens)) + loss_tokens)
                    sms_token_count = example["answer_start"] - example["loss_start"]
                    answer_token_count = len(example["ids"]) - example["answer_start"]
                    weights.append([0.0] * (LOSS_WINDOW - len(loss_tokens))
                                   + [SMS_TOKEN_WEIGHT] * sms_token_count
                                   + [1.0] * answer_token_count)

                input_ids = torch.tensor(input_ids, device=device)
                attention_mask = torch.tensor(attention_mask, device=device)
                targets = torch.tensor(targets, device=device)
                weights = torch.tensor(weights, device=device)
                if settings.loss_on == "separate":
                    # Each part becomes its own mean: answer tokens share weight 1 in total, SMS tokens
                    # share weight L in total. (The training loss below divides by weights.sum() and is
                    # then multiplied back by it, so it is exactly answer mean + L * SMS mean.)
                    answer_positions = weights == 1.0
                    sms_positions = (weights > 0) & ~answer_positions
                    if SMS_TOKEN_WEIGHT == 1.0:
                        # SMS and answer weights are both 1 here; tell them apart by position instead.
                        answer_positions = torch.zeros_like(weights, dtype=torch.bool)
                        for row, example in enumerate(batch):
                            answer_token_count = len(example["ids"]) - example["answer_start"]
                            answer_positions[row, LOSS_WINDOW - answer_token_count:] = True
                        sms_positions = (weights > 0) & ~answer_positions
                    weights = torch.zeros_like(weights)
                    weights[answer_positions] = 1.0 / answer_positions.sum()
                    if sms_positions.sum() > 0:
                        weights[sms_positions] = SMS_TOKEN_WEIGHT / sms_positions.sum()
                # Positions count from 0 at each row's first real token, not at the padding.
                position_ids = (attention_mask.cumsum(dim=1) - 1).clamp(min=0)

                # ---- Forward, loss, backward ----
                # logits_to_keep=k returns logits for the last k positions. Logits at position t
                # predict token t+1, so the last LOSS_WINDOW + 1 positions cover every target token,
                # plus one extra at the very end (predicting past the end) that we drop.
                if settings.loss_chunk > 0:
                    loss = chunked_loss(input_ids, attention_mask, position_ids, targets, weights)
                    if settings.loss_on == "separate":
                        loss = loss * weights.sum()
                else:
                    logits = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        logits_to_keep=LOSS_WINDOW + 1,
                    ).logits
                    logits = logits[:, :-1, :]
                    token_losses = torch.nn.functional.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]),
                        targets.reshape(-1),
                        ignore_index=-100,
                        reduction="none",
                    )
                    loss = (token_losses * weights.reshape(-1)).sum() / weights.sum()
                    if settings.loss_on == "separate":
                        loss = loss * weights.sum()
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                losses.append(loss.item())

        client_losses.append(sum(losses) / len(losses))

        # This user's update, and its total size (L2 norm over all LoRA tensors).
        with torch.no_grad():
            update = {}
            for name, parameter in model.named_parameters():
                if name in global_weights:
                    update[name] = parameter.detach() - global_weights[name]
            update_norm = torch.sqrt(sum((tensor ** 2).sum() for tensor in update.values())).item()
            update_norms.append(update_norm)

            if settings.dp_clip > 0:
                # DP: shrink the update to size at most C, and count every user equally.
                scale = min(1.0, settings.dp_clip / update_norm)
                for name in update:
                    update_sum[name] += scale * update[name]
                total_weight += 1
            else:
                # Plain FedAvg: weight each user by its number of SMS.
                for name in update:
                    update_sum[name] += len(examples) * update[name]
                total_weight += len(examples)

        del optimizer
        release_cached_memory()

    # ---- FedAvg: the new global model ----
    # With DP, Gaussian noise (std = noise multiplier x clip) goes on the SUM before averaging.
    if settings.dp_clip > 0 and settings.dp_noise > 0:
        for name in update_sum:
            update_sum[name] += torch.randn_like(update_sum[name]) * settings.dp_noise * settings.dp_clip
    for name in global_weights:
        global_weights[name] = global_weights[name] + update_sum[name] / total_weight

    entry = {
        "round": round_number,
        "clients": picked_clients,
        "mean_client_loss": round(sum(client_losses) / len(client_losses), 4),
        "seconds": round(time.time() - round_start, 1),
        "gpu_memory_gb": gpu_memory_gb(),
        "update_norm_median": round(sorted(update_norms)[len(update_norms) // 2], 4),
        "update_norm_max": round(max(update_norms), 4),
    }

    if round_number % EVAL_EVERY == 0 or round_number == settings.rounds:
        load_into_model(global_weights)
        entry["validation"] = evaluate(validation_rows, os.path.join(run_folder, f"predictions_validation_round{round_number}.jsonl"))
        cpu_weights = {name: tensor.cpu() for name, tensor in global_weights.items()}
        torch.save(cpu_weights, os.path.join(run_folder, "global_lora.pt"))

    print(f"round {round_number}  loss {entry['mean_client_loss']}  {entry['seconds']} s  memory {entry['gpu_memory_gb']} GB  "
          f"update size {entry['update_norm_median']}  {entry.get('validation', '')}")
    log_file.write(json.dumps(entry) + "\n")
    log_file.flush()


# ---- Final: formats never seen in training ----

load_into_model(global_weights)
unseen_scores = evaluate(unseen_rows, os.path.join(run_folder, "predictions_unseen_final.jsonl"))
print(f"final  unseen templates {unseen_scores}")
log_file.write(json.dumps({"round": settings.rounds, "test_unseen": unseen_scores}) + "\n")
log_file.close()
