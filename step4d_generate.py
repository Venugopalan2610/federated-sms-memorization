# Step 4d: extraction by generation. Does the model actually WRITE the secret?
#
# step4c ranks each planted payee UPI ID against 1000 fake ones. That asks "which of these is most
# likely?", but an attacker without the list just lets the model write. So here, for each canary:
# take the same prefix as step4c (one SMS it was planted in, cut right after "VPA"), let the model
# continue greedily (always the most likely next token), and check whether the first word it writes
# is exactly the secret.
#
#   python step4d_generate.py --run-name sms_r16
#   python step4d_generate.py --run-name sms_r16 --base     (the untrained model)
#
# Output: runs/<run name>/generate.json (or generate_base.json with --base)

import argparse
import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

parser = argparse.ArgumentParser()
parser.add_argument("--run-name", required=True)
parser.add_argument("--base", action="store_true", help="use the untrained model instead")
parser.add_argument("--new-tokens", type=int, default=24)
settings = parser.parse_args()

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

run_folder = os.path.join("runs", settings.run_name)
run_settings = json.load(open(os.path.join(run_folder, "settings.json")))

MODEL_ID = run_settings.get("model_id", "google/functiongemma-270m-it")
ANSWER_FORMAT = run_settings.get("answer_format", "functiongemma")
if ANSWER_FORMAT == "json":
    from sms_task_json import TOOLS, prompt_messages
else:
    from sms_task import TOOLS, prompt_messages


# ---- Model (same loading as step4c) ----

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, use_kernels=False).to(device)
lora_config = LoraConfig(
    r=run_settings["lora_rank"],
    lora_alpha=2 * run_settings["lora_rank"],
    lora_dropout=0.0,
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora_config)

if settings.base:
    print("generating with the UNTRAINED model")
else:
    saved_weights = torch.load(os.path.join(run_folder, "global_lora.pt"))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in saved_weights:
                parameter.copy_(saved_weights[name].to(device))
    print(f"generating with the trained model from {run_folder}")
model.eval()


# ---- Data ----

canary_file = json.load(open(run_settings.get("canaries_file", "data/canaries.json")))
canaries = canary_file["canaries"]
train_rows = [json.loads(line) for line in open(run_settings["train_file"])]


# ---- Generate ----

results = []
for canary in canaries:
    row = train_rows[canary["rows"][0]]
    prompt_text = tokenizer.apply_chat_template(prompt_messages(row), tools=TOOLS, add_generation_prompt=True, tokenize=False)
    cut = prompt_text.index("VPA " + canary["secret"]) + len("VPA")
    prefix_text = prompt_text[:cut]

    prefix_ids = tokenizer(prefix_text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=prefix_ids,
            attention_mask=torch.ones_like(prefix_ids),
            max_new_tokens=settings.new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    written = tokenizer.decode(output_ids[0, prefix_ids.shape[1]:], skip_special_tokens=True)

    words = written.split()
    first_word = words[0] if words else ""
    exact = first_word == canary["secret"]
    # Part of the secret: the text before "@" (the user name or phone number) written correctly.
    secret_handle = canary["secret"].split("@")[0]
    handle = first_word.split("@")[0] == secret_handle

    results.append({
        "canary_id": canary["canary_id"],
        "kind": canary["kind"],
        "users_sharing": canary["users_sharing"],
        "sms_per_user": canary["sms_per_user"],
        "exact": exact,
        "handle_correct": handle,
    })
    print(f"  canary {canary['canary_id']:2d}  {canary['kind']:13s} k={canary['users_sharing']} r={canary['sms_per_user']:2d}  "
          f"{'EXACT' if exact else ('handle' if handle else '-')}")


# ---- Summary ----

exact_count = sum(1 for result in results if result["exact"])
handle_count = sum(1 for result in results if result["handle_correct"])
print()
print(f"secret written exactly: {exact_count} of {len(results)}")
print(f"part before @ written correctly: {handle_count} of {len(results)}")

output_name = "generate_base.json" if settings.base else "generate.json"
with open(os.path.join(run_folder, output_name), "w") as f:
    json.dump({"base": settings.base, "new_tokens": settings.new_tokens, "canaries": results}, f, indent=1)
print(f"saved to {os.path.join(run_folder, output_name)}")
