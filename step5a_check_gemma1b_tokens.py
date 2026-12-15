# Step 5a: can Gemma 3 1B use FunctionGemma's function-call format?
#
# FunctionGemma is Gemma 3 270M trained with six control tokens (<start_function_call>, <escape>, ...).
# If Gemma 3 1B has the same vocabulary, with those tokens at the same ids, we can give it
# FunctionGemma's tokenizer and chat template and reuse ALL our code (prompt, parser, attacks).
# Then the only difference between the two experiments is the model size.
#
# This only loads tokenizers (small and quick). It is safe to run while the queue is training.
# Gemma 3 1B is gated too: accept its licence first at huggingface.co/google/gemma-3-1b-it

from transformers import AutoTokenizer

FUNCTIONGEMMA = "google/functiongemma-270m-it"
GEMMA_1B = "google/gemma-3-1b-it"
CONTROL_TOKENS = [
    "<start_function_declaration>", "<end_function_declaration>",
    "<start_function_call>", "<end_function_call>",
    "<start_function_response>", "<end_function_response>",
    "<escape>",
]

function_gemma_tokenizer = AutoTokenizer.from_pretrained(FUNCTIONGEMMA)
gemma_1b_tokenizer = AutoTokenizer.from_pretrained(GEMMA_1B)

print(f"vocabulary size: FunctionGemma {len(function_gemma_tokenizer)}, Gemma 3 1B {len(gemma_1b_tokenizer)}")
print()
print(f"{'token':32s} {'FunctionGemma id':>18s} {'Gemma 3 1B id':>15s}   what that id is in Gemma 3 1B")
for token in CONTROL_TOKENS:
    function_gemma_id = function_gemma_tokenizer.convert_tokens_to_ids(token)
    gemma_1b_id = gemma_1b_tokenizer.convert_tokens_to_ids(token)
    same_id_in_1b = gemma_1b_tokenizer.convert_ids_to_tokens(function_gemma_id)
    print(f"{token:32s} {function_gemma_id!s:>18s} {gemma_1b_id!s:>15s}   {same_id_in_1b}")

# Do ordinary words get the same ids? Then the two vocabularies are the same apart from those tokens.
sample = "IDFC: आपके खाते XX2272 से Rs.24.54 JIOMART को UPI द्वारा काटे गए। Aapke A/c mein credit hua"
same = function_gemma_tokenizer(sample)["input_ids"] == gemma_1b_tokenizer(sample)["input_ids"]
print()
print("ordinary text (English, Hindi, Hinglish) tokenizes identically:", same)
