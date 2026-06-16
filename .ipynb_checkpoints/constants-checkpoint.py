"""
Quantization (GPTQ-INT4): 
Normally, these models would need huge VRAM (e.g., 7B full-precision can need >28GB VRAM).
By using GPTQ INT4 quantization, the model is compressed:
Uses ~25-30% of the memory of a full model.
Slight accuracy trade-off, but makes it possible to run on Kaggle GPUs.
Without GPTQ-INT4, you wouldn't even be able to load the 1.5B or 7B models on Kaggle.

Instruction-tuned models:
These are trained to follow instructions like “Answer Yes or No” — which fits perfectly with your classification task.
This reduces the amount of fine-tuning you need
"""




BASE_MODEL_PATH = "/kaggle/input/qwen2.5-3b-instruct-gptq-int4/transformers/default/1/Qwen2.5-3B-Instruct-GPTQ-Int4"
LORA_PATH = "output/"
DATA_PATH = "/kaggle/input/jigsaw-agile-community-rules/"

POSITIVE_ANSWER = "Yes"
NEGATIVE_ANSWER = "No"
COMPLETE_PHRASE = "Answer:"
BASE_PROMPT = f"Reddit moderation: Does the comment violate the rule? Answer '{POSITIVE_ANSWER}' or '{NEGATIVE_ANSWER}' only."