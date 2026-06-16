BASE_MODEL_PATH = "/kaggle/input/qwen2.5-3b-instruct-gptq-int4/transformers/default/1/Qwen2.5-3B-Instruct-GPTQ-Int4"
LORA_PATH = "output/"
DATA_PATH = "/kaggle/input/jigsaw-agile-community-rules/"

POSITIVE_ANSWER = "Yes"
NEGATIVE_ANSWER = "No"
COMPLETE_PHRASE = "Answer:"
BASE_PROMPT = f"Reddit moderation: Does the comment violate the rule? Answer '{POSITIVE_ANSWER}' or '{NEGATIVE_ANSWER}' only."
