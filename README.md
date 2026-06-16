# Jigsaw — Agile Community Rules Classification

Solution code for the [Kaggle Jigsaw Agile Community Rules Classification](https://www.kaggle.com/competitions/jigsaw-agile-community-rules) competition (2025).

The task is to predict whether a Reddit comment violates a given subreddit rule. Each row includes the comment text, the rule, the subreddit, and two positive and two negative in-context examples. Training data covers only two rules; the test set includes additional rules that models must generalize to.

**Evaluation metric:** per-rule ROC AUC, averaged across all test rules (`94635_Jigsaw_Rules_AUC`).

---

## Best Solution

The strongest ensemble is in:

`src/models/best-qwenemdding-llama-lr.ipynb`

It combines three complementary approaches:

| Component | Model | Role |
|-----------|-------|------|
| Test-time LoRA | Qwen2.5-0.5B-Instruct (GPTQ Int4) | Fine-tuned at inference time on augmented data, then scored with vLLM |
| Pre-trained LoRA | Qwen2.5-14B-Instruct (GPTQ Int4) | Zero-shot-style inference with a community LoRA checkpoint |
| Semantic search | Qwen3-Embedding-0.6B + LoRA | Retrieves similar labeled comments and aggregates violation scores |

Final predictions are a **rank-normalized ensemble**:

```
blend = 0.5 * rank(qwen_0.5b) + 0.3 * rank(qwen3_emb) + 0.2 * rank(qwen_14b)
```

Key tuning in this notebook (vs. earlier experiments): learning rate `1e-4` for the 0.5B LoRA run, rsLoRA, NEFTune noise, and dual-GPU multiprocessing for 0.5B inference.

---

## Repository Layout

```
.
├── data/
│   ├── train.csv              # Labeled training data (~2,048 rows)
│   ├── test.csv               # Public test set
│   └── sample_submission.csv  # Expected submission format
├── src/models/
│   ├── best-qwenemdding-llama-lr.ipynb   # Best ensemble (recommended)
│   ├── qwen2-5-32b-qwen3-embedding-llama.ipynb
│   ├── qwen2-5-32b-qwen3-0-6b-qwen2-5-0-5b.ipynb
│   ├── qwen2-5-32b.ipynb
│   ├── qwen3-0-6b-embedding.ipynb
│   ├── qwen2-5-0-5b-with-training-examples.ipynb
│   ├── Qwen2.5-3b-Instruct-GPTQ-Int4.ipynb
│   ├── constants.py           # Local path stubs (Kaggle paths in notebook)
│   └── accelerate_config.yaml # DeepSpeed config for multi-GPU training
├── Helpers/
│   ├── train.py               # Standalone LoRA training script (simpler baseline)
│   ├── inference.py           # Standalone vLLM inference script
│   ├── utils.py               # Prompt building and data augmentation helpers
│   └── Jigsaw Pytorch Ensemble.ipynb
└── Winner_Explanations/       # Notes and notebooks from top public solutions
```

---

## Data Format

### `train.csv`

| Column | Description |
|--------|-------------|
| `row_id` | Row identifier |
| `body` | Comment text to classify |
| `rule` | Subreddit rule text |
| `subreddit` | Subreddit name |
| `positive_example_1`, `positive_example_2` | Comments that violate the rule |
| `negative_example_1`, `negative_example_2` | Comments that do not violate the rule |
| `rule_violation` | Target label (`0` or `1`) |

### `test.csv`

Same columns except `rule_violation` is omitted.

### `sample_submission.csv`

| Column | Description |
|--------|-------------|
| `row_id` | Must match `test.csv` |
| `rule_violation` | Predicted probability in `[0, 1]` |

---

## Running the Best Solution (Kaggle)

The notebook is designed to run on **Kaggle Notebooks with GPU** (tested with 2× T4 or similar). It uses `%%writefile` cells to generate scripts in the working directory, then runs them with shell commands.

### 1. Create a Kaggle Notebook

1. Go to the [competition page](https://www.kaggle.com/competitions/jigsaw-agile-community-rules).
2. Create a new notebook with **GPU** enabled (Internet off is fine once datasets are attached).

### 2. Add Required Datasets

Add these as notebook inputs:

| Dataset | Used for |
|---------|----------|
| [jigsaw-agile-community-rules](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/data) | Competition train/test CSVs |
| `qwen2.5` (Kaggle model) | Qwen2.5-0.5B and 14B GPTQ Int4 weights |
| `lora_14b_gptq_1epoch_r32` | Pre-trained LoRA for Qwen2.5-14B |
| `qwen-3-embedding` | Qwen3-Embedding-0.6B base model |
| `qwen3-8b-embedding` | LoRA adapter for the embedding model |

> Paths in the notebook assume Kaggle input mount points such as `/kaggle/input/jigsaw-agile-community-rules/` and `/kaggle/input/qwen2.5/transformers/0.5b-instruct-gptq-int4/1`. If your dataset slugs differ, update the paths in the `constants.py` cells.

### 3. Open and Run the Notebook

1. Upload or copy `src/models/best-qwenemdding-llama-lr.ipynb` into the Kaggle notebook.
2. Run all cells top to bottom.

The notebook executes four stages:

#### Stage 1 — Test-time train Qwen2.5 0.5B

- Writes `constants.py`, `utils.py`, `train.py`, `inference.py`, `accelerate_config.yaml`.
- Augments training data with pseudo-labeled examples from 50% of the test set.
- Trains LoRA (rsLoRA, `lr=1e-4`, 1 epoch) via DeepSpeed:

  ```bash
  accelerate launch --config_file accelerate_config.yaml train.py
  ```

- Runs dual-GPU inference with vLLM and saves `submission_qwen.csv`.

#### Stage 2 — Qwen2.5 14B inference

- Writes and runs `infer_qwen.py`.
- Loads the 14B GPTQ model with a pre-trained LoRA.
- Uses a multiple-choice logits processor to constrain output to Yes/No.
- Saves `submission_qwen14b.csv`.

#### Stage 3 — Qwen3 0.6B embedding semantic search

- Writes and runs `semantic.py`.
- Merges a LoRA adapter into Qwen3-Embedding-0.6B.
- For each test rule, retrieves top-`K=2000` similar training comments and aggregates signed similarity scores.
- Saves `submission_qwen3.csv`.

#### Stage 4 — Ensemble

- Rank-normalizes each submission file.
- Blends with weights `0.5 / 0.3 / 0.2`.
- Writes final `/kaggle/working/submission.csv`.

### 4. Submit

Download `submission.csv` from the notebook output, or submit directly from Kaggle if the notebook is configured as a competition submission notebook.

---

## Running Locally (Advanced)

Local reproduction requires significant GPU memory and manual path changes. The notebook hardcodes Kaggle input paths; you must edit `constants.py` (written by the notebook cells) or the `Helpers/` scripts to point to local model and data directories.

### Prerequisites

- NVIDIA GPU(s) with enough VRAM (14B inference needs multi-GPU or a large single GPU)
- Python 3.10+
- CUDA-compatible PyTorch

### Install dependencies

```bash
pip install pandas numpy scipy tqdm datasets transformers peft trl accelerate deepspeed \
    vllm sentence-transformers cleantext logits-processor-zoo
```

### Data

Place competition files in `data/`:

```bash
kaggle competitions download -c jigsaw-agile-community-rules -p data/
unzip data/jigsaw-agile-community-rules.zip -d data/
```

### Simpler baseline (Helpers/)

The `Helpers/` folder contains a stripped-down single-model pipeline for Qwen2.5-3B:

1. Update paths in `src/models/constants.py` (or copy and edit for your environment):

   ```python
   BASE_MODEL_PATH = "/path/to/Qwen2.5-3B-Instruct-GPTQ-Int4"
   DATA_PATH = "/path/to/data"
   LORA_PATH = "output/"
   ```

2. Train:

   ```bash
   cd Helpers
   python train.py
   ```

3. Infer:

   ```bash
   python inference.py
   ```

   This writes `submission.csv` with Yes/No log-probability scores.

This baseline does **not** include the full three-model ensemble or test-time augmentation logic from the best notebook.

---

## Other Experiments

Additional ensemble variants live in `src/models/`:

| Notebook | Description |
|----------|-------------|
| `qwen2-5-32b-qwen3-embedding-llama.ipynb` | Larger Qwen2.5-32B + embedding ensemble |
| `qwen2-5-32b-qwen3-0-6b-qwen2-5-0-5b.ipynb` | 32B + 0.6B embedding + 0.5B combination |
| `qwen3-0-6b-embedding.ipynb` | Embedding-only semantic search |
| `qwen2-5-0-5b-with-training-examples.ipynb` | 0.5B with in-context training examples |
| `Qwen2.5-3b-Instruct-GPTQ-Int4.ipynb` | Smaller 3B model baseline |

`Winner_Explanations/` contains public write-ups and reference code from top competition solutions.

---

## Approach Summary

1. **Data augmentation:** Expand the small training set by treating test-set positive/negative examples as labeled comments, and by randomly sampling in-context examples when building prompts.
2. **Test-time training:** Fine-tune a small Qwen2.5-0.5B model with LoRA during the inference window so it adapts to the competition distribution.
3. **Constrained decoding:** Use `MultipleChoiceLogitsProcessor` from `logits-processor-zoo` to force Yes/No outputs and extract calibrated probabilities via softmax over logprobs.
4. **Semantic retrieval:** Use a fine-tuned Qwen3 embedding model to find similar labeled comments per rule and vote on violation scores.
5. **Rank ensemble:** Convert each model's raw scores to ranks before blending, which is robust to different score scales across models.

---

## References

Public notebooks and discussions that informed this solution (also listed in the best notebook):

- [jigsaw-mpnet-base-v2-inference](https://www.kaggle.com/code/abdmental01/jigsaw-mpnet-base-v2-inference-cv-0-876)
- [jigsaw-acrc-qwen7b-finetune-logits-processor-zoo](https://www.kaggle.com/code/aerdem4/jigsaw-acrc-qwen7b-finetune-logits-processor-zoo)
- [jigsaw-llama3-1-8b-instruct-training-one-epoch](https://www.kaggle.com/code/mks2192/jigsaw-llama3-1-8b-instruct-training-one-epoch)
- [qwen2-5-lora-finetune-baseline-inference](https://www.kaggle.com/code/fuumin621/qwen2-5-lora-finetune-baseline-inference)
- [30-min-just-use-semantic-search-qwen3-emb-0-6b](https://www.kaggle.com/code/neibyr/30-min-just-use-semantic-search-qwen3-emb-0-6b)

---

## License

Competition data is released under [CC0: Public Domain](https://creativecommons.org/publicdomain/zero/1.0/). Model weights are subject to their respective Hugging Face / Qwen licenses.
