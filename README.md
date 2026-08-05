# AER Model — Antecedent Event Relation Classification

Given a **target event** and four candidate **options (A–D)**, predict which
options are plausible **causes** of that event. This is a multi-label
classification problem (zero or more of the four options can be correct
simultaneously), fine-tuned on top of [`roberta-base`](https://huggingface.co/roberta-base).

## Task

Each example looks like this:

```
Target event: Videos of the assassination circulated on social media.

A: The shooter used a handmade gun.
B: Security arrested the suspected gunman, Tetsuya Yamagami.
C: Shinzo Abe became the deputy chief cabinet secretary in the early 2000s.
D: A man fired twice at Shinzo Abe.

Which options are the plausible causes?
```

Golden answer: `D` → label vector `[0, 0, 0, 1]`

An example can have multiple correct options (e.g. `B,D` → `[0, 1, 0, 1]`),
so the model outputs an independent sigmoid probability per option rather
than a single softmax over four classes.

## Pipeline overview

```
raw JSONL                    csv                 encoded csv                tokenized              trained
(target_event,       -->  (flat table)   -->  (+ multi-hot        -->    (input_ids,      -->    RoBERTa
 option_A..D,                                  "labels" column,          attention_mask)          classifier
 golden_answer)                                 + built "text"                                     (4 sigmoid
                                                 prompt)                                             outputs)
```

1. **Load** `data/row_jsonl_data/*.jsonl` into a DataFrame.
2. **Encode labels**: `golden_answer` (e.g. `"A,C"`) → multi-hot vector `[1,0,1,0]`.
3. **Build input text**: target event + options A–D are concatenated into one prompt string (shown above).
4. **Tokenize** with the `roberta-base` tokenizer (`max_length=256`, padded/truncated).
5. **Fine-tune** `RobertaForSequenceClassification` with `problem_type="multi_label_classification"` (sigmoid + BCE loss instead of softmax + cross-entropy) for 4 epochs.
6. **Evaluate**: sigmoid outputs are thresholded at `0.5` to get 0/1 predictions per option, compared against golden multi-hot labels.

## Project layout

```
data/
  row_jsonl_data/            raw *.jsonl input files (train / validation / validation_for_accuracy)
  csv_data/                  generated: raw jsonl converted to csv
  encoded_data/              generated: csv + multi-hot "labels" column + built "text" prompt
models/
  aer_multilabel_model/      generated: Trainer checkpoints (per-epoch)
  aer_multilabel_roberta/    generated: final saved model + tokenizer
notebooks/
  train.ipynb                full training pipeline: jsonl -> csv -> encoded labels ->
                              tokenize -> fine-tune roberta-base -> save model
  evaluate.ipynb              full evaluation pipeline: jsonl -> csv -> encoded labels ->
                              run saved model -> exact-match / element-wise accuracy, micro P/R/F1
  exploration.ipynb           original end-to-end notebook, kept for reference
```

Each notebook is self-contained (data prep + its own step), so you can run
either one top to bottom without depending on the other. Both are meant to
be run with a working directory of `notebooks/` (paths are relative, e.g.
`../data/...`, `../models/...`).

## Data

| Split                      | Examples | Used for                                   |
|-----------------------------|---------:|---------------------------------------------|
| `train`                     |    1,819 | Fine-tuning                                  |
| `validation`                |      200 | In-training eval (best-checkpoint selection) |
| `validation_for_accuracy`   |      400 | Final held-out accuracy report               |

Each row has: `topic_id`, `uuid`, `target_event`, `option_A`–`option_D`, `golden_answer`.

## Model & training config

- Base model: `roberta-base`
- Head: `RobertaClassificationHead` → 4 outputs, `problem_type="multi_label_classification"` (independent sigmoid + BCE-with-logits loss per option)
- Max sequence length: 256 tokens
- Learning rate: `2e-5`
- Batch size: 8 (train and eval)
- Epochs: 4
- Weight decay: `0.01`
- Best checkpoint selected by lowest `eval_loss` (evaluated each epoch on `validation`)

### Training run result (last run)

| Metric              | Value    |
|---------------------|---------:|
| Final training loss | 0.3605   |
| Final `eval_loss`   | 0.1662   |
| Epochs              | 4.0      |
| Train runtime       | ~397s (~18.3 samples/sec) |

## Accuracy (held-out `validation_for_accuracy`, 400 examples)

| Metric                                          | Value  |
|--------------------------------------------------|-------:|
| **Exact match accuracy** (all 4 options correct) | **84.00%** |
| Element-wise (per-option) accuracy                | 95.19% |
| Micro precision                                   | 92.72% |
| Micro recall                                      | 95.47% |
| Micro F1                                          | 94.07% |

- **Exact match** — the strictest metric: the predicted set of causes must match the golden set exactly (all 4 A–D decisions correct).
- **Element-wise accuracy** — treats each of the 4 options per example as an independent binary prediction (1,600 total decisions for 400 examples).
- **Micro precision/recall/F1** — computed by pooling true/false positives/negatives across all options, so examples with more positive labels contribute proportionally more.

Reproduce this by running `notebooks/evaluate.ipynb` top to bottom (it prints the same table at the end).

## Setup

```
pip install -r requirements.txt
```

## Usage

Open and run top to bottom in Jupyter:

- `notebooks/train.ipynb` — prepares the data and fine-tunes the model,
  saving it to `models/aer_multilabel_roberta/`.
- `notebooks/evaluate.ipynb` — loads the saved model and reports accuracy
  on `data/row_jsonl_data/validation_for_accuracy.jsonl`.
