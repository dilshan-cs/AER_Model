# AER_Model

Multi-label antecedent event relation (AER) classification: given a target
event and four candidate options (A-D), predict which options are plausible
causes. Fine-tunes `roberta-base` as a multi-label sequence classifier.

## Project layout

```
data/
  row_jsonl_data/     raw *.jsonl input files (train / validation / validation_for_accuracy)
  csv_data/            generated: raw jsonl converted to csv
  encoded_data/        generated: csv + multi-hot "labels" column
models/
  aer_multilabel_model/     generated: Trainer checkpoints
  aer_multilabel_roberta/   generated: final saved model + tokenizer
notebooks/
  train.ipynb            full training pipeline: jsonl -> csv -> encoded labels ->
                          tokenize -> fine-tune roberta-base -> save model
  evaluate.ipynb          full evaluation pipeline: jsonl -> csv -> encoded labels ->
                          run saved model -> exact-match / element-wise accuracy, micro P/R/F1
  exploration.ipynb       original end-to-end notebook, kept for reference
```

Each notebook is self-contained (data prep + its own step), so you can run
either one top to bottom without depending on the other. Both are meant to
be run with a working directory of `notebooks/` (paths are relative, e.g.
`../data/...`, `../models/...`).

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
