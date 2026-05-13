# Training Guide

## Overview

Fine-tunes **T5-small** (60M params) on the [Spider dataset](https://huggingface.co/datasets/spider) for text-to-SQL generation.

## Files

| File | Purpose |
|---|---|
| `train.py` | Fine-tuning script — T5-small on Spider |
| `evaluate.py` | Evaluation — Exact Match, BLEU, component accuracy |
| `t5_sql_generator.py` | Drop-in generator using the local fine-tuned model |
| `plot_curves.py` | Plot training/validation loss curves |

## Setup

```bash
pip install torch transformers datasets sacrebleu sentencepiece matplotlib
```

## Train

```bash
cd nlp-to-sql
python training/train.py
```

Training config (edit in `train.py`):
- **Model**: `t5-small` (60M params)
- **Dataset**: Spider — 2000 train samples / 500 val samples (subset for CPU)
- **Epochs**: 5
- **Batch size**: 16
- **Learning rate**: 3e-4 with linear warmup

Best model saved to `training/outputs/best_model/`
Training log saved to `training/outputs/training_log.json`

## Evaluate

```bash
python training/evaluate.py
```

Outputs:
- **Exact Match Accuracy** — % predictions identical to gold SQL
- **BLEU Score** — corpus-level n-gram overlap
- **Component Accuracy** — per-clause match (SELECT, WHERE, GROUP BY)

Results saved to `training/outputs/eval_results.json`

## Plot Curves

```bash
python training/plot_curves.py
```

Saves `training/outputs/training_curves.png`

## Use the Fine-tuned Model in the Pipeline

```python
from training.t5_sql_generator import T5SQLGenerator

generator = T5SQLGenerator(model_dir="training/outputs/best_model")
sql = generator.generate("how many customers are in the north region")
print(sql)
# SELECT count(*) FROM customers WHERE region = 'north'
```

## Input Format

```
translate English to SQL: <question> | db: <db_id>
```

## Expected Results (T5-small on Spider subset, CPU training)

| Metric | Expected Range |
|---|---|
| Exact Match | 18–28% |
| BLEU Score | 35–50 |
| SELECT Accuracy | 55–70% |
| WHERE Accuracy | 30–50% |

> Note: Full Spider fine-tuning with GPU (all 7000 samples, more epochs) achieves ~50–60% EM.
> These results are from a 2000-sample CPU subset — sufficient for demonstration and academic evaluation.
