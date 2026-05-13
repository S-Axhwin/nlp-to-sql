"""
Evaluation Script for Fine-tuned T5 Text-to-SQL Model
======================================================

Metrics computed:
1. Exact Match Accuracy  — predicted SQL == gold SQL (after normalization)
2. BLEU Score            — n-gram overlap between predicted and gold SQL
3. Component Accuracy    — SELECT / WHERE / JOIN / GROUP BY clause matching

Run after training:
    python training/evaluate.py
"""

import json
import re
from pathlib import Path

import sacrebleu
import torch
from datasets import load_dataset
from transformers import T5ForConditionalGeneration, T5Tokenizer


# ─── Config ────────────────────────────────────────────────────────────────────

EVAL_CONFIG = {
    "model_dir": "training/outputs/best_model",
    "max_input_length": 128,
    "max_target_length": 128,
    "batch_size": 8,
    "num_beams": 4,           # beam search for better SQL quality
    "eval_samples": None,     # None = full val set; set int for quick eval
    "results_file": "training/outputs/eval_results.json",
}


# ─── SQL Normalizer ────────────────────────────────────────────────────────────

def normalize_sql(sql: str) -> str:
    """
    Normalize SQL for fair exact-match comparison.

    - Lowercase everything
    - Collapse whitespace
    - Remove trailing semicolons
    - Normalize quotes
    """
    sql = sql.lower().strip().rstrip(";")
    sql = re.sub(r"\s+", " ", sql)
    sql = sql.replace('"', "'")
    return sql


def extract_clause(sql: str, clause: str) -> str:
    """Extract a SQL clause for component-level analysis."""
    sql = sql.upper()
    patterns = {
        "SELECT": r"SELECT\s+(.*?)(?:FROM|$)",
        "FROM": r"FROM\s+(.*?)(?:WHERE|GROUP|ORDER|LIMIT|$)",
        "WHERE": r"WHERE\s+(.*?)(?:GROUP|ORDER|LIMIT|$)",
        "GROUP": r"GROUP BY\s+(.*?)(?:ORDER|LIMIT|HAVING|$)",
    }
    pattern = patterns.get(clause.upper())
    if not pattern:
        return ""
    match = re.search(pattern, sql, re.DOTALL)
    return match.group(1).strip() if match else ""


# ─── Evaluator ─────────────────────────────────────────────────────────────────

class T5SQLEvaluator:
    """
    Evaluates the fine-tuned T5 model on the Spider validation set.

    Metrics:
    - Exact Match Accuracy (EM): % of predictions that exactly match gold SQL
    - BLEU Score: corpus-level BLEU-4 (sacrebleu)
    - Component Accuracy: per-clause match rates (SELECT, WHERE, GROUP BY)
    """

    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"🔍 Loading model from {config['model_dir']}...")
        self.tokenizer = T5Tokenizer.from_pretrained(config["model_dir"])
        self.model = T5ForConditionalGeneration.from_pretrained(config["model_dir"])
        self.model.to(self.device)
        self.model.eval()
        print(f"✅ Model loaded on {self.device}")

    def predict_batch(self, questions: list, db_ids: list) -> list:
        """Generate SQL predictions for a batch of questions."""
        inputs = [
            f"translate English to SQL: {q} | db: {db}"
            for q, db in zip(questions, db_ids)
        ]
        enc = self.tokenizer(
            inputs,
            max_length=self.config["max_input_length"],
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            generated = self.model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_length=self.config["max_target_length"],
                num_beams=self.config["num_beams"],
                early_stopping=True,
            )

        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)

    def evaluate(self) -> dict:
        print("📊 Loading Spider validation set...")
        ds = load_dataset("spider")["validation"]

        if self.config["eval_samples"]:
            ds = ds.select(range(min(self.config["eval_samples"], len(ds))))

        print(f"   Evaluating on {len(ds)} samples...\n")

        all_predictions = []
        all_gold = []
        exact_matches = 0
        component_matches = {"SELECT": 0, "WHERE": 0, "GROUP": 0}
        component_totals = {"SELECT": 0, "WHERE": 0, "GROUP": 0}
        sample_outputs = []  # Store a few examples for the report

        batch_size = self.config["batch_size"]
        num_batches = (len(ds) + batch_size - 1) // batch_size

        for i in range(0, len(ds), batch_size):
            batch_num = i // batch_size + 1
            if batch_num % 10 == 0:
                print(f"  Batch {batch_num}/{num_batches}...")

            batch = ds[i: i + batch_size]
            questions = batch["question"]
            db_ids = batch["db_id"]
            gold_sqls = batch["query"]

            predictions = self.predict_batch(questions, db_ids)

            for pred, gold, question, db_id in zip(predictions, gold_sqls, questions, db_ids):
                pred_norm = normalize_sql(pred)
                gold_norm = normalize_sql(gold)

                all_predictions.append(pred_norm)
                all_gold.append(gold_norm)

                # Exact match
                if pred_norm == gold_norm:
                    exact_matches += 1

                # Component-level accuracy
                for clause in ["SELECT", "WHERE", "GROUP"]:
                    pred_clause = extract_clause(pred_norm, clause)
                    gold_clause = extract_clause(gold_norm, clause)
                    if gold_clause:  # Only score if gold has this clause
                        component_totals[clause] += 1
                        if pred_clause == gold_clause:
                            component_matches[clause] += 1

                # Save first 20 examples
                if len(sample_outputs) < 20:
                    sample_outputs.append({
                        "question": question,
                        "db_id": db_id,
                        "gold_sql": gold,
                        "predicted_sql": pred,
                        "exact_match": pred_norm == gold_norm,
                    })

        # ── Compute Metrics ───────────────────────────────────────
        total = len(all_predictions)
        exact_match_acc = exact_matches / total * 100

        # BLEU (sacrebleu expects list of references as list of lists)
        bleu = sacrebleu.corpus_bleu(
            all_predictions,
            [all_gold],
            tokenize="intl",
        )
        bleu_score = bleu.score

        component_acc = {
            clause: (component_matches[clause] / component_totals[clause] * 100
                     if component_totals[clause] > 0 else 0.0)
            for clause in ["SELECT", "WHERE", "GROUP"]
        }

        results = {
            "total_samples": total,
            "exact_match_accuracy": round(exact_match_acc, 2),
            "bleu_score": round(bleu_score, 2),
            "component_accuracy": {k: round(v, 2) for k, v in component_acc.items()},
            "exact_match_count": exact_matches,
            "sample_predictions": sample_outputs,
        }

        # Print report
        print("\n" + "=" * 55)
        print("📊  EVALUATION RESULTS")
        print("=" * 55)
        print(f"  Total samples       : {total}")
        print(f"  Exact Match (EM)    : {exact_match_acc:.2f}%  ({exact_matches}/{total})")
        print(f"  BLEU Score          : {bleu_score:.2f}")
        print(f"  SELECT accuracy     : {component_acc['SELECT']:.2f}%")
        print(f"  WHERE accuracy      : {component_acc['WHERE']:.2f}%")
        print(f"  GROUP BY accuracy   : {component_acc['GROUP']:.2f}%")
        print("=" * 55)

        print("\n📝 Sample Predictions (first 5):")
        for s in sample_outputs[:5]:
            status = "✅" if s["exact_match"] else "❌"
            print(f"\n  {status} Q: {s['question']}")
            print(f"     Gold : {s['gold_sql']}")
            print(f"     Pred : {s['predicted_sql']}")

        # Save results
        Path(self.config["results_file"]).parent.mkdir(parents=True, exist_ok=True)
        with open(self.config["results_file"], "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n💾 Results saved to {self.config['results_file']}")

        return results


# ─── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    evaluator = T5SQLEvaluator(EVAL_CONFIG)
    results = evaluator.evaluate()
