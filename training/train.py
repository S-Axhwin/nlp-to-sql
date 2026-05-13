"""
T5 Fine-tuning for Text-to-SQL on the Spider Dataset
=====================================================

Model  : t5-small (60M params — CPU-friendly)
Dataset: Spider (Yale) — 7000 train / 1034 val
Task   : Seq2Seq — natural language question → SQL query

Input format  : "translate English to SQL: <question> | db: <db_id>"
Output format : "<sql query>"

This is a standard NLP seq2seq fine-tuning pipeline.
"""

import json
import os
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import T5ForConditionalGeneration, T5Tokenizer, get_linear_schedule_with_warmup


# ─── Config ────────────────────────────────────────────────────────────────────

CONFIG = {
    "model_name": "t5-small",
    "max_input_length": 128,
    "max_target_length": 128,
    "train_batch_size": 16,      # larger batch = fewer steps = faster
    "eval_batch_size": 16,
    "learning_rate": 3e-4,
    "num_epochs": 5,             # 5 epochs sufficient for demo + CA
    "train_subset": 2000,        # use 2000 samples for CPU-feasible training
    "eval_subset": 500,          # use 500 val samples for eval
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "output_dir": "training/checkpoints",
    "best_model_dir": "training/outputs/best_model",
    "log_file": "training/outputs/training_log.json",
    "seed": 42,
}

torch.manual_seed(CONFIG["seed"])


# ─── Dataset ───────────────────────────────────────────────────────────────────

class SpiderDataset(Dataset):
    """
    Spider Text-to-SQL dataset wrapper.

    Formats each sample as:
        Input : "translate English to SQL: <question> | db: <db_id>"
        Target: "<SQL query>"

    This prefix-based format is standard T5 fine-tuning practice.
    """

    def __init__(self, hf_dataset, tokenizer, max_input_len: int, max_target_len: int):
        self.data = hf_dataset
        self.tokenizer = tokenizer
        self.max_input_len = max_input_len
        self.max_target_len = max_target_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        input_text = f"translate English to SQL: {sample['question']} | db: {sample['db_id']}"
        target_text = sample["query"]

        input_enc = self.tokenizer(
            input_text,
            max_length=self.max_input_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        target_enc = self.tokenizer(
            target_text,
            max_length=self.max_target_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        labels = target_enc["input_ids"].squeeze()
        # Replace padding token id with -100 so loss ignores padding
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": input_enc["input_ids"].squeeze(),
            "attention_mask": input_enc["attention_mask"].squeeze(),
            "labels": labels,
        }


# ─── Trainer ───────────────────────────────────────────────────────────────────

class T5SQLTrainer:
    """
    Fine-tunes T5-small on Spider for text-to-SQL.

    Training strategy:
    - AdamW optimizer with linear warmup + decay
    - Best model saved by validation loss
    - Full training log in JSON for plotting
    """

    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🖥️  Device: {self.device}")

        Path(config["output_dir"]).mkdir(parents=True, exist_ok=True)
        Path(config["best_model_dir"]).mkdir(parents=True, exist_ok=True)

        print(f"📦 Loading tokenizer and model: {config['model_name']}")
        self.tokenizer = T5Tokenizer.from_pretrained(config["model_name"])
        self.model = T5ForConditionalGeneration.from_pretrained(config["model_name"])
        self.model.to(self.device)

        param_count = sum(p.numel() for p in self.model.parameters())
        print(f"🔢 Model parameters: {param_count:,}")

    def prepare_data(self):
        print("📊 Loading Spider dataset...")
        ds = load_dataset("spider")

        train_data = ds["train"]
        val_data = ds["validation"]

        # Use subsets for CPU-feasible training
        if self.config.get("train_subset"):
            train_data = train_data.select(range(min(self.config["train_subset"], len(train_data))))
        if self.config.get("eval_subset"):
            val_data = val_data.select(range(min(self.config["eval_subset"], len(val_data))))

        train_dataset = SpiderDataset(
            train_data, self.tokenizer,
            self.config["max_input_length"],
            self.config["max_target_length"],
        )
        val_dataset = SpiderDataset(
            val_data, self.tokenizer,
            self.config["max_input_length"],
            self.config["max_target_length"],
        )

        self.train_loader = DataLoader(
            train_dataset, batch_size=self.config["train_batch_size"], shuffle=True
        )
        self.val_loader = DataLoader(
            val_dataset, batch_size=self.config["eval_batch_size"], shuffle=False
        )

        print(f"   Train batches: {len(self.train_loader)}")
        print(f"   Val batches  : {len(self.val_loader)}")

    def train(self):
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config["learning_rate"],
            weight_decay=self.config["weight_decay"],
        )

        total_steps = len(self.train_loader) * self.config["num_epochs"]
        warmup_steps = int(total_steps * self.config["warmup_ratio"])
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        training_log = []
        best_val_loss = float("inf")
        best_epoch = 0

        print(f"\n🚀 Starting training for {self.config['num_epochs']} epochs...")
        print(f"   Total steps : {total_steps}")
        print(f"   Warmup steps: {warmup_steps}\n")

        for epoch in range(1, self.config["num_epochs"] + 1):
            epoch_start = time.time()

            # ── Train ──────────────────────────────────────────
            self.model.train()
            train_loss = 0.0

            for step, batch in enumerate(self.train_loader, 1):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                train_loss += loss.item()

                if step % 25 == 0:
                    avg = train_loss / step
                    msg = f"  Epoch {epoch} | Step {step}/{len(self.train_loader)} | Loss: {avg:.4f}"
                    print(msg, flush=True)
                    # Write to progress file too
                    with open("training/outputs/progress.txt", "w") as pf:
                        pf.write(msg + f"\n(uptime: {time.time()-epoch_start:.0f}s)\n")

            avg_train_loss = train_loss / len(self.train_loader)

            # ── Validate ────────────────────────────────────────
            val_loss = self._evaluate()
            epoch_time = time.time() - epoch_start

            print(f"\n📈 Epoch {epoch:2d}/{self.config['num_epochs']} | "
                  f"Train Loss: {avg_train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Time: {epoch_time:.0f}s")

            log_entry = {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 4),
                "val_loss": round(val_loss, 4),
                "epoch_time_s": round(epoch_time, 1),
            }
            training_log.append(log_entry)

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                self.model.save_pretrained(self.config["best_model_dir"])
                self.tokenizer.save_pretrained(self.config["best_model_dir"])
                print(f"   ✅ New best model saved (val_loss={val_loss:.4f})")

            # Save log after each epoch
            with open(self.config["log_file"], "w") as f:
                json.dump({
                    "config": self.config,
                    "best_epoch": best_epoch,
                    "best_val_loss": round(best_val_loss, 4),
                    "history": training_log
                }, f, indent=2)

        print(f"\n✅ Training complete! Best epoch: {best_epoch} (val_loss={best_val_loss:.4f})")
        print(f"   Best model saved to: {self.config['best_model_dir']}")
        return training_log

    def _evaluate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for batch in self.val_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                total_loss += outputs.loss.item()
        return total_loss / len(self.val_loader)


# ─── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    trainer = T5SQLTrainer(CONFIG)
    trainer.prepare_data()
    trainer.train()
