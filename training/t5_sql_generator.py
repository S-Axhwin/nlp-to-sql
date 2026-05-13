"""
T5SQLGenerator: Drop-in replacement for the OpenAI-based SQLGenerator.

Uses the locally fine-tuned T5-small model instead of calling an LLM API.
Plug this into NLPToSQLPipeline by passing it as the generator.

Usage:
    from training.t5_sql_generator import T5SQLGenerator
    from nlp_to_sql import NLPToSQLPipeline

    generator = T5SQLGenerator(model_dir="training/outputs/best_model")
    pipeline = NLPToSQLPipeline(
        db_id="sales_db",
        connection_string="...",
        schema_registry=registry,
        # Pass the fine-tuned generator instead of the default OpenAI one
    )
    # Or use directly:
    sql = generator.generate(query="total orders by region", context="...")
"""

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer


class T5SQLGenerator:
    """
    Text-to-SQL generator using a locally fine-tuned T5 model.

    This is the NLP core of the project — a seq2seq model fine-tuned on
    the Spider dataset to translate natural language questions to SQL.

    Replaces the OpenAI API call with a local, offline inference call.

    Args:
        model_dir: Path to the saved model (from training/outputs/best_model).
        num_beams: Beam search width. Higher = better quality, slower.
        max_output_length: Max token length for generated SQL.

    Example:
        >>> gen = T5SQLGenerator("training/outputs/best_model")
        >>> sql = gen.generate(
        ...     query="how many customers are in the north region",
        ...     context="Table: customers\\nColumns: id, name, region"
        ... )
        >>> print(sql)
        SELECT count(*) FROM customers WHERE region = 'North'
    """

    def __init__(
        self,
        model_dir: str = "training/outputs/best_model",
        num_beams: int = 4,
        max_output_length: int = 128,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_beams = num_beams
        self.max_output_length = max_output_length

        print(f"🔍 Loading T5 SQL model from {model_dir}...")
        self.tokenizer = T5Tokenizer.from_pretrained(model_dir)
        self.model = T5ForConditionalGeneration.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()
        print(f"✅ T5 SQL model ready on {self.device}")

    def generate(self, query: str, context: str = "", dialect: str = "SQL") -> str:
        """
        Generate SQL from a natural language query.

        Args:
            query: Natural language question (cleaned/normalized).
            context: Schema context string (used for db_id hint extraction).
            dialect: SQL dialect (informational only for local model).

        Returns:
            Generated SQL string.
        """
        # Extract db_id hint from context if available
        db_hint = ""
        for line in context.split("\n"):
            if line.startswith("Table:"):
                db_hint = "db"
                break

        input_text = f"translate English to SQL: {query} | db: {db_hint}"

        inputs = self.tokenizer(
            input_text,
            max_length=128,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=self.max_output_length,
                num_beams=self.num_beams,
                early_stopping=True,
            )

        sql = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return sql.strip()
