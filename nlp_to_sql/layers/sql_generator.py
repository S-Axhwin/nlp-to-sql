"""
Layer 4: LLM SQL Generator

Calls the LLM with a focused prompt and schema context to generate
a SQL query from a natural language input.

Supports multiple LLM providers via OpenAI-compatible APIs.
"""

from typing import Optional

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


SYSTEM_PROMPT_TEMPLATE = """You are a SQL expert. Generate a {dialect} SQL query based on the user's request and the schema context below.

Rules:
- Use ONLY the tables and columns provided in the context
- Do NOT use SELECT *
- Add appropriate JOINs when data spans multiple tables
- Use table aliases for readability
- NEVER include DML statements (INSERT, UPDATE, DELETE, DROP, TRUNCATE, ALTER)
- If the query is ambiguous, make a reasonable assumption and add a SQL comment explaining it
- Return ONLY the SQL query — no explanation, no markdown code fences

Schema Context:
{context}
"""


class SQLGenerator:
    """
    Generates SQL from natural language using an LLM.

    Uses a strict system prompt with schema context to guide the model.
    Temperature is set low (0.1) to maximize determinism — SQL should
    be precise, not creative.

    Args:
        model: The LLM model identifier (e.g., "gpt-4o", "gpt-3.5-turbo").
        api_key: OpenAI API key. Defaults to OPENAI_API_KEY env var.
        base_url: Optional custom base URL for OpenAI-compatible APIs
                  (e.g., local Ollama, Azure OpenAI, Groq).
        temperature: Sampling temperature. Keep low for SQL generation.

    Example:
        >>> generator = SQLGenerator(model="gpt-4o")
        >>> sql = generator.generate(
        ...     query="total revenue by region for 2024",
        ...     context="Table: orders\\nColumns: region (varchar), amount (decimal)..."
        ... )
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.1,
    ):
        if not OPENAI_AVAILABLE:
            raise ImportError(
                "openai package is required. Install with: pip install openai"
            )
        self.model = model
        self.temperature = temperature
        client_kwargs = {}
        if api_key:
            client_kwargs["api_key"] = api_key
        if base_url:
            client_kwargs["base_url"] = base_url
        self.client = openai.OpenAI(**client_kwargs)

    def generate(self, query: str, context: str, dialect: str = "PostgreSQL") -> str:
        """
        Generate a SQL query for the given natural language query.

        Args:
            query: Cleaned natural language query.
            context: Schema context string from the ContextBuilder.
            dialect: SQL dialect to generate for (e.g., "PostgreSQL", "MySQL", "BigQuery").

        Returns:
            Generated SQL query string.

        Raises:
            openai.OpenAIError: On API errors or rate limiting.
        """
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            dialect=dialect, context=context
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query},
            ],
            temperature=self.temperature,
        )

        sql = response.choices[0].message.content.strip()

        # Strip markdown code fences if model ignores instructions
        if sql.startswith("```"):
            lines = sql.split("\n")
            sql = "\n".join(lines[1:-1]) if len(lines) > 2 else sql

        return sql
