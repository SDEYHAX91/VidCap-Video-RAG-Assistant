import os
import time
from typing import Any

import httpx
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

GROQ_DEFAULT_MODEL = os.getenv("GROQ_DEFAULT_MODEL", "openai/gpt-oss-20b")
MAX_RETRIES = 6


def get_llm(temperature: float = 0.3, model: str | None = None):
    """Return the selected Groq chat model (20B by default)."""
    load_dotenv()
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set in environment / .env")

    return ChatGroq(
        model=model or GROQ_DEFAULT_MODEL,
        groq_api_key=groq_api_key,
        temperature=temperature,
    )


def invoke_with_retry(chain: Any, payload: Any, max_retries: int = MAX_RETRIES) -> Any:
    """Invoke a chain with backoff for transient network errors."""
    for attempt in range(1, max_retries + 1):
        try:
            return chain.invoke(payload)
        except (httpx.RequestError, httpx.StreamError) as e:
            if attempt == max_retries:
                raise
            wait = min(2 ** attempt, 30)
            print(f"  ⚠️ Model provider connection error ({e.__class__.__name__}), retrying in {wait}s")
            time.sleep(wait)
