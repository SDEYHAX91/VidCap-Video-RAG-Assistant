import os
import time
from typing import Any

import httpx
from dotenv import load_dotenv
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_groq import ChatGroq
from langchain_mistralai import ChatMistralAI
from langchain_mistralai.chat_models import MistralAIRateLimitError

load_dotenv()

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "mistral-small-latest")
MAX_RETRIES = 6

_rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.5,
    check_every_n_seconds=0.1,
    max_bucket_size=1,
)


def _mistral_llm(temperature: float) -> ChatMistralAI:
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise RuntimeError("MISTRAL_API_KEY is not set in environment / .env")
    return ChatMistralAI(
        model=MISTRAL_MODEL,
        mistral_api_key=api_key,
        temperature=temperature,
        rate_limiter=_rate_limiter,
    )


def get_llm(temperature: float = 0.3):
    """Return Groq as the primary model, with Mistral as the fallback."""
    load_dotenv()
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        return _mistral_llm(temperature)

    primary = ChatGroq(
        model=GROQ_MODEL,
        groq_api_key=groq_api_key,
        temperature=temperature,
    )
    if not os.getenv("MISTRAL_API_KEY"):
        return primary
    return primary.with_fallbacks([_mistral_llm(temperature)])


def _retry_after_seconds(err: MistralAIRateLimitError, attempt: int) -> float:
    header = err.response.headers.get("retry-after") if err.response is not None else None
    try:
        return max(float(header) + 1.0, 1.0)
    except (TypeError, ValueError):
        return min(3 * (2 ** (attempt - 1)), 60)


def invoke_with_retry(chain: Any, payload: Any, max_retries: int = MAX_RETRIES) -> Any:
    """Invoke a chain with backoff for Mistral rate limits and transient network errors."""
    for attempt in range(1, max_retries + 1):
        try:
            return chain.invoke(payload)
        except MistralAIRateLimitError as e:
            if attempt == max_retries:
                raise
            wait = _retry_after_seconds(e, attempt)
            print(f"  ⏳ Mistral rate limit hit, retrying in {wait:.0f}s (attempt {attempt}/{max_retries})")
            time.sleep(wait)
        except (httpx.RequestError, httpx.StreamError) as e:
            if attempt == max_retries:
                raise
            wait = min(2 ** attempt, 30)
            print(f"  ⚠️ Model provider connection error ({e.__class__.__name__}), retrying in {wait}s")
            time.sleep(wait)
