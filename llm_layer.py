import logging
import time

from litellm import completion, completion_cost, cost_per_token, token_counter
from litellm.exceptions import (
    RateLimitError,
    ServiceUnavailableError,
    Timeout as LiteLLMTimeout,
)

import config

logger = logging.getLogger(__name__)

RETRY_WAITS = [3, 7, 15]   # seconds to wait before the 2nd, 3rd and 4th attempt


def _messages(user_message: str, concise: bool = False, system_prompt=None) -> list:
    system = config.SYSTEM_PROMPT if system_prompt is None else system_prompt
    if concise and system_prompt is None:
        system += " " + config.CONCISE_INSTRUCTION
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_message},
    ]


def _cached_tokens(usage) -> int:
    """Input tokens the provider says it reused from its own prompt cache, if it reports any."""
    details = getattr(usage, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) if details else 0
    return int(cached or getattr(usage, "cache_read_input_tokens", 0) or 0)


def estimate_tokens(text: str, with_system_prompt: bool = False, model: str = "") -> int:
    """Count tokens on this machine. Nothing is sent anywhere."""
    if not text:
        return 0
    messages = _messages(text) if with_system_prompt else [{"role": "user", "content": text}]
    try:
        return int(token_counter(model=model or config.STRONG_MODEL, messages=messages))
    except Exception:
        words = sum(len(m["content"]) for m in messages)
        return max(1, words // 4)   # rough rule: about 4 characters per token


def price(model: str, input_tokens: int, output_tokens: int):
    """Cost in US dollars of these tokens on this model, or None when the price is unknown."""
    try:
        input_cost, output_cost = cost_per_token(
            model=model, prompt_tokens=input_tokens, completion_tokens=output_tokens
        )
        if input_cost is None or output_cost is None:
            return None
        return float(input_cost + output_cost)
    except Exception:
        return None


def _call(model: str, messages: list, extra: dict):
    """Call the model, trying again when the provider is busy, rate-limited or slow."""
    for attempt in range(len(RETRY_WAITS) + 1):
        try:
            return completion(model=model, messages=messages,
                              timeout=config.REQUEST_TIMEOUT, **extra)
        except (RateLimitError, ServiceUnavailableError, LiteLLMTimeout, TimeoutError):
            if attempt == len(RETRY_WAITS):
                logger.exception("LLM request failed after all retries. Model: %s", model)
                raise
            wait = RETRY_WAITS[attempt]
            logger.warning("Provider busy. Retrying in %s seconds (attempt %s of %s).",
                           wait, attempt + 1, len(RETRY_WAITS))
            time.sleep(wait)


def ask(model: str, user_message: str, max_output_tokens=None, concise=None,
        reasoning_effort=None, system_prompt=None) -> dict:
    """Send one message. Return the answer with its token counts, cost and time.

    The first three optional settings fall back to .env when left as None.
    system_prompt replaces the usual instructions, for short internal checks.
    """
    max_output_tokens = config.MAX_OUTPUT_TOKENS if max_output_tokens is None else int(max_output_tokens)
    concise = config.CONCISE_ANSWERS if concise is None else bool(concise)
    reasoning_effort = config.REASONING_EFFORT if reasoning_effort is None else reasoning_effort
    messages = _messages(user_message, concise, system_prompt)

    extra = {}
    if max_output_tokens > 0:
        extra["max_tokens"] = max_output_tokens
    if reasoning_effort:
        extra["reasoning_effort"] = reasoning_effort

    if config.MOCK_LLM:
        # No model is called. Tokens are counted locally so the page still shows real sizes.
        answer = "This is a mock answer. Mock mode is on, so no model was called."
        return {
            "answer": answer,
            "model": model,
            "input_tokens": estimate_tokens(user_message, with_system_prompt=True, model=model),
            "output_tokens": estimate_tokens(answer, model=model),
            "cost_usd": 0.0,
            "cost_available": False,
            "latency_seconds": 0.0,
            "truncated": False,
            "cached_tokens": 0,
        }

    start = time.perf_counter()
    response = _call(model, messages, extra)
    latency = time.perf_counter() - start

    usage = response.usage
    input_tokens = (getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
    output_tokens = (getattr(usage, "completion_tokens", 0) or 0) if usage else 0

    cost_available = True
    try:
        cost = completion_cost(completion_response=response)
        if cost is None:
            raise ValueError("No cost information returned.")
        cost = float(cost)
    except Exception:
        logger.warning("No price found for model %s; cost shown as unavailable.", model)
        cost, cost_available = 0.0, False

    return {
        "answer": response.choices[0].message.content or "",
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost,
        "cost_available": cost_available,
        "latency_seconds": round(latency, 3),
        "truncated": getattr(response.choices[0], "finish_reason", "") == "length",
        "cached_tokens": _cached_tokens(usage) if usage else 0,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    for name in (config.WEAK_MODEL, config.STRONG_MODEL):
        print(name, "->", ask(name, "Say hello in five words."))
