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


def _messages(user_message: str) -> list:
    return [
        {"role": "system", "content": config.SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]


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


def _call(model: str, messages: list):
    """Call the model, trying again when the provider is busy, rate-limited or slow."""
    for attempt in range(len(RETRY_WAITS) + 1):
        try:
            return completion(model=model, messages=messages, timeout=config.REQUEST_TIMEOUT)
        except (RateLimitError, ServiceUnavailableError, LiteLLMTimeout, TimeoutError):
            if attempt == len(RETRY_WAITS):
                logger.exception("LLM request failed after all retries. Model: %s", model)
                raise
            wait = RETRY_WAITS[attempt]
            logger.warning("Provider busy. Retrying in %s seconds (attempt %s of %s).",
                           wait, attempt + 1, len(RETRY_WAITS))
            time.sleep(wait)


def ask(model: str, user_message: str) -> dict:
    """Send one message. Return the answer with its token counts, cost and time."""
    messages = _messages(user_message)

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
        }

    start = time.perf_counter()
    response = _call(model, messages)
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
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    for name in (config.WEAK_MODEL, config.STRONG_MODEL):
        print(name, "->", ask(name, "Say hello in five words."))
