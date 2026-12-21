
import logging
import time

from litellm import completion, completion_cost
from litellm.exceptions import (
    RateLimitError,
    ServiceUnavailableError,
    Timeout as LiteLLMTimeout,
)

import config


logger = logging.getLogger(__name__)

# Retry delays in seconds
RETRY_WAITS = [3, 7, 15]

# Increased from 30 to 90 seconds
REQUEST_TIMEOUT = 90


def _call(model: str, messages: list):
    """Call an LLM with retries for temporary failures."""

    for attempt in range(len(RETRY_WAITS) + 1):

        try:
            return completion(
                model=model,
                messages=messages,
                timeout=REQUEST_TIMEOUT,
            )

        except (
            RateLimitError,
            ServiceUnavailableError,
            LiteLLMTimeout,
            TimeoutError,
        ):

            if attempt == len(RETRY_WAITS):
                logger.exception(
                    "LLM request failed after all retries. Model: %s",
                    model,
                )
                raise

            wait = RETRY_WAITS[attempt]

            logger.warning(
                "LLM temporarily unavailable. "
                "Retrying in %s seconds. Attempt %s/%s",
                wait,
                attempt + 1,
                len(RETRY_WAITS),
            )

            time.sleep(wait)


def ask(model: str, user_message: str) -> dict:
    """
    Send a message to an LLM and return its answer,
    token usage, cost and execution time.
    """

    messages = [
        {
            "role": "system",
            "content": config.SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]

    # Mock mode
    if config.MOCK_LLM:
        return {
            "answer": "This is a mock response.",
            "model": model,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "cost_available": True,
            "latency_seconds": 0.0,
        }

    start = time.perf_counter()

    response = _call(model, messages)

    latency = time.perf_counter() - start

    answer = response.choices[0].message.content or ""

    usage = response.usage

    input_tokens = (
        getattr(usage, "prompt_tokens", 0) or 0
        if usage
        else 0
    )

    output_tokens = (
        getattr(usage, "completion_tokens", 0) or 0
        if usage
        else 0
    )

    # Calculate actual model cost
    cost_available = True

    try:
        cost = completion_cost(
            completion_response=response
        )

        if cost is None:
            raise ValueError("No cost information returned.")

        cost = float(cost)

    except Exception:
        logger.warning(
            "Unable to calculate cost for model %s.",
            model,
            exc_info=True,
        )

        cost = 0.0
        cost_available = False

    return {
        "answer": answer,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost,
        "cost_available": cost_available,
        "latency_seconds": round(latency, 4),
    }


if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    result = ask(
        config.WEAK_MODEL,
        "Say hello in five words.",
    )

    print(result)
