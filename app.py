
import hashlib
import logging
import time

import streamlit as st
from litellm import cost_per_token, token_counter

import config
import ledger
import llm_layer
import pipeline


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


st.set_page_config(
    page_title="Token Saver",
    layout="wide",
)

st.title("Token Saver")

st.caption(
    "Reduce LLM costs through semantic caching, "
    "model routing and context compression."
)


# --------------------------------------------------
# Inputs
# --------------------------------------------------

team = st.text_input(
    "Team",
    value="demo",
)

context = st.text_area(
    "Context (optional): paste a long document",
    height=150,
)

question = st.text_input("Question")

run_baseline = st.checkbox(
    "Also run the real baseline (doubles the cost of this question)"
)


# --------------------------------------------------
# Token counting
# --------------------------------------------------

def count(
    text: str,
    with_system_prompt: bool = False,
) -> int:
    """
    Estimate token usage using the strong model tokenizer.
    """

    messages = [
        {
            "role": "user",
            "content": text,
        }
    ]

    if with_system_prompt:
        messages.insert(
            0,
            {
                "role": "system",
                "content": config.SYSTEM_PROMPT,
            },
        )

    return token_counter(
        model=config.STRONG_MODEL,
        messages=messages,
    )


# --------------------------------------------------
# Cost calculation
# --------------------------------------------------

def price(
    input_tokens: int,
    output_tokens: int,
):
    """
    Estimate the cost of tokens using the strong model.

    Returns None when LiteLLM cannot determine pricing.
    """

    try:
        input_cost, output_cost = cost_per_token(
            model=config.STRONG_MODEL,
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
        )

        if input_cost is None or output_cost is None:
            return None

        return float(input_cost + output_cost)

    except Exception:
        logger.warning(
            "Unable to estimate baseline cost for model %s.",
            config.STRONG_MODEL,
            exc_info=True,
        )

        return None


def format_cost(value):
    """Format USD cost without hiding unavailable pricing."""

    if value is None:
        return "Unavailable"

    return f"${value:.6f}"


# --------------------------------------------------
# Main request execution
# --------------------------------------------------

if st.button("Ask", type="primary"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:

        try:
            team_name = team.strip() or "demo"

            # Isolate cache entries by team and document.
            # Different teams should not accidentally share
            # answers from the same document scope.
            document_hash = hashlib.sha256(
                context.encode("utf-8")
            ).hexdigest()[:24]

            scope = f"{team_name}_{document_hash}"

            # Build the exact uncompressed baseline prompt.
            prompt = (
                f"Context:\n{context}\n\nQuestion: {question}"
                if context
                else question
            )

            # --------------------------------------------------
            # WITH TOKEN SAVER
            # --------------------------------------------------

            start = time.perf_counter()

            saver = pipeline.answer(
                question,
                context=context,
                team=team_name,
                scope=scope,
            )

            saver_seconds = time.perf_counter() - start

            # --------------------------------------------------
            # WITHOUT TOKEN SAVER
            # --------------------------------------------------

            if run_baseline:

                # Actual baseline: strong model, full context,
                # without cache, routing or compression.
                start = time.perf_counter()

                base = llm_layer.ask(
                    config.STRONG_MODEL,
                    prompt,
                )

                base_seconds = time.perf_counter() - start

                base_tokens = base["input_tokens"]
                base_output_tokens = base["output_tokens"]
                base_cost = base["cost_usd"]

                base_cost_available = base.get(
                    "cost_available",
                    True,
                )

                baseline_label = (
                    "mock"
                    if config.MOCK_LLM
                    else "measured"
                )

            else:

                # Estimated baseline: no additional model call.
                # Count the full original prompt including system prompt.
                base_tokens = count(
                    prompt,
                    with_system_prompt=True,
                )

                # Estimate output tokens using the answer generated
                # by Token Saver, including when it came from cache.
                base_output_tokens = count(
                    saver["answer"]
                )

                base_cost = price(
                    base_tokens,
                    base_output_tokens,
                )

                base_cost_available = base_cost is not None

                base_seconds = None
                baseline_label = "estimated"

            # --------------------------------------------------
            # DISPLAY COMPARISON
            # --------------------------------------------------

            st.divider()

            st.subheader("Cost and performance comparison")

            left, right = st.columns(2)

            saver_input_tokens = saver["input_tokens"]
            saver_output_tokens = saver["output_tokens"]
            saver_cost = saver["cost_usd"]

            with left:

                st.subheader(
                    f"Without Token Saver ({baseline_label})"
                )

                st.metric(
                    "Input tokens",
                    f"{base_tokens:,}",
                )

                st.metric(
                    "Output tokens",
                    f"{base_output_tokens:,}",
                )

                st.metric(
                    "Cost (USD)",
                    format_cost(
                        base_cost if base_cost_available else None
                    ),
                )

                st.metric(
                    "Seconds",
                    (
                        f"{base_seconds:.2f}"
                        if base_seconds is not None
                        else "Not run"
                    ),
                )

            with right:

                st.subheader("With Token Saver")

                st.metric(
                    "Input tokens",
                    f"{saver_input_tokens:,}",
                    delta=f"{saver_input_tokens - base_tokens:+,}",
                    delta_color="inverse",
                )

                st.metric(
                    "Output tokens",
                    f"{saver_output_tokens:,}",
                )

                st.metric(
                    "Cost (USD)",
                    format_cost(saver_cost),
                )

                st.metric(
                    "Seconds",
                    f"{saver_seconds:.2f}",
                )

            # --------------------------------------------------
            # SAVINGS
            # --------------------------------------------------

            st.divider()

            st.subheader("Savings")

            if (
                base_cost_available
                and base_cost is not None
                and base_cost > 0
            ):

                cost_saved = base_cost - saver_cost

                savings_percentage = (
                    cost_saved / base_cost
                ) * 100

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Cost saved (USD)",
                        f"${cost_saved:.6f}",
                    )

                with col2:
                    st.metric(
                        "Cost reduction",
                        f"{savings_percentage:.2f}%",
                    )

            else:

                st.info(
                    "Cost savings cannot be calculated because "
                    "baseline pricing is unavailable or zero."
                )

            # --------------------------------------------------
            # EXPLAIN WHAT HAPPENED
            # --------------------------------------------------

            st.divider()

            if saver["source"] == "cache":

                st.success(
                    "Cache hit: answered using a previously "
                    "saved response. No LLM inference was performed."
                )

            else:

                note = (
                    f"Model used: {saver['model']}"
                )

                if saver["tokens_removed"] > 0:
                    note += (
                        f"\n\nContext shortened by "
                        f"{saver['tokens_removed']:,} tokens."
                    )

                st.info(note)

            # --------------------------------------------------
            # ANSWER
            # --------------------------------------------------

            st.subheader("Answer")

            st.write(saver["answer"])

            if config.MOCK_LLM:
                st.warning(
                    "Mock mode is enabled. These responses do not "
                    "represent real provider usage or billing."
                )

        except Exception as exc:

            logger.exception(
                "Token Saver request failed."
            )

            st.error(
                f"Request failed: {type(exc).__name__}. "
                "Check the terminal logs for the complete error."
            )


# --------------------------------------------------
# TOTALS
# --------------------------------------------------

st.divider()

st.subheader("Totals so far")

try:

    totals = ledger.summary()

    totals["cost_usd"] = round(
        totals["cost_usd"],
        6,
    )

    st.table([totals])

    st.subheader("Spend by team")

    team_data = [
        {
            "team": name,
            "requests": requests,
            "cache hits": hits,
            "cost (USD)": round(cost, 6),
        }
        for name, requests, hits, cost in ledger.by_team()
    ]

    if team_data:
        st.table(team_data)
    else:
        st.info("No team usage recorded yet.")

except Exception:

    logger.exception(
        "Unable to load usage statistics."
    )

    st.error(
        "Unable to load usage statistics. "
        "Check the terminal logs for details."
    )
