
import hashlib

import cache_layer
import compress_layer
import ledger
import llm_layer
import router_layer


def answer(
    question: str,
    context: str = "",
    team: str = "default",
    scope: str = "general",
) -> dict:
    """
    Process a question using caching, routing and compression.

    Document questions use their document-specific cache scope.
    General knowledge questions use an isolated scope based on
    the normalized question, preventing unrelated questions from
    sharing semantic cache entries.
    """

    question = question.strip()
    context = context.strip()
    team = team.strip() or "default"

    if not question:
        raise ValueError("Question cannot be empty.")

    # 1. Determine the cache scope.
    if context:
        # Document-based questions use the supplied document scope.
        cache_scope = scope
    else:
        # General questions get a unique scope per exact question.
        normalized_question = " ".join(question.lower().split())

        question_hash = hashlib.sha256(
            normalized_question.encode("utf-8")
        ).hexdigest()[:24]

        cache_scope = f"general_{team}_{question_hash}"

    # 2. Check the cache.
    saved = cache_layer.lookup(
        question,
        cache_scope,
    )

    if saved is not None:
        ledger.record(
            team,
            question,
            source="cache",
        )

        return {
            "answer": saved,
            "source": "cache",
            "model": "",
            "cost_usd": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "tokens_removed": 0,
        }

    # 3. Select the model.
    model = router_layer.pick_model(question)

    # 4. Compress context when required.
    short = compress_layer.shorten(context)

    # 5. Build the actual user message.
    if short["text"]:
        user_message = (
            f"Context:\n{short['text']}\n\n"
            f"Question: {question}"
        )
    else:
        user_message = question

    # 6. Execute the LLM call.
    result = llm_layer.ask(
        model,
        user_message,
    )

    # 7. Store the answer in the appropriate cache.
    cache_layer.store(
        question,
        result["answer"],
        cache_scope,
    )

    # 8. Record actual usage.
    ledger.record(
        team,
        question,
        source="model",
        model=model,
        context_tokens_before=short["tokens_before"],
        context_tokens_after=short["tokens_after"],
        input_tokens=result["input_tokens"],
        output_tokens=result["output_tokens"],
        cost_usd=result["cost_usd"],
    )

    # 9. Return standardized response.
    return {
        "answer": result["answer"],
        "source": "model",
        "model": model,
        "cost_usd": result["cost_usd"],
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"],
        "tokens_removed": (
            short["tokens_before"]
            - short["tokens_after"]
        ),
    }
