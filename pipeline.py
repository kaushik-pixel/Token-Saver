"""The whole idea in one place: privacy, cache, router, compression, model call, restore, record."""
import hashlib
import time

import cache_layer
import compress_layer
import config
import ledger
import llm_layer
import redact_layer
import router_layer
import select_layer


def default_options() -> dict:
    """The settings from .env. The demo page overrides these per question."""
    return {
        "redact": config.USE_REDACTION,
        "names": config.USE_NAME_MODEL,
        "cache": config.USE_CACHE,
        "cache_similarity": config.CACHE_SIMILARITY,
        "select": config.USE_SELECTION,
        "select_top_k": config.SELECT_TOP_K,
        "compress": config.USE_COMPRESSION,
        "compress_rate": config.COMPRESS_RATE,
        "compress_min_words": config.COMPRESS_MIN_WORDS,
        "router": config.ROUTER_MODE,
        "max_output_tokens": config.MAX_OUTPUT_TOKENS,
        "concise": config.CONCISE_ANSWERS,
    }


def _settings(options) -> dict:
    merged = default_options()
    merged.update(options or {})
    return merged


def _prompt(context: str, question: str) -> str:
    return f"Context:\n{context}\n\nQuestion: {question}" if context else question


def _note(steps: list, name: str, result: str, detail: str, started: float) -> None:
    """Add one line to the step-by-step record shown on the page."""
    steps.append({"step": name, "result": result, "detail": detail,
                  "seconds": round(time.perf_counter() - started, 3)})


def answer(question: str, context: str = "", team: str = "default",
           scope=None, options=None) -> dict:
    opts = _settings(options)
    question, context = question.strip(), context.strip()
    team = team.strip() or "default"
    if not question:
        raise ValueError("Question cannot be empty.")

    steps = []
    began = time.perf_counter()

    # What this request would cost in tokens with no help at all. Counted locally.
    baseline_tokens = llm_layer.estimate_tokens(_prompt(context, question), with_system_prompt=True)

    out = {
        "answer": "", "raw_answer": "", "source": "model", "model": "",
        "cost_usd": 0.0, "cost_available": True,
        "input_tokens": 0, "output_tokens": 0, "baseline_tokens": baseline_tokens,
        "tokens_removed": 0, "context_tokens_before": 0, "context_tokens_after": 0,
        "compressed": False, "masked": {}, "sent_text": "",
        "original_context": context, "masked_context": context, "compressed_context": context,
        "cache": {"used": False, "hit": False, "similarity": 0.0, "matched_question": "",
                  "threshold": opts["cache_similarity"], "entries": 0},
        "route": {"mode": opts["router"], "reason": ""},
        "truncated": False, "provider_cached_tokens": 0,
        "selected_context": context,
        "selection": {"selected": False, "reason": "", "parts": [], "kept": 0, "total": 0},
        "steps": steps, "options": opts,
    }

    # 1. Privacy: swap personal details for placeholders before anything else sees the text
    started = time.perf_counter()
    table = {}
    safe_question, safe_context = question, context
    if opts["redact"]:
        safe_question = redact_layer.mask(question, table, names=opts["names"])
        safe_context = redact_layer.mask(context, table, names=opts["names"])
        out["masked"] = redact_layer.counts(table)
        out["masked_context"] = safe_context
        if out["masked"]:
            found = ", ".join(f"{items} {kind}" for kind, items in out["masked"].items())
            result, detail = "masked", f"{found} replaced with placeholders"
        else:
            result, detail = "nothing to mask", "no personal details were found"
        if opts["names"] and redact_layer.name_model_error:
            detail += f"; {redact_layer.name_model_error}"
        _note(steps, "1. Privacy", result, detail, started)
    else:
        _note(steps, "1. Privacy", "off", "switched off for this question", started)
    personal_question = safe_question != question

    # 2. Cache: has a question with the same meaning been answered for this document?
    started = time.perf_counter()
    document = hashlib.sha256(context.encode("utf-8")).hexdigest()[:16] if context else "general"
    cache_scope = scope or f"{team}:{document}"
    # Answers saved with placeholders are kept apart from answers saved without them.
    cache_scope += f"|privacy={int(bool(opts['redact']))}{int(bool(opts['names']))}"
    if config.MOCK_LLM:
        cache_scope = "mock:" + cache_scope   # mock answers never mix with real ones
    use_cache = opts["cache"] and not personal_question
    if not opts["cache"]:
        _note(steps, "2. Cache", "off", "switched off for this question", started)
    elif personal_question:
        _note(steps, "2. Cache", "skipped",
              "the question itself contains a personal detail, so a saved answer is never reused for it",
              started)
    else:
        found = cache_layer.find(question, cache_scope, opts["cache_similarity"])
        saved_answer = found.pop("answer")
        out["cache"].update(found)
        out["cache"]["used"] = True
        if found["hit"]:
            detail = (f"a saved question scored {found['similarity']:.2f}, at or above the "
                      f"{found['threshold']:.2f} needed. No model was called")
            if table:
                detail += ". The saved answer held placeholders, and the real values were put back"
            _note(steps, "2. Cache", "hit", detail, started)
            ledger.record(team, safe_question, source="cache")
            ledger.record_saving(team, baseline_tokens, 0)
            # The cache holds the answer as the model wrote it, placeholders included.
            shown = redact_layer.restore(saved_answer, table) if table else saved_answer
            out.update(answer=shown, raw_answer=saved_answer, source="cache",
                       seconds=round(time.perf_counter() - began, 3))
            return out
        if found["entries"]:
            detail = (f"the closest saved question scored {found['similarity']:.2f}, "
                      f"below the {found['threshold']:.2f} needed")
        else:
            detail = "nothing is saved for this document yet"
        _note(steps, "2. Cache", "miss", detail, started)

    # 3. Router: choose a model, judging the masked question
    started = time.perf_counter()
    route = router_layer.decide(safe_question, opts["router"])
    out["route"] = {"mode": route["mode"], "reason": route["reason"]}
    _note(steps, "3. Router", route["model"], route["reason"], started)

    # 4a. Relevance: keep only the parts of the document that match the question
    started = time.perf_counter()
    working_context = safe_context
    if opts["select"]:
        picked = select_layer.choose(safe_question, safe_context, opts["select_top_k"])
        working_context = picked["text"]
        out["selection"] = {key: picked[key] for key in ("selected", "reason", "parts", "kept", "total")}
        _note(steps, "4a. Relevance", "selected" if picked["selected"] else "unchanged",
              picked["reason"], started)
    else:
        _note(steps, "4a. Relevance", "off", "switched off for this question", started)
    out["selected_context"] = working_context

    # 4b. Compression: shorten what is left, never the question
    started = time.perf_counter()
    if opts["compress"]:
        short = compress_layer.shorten(working_context, opts["compress_rate"], opts["compress_min_words"])
    else:
        short = {"text": working_context, "tokens_before": 0, "tokens_after": 0,
                 "compressed": False, "reason": "switched off for this question"}
    out.update(compressed=short["compressed"], compressed_context=short["text"],
               context_tokens_before=short["tokens_before"],
               context_tokens_after=short["tokens_after"],
               tokens_removed=short["tokens_before"] - short["tokens_after"])
    if short["compressed"]:
        _note(steps, "4b. Compression", "shortened",
              f"context cut from {short['tokens_before']:,} to {short['tokens_after']:,} tokens "
              f"({short['reason']})", started)
    else:
        _note(steps, "4b. Compression", "unchanged", short["reason"], started)

    # 5. The paid call: only masked, shortened text leaves this machine
    started = time.perf_counter()
    user_message = _prompt(short["text"], safe_question)
    result = llm_layer.ask(route["model"], user_message,
                           max_output_tokens=opts["max_output_tokens"], concise=opts["concise"])
    out.update(sent_text=user_message, model=route["model"], raw_answer=result["answer"],
               input_tokens=result["input_tokens"], output_tokens=result["output_tokens"],
               cost_usd=result["cost_usd"], cost_available=result.get("cost_available", True),
               truncated=result.get("truncated", False),
               provider_cached_tokens=result.get("cached_tokens", 0))
    detail = f"{result['input_tokens']:,} tokens sent, {result['output_tokens']:,} tokens returned"
    if opts["concise"]:
        detail += "; the model was asked to be brief"
    if opts["max_output_tokens"]:
        detail += f"; answer limited to {opts['max_output_tokens']:,} tokens"
    if out["truncated"]:
        detail += "; THE ANSWER WAS CUT OFF AT THE LIMIT"
    if out["provider_cached_tokens"]:
        detail += f"; the provider reused {out['provider_cached_tokens']:,} tokens from its own cache"
    _note(steps, "5. Model call", "cut off" if out["truncated"] else "answered", detail, started)

    # 6. Restore: put the real values back into the answer
    started = time.perf_counter()
    out["answer"] = redact_layer.restore(result["answer"], table) if table else result["answer"]
    if table:
        _note(steps, "6. Restore", "restored", "placeholders in the answer were swapped back", started)
    else:
        _note(steps, "6. Restore", "nothing to restore", "no placeholders were used", started)

    # 7. Save the answer for next time and record what happened
    started = time.perf_counter()
    if use_cache and not out["truncated"]:
        # Saved as the model wrote it. With privacy on, that means placeholders, not real values.
        cache_layer.store(question, result["answer"], cache_scope)
    ledger.record(
        team, safe_question, source="model", model=route["model"],
        context_tokens_before=short["tokens_before"],
        context_tokens_after=short["tokens_after"],
        input_tokens=result["input_tokens"],
        output_tokens=result["output_tokens"],
        cost_usd=result["cost_usd"],
    )
    if out["masked"]:
        ledger.record_redactions(team, out["masked"])
    ledger.record_saving(team, baseline_tokens, result["input_tokens"])
    if use_cache and not out["truncated"]:
        outcome = "saved to cache"
        detail = ("the answer is saved with its placeholders, so the cache holds no masked value"
                  if table else "the answer is saved for next time")
    else:
        outcome = "recorded"
        detail = ("a cut-off answer is never saved" if out["truncated"]
                  else "this answer is not saved for reuse")
    _note(steps, "7. Save and record", outcome,
          detail + ". The usage record stores the masked question", started)

    out["seconds"] = round(time.perf_counter() - began, 3)
    return out


def baseline(question: str, context: str = "", options=None) -> dict:
    """The same question without the savings: strong model, full context, no cache.

    Privacy masking still applies when it is on, so no real personal detail is sent.
    """
    opts = _settings(options)
    question, context = question.strip(), context.strip()
    table = {}
    if opts["redact"]:
        question = redact_layer.mask(question, table, names=opts["names"])
        context = redact_layer.mask(context, table, names=opts["names"])
    started = time.perf_counter()
    # The plain way: no answer limit, no request for brevity, the provider's default reasoning.
    result = llm_layer.ask(config.STRONG_MODEL, _prompt(context, question),
                           max_output_tokens=0, concise=False, reasoning_effort="")
    return {
        "answer": redact_layer.restore(result["answer"], table) if table else result["answer"],
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"],
        "cost_usd": result["cost_usd"],
        "cost_available": result.get("cost_available", True),
        "seconds": round(time.perf_counter() - started, 3),
    }


def judge(question: str, first: str, second: str, options=None) -> dict:
    """Ask the cheaper model whether two answers state the same facts."""
    opts = _settings(options)
    table = {}
    if opts["redact"]:
        question = redact_layer.mask(question, table, names=opts["names"])
        first = redact_layer.mask(first, table, names=opts["names"])
        second = redact_layer.mask(second, table, names=opts["names"])
    prompt = (
        "Two answers to the same question are given below. Decide whether Answer B "
        "states the same facts as Answer A. Reply with one word, SAME or DIFFERENT, "
        "then one short sentence giving the reason.\n\n"
        f"Question: {question}\n\nAnswer A:\n{first}\n\nAnswer B:\n{second}"
    )
    result = llm_layer.ask(config.WEAK_MODEL, prompt, max_output_tokens=0, concise=False)
    text = redact_layer.restore(result["answer"], table) if table else result["answer"]
    opening = text.strip().upper()
    if opening.startswith("SAME"):
        verdict = "same"
    elif opening.startswith("DIFFERENT"):
        verdict = "different"
    else:
        verdict = "unclear"
    return {"verdict": verdict, "explanation": text.strip(),
            "input_tokens": result["input_tokens"], "cost_usd": result["cost_usd"]}
