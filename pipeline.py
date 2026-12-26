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
        "cache_confirm": config.CACHE_CONFIRM,
        "cache_confirm_from": config.CACHE_CONFIRM_FROM,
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


CHECK_INSTRUCTION = "You compare two questions. Reply with one word only: YES or NO."


def same_question(first: str, second: str) -> dict:
    """Ask the cheaper model whether two questions ask for the same information."""
    prompt = ("Do these two questions ask for exactly the same information, so that one answer "
              "is correct for both? Reply YES or NO.\n\n"
              f"Question 1: {first}\nQuestion 2: {second}")
    result = llm_layer.ask(config.WEAK_MODEL, prompt, max_output_tokens=0, concise=False,
                           system_prompt=CHECK_INSTRUCTION)
    return {"same": result["answer"].strip().upper().startswith("YES"),
            "input_tokens": result["input_tokens"], "output_tokens": result["output_tokens"],
            "cost_usd": result["cost_usd"], "cost_available": result.get("cost_available", True)}


def answer(question: str, context: str = "", team: str = "default",
           scope=None, options=None) -> dict:
    opts = _settings(options)
    question, context = question.strip(), context.strip()
    team = team.strip() or "default"
    if not question:
        raise ValueError("Question cannot be empty.")

    steps = []
    began = time.perf_counter()
    # Tokens and cost of the cache double-check, when one is made. They count as spending.
    check = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "cost_available": True}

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
                  "threshold": opts["cache_similarity"], "entries": 0,
                  "checked": False, "confirmed": False, "check_tokens": 0},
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
    # The document is always part of the scope, so an answer about one document
    # is never reused for another, even when a caller passes its own scope name.
    cache_scope = f"{scope or team}:{document}"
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
        threshold = opts["cache_similarity"]
        # With the double-check on, saved questions that score a little lower are looked at too.
        floor = min(opts["cache_confirm_from"], threshold) if opts["cache_confirm"] else threshold
        found = cache_layer.find(question, cache_scope, floor)
        saved_answer = found.pop("answer")
        found["threshold"] = threshold
        direct = found["hit"] and found["similarity"] >= threshold
        near = found["hit"] and not direct
        found["hit"] = direct
        out["cache"].update(found)
        out["cache"]["used"] = True
        score = found["similarity"]

        confirmed, said = False, ""
        if near:
            # Close, but not close enough to trust: ask the cheaper model whether they match.
            other = found["matched_question"]
            if opts["redact"]:
                other = redact_layer.mask(other, {}, names=opts["names"])
            try:
                verdict = same_question(safe_question, other)
                check.update({key: verdict[key] for key in check})
                confirmed = verdict["same"]
                said = "yes" if confirmed else "no"
            except Exception as error:
                said = f"nothing, because the check failed ({type(error).__name__})"
            out["cache"].update(checked=True, confirmed=confirmed, check_tokens=check["input_tokens"])

        if direct or confirmed:
            if direct:
                outcome = "hit"
                detail = (f"a saved question scored {score:.2f}, at or above the "
                          f"{threshold:.2f} needed. No model was called")
            else:
                outcome = "hit after check"
                detail = (f"a saved question scored {score:.2f}, below the {threshold:.2f} needed for "
                          "an automatic match, so the cheaper model was asked whether the two "
                          f"questions are the same. It said yes. The check used {check['input_tokens']:,} tokens")
                # Save this wording too, so the same question matches directly next time.
                cache_layer.store(question, saved_answer, cache_scope)
            if table:
                detail += ". The saved answer held placeholders, and the real values were put back"
            _note(steps, "2. Cache", outcome, detail, started)
            ledger.record(team, safe_question, source="cache",
                          model=config.WEAK_MODEL if confirmed else "",
                          input_tokens=check["input_tokens"], output_tokens=check["output_tokens"],
                          cost_usd=check["cost_usd"])
            ledger.record_saving(team, baseline_tokens, check["input_tokens"])
            # The cache holds the answer as the model wrote it, placeholders included.
            shown = redact_layer.restore(saved_answer, table) if table else saved_answer
            out["cache"]["hit"] = True
            out.update(answer=shown, raw_answer=saved_answer, source="cache",
                       input_tokens=check["input_tokens"], output_tokens=check["output_tokens"],
                       cost_usd=check["cost_usd"], cost_available=check["cost_available"],
                       seconds=round(time.perf_counter() - began, 3))
            return out
        if near:
            _note(steps, "2. Cache", "miss after check",
                  f"a saved question scored {score:.2f}, so the cheaper model was asked whether the "
                  f"two questions are the same. It said {said}, so the question is answered "
                  f"normally. The check used {check['input_tokens']:,} tokens", started)
        elif found["entries"]:
            _note(steps, "2. Cache", "miss",
                  f"the closest saved question scored {score:.2f}, below the {floor:.2f} needed",
                  started)
        else:
            _note(steps, "2. Cache", "miss", "nothing is saved for this document yet", started)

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
    out["input_tokens"] += check["input_tokens"]
    out["output_tokens"] += check["output_tokens"]
    out["cost_usd"] += check["cost_usd"]
    detail = f"{result['input_tokens']:,} tokens sent, {result['output_tokens']:,} tokens returned"
    if opts["concise"]:
        detail += "; the model was asked to be brief"
    if opts["max_output_tokens"]:
        detail += f"; answer limited to {opts['max_output_tokens']:,} tokens"
    if out["truncated"]:
        detail += "; THE ANSWER WAS CUT OFF AT THE LIMIT"
    if out["provider_cached_tokens"]:
        detail += f"; the provider reused {out['provider_cached_tokens']:,} tokens from its own cache"
    empty = not result["answer"].strip()
    if empty:
        detail += "; the model returned an empty answer"
    _note(steps, "5. Model call",
          "cut off" if out["truncated"] else ("empty answer" if empty else "answered"), detail, started)

    # 6. Restore: put the real values back into the answer
    started = time.perf_counter()
    out["answer"] = redact_layer.restore(result["answer"], table) if table else result["answer"]
    if table:
        _note(steps, "6. Restore", "restored", "placeholders in the answer were swapped back", started)
    else:
        _note(steps, "6. Restore", "nothing to restore", "no placeholders were used", started)

    # 7. Save the answer for next time and record what happened
    started = time.perf_counter()
    worth_saving = use_cache and not out["truncated"] and not empty
    if worth_saving:
        # Saved as the model wrote it. With privacy on, that means placeholders, not real values.
        cache_layer.store(question, result["answer"], cache_scope)
    ledger.record(
        team, safe_question, source="model", model=route["model"],
        context_tokens_before=short["tokens_before"],
        context_tokens_after=short["tokens_after"],
        input_tokens=out["input_tokens"],
        output_tokens=out["output_tokens"],
        cost_usd=out["cost_usd"],
    )
    if out["masked"]:
        ledger.record_redactions(team, out["masked"])
    ledger.record_saving(team, baseline_tokens, out["input_tokens"])
    if worth_saving:
        outcome = "saved to cache"
        detail = ("the answer is saved with its placeholders, so the cache holds no masked value"
                  if table else "the answer is saved for next time")
    else:
        outcome = "recorded"
        if out["truncated"]:
            detail = "a cut-off answer is never saved"
        elif empty:
            detail = "an empty answer is never saved"
        else:
            detail = "this answer is not saved for reuse"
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
