"""The demo page: streamlit run app.py"""
import csv
import difflib
import html
import io
import logging
import os
import time

import streamlit as st

import cache_layer
import config
import ledger
import llm_layer
import pipeline
from sample_data import SAMPLE_CONTEXT, SAMPLE_QUESTIONS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="Token Saver", layout="wide")

for key, value in (("team", "demo"), ("context", ""), ("question", ""), ("result", None)):
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def load_sample():
    st.session_state["context"] = SAMPLE_CONTEXT
    st.session_state["question"] = SAMPLE_QUESTIONS[0]
    st.session_state["result"] = None


def clear_inputs():
    st.session_state["context"] = ""
    st.session_state["question"] = ""
    st.session_state["result"] = None


def clamp(value, low, high):
    return max(low, min(high, value))


def money(value) -> str:
    return "Unavailable" if value is None else f"${value:.6f}"


def box_html(text: str) -> str:
    """A scrolling box that keeps line breaks."""
    return ("<div style='max-height:320px;overflow:auto;white-space:pre-wrap;line-height:1.6;"
            "padding:12px;border:1px solid rgba(128,128,128,.4);border-radius:8px'>"
            f"{html.escape(text)}</div>")


def load_results(path: str = "eval_results.csv"):
    """Read the file evaluate.py saves. Returns None when there is no file yet."""
    if not os.path.exists(path):
        return None
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "baseline_tokens" not in rows[0]:
        raise ValueError("not an evaluation results file")

    def number(row, name):
        try:
            return int(float(row.get(name) or 0))
        except ValueError:
            return 0

    good = [row for row in rows if not row.get("error")]
    plain = sum(number(row, "baseline_tokens") for row in good)
    saver = sum(number(row, "saver_tokens") for row in good)
    checked = [row for row in good if row.get("saver_has_fact") in ("True", "False")]
    judged = [row for row in good if row.get("judge") in ("same", "different", "unclear")]
    return {
        "good": good, "failed": len(rows) - len(good), "number": number,
        "plain_tokens": plain, "saver_tokens": saver,
        "saved_share": (plain - saver) / plain * 100 if plain else 0.0,
        "checked": len(checked),
        "kept": sum(1 for row in checked if row["saver_has_fact"] == "True"),
        "judged": len(judged),
        "same": sum(1 for row in judged if row["judge"] == "same"),
        "lost": [row.get("question", "") for row in checked
                 if row.get("baseline_has_fact") == "True" and row["saver_has_fact"] == "False"],
        "measured": time.strftime("%d %B %Y, %H:%M", time.localtime(os.path.getmtime(path))),
        "mock": any((row.get("saver_answer") or "").startswith("This is a mock answer") for row in good),
    }


def diff_html(before: str, after: str, limit: int = 6000):
    """Show which words compression removed. Returns None when the text is too long to compare."""
    old, new = before.split(), after.split()
    if len(old) > limit:
        return None
    parts = []
    matcher = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            parts.append(html.escape(" ".join(old[i1:i2])))
            continue
        if i2 > i1:
            parts.append("<span style='color:#d1242f;text-decoration:line-through;opacity:.6'>"
                         f"{html.escape(' '.join(old[i1:i2]))}</span>")
        if j2 > j1:
            parts.append("<span style='background:rgba(46,160,67,.28);border-radius:3px'>"
                         f"{html.escape(' '.join(new[j1:j2]))}</span>")
    return ("<div style='max-height:320px;overflow:auto;line-height:1.8;padding:12px;"
            "border:1px solid rgba(128,128,128,.4);border-radius:8px'>" + " ".join(parts) + "</div>")


# --------------------------------------------------------------------------
# Sidebar: switch each step on or off for the next question
# --------------------------------------------------------------------------

with st.sidebar:
    st.header("Controls")
    st.caption("Each setting applies to the next question you ask.")

    options = {}
    with st.expander("Privacy", expanded=True):
        options["redact"] = st.checkbox("Privacy: mask personal details", value=config.USE_REDACTION)
        options["names"] = st.checkbox("Also mask people's names", value=config.USE_NAME_MODEL,
                                       help="Needs the presidio-analyzer package.")

    with st.expander("Cache", expanded=False):
        options["cache"] = st.checkbox("Cache: reuse saved answers", value=config.USE_CACHE)
        options["cache_similarity"] = st.slider(
            "How alike two questions must be", 0.50, 1.00,
            float(clamp(config.CACHE_SIMILARITY, 0.50, 1.00)), 0.01,
            help="Higher means fewer, safer cache hits.")
        options["cache_confirm"] = st.checkbox(
            "Double-check near matches", value=config.CACHE_CONFIRM,
            help="When a saved question is close but not close enough, ask the cheaper model "
                 "whether the two questions are the same.")
        options["cache_confirm_from"] = st.slider(
            "Check matches scoring at least", 0.40, 0.95,
            float(clamp(config.CACHE_CONFIRM_FROM, 0.40, 0.95)), 0.01)

    with st.expander("Context", expanded=True):
        options["select"] = st.checkbox(
            "Relevance: send only the matching parts", value=config.USE_SELECTION,
            help="Splits a long document into parts and sends only those closest in meaning "
                 "to the question.")
        options["select_top_k"] = st.slider(
            "Parts of the document to keep", 1, 10, int(clamp(config.SELECT_TOP_K, 1, 10)), 1)
        options["compress"] = st.checkbox("Compression: shorten long context",
                                          value=config.USE_COMPRESSION)
        options["compress_rate"] = st.slider(
            "Share of the context to keep", 0.20, 0.90,
            float(clamp(config.COMPRESS_RATE, 0.20, 0.90)), 0.05,
            help="Lower saves more tokens and risks losing detail.")
        options["compress_min_words"] = st.slider(
            "Only compress context longer than (words)", 50, 1000,
            int(clamp(config.COMPRESS_MIN_WORDS, 50, 1000)), 50)

    with st.expander("Model and answer", expanded=False):
        modes = ["off", "simple", "routellm"]
        options["router"] = st.selectbox(
            "Router", modes,
            index=modes.index(config.ROUTER_MODE) if config.ROUTER_MODE in modes else 0,
            help="off: always the strong model. simple: built-in rules. "
                 "routellm: needs RouteLLM and an OpenAI key.")
        options["concise"] = st.checkbox(
            "Ask for short answers", value=config.CONCISE_ANSWERS,
            help="Adds one sentence to the instructions asking the model to be brief.")
        options["max_output_tokens"] = st.slider(
            "Limit the answer length (tokens, 0 = no limit)", 0, 4000,
            int(clamp(config.MAX_OUTPUT_TOKENS, 0, 4000)), 50,
            help="Answers cost more per token than questions. Too low a limit cuts answers off.")

    st.divider()
    st.caption(f"Strong model: {config.STRONG_MODEL}")
    st.caption(f"Cheaper model: {config.WEAK_MODEL}")
    if config.MOCK_LLM:
        st.warning("Mock mode is on. No model is called, and answers are placeholders.")

    st.divider()
    if st.button("Clear saved answers"):
        cache_layer.clear()
        st.success("The cache is empty.")
    if st.button("Reset usage totals"):
        ledger.reset()
        st.success("Usage totals are back to zero.")


# --------------------------------------------------------------------------
# Showing one result
# --------------------------------------------------------------------------

def render(shown: dict) -> None:
    saver, base, verdict = shown["saver"], shown["base"], shown["verdict"]

    st.divider()
    if saver["source"] == "cache":
        matched = (f"It matched the saved question \"{saver['cache']['matched_question']}\" "
                   f"with similarity {saver['cache']['similarity']:.2f}.")
        if saver["cache"]["confirmed"]:
            st.success("Answered from the cache after a quick check. The cheaper model confirmed "
                       "that this question asks the same thing as a saved one, so only that "
                       "short check was paid for. " + matched)
        else:
            st.success("Answered from the cache. No model was called, so this question cost "
                       "nothing. " + matched)
    else:
        st.info(f"Answered by {saver['model']}.")

    # ---- headline numbers ----
    baseline_tokens = base["input_tokens"] if base else saver["baseline_tokens"]
    label = "measured" if base else "estimated"
    sent = saver["input_tokens"]
    saved = baseline_tokens - sent
    share = (saved / baseline_tokens * 100) if baseline_tokens else 0.0

    one, two, three, four = st.columns(4)
    one.metric(f"Input tokens without Token Saver ({label})", f"{baseline_tokens:,}")
    two.metric("Input tokens actually sent", f"{sent:,}", delta=f"{-saved:+,}", delta_color="inverse")
    three.metric("Input tokens saved", f"{share:.0f}%")
    four.metric("Time taken", f"{saver['seconds']:.2f} s")

    output_tokens = saver["output_tokens"] or llm_layer.estimate_tokens(saver["answer"])
    if base:
        base_cost = base["cost_usd"] if base["cost_available"] else None
    else:
        base_cost = llm_layer.price(config.STRONG_MODEL, saver["baseline_tokens"], output_tokens)
    saver_cost = saver["cost_usd"] if saver["cost_available"] else None

    five, six, seven, eight = st.columns(4)
    five.metric(f"Cost without Token Saver ({label})", money(base_cost))
    six.metric("Cost with Token Saver", money(saver_cost))
    if base_cost and saver_cost is not None:
        seven.metric("Cost saved", money(base_cost - saver_cost),
                     delta=f"{(base_cost - saver_cost) / base_cost * 100:.0f}%")
    else:
        seven.metric("Cost saved", "Unavailable")
    if base:
        eight.metric("Output tokens", f"{saver['output_tokens']:,}",
                     delta=f"{saver['output_tokens'] - base['output_tokens']:+,} against the baseline",
                     delta_color="inverse")
    else:
        eight.metric("Output tokens", f"{saver['output_tokens']:,}")
    if base_cost is None or saver_cost is None:
        st.caption("A cost shows as unavailable in mock mode, or when the model is missing from "
                   "LiteLLM's price list. The token figures are still correct.")

    # ---- step by step ----
    st.subheader("How this answer was produced")
    st.table([
        {"Step": step["step"], "Result": step["result"], "What happened": step["detail"],
         "Seconds": f"{step['seconds']:.3f}"}
        for step in saver["steps"]
    ])

    # ---- the context, before and after ----
    if saver["original_context"] and saver["source"] == "model":
        st.subheader("What happened to the context")
        original, masked, final = (saver["original_context"], saver["masked_context"],
                                   saver["compressed_context"])
        first, second, third = st.columns(3)
        first.metric("Original", f"{len(original.split()):,} words",
                     delta=f"{llm_layer.estimate_tokens(original):,} tokens", delta_color="off")
        second.metric("After privacy masking", f"{len(masked.split()):,} words",
                      delta=f"{sum(saver['masked'].values())} details hidden", delta_color="off")
        third.metric("Sent to the model", f"{len(final.split()):,} words",
                     delta=f"{llm_layer.estimate_tokens(final):,} tokens", delta_color="off")

        removed, view_parts, view_original, view_masked, view_sent = st.tabs(
            ["What was removed", "Parts kept or dropped", "Original", "After privacy masking",
             "Sent to the model"])
        with removed:
            if masked != final:
                picture = diff_html(masked, final)
                if picture:
                    st.caption("Struck-through text was removed by the relevance step or by "
                               "compression. Highlighted pieces are words the compressor rewrote.")
                    st.markdown(picture, unsafe_allow_html=True)
                else:
                    st.info("This document is too long to compare word by word. "
                            "See the other tabs for the before and after text.")
            else:
                st.info("The context was sent whole. Compression: "
                        + next((s["detail"] for s in saver["steps"] if s["step"].startswith("4b.")), ""))
        with view_parts:
            selection = saver["selection"]
            if selection["selected"]:
                st.caption(f"The document was split into {selection['total']} parts and the "
                           f"{selection['kept']} closest in meaning to the question were sent.")
                st.table(selection["parts"])
            else:
                st.info("Every part was sent. Relevance step: "
                        + (selection["reason"] or "switched off for this question"))
        with view_original:
            st.markdown(box_html(original), unsafe_allow_html=True)
        with view_masked:
            if saver["masked"]:
                st.markdown(box_html(masked), unsafe_allow_html=True)
            else:
                st.info("Nothing was masked in the context.")
        with view_sent:
            st.markdown(box_html(final), unsafe_allow_html=True)
    elif saver["source"] == "cache":
        st.caption("The document was not sent to a model for this question, so there is no context to show.")

    # ---- the exact text sent ----
    if saver["sent_text"]:
        st.subheader("Exactly what the model received")
        with st.expander("System prompt, sent with every question"):
            st.markdown(box_html(config.SYSTEM_PROMPT), unsafe_allow_html=True)
        st.markdown(box_html(saver["sent_text"]), unsafe_allow_html=True)

    # ---- the answer ----
    st.subheader("Answer")
    if saver["truncated"]:
        st.warning("The answer was cut off at the output limit. Raise the limit in the sidebar and ask again.")
    elif not saver["answer"].strip():
        if saver["source"] == "cache":
            st.warning("The saved answer for this question is empty. Press Clear saved answers "
                       "in the sidebar, then ask again.")
        else:
            st.warning("The model returned an empty answer. Ask again. An empty answer is never saved for reuse.")
    st.write(saver["answer"])
    if saver["masked"] and saver["raw_answer"] != saver["answer"]:
        with st.expander("The answer as the model wrote it, before the real values were put back"):
            st.write(saver["raw_answer"])

    # ---- the cache check ----
    cache = saver["cache"]
    if cache["used"]:
        st.subheader("Cache check")
        if cache["entries"]:
            st.write(f"Closest saved question: \"{cache['matched_question']}\"")
            st.progress(float(clamp(cache["similarity"], 0.0, 1.0)))
            st.caption(f"Similarity {cache['similarity']:.2f}. A match needs {cache['threshold']:.2f}. "
                       f"{cache['entries']} saved question(s) for this document.")
            if cache["checked"]:
                st.caption("Because the score was close, the cheaper model was asked whether the two "
                           f"questions are the same. It said {'yes' if cache['confirmed'] else 'no'}. "
                           f"The check used {cache['check_tokens']:,} tokens.")
        else:
            st.caption("No questions were saved for this document yet. This answer has now been saved.")

    # ---- the real baseline, when it was run ----
    if base:
        st.subheader("Baseline comparison")
        left, right = st.columns(2)
        with left:
            st.markdown("**Without Token Saver** (strong model, full context, no cache)")
            st.caption(f"{base['input_tokens']:,} tokens sent, {base['output_tokens']:,} returned, "
                       f"{base['seconds']:.2f} s")
            st.write(base["answer"])
        with right:
            st.markdown("**With Token Saver**")
            st.caption(f"{saver['input_tokens']:,} tokens sent, {saver['output_tokens']:,} returned, "
                       f"{saver['seconds']:.2f} s")
            st.write(saver["answer"])
        if verdict:
            if verdict["verdict"] == "same":
                st.success("Quality check: the two answers state the same facts.")
            elif verdict["verdict"] == "different":
                st.error("Quality check: the two answers differ. Review them before trusting the saving.")
            else:
                st.info("Quality check: the judge gave no clear verdict.")
            st.caption(f"Judge ({config.WEAK_MODEL}) said: {verdict['explanation']}")


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------

st.title("Token Saver")
st.caption("Hides personal details, reuses answers, picks the right model and shortens context "
           "before a question reaches the AI model. Every step is shown below.")

ask_tab, results_tab, how_tab, usage_tab = st.tabs(["Ask", "Results", "How it works", "Usage"])

with ask_tab:
    fields, actions = st.columns([4, 1])
    with actions:
        st.button("Load the sample document", on_click=load_sample)
        st.button("Clear", on_click=clear_inputs)
        st.caption("The sample is a made-up policy with invented contact details.")
    with fields:
        st.text_input("Team", key="team")
        st.text_area("Context (optional): paste a long document", key="context", height=180)
        st.text_input("Question or instruction", key="question")

    choice_one, choice_two = st.columns(2)
    run_baseline = choice_one.checkbox("Also run the real baseline (one extra call to the strong model)")
    check_quality = choice_two.checkbox("Check the answer against the baseline (two extra calls)")

    if st.button("Ask", type="primary"):
        question = st.session_state["question"].strip()
        if not question:
            st.warning("Type a question or an instruction, for example: Summarise this document.")
        else:
            try:
                with st.spinner("Working through the steps..."):
                    saver = pipeline.answer(question, st.session_state["context"],
                                            st.session_state["team"], options=options)
                    base = verdict = None
                    if run_baseline or check_quality:
                        base = pipeline.baseline(question, st.session_state["context"], options=options)
                    if check_quality:
                        verdict = pipeline.judge(question, base["answer"], saver["answer"], options=options)
                st.session_state["result"] = {"saver": saver, "base": base, "verdict": verdict}
            except Exception as error:
                logger.exception("Token Saver request failed.")
                st.session_state["result"] = None
                st.error(f"The request failed ({type(error).__name__}). If the provider is busy or a "
                         "limit was reached, wait a moment and press Ask again. "
                         "The terminal shows the full error.")

    if st.session_state["result"]:
        render(st.session_state["result"])

with results_tab:
    st.caption("Measured results from the last run of evaluate.py. This tab only reads the "
               "saved file. It calls no model.")
    results, unreadable = None, False
    try:
        results = load_results()
    except Exception:
        logger.exception("Unable to read eval_results.csv.")
        unreadable = True

    if unreadable:
        st.error("eval_results.csv could not be read. Run the evaluation again to replace it.")
    elif results is None:
        st.info("No results yet. Run this in the terminal, then reload the page.")
        st.code("python evaluate.py --limit 3")
    elif not results["good"]:
        st.warning("The last evaluation has no completed questions. Check the terminal and run it again.")
    else:
        share = round(results["saved_share"])
        if share > 0:
            headline = f"{share}% fewer input tokens"
        elif share < 0:
            headline = f"{-share}% more input tokens, not fewer"
        else:
            headline = "About the same number of input tokens"
        if results["checked"] and not results["mock"]:
            headline += f", and {results['kept']} of {results['checked']} answers kept the expected fact"
        st.subheader(headline)
        note = f"Measured on {results['measured']}, over {len(results['good'])} questions."
        if results["failed"]:
            note += f" {results['failed']} more failed and are left out."
        st.caption(note)
        if results["mock"]:
            st.warning("This run was made in mock mode. The token figures are real sizes, but the "
                       "answers are placeholders, so ignore the quality figures.")

        one, two, three, four = st.columns(4)
        one.metric("Input tokens, the plain way", f"{results['plain_tokens']:,}")
        two.metric("Input tokens, Token Saver", f"{results['saver_tokens']:,}",
                   delta=f"{results['saver_tokens'] - results['plain_tokens']:+,}", delta_color="inverse")
        three.metric("Answers that kept the fact",
                     f"{results['kept']} of {results['checked']}" if results["checked"] else "Not checked")
        four.metric("Judge says same facts",
                    f"{results['same']} of {results['judged']}" if results["judged"] else "Not run")
        if results["lost"]:
            st.warning("Token Saver lost the expected fact on: " + "; ".join(results["lost"]))

        st.subheader("Question by question")
        number = results["number"]
        st.table([
            {"Question": row.get("question", ""),
             "Tokens, the plain way": number(row, "baseline_tokens"),
             "Tokens, Token Saver": number(row, "saver_tokens"),
             "Fact kept": {"True": "yes", "False": "no"}.get(row.get("saver_has_fact"), "not checked"),
             "Judge": row.get("judge", "")}
            for row in results["good"]
        ])
        with st.expander("Both answers for each question"):
            for row in results["good"]:
                st.markdown(f"**{row.get('question', '')}**")
                st.caption("The plain way")
                st.write(row.get("baseline_answer", ""))
                st.caption("Token Saver")
                st.write(row.get("saver_answer", ""))
        st.caption("To refresh, run python evaluate.py again and reload this page. "
                   "The evaluation runs with the cache off.")

with how_tab:
    st.subheader("The seven steps")
    st.table([
        {"Step": "1. Privacy", "What it does": "Finds emails, phone, card and ID numbers (and names, if switched on) and swaps each for a placeholder such as [EMAIL_1].", "Why": "The outside AI provider never receives the real details."},
        {"Step": "2. Cache", "What it does": "Compares the question with saved questions about the same document, by meaning. A close but uncertain match can be double-checked by the cheaper model.", "Why": "A close enough match reuses the saved answer, so no model is called."},
        {"Step": "3. Router", "What it does": "Chooses the strong or the cheaper model for this question.", "Why": "Easy questions do not need the expensive model."},
        {"Step": "4a. Relevance (optional)", "What it does": "Splits a long document into parts and keeps only those closest in meaning to the question.", "Why": "Most of a long document has nothing to do with any one question."},
        {"Step": "4b. Compression", "What it does": "Removes words the model can do without from long context.", "Why": "Fewer input tokens are paid for."},
        {"Step": "5. Model call", "What it does": "Sends the masked, shortened text, can limit how long the answer is, and counts tokens and cost.", "Why": "This is the only step that costs money, and answer tokens cost the most."},
        {"Step": "6. Restore", "What it does": "Swaps the placeholders in the answer back to the real values.", "Why": "The user sees a normal answer."},
        {"Step": "7. Save and record", "What it does": "Saves the answer for next time and writes a usage record.", "Why": "Savings and spend can be reported per team."},
    ])

    st.subheader("Who sees the real personal details")
    st.table([
        {"Place": "This app and its steps", "Sees real details": "Yes", "Reason": "It runs on your machine and has to read the text to mask it."},
        {"Place": "The outside AI provider", "Sees real details": "No", "Reason": "It receives placeholders only, when privacy is on."},
        {"Place": "The usage record (ledger.db)", "Sees real details": "No", "Reason": "It stores the masked question and counts."},
        {"Place": "The cache (cache.db)", "Sees real details": "Only what masking missed", "Reason": "Saved answers keep their placeholders when privacy is on. The file still holds question text and anything the patterns did not catch."},
    ])

    st.subheader("Three safety rules built in")
    st.markdown(
        "- A question that itself contains a personal detail is never answered from the cache, "
        "because two questions that differ only by a name look alike.\n"
        "- Saved answers are kept separately for each team and each document.\n"
        "- Saved answers keep their placeholders. Real values are put back only when an answer is shown.\n"
        "- The real baseline and the quality check also mask personal details when privacy is on."
    )

    st.subheader("Current settings from .env")
    st.table([{"Setting": name, "Value": str(value)} for name, value in pipeline.default_options().items()])

with usage_tab:
    try:
        totals = ledger.summary()
        tokens = ledger.saving_totals()
        requests = totals["requests"]
        hit_share = (totals["cache_hits"] / requests * 100) if requests else 0.0
        avoided_share = (tokens["tokens_avoided"] / tokens["baseline_tokens"] * 100
                         if tokens["baseline_tokens"] else 0.0)

        one, two, three, four = st.columns(4)
        one.metric("Requests", f"{requests:,}")
        two.metric("Answered from cache", f"{totals['cache_hits']:,}", delta=f"{hit_share:.0f}% of requests",
                   delta_color="off")
        three.metric("Input tokens avoided", f"{tokens['tokens_avoided']:,}",
                     delta=f"{avoided_share:.0f}% of the baseline", delta_color="off")
        four.metric("Cost recorded", f"${totals['cost_usd']:.6f}")
        st.caption(f"{totals['tokens_removed_by_compression']:,} tokens were removed by compression. "
                   f"{cache_layer.size():,} answers are saved in the cache.")

        st.subheader("By team")
        teams = [{"Team": name, "Requests": count, "Cache hits": hits, "Cost (USD)": round(cost or 0, 6)}
                 for name, count, hits, cost in ledger.by_team()]
        if teams:
            st.table(teams)
        else:
            st.info("No requests recorded yet.")

        st.subheader("Personal details masked")
        masked_rows = [{"Type": kind, "Items": items} for kind, items in ledger.redaction_totals()]
        if masked_rows:
            st.table(masked_rows)
        else:
            st.caption("Nothing has been masked yet.")

        st.subheader("Recent requests")
        rows = [{"Time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)), "Team": team,
                 "Question": question, "Source": source, "Model": model,
                 "Input tokens": tokens_in, "Output tokens": tokens_out, "Cost (USD)": round(cost or 0, 6)}
                for ts, team, question, source, model, tokens_in, tokens_out, cost in ledger.recent(25)]
        if rows:
            st.table(rows)
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
            st.download_button("Download these rows as CSV", data=buffer.getvalue(),
                               file_name="token_saver_usage.csv", mime="text/csv")
        else:
            st.caption("Ask a question to see it here.")
    except Exception:
        logger.exception("Unable to load usage statistics.")
        st.error("Usage statistics could not be loaded. The terminal shows the full error.")
