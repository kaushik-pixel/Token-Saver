"""Measure what Token Saver saves and whether the answers hold up.

    python evaluate.py                 run the built-in questions on the sample document
    python evaluate.py --limit 5       only the first five questions
    python evaluate.py --no-judge      skip the judge call (two model calls per question, not three)
    python evaluate.py --questions my_questions.json --context my_document.txt

Each question is answered twice: once the plain way (strong model, full context) and once
through Token Saver. The script compares tokens, cost and the answers.
"""
import argparse
import csv
import json
import re
import time

import config
import pipeline
from sample_data import SAMPLE_CONTEXT

# Each question has one or more acceptable forms of the fact a correct answer must contain.
QUESTIONS = [
    {"question": "How many days of paid annual leave does a full-time employee receive each year?", "expected": ["24"]},
    {"question": "How many unused leave days can be carried into the next year?", "expected": ["five", "5"]},
    {"question": "By the end of which month must carried-over leave be used?", "expected": ["March"]},
    {"question": "How much notice is needed for leave of three days or more?", "expected": ["two weeks", "2 weeks"]},
    {"question": "How many days of paid sick leave are allowed in a year?", "expected": ["ten", "10"]},
    {"question": "Which class are flights booked in?", "expected": ["economy"]},
    {"question": "What is the daily limit for meals during travel?", "expected": ["1,200", "1200"]},
    {"question": "Within how many days of a journey must an expense claim be made?", "expected": ["30"]},
    {"question": "After how many days is a late claim not paid?", "expected": ["60"]},
    {"question": "For how many years are expense records kept?", "expected": ["seven", "7"]},
    {"question": "In which month is the policy reviewed each year?", "expected": ["January"]},
    {"question": "What is the email address of the finance desk?", "expected": ["finance.desk@northwind-trust.example"]},
]


def has_fact(answer: str, expected: list) -> bool:
    """True when the answer contains any accepted form of the expected fact."""
    for form in expected:
        # The fact must stand alone: "30" must not match inside "30,000", "130", "0.30" or "30.5".
        # "30.0" still counts, because it is the same number.
        pattern = r"(?<!\w)(?<!\d[.,])" + re.escape(form) + r"(?!\w)(?!,\d)(?!\.\d*[1-9])"
        if re.search(pattern, answer, flags=re.IGNORECASE):
            return True
    return False


def run(questions: list, context: str, use_judge: bool, use_cache: bool, pause: float,
        extra_options=None) -> list:
    options = {"cache": use_cache}
    options.update(extra_options or {})
    rows = []
    for number, item in enumerate(questions, start=1):
        question, expected = item["question"], item.get("expected", [])
        row = {"question": question, "error": ""}
        print(f"[{number}/{len(questions)}] {question}")
        try:
            base = pipeline.baseline(question, context, options=options)
            time.sleep(pause)
            saver = pipeline.answer(question, context, team="evaluation", options=options)
            if saver["source"] == "model":
                time.sleep(pause)
            verdict = {"verdict": "not run", "explanation": ""}
            if use_judge:
                verdict = pipeline.judge(question, base["answer"], saver["answer"], options=options)
                time.sleep(pause)
            row.update(
                baseline_tokens=base["input_tokens"], saver_tokens=saver["input_tokens"],
                baseline_cost=base["cost_usd"] if base["cost_available"] else None,
                saver_cost=saver["cost_usd"] if saver["cost_available"] else None,
                source=saver["source"], model=saver["model"],
                masked=sum(saver["masked"].values()),
                baseline_has_fact=has_fact(base["answer"], expected) if expected else None,
                saver_has_fact=has_fact(saver["answer"], expected) if expected else None,
                judge=verdict["verdict"],
                baseline_answer=base["answer"], saver_answer=saver["answer"],
            )
            print(f"      tokens {base['input_tokens']:,} -> {saver['input_tokens']:,}   "
                  f"fact kept: {row['saver_has_fact']}   judge: {verdict['verdict']}")
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"[:200]
            print(f"      FAILED: {row['error']}")
        rows.append(row)
    return rows


def summarise(rows: list) -> None:
    good = [row for row in rows if not row["error"]]
    failed = len(rows) - len(good)
    print("\n" + "=" * 64)
    print(f"Questions run:               {len(good)} ({failed} failed)")
    if not good:
        print("Nothing to report. Check the errors above.")
        return

    base_tokens = sum(row["baseline_tokens"] for row in good)
    saver_tokens = sum(row["saver_tokens"] for row in good)
    saved = (base_tokens - saver_tokens) / base_tokens * 100 if base_tokens else 0.0
    print(f"Input tokens, plain way:     {base_tokens:,}")
    print(f"Input tokens, Token Saver:   {saver_tokens:,}")
    share = round(saved)
    print(f"Input tokens saved:          {share}%")
    if share > 0:
        change = f"{share}% fewer input tokens"
    elif share < 0:
        change = f"{-share}% more input tokens, not fewer"
    else:
        change = "about the same number of input tokens"

    if all(row["baseline_cost"] is not None and row["saver_cost"] is not None for row in good):
        base_cost = sum(row["baseline_cost"] for row in good)
        saver_cost = sum(row["saver_cost"] for row in good)
        print(f"Cost, plain way:             ${base_cost:.6f}")
        print(f"Cost, Token Saver:           ${saver_cost:.6f}")
    else:
        print("Cost:                        unavailable (mock mode, or a model missing from the price list)")
    print(f"Personal details masked:     {sum(row['masked'] for row in good)}")

    checked = [row for row in good if row["saver_has_fact"] is not None]
    kept = sum(1 for row in checked if row["saver_has_fact"])
    if checked:
        base_kept = sum(1 for row in checked if row["baseline_has_fact"])
        print(f"Expected fact in the answer: plain way {base_kept} of {len(checked)}, "
              f"Token Saver {kept} of {len(checked)}")
    judged = [row for row in good if row["judge"] != "not run"]
    if judged:
        same = sum(1 for row in judged if row["judge"] == "same")
        different = sum(1 for row in judged if row["judge"] == "different")
        print(f"Judge says same facts:       {same} of {len(judged)} "
              f"({different} different, {len(judged) - same - different} unclear)")

    lost = [row["question"] for row in checked if row["baseline_has_fact"] and not row["saver_has_fact"]]
    if lost:
        print("\nToken Saver lost the fact on:")
        for question in lost:
            print(f"  - {question}")
        print("Try a higher COMPRESS_RATE, then run this again.")

    if config.MOCK_LLM:
        print(f"\nHeadline: {change}.")
        print("Mock mode is on. The token figures are real sizes, but the answers are "
              "placeholders, so ignore the quality figures until MOCK_LLM=false.")
    else:
        print("\nHeadline: " + change
              + (f", and {kept} of {len(checked)} answers kept the expected fact." if checked else "."))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Token Saver with the plain way.")
    parser.add_argument("--questions", help="JSON file: a list of {\"question\": ..., \"expected\": [...]}")
    parser.add_argument("--context", help="text file holding the document to ask about")
    parser.add_argument("--limit", type=int, default=0, help="run only the first N questions")
    parser.add_argument("--pause", type=float, default=7.0,
                        help="seconds to wait after each model call, for free-tier limits")
    parser.add_argument("--no-judge", action="store_true", help="skip the judge call")
    parser.add_argument("--cache", action="store_true",
                        help="leave the cache on (off by default so every run is measured the same way)")
    parser.add_argument("--select", action="store_true",
                        help="switch the relevance step on for this run")
    parser.add_argument("--top-k", type=int, default=0, help="parts to keep when --select is used")
    parser.add_argument("--out", default="eval_results.csv", help="where to save the detailed results")
    args = parser.parse_args()

    questions = QUESTIONS
    if args.questions:
        with open(args.questions, encoding="utf-8") as handle:
            questions = json.load(handle)
    context = SAMPLE_CONTEXT
    if args.context:
        with open(args.context, encoding="utf-8") as handle:
            context = handle.read()
    if args.limit:
        questions = questions[:args.limit]

    pause = 0.0 if config.MOCK_LLM else args.pause
    calls = len(questions) * (2 if args.no_judge else 3)
    print(f"{len(questions)} questions, about {calls} model calls, "
          f"roughly {calls * pause / 60:.0f} minutes of waiting between calls.\n")

    extra = {}
    if args.select:
        extra["select"] = True
        if args.top_k:
            extra["select_top_k"] = args.top_k
        print("Relevance step: on for this run.\n")

    rows = run(questions, context, use_judge=not args.no_judge, use_cache=args.cache, pause=pause,
               extra_options=extra)

    columns = ["question", "baseline_tokens", "saver_tokens", "baseline_cost", "saver_cost", "source",
               "model", "masked", "baseline_has_fact", "saver_has_fact", "judge",
               "baseline_answer", "saver_answer", "error"]
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows([{name: row.get(name, "") for name in columns} for row in rows])

    summarise(rows)
    print(f"\nDetailed results saved to {args.out}")


if __name__ == "__main__":
    main()
