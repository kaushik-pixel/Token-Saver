"""Find a good CACHE_SIMILARITY for the embedding model on this machine.

    python calibrate_cache.py              scores only; no AI model is called
    python calibrate_cache.py --confirm    also tests the double-check on the close pairs

It compares pairs of questions and prints how alike the cache thinks they are.
With --confirm it makes one short model call for each pair that scores between
CACHE_CONFIRM_FROM and CACHE_SIMILARITY.
"""
import argparse
import time

import numpy as np

import cache_layer
import config

# Pairs that mean the same thing. The cache SHOULD reuse the answer.
SAME = [
    ("How many days of annual leave does a full-time employee get?",
     "How many annual leave days do full-time staff receive?"),
    ("How many days of annual leave does a full-time employee get?",
     "What is the yearly holiday allowance for full-time workers?"),
    ("How do I claim travel expenses?",
     "What is the process for getting travel costs repaid?"),
    ("Who do I contact about a claim?",
     "Who should I ask if I have a question about my expenses claim?"),
    ("How many sick days are allowed each year?",
     "What is the annual sick leave allowance?"),
    ("When is the policy reviewed?",
     "In which month does the policy get reviewed?"),
]

# Pairs that look alike but need different answers. The cache must NOT reuse the answer.
DIFFERENT = [
    ("How many days of annual leave does a full-time employee get?",
     "How many days of sick leave does a full-time employee get?"),
    ("How many days of annual leave does a full-time employee get?",
     "How many unused leave days can be carried into the next year?"),
    ("How do I claim travel expenses?",
     "How do I claim sick leave?"),
    ("What is the daily limit for meals?",
     "What is the fare limit for flights?"),
    ("Within how many days must a claim be made?",
     "After how many days is a late claim not paid?"),
    ("Who do I contact about a claim?",
     "Who keeps the expense records?"),
]


def score(first: str, second: str) -> float:
    return float(np.dot(cache_layer._embed(first), cache_layer._embed(second)))


def result_at(threshold: float, same: list, different: list) -> tuple:
    """How many rewordings are caught, and how many different questions are wrongly matched."""
    return (sum(1 for value in same if value >= threshold),
            sum(1 for value in different if value >= threshold))


def test_double_check(same: list, different: list, pause: float) -> None:
    """Ask the cheaper model about every pair in the band the double-check would look at."""
    import pipeline   # imported here so the plain run stays free of model code

    low, high = min(config.CACHE_CONFIRM_FROM, config.CACHE_SIMILARITY), config.CACHE_SIMILARITY
    print("\n" + "=" * 64)
    print(f"Double-check test: pairs scoring from {low:.2f} up to {high:.2f}\n")

    def ask(pairs, scores, should_match):
        right = total = said_yes = 0
        for value, (a, b) in zip(scores, pairs):
            if not low <= value < high:
                continue
            total += 1
            try:
                said_same = pipeline.same_question(a, b)["same"]
            except Exception as error:
                print(f"  failed ({type(error).__name__})  {a}  <->  {b}")
                continue
            right += said_same == should_match
            said_yes += said_same
            mark = "ok   " if said_same == should_match else "WRONG"
            print(f"  {mark} said {'yes' if said_same else 'no '}  {value:.2f}  {a}  <->  {b}")
            time.sleep(pause)
        return right, total, said_yes

    print("Same meaning (the check should say yes)")
    same_right, same_total, same_yes = ask(SAME, same, True)
    print("Different meaning (the check should say no)")
    different_right, different_total, different_yes = ask(DIFFERENT, different, False)

    direct = sum(1 for value in same if value >= high)
    wrong_direct = sum(1 for value in different if value >= high)
    print(f"\nThe check was right on {same_right} of {same_total} rewordings "
          f"and {different_right} of {different_total} different questions.")
    # Only a "yes" reuses an answer. A failed check falls back to a normal call.
    print(f"With the double-check on, the cache would catch {direct + same_yes} of {len(same)} "
          f"rewordings and wrongly match {wrong_direct + different_yes} "
          f"of {len(different)} different questions.")
    if config.MOCK_LLM:
        print("Mock mode is on, so the check's answers are placeholders. Set MOCK_LLM=false to test it.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Find a good cache similarity setting.")
    parser.add_argument("--confirm", action="store_true",
                        help="also test the double-check with real model calls")
    parser.add_argument("--pause", type=float, default=7.0,
                        help="seconds to wait after each model call, for free-tier limits")
    args = parser.parse_args()

    same = [score(a, b) for a, b in SAME]
    different = [score(a, b) for a, b in DIFFERENT]

    print("Same meaning (should match)")
    for value, (a, b) in sorted(zip(same, SAME)):
        print(f"  {value:.2f}  {a}  <->  {b}")
    print("\nDifferent meaning (must not match)")
    for value, (a, b) in sorted(zip(different, DIFFERENT), reverse=True):
        print(f"  {value:.2f}  {a}  <->  {b}")

    lowest_same, highest_different = min(same), max(different)
    print("\n" + "=" * 64)
    print(f"Lowest score for a true rewording:     {lowest_same:.2f}")
    print(f"Highest score for a different question: {highest_different:.2f}")

    caught, wrong = result_at(config.CACHE_SIMILARITY, same, different)
    print(f"\nYour current setting, {config.CACHE_SIMILARITY:.2f}: catches {caught} of {len(same)} "
          f"rewordings, wrongly matches {wrong} of {len(different)} different questions.")

    if lowest_same > highest_different:
        suggestion = round((lowest_same + highest_different) / 2, 2)
        print(f"\nThe two groups do not overlap. Suggested CACHE_SIMILARITY: {suggestion:.2f}")
    else:
        # Safety first: the lowest setting that never matches a different question.
        suggestion = min(0.99, round(highest_different + 0.01, 2))
        caught, wrong = result_at(suggestion, same, different)
        print("\nThe two groups overlap, so no setting gets every pair right.")
        print(f"Safest setting: {suggestion:.2f}. It wrongly matches {wrong} different questions "
              f"and still catches {caught} of {len(same)} rewordings.")
        print("A wrong answer is worse than a missed saving, so prefer the safe setting.")
    print("\nThese are a dozen pairs about one sample document. Add pairs from your own "
          "questions before trusting the number.")

    if args.confirm:
        test_double_check(same, different, 0.0 if config.MOCK_LLM else args.pause)


if __name__ == "__main__":
    main()
