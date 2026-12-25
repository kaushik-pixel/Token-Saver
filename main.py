"""Try the pipeline from the terminal: python main.py"""
import ledger
import pipeline
from sample_data import SAMPLE_CONTEXT, SAMPLE_QUESTIONS

for question in SAMPLE_QUESTIONS:
    out = pipeline.answer(question, context=SAMPLE_CONTEXT, team="hr-bot")
    print(f"[{out['source']}] {question}")
    for step in out["steps"]:
        print(f"    {step['step']:<20} {step['result']:<18} {step['detail']}")
    print(f"    tokens without help: {out['baseline_tokens']:,}   tokens sent: {out['input_tokens']:,}")
    print(f"    answer: {out['answer'][:200]}\n")

print("totals:", ledger.summary())
print("tokens:", ledger.saving_totals())
print("masked:", ledger.redaction_totals())
