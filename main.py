import ledger
import pipeline

with open("policy.txt", encoding="utf-8") as f:
    policy = f.read()   # any long text file

questions = [
    "How many days of annual leave do employees get?",
    "How many annual leave days do employees get?",   # same meaning
    "How do I claim travel expenses?",
]

for q in questions:
    out = pipeline.answer(q, context=policy, team="hr-bot", scope="policy-v1")
    print(f"[{out['source']}] {q}\n    {out['answer']}\n")

print(ledger.summary())
print(ledger.by_team())