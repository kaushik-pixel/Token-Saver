# Token Saver

> A privacy and cost layer that sits between your apps and an AI model.

Before a question reaches the model, Token Saver hides personal details, reuses a saved
answer when it can, picks a suitable model, and shortens long context. A demo page shows
every step and what it saved.

## Results so far

Measured with `evaluate.py` on the built-in sample document, using a Gemini free-tier key.

| Measure | The plain way | With Token Saver |
| --- | --- | --- |
| Input tokens, 3 questions | 2,033 | 1,301 |
| Cost, by LiteLLM's price list | $0.000770 | $0.000538 |
| Answers containing the expected fact | 3 of 3 | 3 of 3 |

That is **36% fewer input tokens** with every answer intact, and a second model judged all
three pairs of answers to state the same facts. The saving here comes from compression alone:
the cache, the router and the relevance step were off. Three questions on one short document
is a small sample.

## How it works

```mermaid
flowchart LR
    Q(["Question and context"]) --> P["Privacy<br/>mask personal details"]
    P --> C{"Cache<br/>asked before?"}
    C -- "yes" --> H(["Saved answer<br/>no model call"])
    C -- "no" --> R["Router<br/>pick a model"]
    R --> X["Relevance and compression<br/>shorten context"]
    X --> M["Model call<br/>count tokens and cost"]
    M --> S["Restore<br/>real values back"]
    S --> L["Save and record"]
    L --> A(["Answer"])
```

| Step | File | What it does | Why it matters |
| --- | --- | --- | --- |
| 1. Privacy | `redact_layer.py` | Swaps emails, phone, card and ID numbers for placeholders such as `[EMAIL_1]`. Names are optional | The outside provider never receives the real details |
| 2. Cache | `cache_layer.py` | Compares the question, by meaning, with saved questions about the same document | A close match reuses the saved answer, so no model is called |
| 3. Router | `router_layer.py` | Chooses the strong or the cheaper model | Easy questions do not need the expensive model |
| 4a. Relevance (optional) | `select_layer.py` | Splits a long document into parts and keeps only those closest in meaning to the question | Most of a long document has nothing to do with any one question |
| 4b. Compression | `compress_layer.py` | Removes words the model can do without from what is left | Fewer input tokens are paid for |
| 5. Model call | `llm_layer.py` | Sends the text, retries when the provider is busy, can limit the answer length, counts tokens and cost | The only step that costs money |
| 6. Restore | `redact_layer.py` | Puts the real values back into the answer | The user sees a normal answer |
| 7. Save and record | `ledger.py` | Saves the answer and writes a usage record | Savings and spend can be reported per team |

`pipeline.py` runs the steps in order and returns a record of what each one did.

## What leaves your machine

```mermaid
sequenceDiagram
    participant App as Your app
    participant TS as Token Saver (your machine)
    participant AI as AI provider (outside)
    App->>TS: Write to priya@example.com about card 4111 1111 1111 1111
    Note over TS: mask, check the cache, shorten
    TS->>AI: Write to [EMAIL_1] about card [CARD_1]
    AI-->>TS: Dear [EMAIL_1], your card [CARD_1] ...
    Note over TS: put the real values back
    TS-->>App: Dear priya@example.com, your card 4111 1111 1111 1111 ...
```

| Place | Sees the real details? | Reason |
| --- | --- | --- |
| Token Saver and its steps | Yes | It runs on your machine and must read the text to mask it |
| The outside AI provider | No | It receives placeholders only, when privacy is on |
| The usage record, `ledger.db` | No | It stores the masked question and counts |
| The cache, `cache.db` | Only what masking missed | Saved answers keep their placeholders when privacy is on. The file still holds question text, so keep it private |

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
cp .env.example .env               # then put your own key and model names in .env
```

```bash
python test_redaction.py           # checks the privacy layer, needs no key
python main.py                     # runs five sample questions in the terminal
streamlit run app.py               # opens the demo page
```

Keep `MOCK_LLM=true` while building: no model is called and nothing is spent.
After changing `.env`, stop the page with Ctrl+C and start it again.

## The demo page

The page has three tabs: **Ask**, **How it works** and **Usage**.

For every question the Ask tab shows:

- tokens and cost without Token Saver, with it, and the difference
- a table of every step, with what it did and how long it took
- the context as it was, after masking, and as sent, with removed text struck through
- which parts of the document were kept or dropped, with their scores
- the exact text the model received
- the saved question a cache hit matched, and its similarity score
- optionally, the real baseline answer and a check that the two answers agree

The sidebar switches each step on or off for the next question.

### A three-minute demo

1. Click **Load the sample document**, then **Ask**. The context is masked and shortened.
2. Change the question to "How many annual leave days do full-time staff receive?" and ask again. It is answered from the cache.
3. Switch on **Relevance** in the sidebar and ask something new. Only the matching parts are sent.

## Example output

`python main.py` prints one block like this for each question, with your own token counts.

```text
[model] How many days of annual leave does a full-time employee get?
    1. Privacy           masked             2 EMAIL, 1 CARD, 1 PAN, 1 PHONE replaced with placeholders
    2. Cache             miss               nothing is saved for this document yet
    3. Router            <strong model>     router is off, so the strong model is used
    4a. Relevance        off                switched off for this question
    4b. Compression      shortened          context cut from ... to ... tokens (kept about 50% of the tokens)
    5. Model call        answered           ... tokens sent, ... tokens returned
    6. Restore           restored           placeholders in the answer were swapped back
    7. Save and record   saved to cache     the answer is saved with its placeholders
```

## Measuring it

`evaluate.py` answers a fixed set of questions twice, once the plain way (strong model, full
context) and once through Token Saver, then compares tokens, cost and the answers.

```bash
python evaluate.py --limit 3            # a short first run
python evaluate.py                      # all twelve built-in questions
python evaluate.py --limit 3 --select   # the same, with the relevance step on
python evaluate.py --questions my_questions.json --context my_document.txt
```

It prints a headline, lists any question where the expected fact was lost, and saves every
answer to `eval_results.csv`. The cache is off during evaluation, so every run is measured
the same way.

`calibrate_cache.py` helps choose `CACHE_SIMILARITY`. It scores pairs of questions that mean
the same thing and pairs that only look alike, then suggests a setting. It calls no AI model.

```bash
python calibrate_cache.py
```

## Settings

All settings live in `.env`. Each step can also be switched per question from the sidebar.

| Setting | Default | Meaning |
| --- | --- | --- |
| `STRONG_MODEL`, `WEAK_MODEL` | none | Model names in LiteLLM's `provider/model` form |
| `MOCK_LLM` | `false` | `true` returns placeholder answers without calling a model |
| `USE_REDACTION` | `true` | Mask personal details |
| `USE_NAME_MODEL` | `false` | Also mask people's names (needs `presidio-analyzer`) |
| `USE_CACHE` | `true` | Reuse saved answers |
| `CACHE_SIMILARITY` | `0.90` | How alike two questions must be, from 0 to 1 |
| `USE_SELECTION` | `false` | Send only the parts of a long document that match the question |
| `SELECT_TOP_K` | `3` | How many parts to keep |
| `SELECT_MIN_WORDS` | `300` | Shorter context is left whole |
| `USE_COMPRESSION` | `true` | Shorten long context |
| `COMPRESS_RATE` | `0.5` | Share of the context to keep |
| `COMPRESS_MIN_WORDS` | `200` | Shorter context is sent unchanged |
| `ROUTER_MODE` | `off` | `off`, `simple` (built-in rules) or `routellm` |
| `MAX_OUTPUT_TOKENS` | `0` | Longest answer allowed, in tokens. `0` means no limit |
| `CONCISE_ANSWERS` | `false` | `true` asks the model to be brief |
| `REASONING_EFFORT` | empty | `none`, `low`, `medium` or `high`. Empty keeps the provider's default |
| `CACHE_CONFIRM` | `false` | `true` asks the cheaper model to confirm matches that score a little lower |
| `CACHE_CONFIRM_FROM` | `0.70` | Lowest score worth checking |

## Project layout

```text
Token-Saver/
├── app.py               the demo page
├── pipeline.py          runs the steps in order
├── redact_layer.py      step 1 and step 6: mask and restore
├── cache_layer.py       step 2: semantic cache
├── router_layer.py      step 3: model choice
├── select_layer.py      step 4a: keep only the matching parts (optional)
├── compress_layer.py    step 4b: context compression
├── llm_layer.py         step 5: the model call
├── ledger.py            step 7: usage records
├── config.py            reads the settings
├── sample_data.py       a made-up document for the demo
├── main.py              terminal run
├── evaluate.py          measures the saving and checks the answers
├── calibrate_cache.py   helps choose the cache similarity setting
├── test_redaction.py    privacy layer check
├── service.py           HTTP endpoint (no login; keep it local)
├── requirements.txt
└── .env.example
```

## Built with

[LiteLLM](https://github.com/BerriAI/litellm) for model calls and prices,
[LLMLingua](https://github.com/microsoft/LLMLingua) for compression,
[GPTCache](https://github.com/zilliztech/GPTCache) for its embedding model,
[Streamlit](https://streamlit.io) for the page, and optionally
[Presidio](https://github.com/microsoft/presidio) for names and
[RouteLLM](https://github.com/lm-sys/RouteLLM) for routing.

## Limits

- The privacy layer does not catch everything. Unusual formats pass through, and names are the least reliable type.
- Masking can break a task that needs the real value, such as working out an age from a date of birth.
- The relevance step can drop the part that held the answer. Requests for a summary or a translation are sent whole.
- Savings depend on the traffic: the cache helps only when questions repeat, and compression only when context is long.
- This is a proof of concept. It is an extra safeguard, not proof of compliance.

## Testing status

Run for real on macOS with Python 3.9 and a Gemini free-tier key: the demo page, privacy
masking, the cache, compression, the model call and the evaluation script.

Not yet run for real: the relevance step, the answer-length settings, name masking with
Presidio, and the RouteLLM router. These were only run against stand-ins.
