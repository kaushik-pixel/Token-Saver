# Token Saver

> A privacy and cost layer that sits between your apps and an AI model.

Before a question reaches the model, Token Saver hides personal details, reuses a saved
answer when it can, picks a suitable model, and shortens long context. A demo page shows
every step and what it saved.

## How it works

```mermaid
flowchart LR
    Q(["Question and context"]) --> P["Privacy<br/>mask personal details"]
    P --> C{"Cache<br/>asked before?"}
    C -- "yes" --> H(["Saved answer<br/>no model call"])
    C -- "no" --> R["Router<br/>pick a model"]
    R --> X["Compression<br/>shorten context"]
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
| 4. Compression | `compress_layer.py` | Removes words the model can do without from long context | Fewer input tokens are paid for |
| 5. Model call | `llm_layer.py` | Sends the text, retries when the provider is busy, counts tokens and cost | The only step that costs money |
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
- a table of the seven steps, with what each one did and how long it took
- the context as it was, after masking, and as sent, with removed words struck through
- the exact text the model received
- the closest saved question and its similarity score
- optionally, the real baseline answer and a check that the two answers agree

The sidebar switches each step on or off for the next question.

### A three-minute demo

1. Click **Load the sample document**, then **Ask**. The context is masked and shortened.
2. Change the question to "How many annual leave days do full-time staff receive?" and ask again. It is answered from the cache.
3. Switch compression off in the sidebar and ask something new. The token count goes back up.

## Example output

`python main.py` prints one block like this for each question. Your numbers will differ.

```text
[model] How many days of annual leave does a full-time employee get?
    1. Privacy           masked             2 EMAIL, 1 CARD, 1 PAN, 1 PHONE replaced with placeholders
    2. Cache             miss               nothing is saved for this document yet
    3. Router            <strong model>     router is off, so the strong model is used
    4. Compression       shortened          context cut from 419 to 281 tokens (kept about 50% of the tokens)
    5. Model call        answered           406 tokens sent, 14 tokens returned
    6. Restore           restored           placeholders in the answer were swapped back
    7. Save and record   saved to cache     the usage record stores the masked question, never the personal details
    tokens without help: 549   tokens sent: 406
```
## Measuring it

`evaluate.py` answers a fixed set of questions twice, once the plain way (strong model, full
context) and once through Token Saver, then compares tokens, cost and the answers.

```bash
python evaluate.py --limit 3       # a short first run
python evaluate.py                 # all twelve built-in questions
python evaluate.py --questions my_questions.json --context my_document.txt
```

It prints a headline such as "25% fewer input tokens, and 11 of 12 answers kept the expected
fact", lists any question where the fact was lost, and saves every answer to `eval_results.csv`.
The cache is off during evaluation, so the figure reflects compression, routing and masking.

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
| `USE_COMPRESSION` | `true` | Shorten long context |
| `COMPRESS_RATE` | `0.5` | Share of the context to keep |
| `COMPRESS_MIN_WORDS` | `200` | Shorter context is sent unchanged |
| `ROUTER_MODE` | `off` | `off`, `simple` (built-in rules) or `routellm` |
| `MAX_OUTPUT_TOKENS` | `0` | Longest answer allowed, in tokens. `0` means no limit |
| `CONCISE_ANSWERS` | `false` | `true` asks the model to be brief |
| `REASONING_EFFORT` | empty | `none`, `low`, `medium` or `high`. Empty keeps the provider's default |

## Project layout

```text
Token-Saver/
├── app.py               the demo page
├── pipeline.py          runs the seven steps in order
├── redact_layer.py      step 1 and step 6: mask and restore
├── cache_layer.py       step 2: semantic cache
├── router_layer.py      step 3: model choice
├── compress_layer.py    step 4: context compression
├── llm_layer.py         step 5: the model call
├── ledger.py            step 7: usage records
├── config.py            reads the settings
├── sample_data.py       a made-up document for the demo
├── main.py              terminal run
├── service.py           HTTP endpoint (no login; keep it local)
├── test_redaction.py    privacy layer check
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
- Savings depend on the traffic: the cache helps only when questions repeat, and compression only when context is long.
- This is a proof of concept. It is an extra safeguard, not proof of compliance.

## Testing status

The privacy layer was run for real on made-up records. The pipeline and the page logic were
run against stand-ins for the model, the embedding model, the compressor and Streamlit.
