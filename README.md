Token Saver

A small service that sits between an app and an AI model. Before a question reaches the model it hides personal details, reuses a saved answer when it can, picks a suitable model and shortens long context. A demo page shows every step.

Setup
bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
cp .env.example .env               # then put your own key and model names in .env
Run
bash
python test_redaction.py           # checks the privacy layer, needs no key
python main.py                     # runs five sample questions in the terminal
streamlit run app.py               # the demo page

Keep MOCK_LLM=true while building. No model is called and nothing is spent. After changing .env, stop the page with Ctrl+C and start it again.

The seven steps
Step	File	What it does
1. Privacy	redact_layer.py	Swaps emails, phone, card and ID numbers (and names, optionally) for placeholders
2. Cache	cache_layer.py	Reuses the saved answer when a question with the same meaning was asked about the same document
3. Router	router_layer.py	Chooses the strong or the cheaper model
4. Compression	compress_layer.py	Removes words the model can do without from long context
5. Model call	llm_layer.py	Sends the text, retries when the provider is busy, counts tokens and cost
6. Restore	redact_layer.py	Puts the real values back into the answer
7. Save and record	ledger.py	Saves the answer and writes a usage record

pipeline.py runs the steps in order and returns a record of what each one did. app.py is the demo page. service.py exposes the pipeline over HTTP.

Settings (.env)
Setting	Default	Meaning
STRONG_MODEL, WEAK_MODEL	none	Model names in LiteLLM's provider/model form
MOCK_LLM	false	true returns placeholder answers without calling a model
USE_REDACTION	true	Mask personal details
USE_NAME_MODEL	false	Also mask people's names (needs presidio-analyzer)
USE_CACHE	true	Reuse saved answers
CACHE_SIMILARITY	0.90	How alike two questions must be, from 0 to 1
USE_COMPRESSION	true	Shorten long context
COMPRESS_RATE	0.5	Share of the context to keep
COMPRESS_MIN_WORDS	200	Shorter context is sent unchanged
ROUTER_MODE	off	off, simple (built-in rules) or routellm

Every step can also be switched on or off per question from the page's sidebar.

Data files

ledger.db holds usage records and cache.db holds saved answers. Saved answers contain the real values, so treat cache.db as private. Both are in .gitignore.

What has been tested

The privacy layer was run for real on made-up records. The pipeline and the page logic were run against stand-ins for the model, the embedding model, the compressor and Streamlit. The real libraries and a real provider were not run. Treat the first real run as a test.
