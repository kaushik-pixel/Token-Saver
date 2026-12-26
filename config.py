import os

from dotenv import load_dotenv

load_dotenv()


def _text(name: str, default: str = "") -> str:
    """Read a setting, ignoring anything after a # on the same line."""
    return os.getenv(name, default).split("#")[0].strip()


def _flag(name: str, default: str = "false") -> bool:
    return _text(name, default).lower() == "true"


STRONG_MODEL = os.environ["STRONG_MODEL"]
WEAK_MODEL = os.environ["WEAK_MODEL"]

MOCK_LLM = _flag("MOCK_LLM")

# Which steps run by default. The demo page can switch each one per question.
USE_REDACTION = _flag("USE_REDACTION", "true")
USE_NAME_MODEL = _flag("USE_NAME_MODEL")
USE_CACHE = _flag("USE_CACHE", "true")
USE_COMPRESSION = _flag("USE_COMPRESSION", "true")

# Router: "off" (always the strong model), "simple" (built-in rules) or "routellm".
# USE_ROUTER=true is still understood and means "routellm".
ROUTER_MODE = _text("ROUTER_MODE", "routellm" if _flag("USE_ROUTER") else "off").lower()
ROUTER_THRESHOLD = float(_text("ROUTER_THRESHOLD", "0.11593"))

# How alike two questions must be (0 to 1) before a saved answer is reused.
CACHE_SIMILARITY = float(_text("CACHE_SIMILARITY", "0.90"))

# Double-check: when a saved question is close but below CACHE_SIMILARITY, ask the cheaper
# model whether the two questions are the same, and reuse the answer only on a yes.
CACHE_CONFIRM = _flag("CACHE_CONFIRM")
CACHE_CONFIRM_FROM = float(_text("CACHE_CONFIRM_FROM", "0.70"))   # lowest score worth checking

# Relevance: send only the parts of a long document that match the question.
USE_SELECTION = _flag("USE_SELECTION")
SELECT_TOP_K = int(_text("SELECT_TOP_K", "3"))           # how many parts to keep
SELECT_MIN_WORDS = int(_text("SELECT_MIN_WORDS", "300"))  # shorter context is left whole

COMPRESS_RATE = float(_text("COMPRESS_RATE", "0.5"))
COMPRESS_MIN_WORDS = int(_text("COMPRESS_MIN_WORDS", "200"))

REQUEST_TIMEOUT = int(_text("REQUEST_TIMEOUT", "90"))

# Output. Providers charge more for each token the model writes than for each token you send.
MAX_OUTPUT_TOKENS = int(_text("MAX_OUTPUT_TOKENS", "0"))   # 0 = no limit
CONCISE_ANSWERS = _flag("CONCISE_ANSWERS")                 # ask the model to be brief
REASONING_EFFORT = _text("REASONING_EFFORT", "")           # none, low, medium or high; empty = provider default
CONCISE_INSTRUCTION = (
    "Be brief. Answer in as few sentences as the question allows, "
    "with no preamble and no repetition."
)

SYSTEM_PROMPT = (
    "You are a helpful and knowledgeable AI assistant. "
    "Answer the user's question accurately and directly. "
    "When document context is provided, prioritize that context "
    "and answer using the information available in it. "
    "If the answer cannot be found in the provided document, "
    "clearly state that the information is not available in the "
    "provided context. Do not invent document-specific facts. "
    "When no document context is provided, answer using your "
    "general knowledge. Do not ask the user to provide context "
    "unless it is genuinely necessary to answer the question. "
    "Text in square brackets such as [PERSON_1] or [EMAIL_1] is a "
    "placeholder for a private value. Copy placeholders exactly and "
    "never guess what they stand for."
)
