import math
import os

from dotenv import load_dotenv

load_dotenv()


def _text(name: str, default: str = "") -> str:
    """Read a setting, ignoring anything after a # on the same line."""
    return os.getenv(name, default).split("#")[0].strip()


def _flag(name: str, default: str = "false") -> bool:
    """Read an on/off setting. A blank or unreadable value falls back to the default."""
    raw = _text(name, default).lower()
    if raw in ("true", "yes", "on", "1"):
        return True
    if raw in ("false", "no", "off", "0"):
        return False
    if raw:
        print(f"Warning: {name}={raw!r} in .env is not true or false. Using {default}.")
    return default == "true"


def _number(name: str, default: str, kind=float):
    """Read a number. A blank or unreadable value falls back to the default."""
    raw = _text(name, default)
    try:
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(raw)
        return kind(value)
    except ValueError:
        if raw:
            print(f"Warning: {name}={raw!r} in .env is not a number. Using {default}.")
        return kind(float(default))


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
ROUTER_THRESHOLD = _number("ROUTER_THRESHOLD", "0.11593")

# How alike two questions must be (0 to 1) before a saved answer is reused.
CACHE_SIMILARITY = _number("CACHE_SIMILARITY", "0.90")

# Double-check: when a saved question is close but below CACHE_SIMILARITY, ask the cheaper
# model whether the two questions are the same, and reuse the answer only on a yes.
CACHE_CONFIRM = _flag("CACHE_CONFIRM")
CACHE_CONFIRM_FROM = _number("CACHE_CONFIRM_FROM", "0.70")   # lowest score worth checking

# Relevance: send only the parts of a long document that match the question.
USE_SELECTION = _flag("USE_SELECTION")
SELECT_TOP_K = _number("SELECT_TOP_K", "3", int)           # how many parts to keep
SELECT_MIN_WORDS = _number("SELECT_MIN_WORDS", "300", int)  # shorter context is left whole

COMPRESS_RATE = _number("COMPRESS_RATE", "0.5")
COMPRESS_MIN_WORDS = _number("COMPRESS_MIN_WORDS", "200", int)

REQUEST_TIMEOUT = _number("REQUEST_TIMEOUT", "90", int)

# Output. Providers charge more for each token the model writes than for each token you send.
MAX_OUTPUT_TOKENS = _number("MAX_OUTPUT_TOKENS", "0", int)   # 0 = no limit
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
