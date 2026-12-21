
import os

from dotenv import load_dotenv


load_dotenv()


def _flag(name: str) -> bool:
    return (
        os.getenv(name, "false")
        .split("#")[0]
        .strip()
        .lower()
        == "true"
    )


STRONG_MODEL = os.environ["STRONG_MODEL"]
WEAK_MODEL = os.environ["WEAK_MODEL"]

USE_ROUTER = _flag("USE_ROUTER")
MOCK_LLM = _flag("MOCK_LLM")

CACHE_THRESHOLD = float(
    os.getenv("CACHE_THRESHOLD", "0.8")
)

COMPRESS_RATE = float(
    os.getenv("COMPRESS_RATE", "0.5")
)

COMPRESS_MIN_WORDS = int(
    os.getenv("COMPRESS_MIN_WORDS", "200")
)

ROUTER_THRESHOLD = float(
    os.getenv("ROUTER_THRESHOLD", "0.11593")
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
    "unless it is genuinely necessary to answer the question."
)
