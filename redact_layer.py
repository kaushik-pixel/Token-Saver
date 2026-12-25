"""Privacy layer: swap personal details for placeholders before text leaves this machine."""
import re

import config

# Details with a fixed shape. Order matters: the stricter patterns run first.
PATTERNS = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("CARD", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b")),
    ("AADHAAR", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("PHONE", re.compile(r"(?<![\w-])\+?\d[\d ()-]{8,16}\d(?![\w-])")),
]

_analyzer = None        # the name-finding model, loaded on first use
name_model_error = ""   # set when names were requested but the model could not be used


def _looks_real(kind: str, value: str) -> bool:
    """Reject look-alikes, such as a date that resembles a phone number."""
    if kind == "PHONE":
        return 10 <= sum(ch.isdigit() for ch in value) <= 13
    return True


def _placeholder(kind: str, value: str, table: dict) -> str:
    """Return the placeholder for this value, creating one if it is new."""
    for name, original in table.items():
        if original == value:
            return name
    number = 1 + sum(1 for name in table if name.startswith(f"[{kind}_"))
    name = f"[{kind}_{number}]"
    table[name] = value
    return name


def _find_names(text: str) -> list:
    """People's names, found by a model that runs on this machine."""
    global _analyzer
    if _analyzer is None:
        from presidio_analyzer import AnalyzerEngine
        _analyzer = AnalyzerEngine()
    found = _analyzer.analyze(text=text, entities=["PERSON"], language="en")
    names = {text[item.start:item.end] for item in found if item.score >= 0.5}
    return sorted(names, key=len, reverse=True)   # longest first: full name before first name


def mask(text: str, table: dict, names=None) -> str:
    """Swap personal details for placeholders. The table remembers what each one stands for."""
    global name_model_error
    if not text:
        return text
    for kind, pattern in PATTERNS:
        def swap(match, kind=kind):
            value = match.group(0)
            return _placeholder(kind, value, table) if _looks_real(kind, value) else value
        text = pattern.sub(swap, text)

    use_names = config.USE_NAME_MODEL if names is None else names
    if use_names:
        try:
            for name in _find_names(text):
                text = text.replace(name, _placeholder("PERSON", name, table))
            name_model_error = ""
        except Exception as error:
            name_model_error = f"name model not available ({type(error).__name__})"
    return text


def restore(text: str, table: dict) -> str:
    """Put the real values back into the model's answer."""
    for name, original in table.items():
        text = text.replace(name, original)
        bare = name.strip("[]")                       # the model sometimes drops the brackets
        text = re.sub(rf"\b{bare}\b", lambda _: original, text)
    return text


def counts(table: dict) -> dict:
    """How many items were masked, by type. Never the values themselves."""
    totals = {}
    for name in table:
        kind = name.strip("[]").rsplit("_", 1)[0]
        totals[kind] = totals.get(kind, 0) + 1
    return totals
