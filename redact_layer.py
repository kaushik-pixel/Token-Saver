"""Privacy layer: swap personal details for placeholders before text leaves this machine."""
import re

import config

# Details with a fixed shape. Order matters: the most recognisable shapes run first, so that
# two numbers written side by side are not cut in the wrong place.
PATTERNS = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("CARD", re.compile(r"\b3[47]\d{2}[ -]?\d{6}[ -]?\d{5}\b")),                                  # 15-digit cards
    ("PHONE", re.compile(r"(?<![\w.])(?:\+?\d{1,3}\.)?\d{3}\.\d{3}\.\d{4}(?!\w)(?!\.\d)")),       # 843.555.1234
    ("PHONE", re.compile(r"(?<![\w-])\+\d[\d ()-]{8,16}\d(?![\w-])")),                             # +91 98765 43210
    ("PHONE", re.compile(r"(?<![\w-])\(\d{2,5}\)[ -]?\d[\d -]{5,11}\d(?![\w-])(?![ -]?\d{4}\b)")),  # (020) 7946 0958
    ("GROUPS", re.compile(r"\b\d{4}(?:[ -]\d{4}){2,}\b")),                                        # 4111 1111 1111 1111
    ("CARD", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b")),
    ("AADHAAR", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?<![\w-])\+?\d[\d ()-]{8,16}\d(?![\w-])")),
]

_DIGIT_GROUP = re.compile(r"\+?\d+")
_PLACEHOLDER = re.compile(r"\[\s*([A-Za-z]+)[_ ]?(\d+)\s*\]|\b([A-Z]+_\d+)\b")

_analyzer = None        # the name-finding model, loaded on first use
name_model_error = ""   # set when names were requested but the model could not be used


def _placeholder(kind: str, value: str, table: dict) -> str:
    """Return the placeholder for this value, creating one if it is new."""
    for name, original in table.items():
        if original == value:
            return name
    number = 1 + sum(1 for name in table if name.startswith(f"[{kind}_"))
    name = f"[{kind}_{number}]"
    table[name] = value
    return name


def _phone_inside(value: str):
    """Several numbers ran together. Return (start, end) of the phone number among them, or None."""
    groups = [(found.start(), found.end(), sum(ch.isdigit() for ch in found.group(0)))
              for found in _DIGIT_GROUP.finditer(value)]
    best, best_score = None, None
    for first in range(len(groups)):
        total = 0
        for last in range(first, len(groups)):
            total += groups[last][2]
            if total > 13:
                break
            if total < 10:
                continue
            # A phone number is usually written with one kind of separator all the way through.
            gaps = {value[groups[index][1]:groups[index + 1][0]] for index in range(first, last)}
            score = (len(gaps) <= 1, value[groups[first][0]] == "+", -first, total)
            if best_score is None or score > best_score:
                best, best_score = (groups[first][0], groups[last][1]), score
    return best


def _mask_groups(value: str, table: dict) -> str:
    """Four-digit groups in a row: a card number is four groups, an Aadhaar number is three."""
    groups = list(re.finditer(r"\d{4}", value))
    count = len(groups)
    if count == 5:
        sizes = [5]   # cannot be split into fours and threes, so the whole run is masked as one
    else:
        fours = next(n for n in range(count // 4, -1, -1) if (count - 4 * n) % 3 == 0)
        sizes = [4] * fours + [3] * ((count - 4 * fours) // 3)
    pieces, first, position = [], 0, 0
    for size in sizes:
        start, end = groups[first].start(), groups[first + size - 1].end()
        pieces.append(value[position:start])
        pieces.append(_placeholder("AADHAAR" if size == 3 else "CARD", value[start:end], table))
        first, position = first + size, end
    return "".join(pieces)


def _mask_phones(text: str, pattern, table: dict) -> str:
    """Mask phone numbers: 10 to 13 digits. Dates and short numbers are left alone."""
    pieces, position = [], 0
    while True:
        match = pattern.search(text, position)
        if not match:
            break
        value = match.group(0)
        digits = sum(ch.isdigit() for ch in value)
        found = (0, len(value)) if 10 <= digits <= 13 else None
        if digits > 13:
            # A phone number written next to another number, such as a year: mask only the phone.
            found = _phone_inside(value)
        if found:
            start, end = match.start() + found[0], match.start() + found[1]
            pieces.append(text[position:start])
            pieces.append(_placeholder("PHONE", text[start:end], table))
        else:
            # Not a phone number. Step past its first group of digits only, because a real
            # phone number may start later in the same run, as in "12 - (020) 7946 0958".
            end = match.start() + _DIGIT_GROUP.search(value).end()
            pieces.append(text[position:end])
        position = end
    pieces.append(text[position:])
    return "".join(pieces)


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
        if kind == "PHONE":
            text = _mask_phones(text, pattern, table)
        elif kind == "GROUPS":
            text = pattern.sub(lambda match: _mask_groups(match.group(0), table), text)
        else:
            text = pattern.sub(lambda match, kind=kind: _placeholder(kind, match.group(0), table), text)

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
    """Put the real values back into the model's answer, in a single pass."""
    if not table or not text:
        return text

    def swap(match):
        if match.group(1):
            name = f"[{match.group(1).upper()}_{match.group(2)}]"   # [EMAIL_1], [email 1], [ EMAIL_1 ]
        else:
            name = f"[{match.group(3)}]"                             # the model dropped the brackets
        return table.get(name, match.group(0))

    return _PLACEHOLDER.sub(swap, text)


def counts(table: dict) -> dict:
    """How many items were masked, by type. Never the values themselves."""
    totals = {}
    for name in table:
        kind = name.strip("[]").rsplit("_", 1)[0]
        totals[kind] = totals.get(kind, 0) + 1
    return totals
