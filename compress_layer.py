import config

_compressor = None   # the compression model, loaded on first use


def _load():
    global _compressor
    if _compressor is None:
        from llmlingua import PromptCompressor
        _compressor = PromptCompressor(
            model_name="microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
            use_llmlingua2=True,
            device_map="cpu",   # "cuda" if you have an NVIDIA GPU
        )
    return _compressor


def shorten(context: str, rate=None, min_words=None) -> dict:
    """Compress long context. Short context comes back unchanged."""
    rate = config.COMPRESS_RATE if rate is None else float(rate)
    min_words = config.COMPRESS_MIN_WORDS if min_words is None else int(min_words)
    words = len(context.split())

    if words < min_words:
        reason = "no context" if not words else f"{words} words is under the {min_words}-word minimum"
        return {"text": context, "tokens_before": 0, "tokens_after": 0,
                "compressed": False, "reason": reason}

    result = _load().compress_prompt(context, rate=rate, force_tokens=["\n", "?"])
    return {
        "text": result["compressed_prompt"],
        "tokens_before": result["origin_tokens"],
        "tokens_after": result["compressed_tokens"],
        "compressed": True,
        "reason": f"kept about {round(rate * 100)}% of the tokens",
    }
