from llmlingua import PromptCompressor

import config

_compressor = PromptCompressor(
    model_name="microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
    use_llmlingua2=True,
    device_map="cpu",   # "cuda" if you have an NVIDIA GPU
)


def shorten(context: str) -> dict:
    """Compress long context. Short context comes back unchanged."""
    if len(context.split()) < config.COMPRESS_MIN_WORDS:
        return {"text": context, "tokens_before": 0, "tokens_after": 0}

    result = _compressor.compress_prompt(
        context,
        rate=config.COMPRESS_RATE,
        force_tokens=["\n", "?"],
    )
    return {
        "text": result["compressed_prompt"],
        "tokens_before": result["origin_tokens"],
        "tokens_after": result["compressed_tokens"],
    }