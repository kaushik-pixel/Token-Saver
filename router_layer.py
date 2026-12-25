import config

_controller = None   # RouteLLM, loaded only when that mode is used

# Words that usually mean the question needs reasoning, not a lookup.
HARD_WORDS = (
    "why", "explain", "compare", "analyse", "analyze", "design", "step by step",
    "prove", "derive", "evaluate", "trade-off", "tradeoff", "strategy", "debug",
    "calculate", "write code", "pros and cons", "recommend",
)
LONG_QUESTION_WORDS = 25


def _simple(question: str) -> dict:
    """Built-in rules: long questions and reasoning words go to the strong model."""
    lowered = question.lower()
    words = len(lowered.split())
    found = [word for word in HARD_WORDS if word in lowered]
    if found:
        return {"model": config.STRONG_MODEL, "reason": f"asks to '{found[0]}', which needs reasoning"}
    if words > LONG_QUESTION_WORDS:
        return {"model": config.STRONG_MODEL, "reason": f"long question ({words} words)"}
    return {"model": config.WEAK_MODEL, "reason": f"short lookup-style question ({words} words)"}


def _routellm(question: str) -> dict:
    global _controller
    if _controller is None:
        from routellm.controller import Controller
        _controller = Controller(
            routers=["mf"], strong_model=config.STRONG_MODEL, weak_model=config.WEAK_MODEL
        )
    model = _controller.route(prompt=question, router="mf", threshold=config.ROUTER_THRESHOLD)
    return {"model": model, "reason": f"RouteLLM score against threshold {config.ROUTER_THRESHOLD}"}


def decide(question: str, mode=None) -> dict:
    """Choose a model for this question and say why."""
    mode = (mode or config.ROUTER_MODE or "off").lower()
    if mode == "simple":
        choice = _simple(question)
    elif mode == "routellm":
        try:
            choice = _routellm(question)
        except Exception as error:
            choice = {"model": config.STRONG_MODEL,
                      "reason": f"RouteLLM unavailable ({type(error).__name__}); used the strong model"}
    else:
        mode = "off"
        choice = {"model": config.STRONG_MODEL, "reason": "router is off, so the strong model is used"}
    choice["mode"] = mode
    return choice


def pick_model(question: str) -> str:
    """Return only the model name. Kept for older code."""
    return decide(question)["model"]
