import config

_controller = None
if config.USE_ROUTER:
    from routellm.controller import Controller

    _controller = Controller(
        routers=["mf"],
        strong_model=config.STRONG_MODEL,
        weak_model=config.WEAK_MODEL,
    )


def pick_model(question: str) -> str:
    """Return the name of the model that should answer this question."""
    if _controller is None:
        return config.STRONG_MODEL   # router off: always the strong model
    return _controller.route(
        prompt=question,
        router="mf",
        threshold=config.ROUTER_THRESHOLD,
    )