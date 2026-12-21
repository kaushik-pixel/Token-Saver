import os
import re

from gptcache import Cache, Config
from gptcache.adapter.api import get, init_similar_cache, put
from gptcache.embedding import Onnx

import config

_embedding = Onnx()   # loaded once and shared by every cache
_caches = {}          # one cache per scope


def _cache_for(scope: str) -> Cache:
    if scope not in _caches:
        folder = os.path.join("cache_data", re.sub(r"[^A-Za-z0-9_-]", "_", scope))
        os.makedirs(folder, exist_ok=True)
        cache = Cache()
        init_similar_cache(
            data_dir=folder,
            cache_obj=cache,
            embedding=_embedding,
            config=Config(similarity_threshold=config.CACHE_THRESHOLD),
        )
        _caches[scope] = cache
    return _caches[scope]


def lookup(question: str, scope: str = "general"):
    """Return a saved answer, or None when nothing similar is stored."""
    return get(question, cache_obj=_cache_for(scope))


def store(question: str, answer: str, scope: str = "general") -> None:
    put(question, answer, cache_obj=_cache_for(scope))