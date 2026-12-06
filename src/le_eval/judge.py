"""LLM-as-a-Judge wiring for Ragas with Lehmus AI models (design D2)."""
from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Any, Callable

from le_eval.config import JudgeSettings


MAX_TOKENS = 8192


@dataclass
class Judge:
    which: str
    model: str
    llm: Any
    embeddings: Any
    llm_uncached: Any = None  # for DiscreteMetric: its dynamic response model cannot be pickled by DiskCacheBackend


def build_judge(
    settings: JudgeSettings,
    which: str = "large",
    cache_dir: str | pathlib.Path = "cache/judge",
    llm_factory: Callable | None = None,
    embeddings_cls: Callable | None = None,
    sync_client: bool = False,
    keepalive: bool = True,
) -> Judge:
    """Create the Ragas LLM (temperature 0, disk-cached) and embeddings for the chosen Lehmus judge.

    sync_client=True uses a synchronous OpenAI client, needed by the TestsetGenerator, which runs its own
    event loop (as in docs/howtos/customizations/testgenerator/prechunked_data.md).
    """
    from openai import AsyncOpenAI, OpenAI

    if llm_factory is None:
        from ragas.llms import llm_factory
    if embeddings_cls is None:
        from ragas.embeddings import OpenAIEmbeddings as embeddings_cls
    from ragas.cache import DiskCacheBackend

    model = settings.large_model if which == "large" else settings.small_model
    if sync_client:
        client = OpenAI(base_url=settings.base_url, api_key=settings.api_key, timeout=180, max_retries=3)
    elif not keepalive:
        # Ragas' TestsetGenerator runs each stage in a fresh event loop; pooled connections from a closed
        # loop then fail with "Event loop is closed". No keep-alive = no connection reuse across loops.
        import httpx
        client = AsyncOpenAI(base_url=settings.base_url, api_key=settings.api_key, timeout=180, max_retries=3,
                             http_client=httpx.AsyncClient(limits=httpx.Limits(max_keepalive_connections=0),
                                                           timeout=180))
    else:
        client = AsyncOpenAI(base_url=settings.base_url, api_key=settings.api_key, timeout=180, max_retries=3)
    cache = DiskCacheBackend(cache_dir=str(pathlib.Path(cache_dir) / which))
    # max_tokens: GPT OSS 120B is a reasoning model whose hidden reasoning counts against the limit; Ragas'
    # default of 1024 truncated structured outputs (IncompleteOutputException).
    llm = llm_factory(model, provider="openai", client=client, cache=cache, temperature=0, max_tokens=MAX_TOKENS)
    llm_uncached = llm_factory(model, provider="openai", client=client, temperature=0, max_tokens=MAX_TOKENS)
    embeddings = embeddings_cls(client=client, model=settings.embed_model)
    return Judge(which=which, model=model, llm=llm, embeddings=embeddings, llm_uncached=llm_uncached)
