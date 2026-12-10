import argparse
import json
from types import SimpleNamespace

import pytest

import extract_pipeline as ep
from qgent.llm_cache import CACHE_VERSION, ResponseCache, cache_key


def test_key_covers_every_input_that_changes_the_completion():
    base = dict(
        model="m",
        system="s",
        user="u",
        temperature=0.0,
        max_tokens=100,
    )
    key = cache_key(**base)

    assert cache_key(**base) == key
    assert cache_key(**{**base, "model": "other"}) != key
    assert cache_key(**{**base, "system": "s2"}) != key
    assert cache_key(**{**base, "user": "u2"}) != key
    assert cache_key(**{**base, "max_tokens": 101}) != key
    assert cache_key(**{**base, "extra": {"enable_thinking": False}}) != key


def test_roundtrip_and_miss(tmp_path):
    cache = ResponseCache(tmp_path)
    key = cache_key(
        model="m", system="s", user="u", temperature=0.0, max_tokens=10
    )

    assert cache.get(key) is None
    assert cache.put(key, "answer", model="m") is True
    assert cache.get(key) == "answer"
    assert cache.stats() == {"hits": 1, "misses": 1}


def test_corrupt_and_stale_entries_miss(tmp_path):
    cache = ResponseCache(tmp_path)
    key = cache_key(
        model="m", system="s", user="u", temperature=0.0, max_tokens=10
    )
    path = cache.path_for(key)
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    assert cache.get(key) is None

    # An entry written under an older cache schema must not be served.
    path.write_text(
        json.dumps({"version": CACHE_VERSION - 1, "content": "old"}),
        encoding="utf-8",
    )
    assert cache.get(key) is None


def _response(text):
    return SimpleNamespace(
        status_code=200,
        usage=None,
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
    )


def test_llm_client_serves_repeat_calls_from_disk(tmp_path, monkeypatch):
    calls = []
    budget = []

    def create(**kwargs):
        calls.append(kwargs)
        return _response("hello")

    monkeypatch.setattr(ep, "Completions", SimpleNamespace(create=create))
    cache = ResponseCache(tmp_path)
    client = ep.LLMClient(
        "http://example.invalid",
        "key",
        "model",
        timeout=5,
        max_retries=0,
        max_tokens=100,
        before_request=lambda: budget.append(1),
        cache=cache,
    )

    assert client.complete("system", "user") == "hello"
    assert client.complete("system", "user") == "hello"

    assert len(calls) == 1
    # A cache hit makes no API request, so it must not consume the budget.
    assert len(budget) == 1
    assert cache.stats() == {"hits": 1, "misses": 1}


def test_llm_client_misses_when_the_prompt_changes(tmp_path, monkeypatch):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return _response(f"answer {len(calls)}")

    monkeypatch.setattr(ep, "Completions", SimpleNamespace(create=create))
    client = ep.LLMClient(
        "http://example.invalid",
        "key",
        "model",
        timeout=5,
        max_retries=0,
        max_tokens=100,
        cache=ResponseCache(tmp_path),
    )

    assert client.complete("system", "user") == "answer 1"
    assert client.complete("system", "user") == "answer 1"
    assert client.complete("system", "different") == "answer 2"
    assert len(calls) == 2


def test_cache_is_disabled_by_no_cache_and_replace(tmp_path, monkeypatch):
    ep._CACHES.clear()
    try:
        for flag in ("no_cache", "replace"):
            args = argparse.Namespace(
                no_cache=False, replace=False, cache_dir=tmp_path
            )
            setattr(args, flag, True)
            assert ep._response_cache(args) is None

        args = argparse.Namespace(
            no_cache=False, replace=False, cache_dir=tmp_path
        )
        first = ep._response_cache(args)
        assert first is not None
        # One process, one cache: a --scan must not reopen it per paper.
        assert ep._response_cache(args) is first
    finally:
        ep._CACHES.clear()


@pytest.mark.parametrize("bad", ["", "   "])
def test_empty_completion_is_not_cached(tmp_path, monkeypatch, bad):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return _response(bad)

    monkeypatch.setattr(ep, "Completions", SimpleNamespace(create=create))
    cache = ResponseCache(tmp_path)
    client = ep.LLMClient(
        "http://example.invalid",
        "key",
        "model",
        timeout=5,
        max_retries=0,
        max_tokens=100,
        cache=cache,
    )

    with pytest.raises(ep.LLMError):
        client.complete("system", "user")
    assert cache.stats()["hits"] == 0
    assert cache.stats()["misses"] == 1
    assert calls