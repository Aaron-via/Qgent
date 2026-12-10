"""Unit tests for the within-paper call scheduler.

The end-to-end suite runs with `--concurrency 1` because its stub assigns
injected faults by call ordinal. This file covers the scheduler itself:
order preservation, real overlap, and error capture.
"""

from __future__ import annotations

import threading
import time

import extract_pipeline as p


def test_call_many_preserves_input_order() -> None:
    def call(index: int) -> int:
        # Later calls finish first; the result order must not follow that.
        time.sleep((3 - index) * 0.01)
        return index * 2

    results = p._call_many(call, 4, 4)
    assert [value for value, error in results] == [0, 2, 4, 6]
    assert all(error is None for _value, error in results)


def test_call_many_actually_overlaps_calls() -> None:
    active = 0
    peak = 0
    lock = threading.Lock()

    def call(index: int) -> int:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return index

    p._call_many(call, 4, 4)
    assert peak >= 2


def test_call_many_captures_llm_error_in_place() -> None:
    def call(index: int) -> int:
        if index == 1:
            raise p.LLMError("boom")
        return index

    results = p._call_many(call, 3, 3)
    assert results[0] == (0, None)
    assert results[1][0] is None
    assert isinstance(results[1][1], p.LLMError)
    assert results[2] == (2, None)


def test_call_many_with_one_worker_is_sequential() -> None:
    seen: list[int] = []

    def call(index: int) -> int:
        seen.append(index)
        return index

    assert p._call_many(call, 3, 1) == [(0, None), (1, None), (2, None)]
    assert seen == [0, 1, 2]


def test_non_llm_errors_are_not_swallowed() -> None:
    def call(_index: int) -> int:
        raise ValueError("programming error")

    try:
        p._call_many(call, 1, 1)
    except ValueError:
        pass
    else:  # pragma: no cover - the assertion is the point
        raise AssertionError("ValueError should propagate")