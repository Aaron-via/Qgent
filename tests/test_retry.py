from qgent.retry import delay_for, retry_after_seconds


def test_exponential_with_jitter_bounds():
    for attempt in range(5):
        delay = delay_for(attempt, cap=8.0)
        base = min(2**attempt, 8.0)
        assert base <= delay <= base * 1.25


def test_retry_after_raises_the_floor():
    delay = delay_for(0, cap=8.0, retry_after=5.0)
    assert delay >= 5.0


def test_retry_after_is_capped():
    delay = delay_for(0, cap=8.0, retry_after=300.0)
    assert delay <= 30.0 * 1.25


def test_header_parsing():
    assert retry_after_seconds({"Retry-After": "12"}) == 12.0
    assert retry_after_seconds({"Retry-After": "1.5"}) == 1.5
    assert retry_after_seconds({"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}) is None
    assert retry_after_seconds({}) is None
    assert retry_after_seconds(None) is None
