from qgent.llm import estimate_cost, usage_tokens


def test_openai_usage_shape():
    assert usage_tokens(
        {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}
    ) == (10, 4, 14)


def test_dashscope_usage_shape():
    assert usage_tokens({"input_tokens": 7, "output_tokens": 3}) == (7, 3, 10)


def test_object_usage_shape():
    class Usage:
        input_tokens = 5
        output_tokens = 2
        total_tokens = 7

    assert usage_tokens(Usage()) == (5, 2, 7)


def test_missing_usage_is_zero():
    assert usage_tokens(None) == (0, 0, 0)
    assert usage_tokens({}) == (0, 0, 0)


def test_cost_is_per_million_tokens():
    assert estimate_cost(1_000_000, 1_000_000, 1.5, 2.0) == 3.5
    assert estimate_cost(0, 0, 1.5, 2.0) == 0

