import pytest

from continuous_eval.metrics.tools.match import ToolSelectionAccuracy


def _search(query):
    return {"name": "search", "kwargs": {"query": query}}


def _calc(expr):
    return {"name": "calculator", "kwargs": {"expr": expr}}


@pytest.mark.parametrize("ignore_kwargs", [False, True])
def test_identical_repeated_calls_score_one(ignore_kwargs):
    calls = [_search("a"), _search("a")]
    metric = ToolSelectionAccuracy(ignore_kwargs=ignore_kwargs)
    result = metric(tools=list(calls), ground_truths=list(calls))
    assert result == {"num_correct": 2, "score": 1.0}


def test_repeated_names_with_ignore_kwargs():
    ground_truths = [_search("a"), _search("b")]
    tools = [_search("c"), _search("d")]
    metric = ToolSelectionAccuracy(ignore_kwargs=True)
    result = metric(tools=tools, ground_truths=ground_truths)
    assert result == {"num_correct": 2, "score": 1.0}


@pytest.mark.parametrize("ignore_kwargs", [False, True])
def test_repeated_calls_in_any_order(ignore_kwargs):
    ground_truths = [_search("a"), _calc("1+1"), _search("a")]
    tools = [_search("a"), _search("a"), _calc("1+1")]
    metric = ToolSelectionAccuracy(ignore_kwargs=ignore_kwargs)
    result = metric(tools=tools, ground_truths=ground_truths)
    assert result == {"num_correct": 3, "score": 1.0}


@pytest.mark.parametrize("ignore_kwargs", [False, True])
def test_missing_repeated_call_scores_half(ignore_kwargs):
    ground_truths = [_search("a"), _search("a")]
    tools = [_search("a")]
    metric = ToolSelectionAccuracy(ignore_kwargs=ignore_kwargs)
    result = metric(tools=tools, ground_truths=ground_truths)
    assert result == {"num_correct": 1, "score": 0.5}


@pytest.mark.parametrize("ignore_kwargs", [False, True])
def test_extra_calls_do_not_exceed_expected(ignore_kwargs):
    ground_truths = [_search("a"), _search("a")]
    tools = [_search("a")] * 5
    metric = ToolSelectionAccuracy(ignore_kwargs=ignore_kwargs)
    result = metric(tools=tools, ground_truths=ground_truths)
    assert result == {"num_correct": 2, "score": 1.0}


def test_extra_call_of_single_expected_tool():
    metric = ToolSelectionAccuracy()
    result = metric(tools=[_search("a")] * 3, ground_truths=[_search("a")])
    assert result == {"num_correct": 1, "score": 1.0}


def test_no_repeats_unchanged():
    ground_truths = [_search("a"), _calc("1+1")]
    tools = [_calc("1+1"), _search("b")]
    metric = ToolSelectionAccuracy()
    result = metric(tools=tools, ground_truths=ground_truths)
    assert result == {"num_correct": 1, "score": 0.5}

    metric = ToolSelectionAccuracy(ignore_kwargs=True)
    result = metric(tools=tools, ground_truths=ground_truths)
    assert result == {"num_correct": 2, "score": 1.0}


def test_order_sensitive_unchanged():
    ground_truths = [_search("a"), _search("a")]
    metric = ToolSelectionAccuracy(order_sensitive=True)
    result = metric(tools=list(ground_truths), ground_truths=ground_truths)
    assert result == {"num_correct": 2, "score": 1.0}

    ground_truths = [_search("a"), _calc("1+1")]
    tools = [_calc("1+1"), _search("a")]
    result = metric(tools=tools, ground_truths=ground_truths)
    assert result == {"num_correct": 1, "score": 0.5}


@pytest.mark.parametrize("order_sensitive", [False, True])
def test_empty_cases(order_sensitive):
    metric = ToolSelectionAccuracy(order_sensitive=order_sensitive)
    assert metric(tools=[], ground_truths=[]) == {
        "num_correct": 0,
        "score": 1.0,
    }
    assert metric(tools=[_search("a")], ground_truths=[]) == {
        "num_correct": 0,
        "score": 0.0,
    }
    assert metric(tools=[], ground_truths=[_search("a")]) == {
        "num_correct": 0,
        "score": 0.0,
    }


def test_nested_kwargs():
    def nested(value):
        return {
            "name": "query",
            "kwargs": {"filter": {"tags": ["x", value], "n": {"k": 1}}},
        }

    ground_truths = [nested("y"), nested("y"), nested("z")]
    metric = ToolSelectionAccuracy()
    result = metric(
        tools=list(reversed(ground_truths)), ground_truths=ground_truths
    )
    assert result == {"num_correct": 3, "score": 1.0}

    result = metric(
        tools=[nested("y"), nested("w")], ground_truths=ground_truths
    )
    assert result == {"num_correct": 1, "score": 1 / 3}
