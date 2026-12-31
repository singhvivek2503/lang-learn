"""LangSmith pytest integration: plain asserts, results also logged to LangSmith as an experiment.

Run from the repo root: pytest labs/lab10_langsmith_evals/test_agent.py
"""
import pytest
from langsmith import testing as t

from labs.lab10_langsmith_evals.main import target


@pytest.mark.langsmith
def test_downloaded_digital_goods_are_not_refundable():
    question = "Can I get a refund for order A103?"
    t.log_inputs({"question": question})

    out = target({"question": question})
    t.log_outputs(out)

    t.log_feedback(key="checked_policy", score="search_policy" in out["tools_used"])
    assert "search_policy" in out["tools_used"]
    assert "download" in out["answer"].lower()


@pytest.mark.langsmith
def test_unknown_order_is_handled_gracefully():
    out = target({"question": "Where is order Z999?"})
    t.log_outputs(out)
    assert "get_order" in out["tools_used"]
    assert "z999" in out["answer"].lower()
