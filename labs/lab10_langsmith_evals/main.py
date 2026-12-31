"""Lab 10: dataset + code evaluators + trajectory check + LLM-as-judge + experiment comparison.

Requires LANGSMITH_API_KEY. Run: python -m labs.lab10_langsmith_evals.main
"""
from langchain_core.messages import AIMessage
from langsmith import Client
from pydantic import BaseModel, Field

from common import TODAY, get_model
from labs.lab02_tools_agents.main import SYSTEM_PROMPT, build_agent

DATASET = "kestrel-support-qa"

EXAMPLES = [
    {"inputs": {"question": "What's the status of order A100 and when will it arrive?"},
     "reference_outputs": {"answer": "Shipped with UPS, expected 2027-01-04.",
                 "expected_tools": ["get_order"], "must_include": ["2027-01-04"]}},
    {"inputs": {"question": "Can I get a refund for order A101?"},
     "reference_outputs": {"answer": "Yes, it was delivered within 30 days, but at $640 it is over $500 so it needs manager approval.",
                 "expected_tools": ["get_order", "search_policy"], "must_include": ["manager"]}},
    {"inputs": {"question": "I want my money back for order A103."},
     "reference_outputs": {"answer": "No. It is a digital licence that was downloaded, and downloaded digital goods are non-refundable.",
                 "expected_tools": ["get_order", "search_policy"], "must_include": ["download"]}},
    {"inputs": {"question": "How much does express shipping cost?"},
     "reference_outputs": {"answer": "$19.99, delivered in 1 to 2 business days.",
                 "expected_tools": ["search_policy"], "must_include": ["19.99"]}},
    {"inputs": {"question": "What's the combined total of orders A100 and A102?"},
     "reference_outputs": {"answer": "$165.00 ($120 + $45).",
                 "expected_tools": ["get_order"], "must_include": ["165"]}},
    {"inputs": {"question": "Where is my order Z999?"},
     "reference_outputs": {"answer": "There is no order Z999; ask the customer to check the order ID.",
                 "expected_tools": ["get_order"], "must_include": []}},
]


# ---------------- target ----------------
def make_target(system_prompt: str):
    agent = build_agent(system_prompt=system_prompt)

    def target(inputs: dict) -> dict:
        result = agent.invoke({"messages": [{"role": "user", "content": inputs["question"]}]})
        tools_used = [tc["name"] for m in result["messages"] if isinstance(m, AIMessage) for tc in m.tool_calls]
        return {"answer": result["messages"][-1].text, "tools_used": tools_used}

    return target


target = make_target(SYSTEM_PROMPT)  # imported by test_agent.py


# ---------------- evaluators ----------------
def used_expected_tools(outputs: dict, reference_outputs: dict) -> dict:
    """Trajectory check: every expected tool was called at least once."""
    missing = set(reference_outputs["expected_tools"]) - set(outputs["tools_used"])
    return {"key": "used_expected_tools", "score": not missing,
            "comment": f"missing {sorted(missing)}" if missing else "ok"}


def contains_key_facts(outputs: dict, reference_outputs: dict) -> dict:
    facts = reference_outputs.get("must_include", [])
    if not facts:
        return {"key": "contains_key_facts", "score": 1.0}
    hits = sum(f.lower() in outputs["answer"].lower() for f in facts)
    return {"key": "contains_key_facts", "score": hits / len(facts)}


def tool_call_count(outputs: dict) -> dict:
    return {"key": "tool_calls", "score": len(outputs["tools_used"])}  # a metric, not pass/fail


class Grade(BaseModel):
    reasoning: str = Field(description="Brief step-by-step justification")
    correct: bool = Field(description="True if the answer is consistent with the reference and has no contradicting facts")


judge = get_model().with_structured_output(Grade, method="json_schema")


def correctness_judge(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    grade = judge.invoke(
        "You are grading a customer-support answer. Today is " + TODAY + ".\n"
        f"QUESTION: {inputs['question']}\nREFERENCE ANSWER: {reference_outputs['answer']}\n"
        f"STUDENT ANSWER: {outputs['answer']}\n\n"
        "The student answer may include extra detail. Mark it incorrect only if it contradicts the reference "
        "or misses the reference's main conclusion."
    )
    return {"key": "correctness", "score": grade.correct, "comment": grade.reasoning}


EVALUATORS = [used_expected_tools, contains_key_facts, tool_call_count, correctness_judge]


def ensure_dataset(client: Client) -> None:
    if client.has_dataset(dataset_name=DATASET):
        return
    ds = client.create_dataset(DATASET, description="Kestrel Labs support agent: answers + trajectories")
    client.create_examples(dataset_id=ds.id, examples=EXAMPLES)
    print(f"Created dataset {DATASET} with {len(EXAMPLES)} examples")


if __name__ == "__main__":
    client = Client()
    ensure_dataset(client)

    variants = {
        "v1-detailed": SYSTEM_PROMPT,
        "v2-terse": "You are a support bot. Answer in one short sentence.",
    }
    for name, prompt in variants.items():
        results = client.evaluate(
            make_target(prompt),
            data=DATASET,
            evaluators=EVALUATORS,
            experiment_prefix=f"support-{name}",
            metadata={"prompt_variant": name},
            max_concurrency=2,
        )
        print(f"Experiment done: {results.experiment_name}")

    print("Open LangSmith > Datasets & Experiments >", DATASET, "> select both experiments > Compare")
