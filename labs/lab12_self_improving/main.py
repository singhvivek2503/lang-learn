"""Lab 12: a self-improving agent. Eval-driven prompt optimization with a held-out test split.

A LangGraph "optimizer" graph repeatedly:
  1. runs a LangSmith experiment of the support agent on the TRAIN split,
  2. turns failing examples + evaluator comments into a failure report,
  3. asks a meta-LLM to diagnose and rewrite the system prompt,
  4. re-evaluates the candidate and keeps it ONLY if the train score improves by MIN_GAIN.
Finally, baseline and best prompts are compared on the held-out TEST split, which the optimizer never saw.

The optimizer itself is checkpointed to SQLite: kill it mid-run and re-run the same command to resume.

Requires LANGSMITH_API_KEY. Cost: roughly (MAX_ITERS + 3) experiments x ~6 examples x a few LLM calls each.
Run: python -m labs.lab12_self_improving.main [--thread NAME]
"""
from __future__ import annotations

import argparse
import operator
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langsmith import Client
from pydantic import BaseModel, Field

from common import ROOT, TODAY, get_model
from labs.lab10_langsmith_evals.main import (
    EXAMPLES as TRAIN_EXAMPLES,
    contains_key_facts,
    correctness_judge,
    make_target,
    used_expected_tools,
)
from support_tools import SUPPORT_TOOLS

DATASET = "kestrel-support-optimizer"
BASELINE_PROMPT = "You are a helpful assistant."   # deliberately weak starting point
MAX_ITERS = 3
MIN_GAIN = 0.03          # ignore "improvements" smaller than judge noise
EVALUATORS = [used_expected_tools, contains_key_facts, correctness_judge]
SCORED_KEYS = {"used_expected_tools", "contains_key_facts", "correctness"}
OUT_FILE = Path(__file__).with_name("optimized_prompt.txt")

# Held-out examples: same skills as train, different questions. The optimizer never sees these.
TEST_EXAMPLES = [
    {"inputs": {"question": "Has order A102 shipped yet?"},
     "reference_outputs": {"answer": "No, it is still processing and has not been handed to the carrier.",
                           "expected_tools": ["get_order"], "must_include": ["processing"]}},
    {"inputs": {"question": "Do you ship to the UK, and who pays import duties?"},
     "reference_outputs": {"answer": "Yes, the EU and UK take 7 to 12 business days, and the customer pays import duties.",
                           "expected_tools": ["search_policy"], "must_include": ["dut"]}},
    {"inputs": {"question": "My order A101 arrived fine. Can I return it and get the shipping cost back too?"},
     "reference_outputs": {"answer": "It's within 30 days so it can be refunded, but over $500 it needs manager approval, "
                                     "and original shipping isn't refunded unless the item was damaged or wrong.",
                           "expected_tools": ["get_order", "search_policy"], "must_include": ["manager"]}},
    {"inputs": {"question": "Once a refund is approved, how long until I see the money?"},
     "reference_outputs": {"answer": "Usually 5 to 7 business days, back to the original payment method.",
                           "expected_tools": ["search_policy"], "must_include": ["5"]}},
    {"inputs": {"question": "What would order A103 cost with a 15% discount?"},
     "reference_outputs": {"answer": "$254.15 (15% off $299.00).",
                           "expected_tools": ["get_order"], "must_include": ["254.15"]}},
]

client = Client()
meta_model = get_model()


# ---------------------------------------------------------------------------
# Evaluation helper: run one LangSmith experiment, return score + failure report
# ---------------------------------------------------------------------------
def ensure_dataset() -> None:
    if client.has_dataset(dataset_name=DATASET):
        return
    ds = client.create_dataset(DATASET, description="Support agent prompt optimization (train/test splits)")
    client.create_examples(
        dataset_id=ds.id,
        examples=[{**e, "split": "train"} for e in TRAIN_EXAMPLES] + [{**e, "split": "test"} for e in TEST_EXAMPLES],
    )
    print(f"Created dataset {DATASET}: {len(TRAIN_EXAMPLES)} train / {len(TEST_EXAMPLES)} test")


def run_eval(prompt: str, split: Literal["train", "test"], label: str) -> dict:
    results = client.evaluate(
        make_target(prompt),
        data=client.list_examples(dataset_name=DATASET, splits=[split]),
        evaluators=EVALUATORS,
        experiment_prefix=f"opt-{label}-{split}",
        metadata={"split": split, "label": label, "system_prompt": prompt},
        max_concurrency=4,
    )
    scores: list[float] = []
    failures: list[str] = []
    for row in results:
        failed_checks = []
        for res in row["evaluation_results"]["results"]:
            if res.key not in SCORED_KEYS or res.score is None:
                continue
            scores.append(float(res.score))
            if float(res.score) < 1.0:
                failed_checks.append(f"{res.key}={float(res.score):.2f} ({res.comment or 'no comment'})")
        if failed_checks:
            got = (row["run"].outputs or {}).get("answer", f"ERROR: {row['run'].error}")
            tools = (row["run"].outputs or {}).get("tools_used", [])
            failures.append(
                f"QUESTION: {row['example'].inputs['question']}\n"
                f"EXPECTED: {row['example'].outputs['answer']} (tools: {row['example'].outputs['expected_tools']})\n"
                f"GOT: {got}\nTOOLS USED: {tools}\nFAILED CHECKS: {'; '.join(failed_checks)}"
            )
    score = sum(scores) / len(scores) if scores else 0.0
    return {"score": score, "failures": "\n\n".join(failures) or "(no failures)",
            "experiment": results.experiment_name}


# ---------------------------------------------------------------------------
# Optimizer graph
# ---------------------------------------------------------------------------
class OptState(TypedDict, total=False):
    best_prompt: str
    best_score: float
    best_failures: str
    candidate: str
    candidate_diagnosis: str
    iteration: int
    history: Annotated[list[dict], operator.add]   # every attempt, accepted or not
    test_results: dict


class Proposal(BaseModel):
    diagnosis: str = Field(description="Root causes behind the failures, as general behaviours, not per-question fixes")
    changes: list[str] = Field(description="The specific instructions you added or changed")
    new_prompt: str = Field(description="The complete new system prompt")


proposer = meta_model.with_structured_output(Proposal, method="json_schema")
TOOL_DOCS = "\n".join(f"- {t.name}: {t.description}" for t in SUPPORT_TOOLS)


def evaluate_baseline(state: OptState) -> dict:
    r = run_eval(BASELINE_PROMPT, "train", "baseline")
    print(f"[baseline] train score {r['score']:.3f}  ({r['experiment']})")
    return {"best_prompt": BASELINE_PROMPT, "best_score": r["score"], "best_failures": r["failures"],
            "iteration": 0, "history": [{"iteration": 0, "score": r["score"], "accepted": True,
                                         "diagnosis": "baseline", "experiment": r["experiment"]}]}


def propose(state: OptState) -> dict:
    rejected = [h for h in state["history"] if not h["accepted"]]
    rejected_text = "\n".join(f"- (score {h['score']:.3f}) {h['diagnosis']}" for h in rejected) or "(none)"
    proposal = proposer.invoke(
        "You improve the system prompt of a customer-support agent for Kestrel Labs, a gadget retailer.\n\n"
        f"Facts the prompt may state: today's date is {TODAY}. The agent has these tools:\n{TOOL_DOCS}\n\n"
        f"CURRENT PROMPT (train score {state['best_score']:.3f}):\n<<<\n{state['best_prompt']}\n>>>\n\n"
        f"FAILURES ON THE TRAINING SET:\n{state['best_failures']}\n\n"
        f"EARLIER ATTEMPTS THAT DID NOT HELP (don't repeat them):\n{rejected_text}\n\n"
        "Rules:\n"
        "- Fix the underlying behaviour (e.g. 'always check the handbook before answering policy questions'), "
        "never hard-code an answer, order ID or number from the failures. The prompt is tested on unseen questions.\n"
        "- Keep what already works. Keep the prompt under 250 words.\n"
        "- Return the complete new prompt."
    )
    print(f"\n[propose #{state['iteration'] + 1}] {proposal.diagnosis}")
    for change in proposal.changes:
        print(f"   + {change}")
    return {"candidate": proposal.new_prompt, "candidate_diagnosis": proposal.diagnosis,
            "iteration": state["iteration"] + 1}


def evaluate_candidate(state: OptState) -> dict:
    r = run_eval(state["candidate"], "train", f"iter{state['iteration']}")
    accepted = r["score"] >= state["best_score"] + MIN_GAIN
    print(f"[iter {state['iteration']}] train {r['score']:.3f} vs best {state['best_score']:.3f} -> "
          f"{'ACCEPT' if accepted else 'reject'}  ({r['experiment']})")
    update: dict = {"history": [{"iteration": state["iteration"], "score": r["score"], "accepted": accepted,
                                 "diagnosis": state["candidate_diagnosis"], "experiment": r["experiment"]}]}
    if accepted:
        update |= {"best_prompt": state["candidate"], "best_score": r["score"], "best_failures": r["failures"]}
    return update


def should_continue(state: OptState) -> Literal["propose", "final_test"]:
    if state["best_score"] >= 0.99 or state["iteration"] >= MAX_ITERS:
        return "final_test"
    return "propose"


def final_test(state: OptState) -> dict:
    """The honest number: both prompts on the held-out split."""
    base = run_eval(BASELINE_PROMPT, "test", "baseline")
    best = run_eval(state["best_prompt"], "test", "best")
    return {"test_results": {"baseline": base["score"], "best": best["score"],
                             "baseline_experiment": base["experiment"], "best_experiment": best["experiment"]}}


def build_optimizer(checkpointer):
    builder = StateGraph(OptState)
    builder.add_node("evaluate_baseline", evaluate_baseline)
    builder.add_node("propose", propose)
    builder.add_node("evaluate_candidate", evaluate_candidate)
    builder.add_node("final_test", final_test)
    builder.add_edge(START, "evaluate_baseline")
    builder.add_conditional_edges("evaluate_baseline", should_continue)
    builder.add_edge("propose", "evaluate_candidate")
    builder.add_conditional_edges("evaluate_candidate", should_continue)
    builder.add_edge("final_test", END)
    return builder.compile(checkpointer=checkpointer)


def report(state: OptState) -> None:
    t = state["test_results"]
    print("\n" + "=" * 70)
    print("TRAIN trajectory:")
    for h in state["history"]:
        print(f"  iter {h['iteration']}: {h['score']:.3f}  {'accepted' if h['accepted'] else 'rejected'}")
    print(f"\nHELD-OUT TEST: baseline {t['baseline']:.3f} -> optimized {t['best']:.3f}")
    print(f"Compare in LangSmith: {t['baseline_experiment']} vs {t['best_experiment']}")
    print("\nBEST PROMPT:\n" + state["best_prompt"])
    OUT_FILE.write_text(state["best_prompt"], encoding="utf-8")
    print(f"\nSaved to {OUT_FILE.relative_to(ROOT)}")
    try:  # version the winner in the LangSmith prompt hub so apps can pull it by name
        url = client.push_prompt("kestrel-support-system", object=ChatPromptTemplate.from_messages(
            [("system", state["best_prompt"]), ("placeholder", "{messages}")]))
        print(f"Pushed to prompt hub: {url}")
    except Exception as exc:  # noqa: BLE001 - optional step (e.g. prompt unchanged -> conflict)
        print(f"(Prompt hub push skipped: {exc})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--thread", default="optimizer-1", help="optimization run id; reuse it to resume")
    args = parser.parse_args()
    config = {"configurable": {"thread_id": args.thread}, "run_name": "prompt_optimizer"}

    ensure_dataset()
    with SqliteSaver.from_conn_string(str(ROOT / "optimizer.db")) as checkpointer:
        optimizer = build_optimizer(checkpointer)
        snapshot = optimizer.get_state(config)
        if snapshot.next:                       # an earlier run of this thread was interrupted
            print(f"Resuming '{args.thread}' at {snapshot.next}")
            final = optimizer.invoke(None, config)
        elif snapshot.values.get("test_results"):
            print(f"Run '{args.thread}' already finished; showing it. Use --thread NEW to start over.")
            final = snapshot.values
        else:
            final = optimizer.invoke({"iteration": 0}, config)
        report(final)
