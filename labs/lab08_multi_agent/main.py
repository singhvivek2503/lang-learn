"""Lab 08: supervisor team + parallel map-reduce with Send.

Run: python -m labs.lab08_multi_agent.main
"""
import operator
from typing import Annotated, Literal, TypedDict

from langchain.agents import create_agent
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send
from pydantic import BaseModel, Field

from common import TODAY, get_model
from support_tools import calculator, get_order, search_policy

model = get_model()

# ---------------------------------------------------------------------------
# Part A: supervisor + specialist workers
# ---------------------------------------------------------------------------
WORKERS = {
    "policy_researcher": create_agent(
        model, tools=[search_policy],
        system_prompt="You research Kestrel Labs handbook policies. Quote the exact rule and its source file. Be brief.",
    ),
    "order_analyst": create_agent(
        model, tools=[get_order, calculator],
        system_prompt=f"You look up orders and do arithmetic. Today is {TODAY}. Report facts and numbers only.",
    ),
}


class TeamState(TypedDict, total=False):
    task: str
    instruction: str                              # supervisor's brief for the next worker
    findings: Annotated[list[str], operator.add]  # each worker appends its result
    rounds: int
    answer: str


class Route(BaseModel):
    next: Literal["policy_researcher", "order_analyst", "FINISH"]
    instruction: str = Field(description="Specific instruction for the chosen worker; empty if FINISH")


router = model.with_structured_output(Route, method="json_schema")
MAX_ROUNDS = 4


def findings_text(state: TeamState) -> str:
    return "\n".join(state.get("findings", [])) or "(none yet)"


def supervisor(state: TeamState) -> Command[Literal["policy_researcher", "order_analyst", "writer"]]:
    rounds = state.get("rounds", 0)
    if rounds >= MAX_ROUNDS:
        return Command(goto="writer")
    route = router.invoke(
        "You coordinate two workers:\n"
        "- policy_researcher: looks up handbook policies\n"
        "- order_analyst: looks up orders and calculates\n\n"
        f"Task: {state['task']}\n\nFindings so far:\n{findings_text(state)}\n\n"
        "Pick the next worker, or FINISH if the findings are enough to answer the task."
    )
    if route.next == "FINISH":
        return Command(goto="writer")
    return Command(goto=route.next, update={"instruction": route.instruction, "rounds": rounds + 1})


def make_worker_node(name: str):
    agent = WORKERS[name]

    def node(state: TeamState) -> Command[Literal["supervisor"]]:
        # Fresh briefing as a HumanMessage: share results, not raw histories.
        brief = (f"Overall task: {state['task']}\nYour assignment: {state['instruction']}\n"
                 f"Findings from teammates:\n{findings_text(state)}")
        result = agent.invoke({"messages": [{"role": "user", "content": brief}]})
        return Command(goto="supervisor", update={"findings": [f"[{name}] {result['messages'][-1].text}"]})

    return node


def writer(state: TeamState) -> dict:
    reply = model.invoke(
        f"Write a concise, friendly answer to the customer.\nTask: {state['task']}\n"
        f"Verified findings:\n{findings_text(state)}"
    )
    return {"answer": reply.text}


team_builder = StateGraph(TeamState)
team_builder.add_node("supervisor", supervisor)
for worker_name in WORKERS:
    team_builder.add_node(worker_name, make_worker_node(worker_name))
team_builder.add_node("writer", writer)
team_builder.add_edge(START, "supervisor")
team_builder.add_edge("writer", END)
team = team_builder.compile()

# ---------------------------------------------------------------------------
# Part B: map-reduce with Send (assess many orders in parallel)
# ---------------------------------------------------------------------------
assessor = create_agent(
    model, tools=[get_order, search_policy],
    system_prompt=f"Today is {TODAY}. Decide whether the given order is refundable today per policy. "
                  "Answer in one line: '<ID>: ELIGIBLE|NOT ELIGIBLE: <reason>'.",
)


class BatchState(TypedDict, total=False):
    order_ids: list[str]
    assessments: Annotated[list[str], operator.add]
    report: str


class OrderTask(TypedDict):
    order_id: str


def fan_out(state: BatchState) -> list[Send]:
    return [Send("assess_order", {"order_id": oid}) for oid in state["order_ids"]]


def assess_order(task: OrderTask) -> dict:  # receives the Send payload, not BatchState
    result = assessor.invoke({"messages": [{"role": "user", "content": f"Assess order {task['order_id']}"}]})
    return {"assessments": [result["messages"][-1].text]}


def summarize(state: BatchState) -> dict:
    reply = model.invoke("Summarize these refund assessments as a short markdown table:\n" +
                         "\n".join(state["assessments"]))
    return {"report": reply.text}


batch_builder = StateGraph(BatchState)
batch_builder.add_node("assess_order", assess_order)
batch_builder.add_node("summarize", summarize)
batch_builder.add_conditional_edges(START, fan_out, ["assess_order"])
batch_builder.add_edge("assess_order", "summarize")  # waits for all parallel branches
batch_builder.add_edge("summarize", END)
batch = batch_builder.compile()


if __name__ == "__main__":
    print("=== Part A: supervisor team ===")
    task = ("Customer asks: I paid for order A100 with standard shipping. If I return it after it arrives, "
            "how much will I get back in total, and how long until the money shows up?")
    for update in team.stream({"task": task}, stream_mode="updates"):
        for node, payload in update.items():
            if payload and payload.get("findings"):
                print(f"\n[{node}] {payload['findings'][-1][:300]}")
            else:
                print(f"\n[{node}] -> {payload}")

    print("\n=== Part B: parallel map-reduce ===")
    out = batch.invoke({"order_ids": ["A100", "A101", "A102", "A103"]})
    print(out["report"])
