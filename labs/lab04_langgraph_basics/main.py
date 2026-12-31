"""Lab 04: LangGraph core mechanics with plain functions (no LLM calls).

Run: python -m labs.lab04_langgraph_basics.main
"""
import operator
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class TicketState(TypedDict, total=False):
    ticket: str
    category: str
    draft: str
    attempts: int
    approved: bool
    # Reducer: updates to `log` are appended, not overwritten.
    log: Annotated[list[str], operator.add]


# ---------- Nodes: take state, return a PARTIAL update ----------
def classify(state: TicketState) -> dict:
    text = state["ticket"].lower()
    if any(w in text for w in ("charge", "refund", "invoice", "billing")):
        category = "billing"
    elif any(w in text for w in ("error", "crash", "bug", "broken")):
        category = "tech"
    else:
        category = "general"
    return {"category": category, "attempts": 0, "log": [f"classify -> {category}"]}


def billing(state: TicketState) -> dict:
    return {"draft": "Thanks. Billing will review your charge.", "log": ["billing drafted reply"]}


def tech(state: TicketState) -> dict:
    return {"draft": "Thanks. Please send logs.", "log": ["tech drafted reply"]}


def general(state: TicketState) -> dict:
    return {"draft": "Thanks for reaching out!", "log": ["general drafted reply"]}


def qa_check(state: TicketState) -> dict:
    # Toy rule: a reply must be at least 60 chars. Give up after 3 attempts.
    attempts = state.get("attempts", 0) + 1
    approved = len(state["draft"]) >= 60 or attempts >= 3
    return {"attempts": attempts, "approved": approved, "log": [f"qa attempt {attempts}: approved={approved}"]}


def rewrite(state: TicketState) -> dict:
    longer = state["draft"] + " We aim to respond within one business day."
    return {"draft": longer, "log": ["rewrite made the reply longer"]}


# ---------- Routers: return the name of the next node ----------
def route_by_category(state: TicketState) -> Literal["billing", "tech", "general"]:
    return state["category"]


def after_qa(state: TicketState) -> Literal["rewrite", "__end__"]:
    return END if state["approved"] else "rewrite"


# ---------- Wire the graph ----------
def build_graph():
    builder = StateGraph(TicketState)
    for name, fn in [("classify", classify), ("billing", billing), ("tech", tech),
                     ("general", general), ("qa_check", qa_check), ("rewrite", rewrite)]:
        builder.add_node(name, fn)

    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", route_by_category)  # Literal hints tell LangGraph the targets
    for dept in ("billing", "tech", "general"):
        builder.add_edge(dept, "qa_check")
    builder.add_conditional_edges("qa_check", after_qa)
    builder.add_edge("rewrite", "qa_check")  # a loop
    return builder.compile()


graph = build_graph()

if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())

    print("\n=== invoke: final state ===")
    final = graph.invoke({"ticket": "I was charged twice, need a refund"})
    for line in final["log"]:
        print(" ", line)
    print("draft:", final["draft"])

    print("\n=== stream_mode='updates': one event per node ===")
    for update in graph.stream({"ticket": "App crashes on login"}, stream_mode="updates"):
        print(" ", update)

    print("\n=== stream_mode='values': full state after each super-step ===")
    for state in graph.stream({"ticket": "Hello there"}, stream_mode="values"):
        print("  keys:", sorted(state.keys()), "| log length:", len(state.get("log", [])))
