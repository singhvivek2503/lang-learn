"""Lab 07: approval gate on a sensitive tool with interrupt() + Command.

Run: python -m labs.lab07_human_in_loop.main   (interactive)
"""
import json
from typing import Literal

from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from common import TODAY, get_model
from support_tools import SUPPORT_TOOLS, issue_refund

TOOLS = [*SUPPORT_TOOLS, issue_refund]
SENSITIVE = {"issue_refund"}

SYSTEM = SystemMessage(
    f"You are a Kestrel Labs refunds agent. Today is {TODAY}. Look up the order and the refund policy, "
    "then call issue_refund if the customer is eligible. Every issue_refund call is automatically routed to a "
    "manager for approval, so it is fine to call it for amounts over $500. "
    "If a reviewer rejects a refund, follow their feedback."
)
model_with_tools = get_model().bind_tools(TOOLS)


def agent(state: MessagesState) -> dict:
    return {"messages": [model_with_tools.invoke([SYSTEM, *state["messages"]])]}


def route_after_agent(state: MessagesState) -> Literal["human_review", "tools", "__end__"]:
    calls = state["messages"][-1].tool_calls
    if not calls:
        return END
    if any(c["name"] in SENSITIVE for c in calls):
        return "human_review"
    return "tools"


def human_review(state: MessagesState) -> Command[Literal["tools", "agent"]]:
    # NOTE: everything above interrupt() runs again on resume. Keep it side-effect free.
    calls = state["messages"][-1].tool_calls
    decision = interrupt({
        "question": "Approve these sensitive tool calls?",
        "tool_calls": [{"name": c["name"], "args": c["args"]} for c in calls if c["name"] in SENSITIVE],
    })

    if decision["action"] == "approve":
        return Command(goto="tools")

    # Reject: every tool call in the AI message needs a ToolMessage answer, so answer them all.
    # The history stays append-only, and the model sees the feedback and adapts.
    feedback = f"Rejected by human reviewer: {decision.get('reason', 'no reason given')}. Nothing was executed."
    return Command(
        goto="agent",
        update={"messages": [ToolMessage(content=feedback, tool_call_id=c["id"]) for c in calls]},
    )


builder = StateGraph(MessagesState)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_node("human_review", human_review)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route_after_agent)
builder.add_edge("tools", "agent")
graph = builder.compile(checkpointer=InMemorySaver())  # interrupts require a checkpointer


def ask_reviewer(payload: dict) -> dict:
    print("\n--- HUMAN REVIEW REQUIRED ---")
    print(json.dumps(payload, indent=2))
    answer = input("approve / reject? ").strip().lower()
    if answer.startswith("a"):
        return {"action": "approve"}
    return {"action": "reject", "reason": input("Reason / instructions for the agent: ")}


if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())
    config = {"configurable": {"thread_id": "refund-1"}}
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "My 4K monitor (order A101) has dead pixels. Please refund me."}]},
        config,
    )
    while "__interrupt__" in result:
        decision = ask_reviewer(result["__interrupt__"][0].value)
        result = graph.invoke(Command(resume=decision), config)

    print("\nFINAL:", result["messages"][-1].text)
    print("\nPending next nodes:", graph.get_state(config).next)  # () means finished
