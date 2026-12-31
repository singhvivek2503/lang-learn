"""Lab 05: ReAct agent as an explicit LangGraph graph.

Run: python -m labs.lab05_react_from_scratch.main
"""
from langchain_core.messages import SystemMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from common import TODAY, get_model
from support_tools import SUPPORT_TOOLS

SYSTEM = SystemMessage(
    f"You are a Kestrel Labs support agent. Today is {TODAY}. "
    "Use tools to look up orders and policies; never guess. Cite the policy file you used."
)

model_with_tools = get_model().bind_tools(SUPPORT_TOOLS)


def agent(state: MessagesState) -> dict:
    # System prompt is prepended at call time, not stored in state.
    ai = model_with_tools.invoke([SYSTEM, *state["messages"]])
    return {"messages": [ai]}


def build_graph():
    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(SUPPORT_TOOLS))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)  # -> "tools" or END
    builder.add_edge("tools", "agent")
    return builder.compile()


graph = build_graph()

if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())
    question = {"messages": [{"role": "user", "content":
                "Order A102 hasn't shipped yet. Can I cancel it, and would I get the shipping fee back?"}]}

    print("\n=== node-by-node updates ===")
    for update in graph.stream(question, stream_mode="updates"):
        for node, payload in update.items():
            last = payload["messages"][-1]
            detail = getattr(last, "tool_calls", None) or last.text[:120]
            print(f"[{node}] {detail}")

    print("\n=== token streaming of the agent node only ===")
    for chunk, meta in graph.stream(question, stream_mode="messages"):
        if meta["langgraph_node"] == "agent" and chunk.text:
            print(chunk.text, end="", flush=True)
    print()

    print("\n=== recursion limit ===")
    try:
        graph.invoke(question, config={"recursion_limit": 2})
    except GraphRecursionError as exc:
        print("GraphRecursionError:", str(exc)[:120])
