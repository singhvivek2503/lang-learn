"""Lab 02: tool calling by hand, then create_agent.

Run: python -m labs.lab02_tools_agents.main
"""
from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from common import TODAY, get_model
from support_tools import SUPPORT_TOOLS

model = get_model()

SYSTEM_PROMPT = (
    f"You are a customer support agent for Kestrel Labs. Today is {TODAY}. "
    "Always look up orders and check the handbook policy before answering questions about them. "
    "Be concise and cite the policy file you relied on."
)


def show_raw_tool_call():
    print("\n=== 1. What a tool call looks like ===")
    model_with_tools = model.bind_tools(SUPPORT_TOOLS)
    ai = model_with_tools.invoke("What's the status of order A100?")
    print("text:", repr(ai.text))
    print("tool_calls:", ai.tool_calls)  # [{'name': 'get_order', 'args': {...}, 'id': 'toolu_...', 'type': 'tool_call'}]


def manual_agent_loop(question: str) -> str:
    """The whole 'agent' idea in ~15 lines."""
    print("\n=== 2. Hand-written agent loop ===")
    tools_by_name = {t.name: t for t in SUPPORT_TOOLS}
    model_with_tools = model.bind_tools(SUPPORT_TOOLS)
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]

    while True:
        ai = model_with_tools.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            return ai.text
        for call in ai.tool_calls:
            print(f"  -> {call['name']}({call['args']})")
            # Invoking a tool with the ToolCall dict returns a ToolMessage with the right tool_call_id.
            tool_msg = tools_by_name[call["name"]].invoke(call)
            messages.append(tool_msg)


def build_agent(system_prompt: str = SYSTEM_PROMPT, response_format=None):
    """Reused by lab 10 (evaluation)."""
    return create_agent(
        model,
        tools=SUPPORT_TOOLS,
        system_prompt=system_prompt,
        response_format=response_format,
    )


def demo_create_agent():
    print("\n=== 3. create_agent ===")
    agent = build_agent()
    result = agent.invoke({"messages": [{"role": "user", "content": "Can I still return order A101?"}]})
    for m in result["messages"]:  # human -> ai(tool_calls) -> tool -> ... -> ai(final)
        calls = getattr(m, "tool_calls", None)
        print(f"[{m.type}] {calls or m.text[:200]}")
    print("\nFINAL:", result["messages"][-1].text)


class RefundAssessment(BaseModel):
    order_id: str
    eligible: bool
    needs_manager_approval: bool
    policy_source: str = Field(description="Handbook file the decision is based on")
    explanation: str


def demo_structured_agent():
    print("\n=== 4. Agent with structured output ===")
    agent = build_agent(response_format=ProviderStrategy(RefundAssessment))
    for order_id in ["A101", "A103"]:
        result = agent.invoke({"messages": [{"role": "user", "content": f"Assess a refund for {order_id}."}]})
        print(result["structured_response"])


if __name__ == "__main__":
    show_raw_tool_call()
    print("FINAL:", manual_agent_loop("Order A100 hasn't arrived. When should it, and how much did I pay incl. 20% tax?"))
    demo_create_agent()
    demo_structured_agent()
