# Lab 05: Build a ReAct agent in LangGraph

**Goal:** rebuild `create_agent` (lab 02) as an explicit two-node graph. Once you can do this, every advanced
pattern (approval gates, reflection, planning, multi-agent) is "add a node or edge".

## Concepts

### `MessagesState` and `add_messages`
```python
class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
```
`add_messages` appends new messages, converts dicts to message objects, and **replaces** a message whose
`id` already exists. Subclass it to add your own keys.

### The graph
```
START → agent ──(has tool_calls?)──→ tools ─┐
          ↑            └─(no)→ END           │
          └──────────────────────────────────┘
```
- `agent` node: `model.bind_tools(tools).invoke(messages)` → `{"messages": [ai]}`
- `ToolNode(tools)` (prebuilt): runs every tool call in the last `AIMessage` (in parallel) and returns `ToolMessage`s.
- `tools_condition` (prebuilt router): `"tools"` if the last message has tool calls, else `END`.

### Guardrails
- `config={"recursion_limit": N}` caps super-steps. Exceeding it raises `GraphRecursionError`.
  One tool round-trip costs 2 steps (agent + tools).
- Keep the system prompt **out of state**: prepend it inside the node. Then you can change it without migrating stored conversations.

### Token streaming
`graph.stream(inputs, stream_mode="messages")` yields `(message_chunk, metadata)` tuples from **any** LLM call
inside the graph. `metadata["langgraph_node"]` tells you which node produced them, so you can stream only the final answer to a UI.

## Run it
```powershell
python -m labs.lab05_react_from_scratch.main
```

## Exercises
1. **Write your own router.** Replace `tools_condition` with a `should_continue(state)` function.
2. **Write your own tool node.** Replace `ToolNode` with a function that loops over `ai.tool_calls`, invokes each tool,
   and returns the `ToolMessage`s. What does `ToolNode` give you that yours doesn't? (Parallelism, error handling.)
3. **Step budget in state.** Add `steps: int` to state; the agent node increments it; the router forces `END`
   with a polite "I couldn't finish" message after 5 steps. Compare to `recursion_limit`.
4. **Reflection node.** After the agent's final answer, route to a `critic` node that asks the model whether the
   answer cites a policy file. If not, append a `HumanMessage("Revise: cite the policy file.")` and loop back.
   (Note: append a *Human* message, because a request must never end on an `AIMessage`.)
5. **Compare with `create_agent`.** Print `create_agent(...).get_graph().draw_mermaid()` and compare it with yours.

## Check yourself
- What would happen if `messages` had no reducer?
- Why must the tool results go back to the *same* model call loop rather than to a fresh conversation?
