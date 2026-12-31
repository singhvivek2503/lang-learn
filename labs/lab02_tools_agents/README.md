# Lab 02: Tools and agents

**Goal:** understand tool calling at the wire level, write the agent loop by hand once, then use
LangChain's `create_agent` and know exactly what it does for you.

## Concepts

### 1. A tool is a function plus a schema
`@tool` turns a Python function into a `BaseTool`. The **name**, **docstring** and **type hints** become
the JSON schema the model sees. The docstring is a prompt: write it for the model, saying what the tool
does, when to use it, and the argument format.

The model never runs your code. It returns an `AIMessage` whose `.tool_calls` say
"please call `get_order` with `{"order_id": "A100"}`". **You** run it and send back a `ToolMessage`
with the matching `tool_call_id`.

### 2. `bind_tools`
`model.bind_tools([...])` returns a new Runnable that sends the tool schemas with every request.
Don't force a tool (`tool_choice="any"`/a name): current Claude models reject it. Ask for the tool in the prompt instead.

### 3. The agent loop (ReAct)
```
messages = [user]
loop:
    ai = model(messages)            # reason
    if no ai.tool_calls: done       # final answer
    for call in ai.tool_calls:      # act
        messages += ToolMessage(run(call))   # observe
```
That's all an "agent" is: a model in a loop choosing tools. Everything else (memory, approval,
multi-agent) is control flow around this loop, which is why LangGraph exists.

### 4. `create_agent`
`langchain.agents.create_agent(model, tools, system_prompt=...)` builds that loop for you **as a LangGraph graph**
(you'll build the same graph by hand in lab 05). It returns a compiled graph, so it has
`invoke`/`stream`, takes a `checkpointer`, and can be a node inside a bigger graph.

Extras you'll meet later:
- `response_format=ProviderStrategy(Schema)` gives a validated object in `result["structured_response"]`.
- `checkpointer=` / `store=` add memory (lab 06).
- `middleware=[...]` hooks before/after model and tool calls: summarization, human-in-the-loop, PII redaction,
  retries, dynamic prompts. Read https://docs.langchain.com/oss/python/langchain/middleware after lab 07.

### 5. Tool design rules of thumb
- Return **errors as strings** so the model can recover, rather than raising.
- Return compact, structured text (JSON) rather than huge blobs; tool output costs input tokens on every later turn.
- Fewer, well-described tools beat many overlapping ones.
- Sensitive tools (money, email, deletes) need a human gate (lab 07).

## Run it
```powershell
python -m labs.lab02_tools_agents.main
```
Shared tools live in [`support_tools.py`](../../support_tools.py). Read it first.

## Exercises
1. **Inspect the schema.** Print `get_order.args_schema.model_json_schema()` and `get_order.description`.
   Now change the docstring to something vague and see whether the agent still picks the right tool.
2. **Add a tool.** Write `cancel_order(order_id)` that only succeeds if status is `processing`. Ask the
   agent to cancel A100 and then A102. Did it explain the A100 failure sensibly?
3. **Parallel tool calls.** Ask "Compare the totals of A100, A101 and A102". Print `ai.tool_calls` in the
   manual loop. How many calls came back in one message?
4. **Stream the agent.** Use `agent.stream(..., stream_mode="updates")` and print which node produced each update.
5. **Break the loop.** In `manual_agent_loop`, add a `max_steps` guard. Why does every production agent need one?

## Check yourself
- Who executes the tool: the model, LangChain, or you?
- What links a `ToolMessage` to the call it answers?
- Why does `create_agent` return a *graph*?
