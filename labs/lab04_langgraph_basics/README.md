# Lab 04: LangGraph fundamentals (no LLM, no cost)

**Goal:** understand LangGraph's execution model with plain Python functions, so that when LLMs are added in
lab 05 the only new thing is the LLM.

## Why LangGraph?
Agents are loops with branches, state, pauses and retries. LangGraph models that explicitly as a **state machine**:

- **State**: a typed dict (`TypedDict`, dataclass or Pydantic) shared by all nodes.
- **Nodes**: functions `state -> partial update` (a dict containing only the keys they change).
- **Edges**: which node runs next. Fixed (`add_edge`) or computed (`add_conditional_edges`).
- **Reducers**: how an update is merged into state. Default = overwrite. `Annotated[list, operator.add]` = append.

Execution runs in **super-steps** (Pregel/BSP model): all nodes scheduled for a step run (possibly in parallel),
their updates are merged via reducers, then the next set of nodes is chosen. After each super-step a
**checkpoint** can be saved, which is what makes memory, human-in-the-loop, time travel and fault tolerance possible (labs 06–07).

```
builder = StateGraph(State)
builder.add_node("name", fn)
builder.add_edge(START, "name")
builder.add_conditional_edges("name", router_fn)   # router returns next node name(s)
graph = builder.compile()                           # -> a Runnable: invoke / stream / batch
```

### Reducers matter
If two nodes write the same key in one super-step and the key has no reducer, you get `InvalidUpdateError`.
With `Annotated[list[str], operator.add]` both updates are appended. Messages use the special `add_messages`
reducer (lab 05), which appends but also **replaces** a message with the same `id`.

### Stream modes
| mode | yields |
|---|---|
| `values` | full state after each step |
| `updates` | `{node_name: update}` per node |
| `messages` | LLM tokens + metadata (lab 05) |
| `custom` | anything you emit with `get_stream_writer()` |
| `debug` | everything |

## The example graph
A support-ticket triage pipeline:
```
START → classify ─┬→ billing ─┐
                  ├→ tech    ─┼→ qa_check ─┬→ END
                  └→ general ─┘     ↑      └→ rewrite ┐
                                    └─────────────────┘
```

## Run it
```powershell
python -m labs.lab04_langgraph_basics.main
```
It prints a Mermaid diagram. Paste it into https://mermaid.live to see the graph.

## Exercises
1. **Reducer bug.** Remove `Annotated[..., operator.add]` from `log`. What happens and why?
2. **Parallel fan-out.** Add a `sentiment` node that runs in parallel with `classify` (two edges from `START`).
   Join them before routing. Which state keys need reducers now?
3. **Custom stream.** In `rewrite`, call `get_stream_writer()` (from `langgraph.config`) and emit
   `{"progress": "rewriting attempt N"}`. Consume with `stream_mode=["updates", "custom"]`.
4. **Retry policy.** Make `classify` randomly raise an exception 50% of the time, then add it with
   `builder.add_node("classify", classify, retry_policy=RetryPolicy(max_attempts=5))`
   (`from langgraph.types import RetryPolicy`). Verify it recovers.
5. **Recursion limit.** Make `qa_check` never approve. What error do you get? Pass
   `config={"recursion_limit": 6}` and observe.

## Check yourself
- Why do nodes return *partial* updates instead of mutating `state`?
- What's a super-step, and why does it matter for parallel nodes?
- How does a conditional edge tell LangGraph where to go next?
