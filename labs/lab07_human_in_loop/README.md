# Lab 07: Human-in-the-loop (HITL)

**Goal:** pause an agent before a risky action, let a human approve or reject it, and resume, possibly hours later
and on a different server.

## Concepts

### `interrupt()` and `Command(resume=...)`
```python
from langgraph.types import interrupt, Command

def review(state):
    decision = interrupt({"question": "Approve?", "details": ...})   # pauses here
    ...                                                              # continues here on resume
```
- `interrupt(payload)` saves a checkpoint and stops the graph. `invoke` returns a result containing
  `"__interrupt__"`, a list of `Interrupt` objects whose `.value` is your payload.
- Resume with `graph.invoke(Command(resume=decision), config)` on the **same `thread_id`**. `interrupt()` then returns `decision`.
- Requires a checkpointer. The pause is just a saved checkpoint, so resume can happen in another process.

### Gotcha: the node re-runs from the top
On resume, LangGraph re-executes the interrupted node **from its first line**; `interrupt()` returns the resume
value instead of pausing. So:
- Code *before* `interrupt()` runs twice. Keep it side-effect free (no emails, no DB writes), or put side effects in a later node.
- Multiple `interrupt()` calls in one node are matched by order. Don't put them in conditional branches that can change between runs.

### Routing with `Command(goto=..., update=...)`
A node can return `Command(goto="tools", update={...})` to update state **and** choose the next node, with no
separate conditional edge. Annotate the return type (`-> Command[Literal["tools", "agent"]]`) so the graph
diagram knows the possible targets.

### Approve / reject / modify
| Decision | Implementation |
|---|---|
| approve | `goto="tools"`: run the tool call as the model wrote it |
| reject (with feedback) | answer the tool call with a `ToolMessage("Rejected by reviewer: ...")` and `goto="agent"`: the model adapts |
| modify | **don't edit the AI message's tool args.** With current Claude models, editing an earlier assistant turn breaks its thinking blocks (400 error). Reject with feedback like "use amount 300 instead" and let the model make a new call. History stays append-only. |

### Prebuilt option
`create_agent(..., middleware=[HumanInTheLoopMiddleware(interrupt_on={"issue_refund": True})])` gives you this
gate without writing the graph. Learn the manual version first, then read
https://docs.langchain.com/oss/python/langchain/human-in-the-loop for the middleware's decision format.

## Run it (interactive)
```powershell
python -m labs.lab07_human_in_loop.main
```
Try once with `approve`, once with `reject` + a reason like "manager says max $300 goodwill refund".

## Exercises
1. **Threshold gate.** Only interrupt for refunds over $500 (the handbook's rule); smaller refunds go straight to `tools`.
2. **Resume later.** Use `SqliteSaver`. Run until the interrupt, exit the process, then write a second script that
   resumes the same `thread_id` with an approval.
3. **Ask-the-human tool.** Give the agent an `ask_human(question)` tool implemented with `interrupt()`, so the
   agent can ask for missing info (e.g. the order ID) mid-run.
4. **Audit trail.** Add `decisions: Annotated[list[dict], operator.add]` to state, recording who approved what and when.
5. **Prove the re-run gotcha.** Put `print("review node started")` before `interrupt()`. How many times does it print?

## Check yourself
- Why is a checkpointer mandatory for `interrupt`?
- What happens if you resume with a different `thread_id`?
- Why is "reject with feedback" safer than editing the tool call?
