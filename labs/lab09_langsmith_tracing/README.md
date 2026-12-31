# Lab 09: LangSmith observability and tracing

**Goal:** see exactly what your agents did (every prompt, tool call, token and millisecond), add your own code to
traces, and capture user feedback.

## Concepts

### Turning it on
Set these in `.env` (no code changes needed for LangChain/LangGraph):
```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=langchain-labs
```
Every `invoke`/`stream` of a Runnable now sends a **trace** (a tree of **runs**) to that project. Open
https://smith.langchain.com → Tracing Projects → `langchain-labs`.

Vocabulary:
- **Run**: one unit of work (LLM call, tool, chain, graph node, retriever). Has inputs, outputs, latency, tokens, cost, errors.
- **Trace**: the root run and all its children.
- **Project**: a bucket of traces (per app/environment).
- **Thread**: traces grouped into a conversation by metadata key `thread_id`/`session_id`/`conversation_id`.

### Tracing your own code: `@traceable`
Non-LangChain functions (your own retrieval, an HTTP call, post-processing) don't appear unless you decorate them:
```python
from langsmith import traceable

@traceable(run_type="retriever", name="vector_lookup")
def lookup(q): ...
```
Nested decorated calls (and LangChain calls inside them) become children automatically. Context propagates through
Python `contextvars`, so threads you spawn yourself may need the context passed along explicitly.

### Tags, metadata, names
Attach them per call via `config` to filter and group in the UI:
```python
chain.invoke(x, config={"run_name": "triage", "tags": ["prod", "v2"], "metadata": {"user_id": "u1", "thread_id": "t1"}})
```
For `@traceable` functions: `fn(x, langsmith_extra={"metadata": {...}, "tags": [...]})`.

### Feedback
Attach scores to runs: thumbs up/down from users, or automated checks. Pass your own `run_id` in config so you know
the ID before the run finishes, then `Client().create_feedback(run_id, key="user_rating", score=1)`.

### Prompt hub
Version prompts in LangSmith instead of code: `client.push_prompt("support-system", object=prompt)` and
`client.pull_prompt("support-system")` (or `"support-system:<commit>"` to pin a version). Lets non-engineers iterate
on prompts in the Playground.

### Privacy and cost controls
- Disable tracing for a block: `with langsmith.tracing_context(enabled=False): ...`
- Hide sensitive payloads: `LANGSMITH_HIDE_INPUTS=true` / `LANGSMITH_HIDE_OUTPUTS=true`, or a `Client(hide_inputs=fn)`.
- Sample in production: `LANGSMITH_TRACING_SAMPLING_RATE=0.1`.
- Traces are sent in a background thread. In short scripts, flush before exit (the lab does this).

## Run it
```powershell
python -m labs.lab09_langsmith_tracing.main
```
Then in the UI:
1. Open the `answer_question` trace. Expand the tree: your `@traceable` functions, the prompt, the LLM call with token counts.
2. Filter by tag `lab09` and by metadata `customer_tier = pro`.
3. Open the **Threads** tab: the two-turn conversation is grouped.
4. Find the run with the `helpfulness` feedback score.
5. Re-run lab 07 or 08 and explore an agent trace: see how each graph node is a child run.

## Exercises
1. **Find the slow step.** In lab 08's trace, which run dominates latency? Which uses the most tokens?
2. **Trace an error.** Make a tool raise an exception and find the error run in LangSmith. Filter the project by `error`.
3. **Prompt hub round-trip.** Push lab 03's `RAG_PROMPT`, edit it in the UI, pull it back and use it.
4. **Dashboard.** In the project's Monitor tab, look at latency p50/p99, token usage and error rate. Create a custom
   chart grouped by the `customer_tier` metadata.
5. **Online evaluation (UI).** Create an automation rule on the project that runs an LLM-as-judge on a sample of traces
   (e.g. "is the answer polite?"). This is how you monitor quality in production without labelled data.

## Check yourself
- What's the difference between a run, a trace and a thread?
- Why would a `@traceable` function called from a worker thread show up as a separate trace?
- What would you never want to log, and how do you prevent it?
