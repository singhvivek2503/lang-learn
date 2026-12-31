# Lab 11: Capstone: policy research & briefing agent

**Goal:** combine everything into one realistic agentic system, run it in LangGraph Studio, trace it, and evaluate it.

## What it does
Given a request like *"Prepare a briefing for a new support hire on refunds and shipping"*:

```
START → plan ──Send×N──→ research (parallel sub-agents with a search tool)
                               ↓
                            write  ←──────────── revise (feedback, max 2)
                               ↓                    ↑
                            review (interrupt: human approves or gives feedback)
                               ↓ approve
                           remember (feedback → long-term per-user style preferences in the Store)
                               ↓
                              END
```
The second brief for the same user automatically follows the style preferences learned from the first.

| Concept | Where |
|---|---|
| Structured output | `planner` (Plan) and `pref_extractor` (Preferences) |
| Dynamic parallelism with `Send` | `fan_out` → `research` |
| Sub-agent with tools (`create_agent`) | `researcher` |
| Reducers | `notes`, `feedback` |
| Human-in-the-loop + `Command(goto)` | `review` |
| Bounded loop | `MAX_REVISIONS` |
| Long-term memory + runtime context | `remember`, `_preferences`, `Context` |
| Checkpointing + streaming | `main.py` |

## Run it
### CLI
```powershell
python -m labs.lab11_capstone.main
```
At the first review, type feedback such as *"use a table and keep it under 200 words"*. Then approve. Watch brief 2 follow it.

### LangGraph Studio (visual debugger)
```powershell
langgraph dev
```
This reads [`langgraph.json`](../../langgraph.json), starts a local API server, and opens Studio in the browser. Pick
`policy_brief`, submit `{"request": "..."}`, watch nodes light up, inspect state at each step, resume the interrupt
from the UI, and edit state to replay. Studio is the fastest way to debug graph logic.

`langgraph.json` is also the deployment manifest: the same project deploys to LangSmith Deployment (LangGraph Platform)
as a scalable API with persistence, streaming and cron jobs built in.

## Exercises (do at least three)
1. **Evaluate it.** Create a LangSmith dataset of 5 briefing requests with a list of facts each brief must contain.
   Write a target that runs the graph and auto-approves at the interrupt (resume with `{"action": "approve"}`), plus:
   a code evaluator for required facts, a citation evaluator (every paragraph cites a `.md` file), and an LLM judge
   for "uses only facts present in the handbook" (groundedness).
2. **Quality gate before the human.** Add a `critic` node between `write` and `review` that checks citations with
   structured output and loops back to `write` automatically (max 1 time) before bothering a human.
3. **Reviewer-friendly streaming.** Stream the writer's tokens to the console with `stream_mode=["updates", "messages"]`
   filtered to `langgraph_node == "write"`.
4. **Cheap workers.** Run researchers on `claude-haiku-5-5` and compare cost and eval scores against the default (lab 10 workflow).
5. **Durable + async.** Switch to `AsyncSqliteSaver`, make nodes `async def`, and run the graph with `ainvoke`.
6. **MCP tools.** Replace `search_policy` with a tool served by an MCP server using `langchain-mcp-adapters`
   (ask before adding packages to a real project; here it's your sandbox).
7. **Functional API.** Re-implement the pipeline with `@entrypoint` / `@task` from `langgraph.func` and compare
   readability with the graph version.

## Where to go next
- **Middleware** in `create_agent` (summarization, PII, guardrails, model fallback): https://docs.langchain.com/oss/python/langchain/middleware
- **Deep agents** (planning + file system + sub-agents harness built on LangGraph): search "deepagents" in the LangChain docs
- **Deployment**: https://docs.langchain.com/langsmith/deployments
- **LangGraph concepts** (durable execution, persistence, streaming): https://docs.langchain.com/oss/python/langgraph/overview
