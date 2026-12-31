# LangChain · LangGraph · LangSmith Labs (Python)

A hands-on path from "call an LLM" to "ship an evaluated, observable, multi-agent system".
Every lab has a `README.md` (concepts + exercises) and a runnable `main.py` (reference solution).

## Roadmap

| # | Lab | You learn | LLM calls? |
|---|-----|-----------|-----------|
| 01 | [Models, messages, prompts](labs/lab01_models_prompts/README.md) | `init_chat_model`, messages, prompt templates, LCEL pipe composition, streaming, batching, structured output | yes |
| 02 | [Tools & agents](labs/lab02_tools_agents/README.md) | `@tool`, `bind_tools`, a hand-written tool loop, `create_agent`, structured agent output | yes |
| 03 | [RAG](labs/lab03_rag/README.md) | loaders, splitters, embeddings, vector stores, 2-step RAG vs agentic RAG | yes |
| 04 | [LangGraph fundamentals](labs/lab04_langgraph_basics/README.md) | `StateGraph`, state + reducers, nodes, edges, conditional routing, loops, stream modes | **no** (free) |
| 05 | [ReAct agent from scratch](labs/lab05_react_from_scratch/README.md) | `MessagesState`, `ToolNode`, `tools_condition`, recursion limits, token streaming | yes |
| 06 | [Memory & persistence](labs/lab06_memory/README.md) | checkpointers, threads, time travel, long-term `Store`, runtime context | yes |
| 07 | [Human-in-the-loop](labs/lab07_human_in_loop/README.md) | `interrupt`, `Command(resume=...)`, approval gates, re-execution gotcha | yes |
| 08 | [Multi-agent systems](labs/lab08_multi_agent/README.md) | supervisor pattern, sub-agents as nodes, `Send` map-reduce, `Command(goto=...)` | yes |
| 09 | [LangSmith tracing](labs/lab09_langsmith_tracing/README.md) | auto-tracing, `@traceable`, tags/metadata, threads, feedback, prompt hub | yes |
| 10 | [LangSmith evaluation](labs/lab10_langsmith_evals/README.md) | datasets, code evaluators, LLM-as-judge, trajectory checks, experiment comparison | yes |
| 11 | [Capstone: research analyst](labs/lab11_capstone/README.md) | everything combined + LangGraph Studio (`langgraph dev`) | yes |
| 12 | [Self-improving agent](labs/lab12_self_improving/README.md) | eval-driven prompt optimization: an agent that diagnoses its failures, rewrites its prompt, and proves it on a held-out test split; durable resumable runs; prompt hub versioning | yes |

Suggested pace: 01–03 (day 1), 04–05 (day 2), 06–07 (day 3), 08 (day 4), 09–10 (day 5), 11 (day 6), 12 (day 7).
If you only care about LangGraph, still skim 01–02: everything later builds on messages and tools.

## Setup

Requires **Python 3.11+** (LangChain 1.x needs 3.10+).

```powershell
cd langchain-labs
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env              # then fill in the keys
```

Optional, lab 11 only: `pip install -r requirements-studio.txt` for LangGraph Studio. On Python 3.15 this needs
Microsoft C++ Build Tools, because one dependency has no prebuilt wheel yet.

In VS Code, pick the venv as the interpreter (Ctrl+Shift+P → "Python: Select Interpreter" → `.venv`),
otherwise the editor reports every package as missing.

Keys you need:

- `ANTHROPIC_API_KEY`: create one at https://platform.claude.com (Console → API keys). LangChain's Anthropic integration reads this variable.
- `LANGSMITH_API_KEY`: free account at https://smith.langchain.com (Settings → API Keys). Needed from lab 09 on, but turn tracing on early: seeing traces makes labs 02–08 much easier to understand.

Run every lab **from the repo root, as a module** (so `common.py` is importable):

```powershell
python -m labs.lab04_langgraph_basics.main
```

## Model choice and cost

`common.get_model()` reads `LAB_MODEL` from `.env` (format `provider:model-id`). The default is
`anthropic:claude-opus-5-6`. For cheaper practice runs, set `LAB_MODEL=anthropic:claude-haiku-5-5`.
Because `init_chat_model` is provider-agnostic, any other LangChain provider also works, e.g. `openai:...`
once you `pip install langchain-openai`.

Note: Claude Opus 5.6 requires your org to have 30-day data retention (not zero-data-retention).

## Gotchas when using LangChain with current Claude models (read once, saves hours)

These apply to Claude Opus/Sonnet 5.6 and similar recent models. The labs already follow them.

1. **Thinking is always on**, so `AIMessage.content` is often a *list of blocks* (thinking + text + tool_use), not a string. Use `msg.text` to get just the text.
2. **Don't pass `temperature` / `top_p` / `top_k`**: newer models reject sampling parameters.
3. **No forced tool choice.** `bind_tools(..., tool_choice="any")` or a specific tool name returns 400. Steer with the prompt instead.
4. **Structured output:** use `with_structured_output(Schema, method="json_schema")` (native JSON-schema mode) and in agents `response_format=ProviderStrategy(Schema)`. The default tool-calling method forces a tool call → 400. Avoid `dict` fields in schemas (they can come back empty); use lists of small models.
5. **Never end a request on an `AIMessage`.** That's "prefill" and returns 400. If you hand one agent's output to another, wrap it in a `HumanMessage`.
6. **History is append-only.** Don't edit or delete earlier AI messages (thinking blocks are tied to the exact conversation). To "change" what an agent did, append a new message saying so. Lab 07 shows this.
7. **Set `max_tokens`.** LangChain's Anthropic default is low; `get_model()` sets 16000.

## Repo layout

```
common.py            # get_model(), handbook loader, keyword search
support_tools.py     # shared tools: orders, policy search, calculator, refunds
data/handbook/*.md   # tiny fictional company handbook used for RAG + tools
labs/labNN_*/        # README.md + main.py per lab
```

## Official docs (bookmark these)

- LangChain: https://docs.langchain.com/oss/python/langchain/overview
- LangGraph: https://docs.langchain.com/oss/python/langgraph/overview
- LangSmith: https://docs.langchain.com/langsmith/home
- Anthropic integration: https://docs.langchain.com/oss/python/integrations/chat/anthropic

APIs in this space move fast. If an import fails, check the installed version (`pip show langchain langgraph`) and the docs before assuming the lab is wrong. Then fix it, because that's part of learning the stack.
