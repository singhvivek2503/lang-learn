# Lab 08: Multi-agent systems

**Goal:** know the main multi-agent architectures, when they're worth the cost, and how to build a supervisor
team and a parallel map-reduce in LangGraph.

## First: do you need multiple agents?
A single agent with good tools beats a team for most tasks. Go multi-agent when:
- one agent has **too many tools** or too much context to choose well,
- sub-tasks need **different instructions/models** (a cheap fast model for lookups, a strong one for synthesis),
- work is **parallelizable** (research N topics, review N files),
- you want **separation of concerns** for testing and ownership.

Costs: more LLM calls, more latency, and information lost at every hand-off.

## Architectures
| Pattern | Shape | Good for |
|---|---|---|
| **Supervisor** | a router LLM picks which worker runs next, loops until done | heterogeneous specialists |
| **Map-reduce (`Send`)** | fan out N copies of a worker in parallel, then aggregate | the same task over many items |
| **Handoffs / swarm** | agents transfer control to each other via `Command(goto=...)` | conversational flows (triage → billing → tech) |
| **Hierarchical** | supervisors of supervisors (subgraphs) | large systems |
| **Agent as tool** | the main agent calls sub-agents as tools | simplest way to add a specialist |

## Key techniques

### Sub-agents as nodes (subgraphs)
`create_agent(...)` returns a compiled graph. Two ways to use it:
1. **Add it directly as a node** if it shares state keys (e.g. both use `messages`).
2. **Call it inside a node function** when states differ: map parent state → sub-agent input, run it, map result → parent update.
   This lab uses option 2, which gives you full control over what each agent sees.

### Share results, not scratchpads
Pass workers' *final text* between agents, not their raw message histories. It's cheaper and clearer. With current
Claude models it's also required: thinking blocks are bound to the conversation that produced them, and a request
must never end with an `AIMessage`. So each worker gets a fresh `HumanMessage` briefing.

### `Send`: dynamic parallelism
A conditional edge can return `[Send("node", payload), ...]`. Each `Send` runs `node` with its own payload in the
same super-step (in parallel); results merge through a reducer such as `Annotated[list, operator.add]`.
The number of branches is decided at runtime.

### `Command(goto=...)`
The supervisor returns `Command(goto=worker, update={...})`, which routes and updates state in one return value.

## Run it
```powershell
python -m labs.lab08_multi_agent.main
```
Turn on LangSmith tracing (lab 09 `.env` settings) and look at the trace tree. It's the best way to understand who did what.

## Exercises
1. **Agent-as-tool.** Rebuild the supervisor team as a single `create_agent` whose tools are
   `ask_policy_researcher(question)` and `ask_order_analyst(question)`, each wrapping a sub-agent. Compare traces, latency and tokens.
2. **Cheaper workers.** Give workers `init_chat_model("anthropic:claude-haiku-5-5", max_tokens=8000)` and keep
   the strong model for the supervisor and writer. Did quality hold?
3. **Handoff.** Build a two-agent customer chat (`triage` ↔ `refunds`) where each agent has a
   `transfer_to_<other>` tool, and a node that returns `Command(goto=other_agent)` when that tool is called.
4. **Map-reduce with structured output.** Make `assess_order` return a Pydantic `Assessment` and have
   `summarize` build a table of eligible/ineligible orders.
5. **Subgraph streaming.** Stream the team with `graph.stream(..., stream_mode="updates", subgraphs=True)`.

## Check yourself
- What information is lost at a hand-off, and how do you mitigate it?
- Why does the supervisor need a round limit?
- When would you pick `Send` over a supervisor?
