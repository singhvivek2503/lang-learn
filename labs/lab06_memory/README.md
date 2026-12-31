# Lab 06: Memory and persistence

**Goal:** give agents short-term memory (per conversation), long-term memory (across conversations), and
learn to inspect and rewind execution.

## Concepts

### Short-term memory = checkpointer + thread
`builder.compile(checkpointer=InMemorySaver())` saves a **checkpoint** (full state + what runs next) after
every super-step. Each conversation is a **thread**:
```python
config = {"configurable": {"thread_id": "conv-42"}}
graph.invoke({"messages": [user_msg]}, config)   # only send the NEW message
```
State for `conv-42` is loaded, your input is merged via reducers, and the graph continues. A different
`thread_id` starts fresh.

| Checkpointer | Use |
|---|---|
| `InMemorySaver` | tests, notebooks |
| `SqliteSaver` (`langgraph-checkpoint-sqlite`) | local apps, demos |
| `PostgresSaver` (`langgraph-checkpoint-postgres`) | production |

### Inspecting and time travel
- `graph.get_state(config)` gives a `StateSnapshot` with `.values`, `.next` (nodes to run), `.config` (includes `checkpoint_id`).
- `graph.get_state_history(config)` lists every checkpoint, newest first.
- `graph.invoke(None, snapshot.config)` **replays** from that checkpoint, creating a new branch (fork). Old history is kept.
- `graph.update_state(config, values, as_node=...)` writes into state as if a node had produced it.

### Long-term memory = Store
Checkpoints belong to one thread. Facts about a *user* ("prefers short answers", "works in EU timezone")
belong in a **Store**: a key-value document store organised by namespace tuples.
```python
store.put(("memories", user_id), key, {"fact": "..."})
store.search(("memories", user_id))         # optionally query=..., if the store has an embedding index
```
Pass `store=` to `compile()`; nodes access it via `runtime.store`.

### Runtime context
Static per-run data (user id, tenant, feature flags) goes in a **context schema**, not in state:
```python
graph = builder.compile(...)          # builder = StateGraph(State, context_schema=Context)
graph.invoke(inputs, config, context=Context(user_id="alice"))
def node(state, runtime: Runtime[Context]): runtime.context.user_id
```

### Context window management
Long threads grow forever. Options: trim old messages before calling the model (`langchain_core.messages.trim_messages`),
summarize, or move facts into the Store. Because current Claude models tie thinking blocks to the exact history,
**trim or summarize what you send to the model inside the node, and don't delete or rewrite messages in the stored state.**

## Run it
```powershell
python -m labs.lab06_memory.main
```

## Exercises
1. **Durable memory.** Swap `InMemorySaver` for SQLite and confirm a conversation survives a restart:
   ```python
   from langgraph.checkpoint.sqlite import SqliteSaver
   with SqliteSaver.from_conn_string("labs.db") as checkpointer:
       graph = builder.compile(checkpointer=checkpointer, store=store)
   ```
2. **Fork a conversation.** Using `get_state_history`, find the checkpoint right after the first user turn and
   replay from it. Print both branches' last answer. Inspect them in LangSmith (lab 09).
3. **Semantic memory search.** Create `InMemoryStore(index={"embed": embeddings, "dims": 384})` with the lab 03
   embeddings and use `store.search(ns, query=last_user_message, limit=3)` to fetch only *relevant* memories.
4. **Memory hygiene.** The extractor can store duplicates. Make it receive existing memories and return only *new* facts.
5. **Trimming.** In the `agent` node, send only the last 6 messages to the model using
   `trim_messages(..., strategy="last", token_counter=len, max_tokens=6, start_on="human")`.

## Check yourself
- What's the difference between a thread and a user?
- Why is `user_id` in runtime context rather than in state?
- Why not delete old messages from state to save tokens?
