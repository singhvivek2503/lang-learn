# Lab 01: Models, messages, prompts, LCEL

**Goal:** be fluent with LangChain's core building block, the `Runnable`, before touching agents.

## Concepts

### 1. Chat models are Runnables
Every LangChain component (models, prompts, parsers, retrievers, tools, and later whole LangGraph graphs)
implements the same `Runnable` interface:

| Method | What it does |
|---|---|
| `invoke(input, config=None)` | one input → one output |
| `stream(input)` | yields chunks as they're produced |
| `batch([inputs])` | runs many inputs concurrently (thread pool) |
| `ainvoke` / `astream` / `abatch` | async versions |

Learn this interface once and it works everywhere. `config` is how you pass cross-cutting things
(tags, metadata, callbacks, `thread_id`, `recursion_limit`) without touching function signatures.

`init_chat_model("anthropic:claude-opus-5-6")` picks the provider class for you, so swapping providers
means changing a string.

### 2. Messages
A conversation is a list of messages: `SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`.
You can also pass plain dicts `{"role": "user", "content": "..."}` or just a string (treated as one human message).

`AIMessage` carries more than text:
- `.content`: a string **or a list of content blocks** (thinking, text, tool_use). Current Claude models always think, so expect a list.
- `.text`: just the text (use this).
- `.tool_calls`: parsed tool calls (lab 02).
- `.usage_metadata`: input/output token counts.

### 3. Prompt templates
`ChatPromptTemplate.from_messages([...])` is a Runnable that turns a dict into a list of messages.
Variables use `{curly}` syntax. `MessagesPlaceholder("history")` splices a list of messages in.

### 4. LCEL: composing with `|`
`prompt | model | to_text` builds a `RunnableSequence`. The output of each step is the input of the next.
Plain functions become Runnables when composed (`RunnableLambda`). Composition gives you stream/batch/async
and tracing **for free** on the whole chain.

> LCEL is great for straight pipelines. As soon as you need loops, branching on LLM output, or state,
> use LangGraph (lab 04+). Don't build agents out of nested LCEL.

### 5. Structured output
`model.with_structured_output(PydanticModel, method="json_schema")` returns a Runnable whose output is a
validated Pydantic instance. Use it for extraction, classification, routing decisions.
`method="json_schema"` uses the provider's native JSON-schema mode. The older default (a forced tool call)
is rejected by current Claude models.

## Run it
```powershell
python -m labs.lab01_models_prompts.main
```
Read `main.py` top to bottom; each `demo_*` function is one concept.

## Exercises
1. **Conversation memory by hand.** Write a REPL loop (`while True: input()`) that keeps a `messages` list,
   appends each `HumanMessage` and the returned `AIMessage`, and prints `.text`. Ask "my name is X" and then
   "what's my name?". You've just built what LangGraph checkpointers automate in lab 06.
2. **Prompt with history.** Rebuild exercise 1 using `ChatPromptTemplate` with a system message and
   `MessagesPlaceholder("history")`.
3. **Structured extraction.** Define a `Meeting` model (`title`, `date`, `attendees: list[str]`,
   `action_items: list[ActionItem]` where `ActionItem` has `owner` and `task`). Extract it from a messy
   meeting-notes paragraph you write.
4. **Batching + cost.** Use `chain.batch()` on 5 inputs with `config={"max_concurrency": 2}`. Sum
   `usage_metadata["output_tokens"]` across results (hint: put the model last in the chain so you get `AIMessage`s).
5. **Async.** Rewrite `demo_stream` with `astream` and `asyncio.run`.

## Check yourself
- Why is `msg.text` safer than `msg.content`?
- What does `prompt | model` return *before* you call `invoke`?
- When would you stop using LCEL and reach for LangGraph?
