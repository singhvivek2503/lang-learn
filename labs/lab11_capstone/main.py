"""Lab 11 capstone CLI driver: persistence, interactive review, memory across briefs.

Run: python -m labs.lab11_capstone.main
"""
import uuid

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from labs.lab11_capstone.graph import Context, builder

store = InMemoryStore()
app = builder.compile(checkpointer=InMemorySaver(), store=store)


def run_brief(request: str, user_id: str) -> str:
    config = {
        "configurable": {"thread_id": str(uuid.uuid4())},
        "metadata": {"user_id": user_id},   # shows up in LangSmith for filtering
        "run_name": "policy_brief",
    }
    ctx = Context(user_id=user_id)

    # Stream progress so long runs don't look frozen.
    stream = app.stream({"request": request}, config, context=ctx, stream_mode="updates")
    while True:
        interrupted = None
        for update in stream:
            if "__interrupt__" in update:
                interrupted = update["__interrupt__"][0].value
            else:
                print("  done:", ", ".join(update.keys()))
        if interrupted is None:
            break

        print("\n" + "=" * 70 + "\nDRAFT\n" + "=" * 70)
        print(interrupted["draft"])
        answer = input("\n[a]pprove or type feedback to revise: ").strip()
        decision = {"action": "approve"} if answer.lower() in ("a", "approve", "") else \
                   {"action": "revise", "feedback": answer}
        stream = app.stream(Command(resume=decision), config, context=ctx, stream_mode="updates")

    return app.get_state(config).values["draft"]


if __name__ == "__main__":
    user = "alex"
    print("Brief 1 (give feedback like 'use a table and keep it under 200 words')\n")
    run_brief("Prepare a briefing for a new support hire on refunds and shipping rules.", user)

    print("\nLearned preferences:", [i.value["preference"] for i in store.search(("preferences", user))])

    print("\nBrief 2 (should already follow your preferences)\n")
    final = run_brief("Prepare a briefing for a new engineer on security and time-off rules.", user)
    print("\nFINAL BRIEF 2:\n", final)
