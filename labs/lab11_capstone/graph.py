"""Lab 11 capstone: a policy research & briefing agent.

plan -> (parallel) research xN -> write -> human review --approve--> remember -> END
                                     ^            |
                                     +--revise----+

Combines: structured output (planner), Send fan-out (researchers), sub-agents with tools,
interrupt (review), Store + runtime context (per-user style preferences), revision loop with a cap.

This module exports `builder` plus `graph`, compiled WITHOUT a checkpointer/store, for LangGraph Studio
(`langgraph dev` supplies its own persistence). main.py compiles its own copy with in-memory persistence.
"""
from __future__ import annotations

import operator
import uuid
from dataclasses import dataclass
from typing import Annotated, Literal, TypedDict

from langchain.agents import create_agent
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, Send, interrupt
from pydantic import BaseModel, Field

from common import TODAY, get_model
from support_tools import search_policy

model = get_model()
MAX_REVISIONS = 2


@dataclass
class Context:
    user_id: str = "default-user"


class BriefState(TypedDict, total=False):
    request: str
    sub_questions: list[str]
    notes: Annotated[list[str], operator.add]
    draft: str
    feedback: Annotated[list[str], operator.add]
    revisions: int
    approved: bool


class ResearchTask(TypedDict):
    question: str


class Plan(BaseModel):
    sub_questions: list[str] = Field(
        description="2 to 5 focused, non-overlapping research questions that together cover the request"
    )


planner = model.with_structured_output(Plan, method="json_schema")

researcher = create_agent(
    model,
    tools=[search_policy],
    system_prompt=(
        f"Today is {TODAY}. You research one question about Kestrel Labs policies. Search the handbook "
        "(more than once if needed), then reply with bullet-point facts, each followed by its source file "
        "in brackets. If the handbook doesn't cover something, say so explicitly."
    ),
)


def _preferences(runtime: Runtime[Context]) -> list[str]:
    if runtime.store is None:
        return []
    user_id = runtime.context.user_id if runtime.context else "default-user"
    return [item.value["preference"] for item in runtime.store.search(("preferences", user_id))]


# ---------------- nodes ----------------
def plan(state: BriefState) -> dict:
    result = planner.invoke(f"Break this briefing request into research questions:\n\n{state['request']}")
    return {"sub_questions": result.sub_questions, "revisions": 0}


def fan_out(state: BriefState) -> list[Send]:
    return [Send("research", {"question": q}) for q in state["sub_questions"]]


def research(task: ResearchTask) -> dict:
    result = researcher.invoke({"messages": [{"role": "user", "content": task["question"]}]})
    return {"notes": [f"### {task['question']}\n{result['messages'][-1].text}"]}


def write(state: BriefState, runtime: Runtime[Context]) -> dict:
    prefs = _preferences(runtime)
    prompt = (
        "Write a briefing document in markdown that answers the request using ONLY the research notes. "
        "Keep source citations like [refunds.md]. Flag gaps the notes call out.\n\n"
        f"REQUEST:\n{state['request']}\n\nRESEARCH NOTES:\n" + "\n\n".join(state["notes"])
    )
    if prefs:
        prompt += "\n\nREADER'S STANDING PREFERENCES:\n" + "\n".join(f"- {p}" for p in prefs)
    if state.get("feedback"):
        prompt += (f"\n\nPREVIOUS DRAFT:\n{state['draft']}\n\nREVIEWER FEEDBACK TO ADDRESS:\n"
                   + "\n".join(f"- {f}" for f in state["feedback"]))
    return {"draft": model.invoke(prompt).text}


def review(state: BriefState) -> Command[Literal["write", "remember"]]:
    decision = interrupt({
        "draft": state["draft"],
        "revisions_so_far": state.get("revisions", 0),
        "instructions": "Resume with {'action': 'approve'} or {'action': 'revise', 'feedback': '...'}",
    })
    if decision.get("action") == "revise" and state.get("revisions", 0) < MAX_REVISIONS:
        return Command(goto="write", update={"feedback": [decision["feedback"]],
                                             "revisions": state.get("revisions", 0) + 1})
    return Command(goto="remember", update={"approved": decision.get("action") == "approve"})


class Preferences(BaseModel):
    preferences: list[str] = Field(
        description="General, reusable style/format preferences implied by the feedback "
                    "(e.g. 'prefers tables'). Exclude anything specific to this one document."
    )


pref_extractor = model.with_structured_output(Preferences, method="json_schema")


def remember(state: BriefState, runtime: Runtime[Context]) -> dict:
    """Turn reviewer feedback into long-term per-user preferences for future briefs."""
    if not state.get("feedback") or runtime.store is None:
        return {}
    user_id = runtime.context.user_id if runtime.context else "default-user"
    result = pref_extractor.invoke("Reviewer feedback:\n" + "\n".join(state["feedback"]))
    for pref in result.preferences:
        runtime.store.put(("preferences", user_id), str(uuid.uuid4()), {"preference": pref})
    return {}


# ---------------- wiring ----------------
builder = StateGraph(BriefState, context_schema=Context)
builder.add_node("plan", plan)
builder.add_node("research", research)
builder.add_node("write", write)
builder.add_node("review", review)
builder.add_node("remember", remember)
builder.add_edge(START, "plan")
builder.add_conditional_edges("plan", fan_out, ["research"])
builder.add_edge("research", "write")   # waits for every parallel researcher
builder.add_edge("write", "review")
builder.add_edge("remember", END)

graph = builder.compile()  # for `langgraph dev` / Studio (server injects persistence)
