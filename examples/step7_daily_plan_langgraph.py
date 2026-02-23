"""Step 7: A second LangGraph workflow for daily planning."""

from __future__ import annotations

import argparse
import os
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph

from task_agent.agent import NON_TASK_REPLY, is_task_related_request
from task_agent.store import SQLiteTaskStore
from task_agent.tools import build_task_tools


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


class DailyPlanState(MessagesState):
    blocked: bool
    final_text: str
    task_summary_text: str
    today_candidates_text: str


def _message_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return str(content)


def _last_user_text(state: DailyPlanState) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            return _message_text(msg)
    return ""


def _looks_like_planning_request(text: str) -> bool:
    normalized = text.strip().lower()
    return any(
        phrase in normalized
        for phrase in (
            "what should i do",
            "plan my day",
            "today",
            "prioritize",
            "priority",
            "focus",
            "schedule my",
            "daily plan",
            "workload",
        )
    )


def build_daily_plan_workflow(db_path: str = "tasks.db", model_name: str | None = None):
    _load_env()
    store = SQLiteTaskStore(db_path)
    tools = {tool.name: tool for tool in build_task_tools(store)}

    model_name = model_name or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    llm = ChatOpenAI(model=model_name, temperature=0)

    def guard_node(state: DailyPlanState) -> dict[str, Any]:
        user_text = _last_user_text(state)
        if not is_task_related_request(user_text):
            return {"blocked": True, "final_text": NON_TASK_REPLY}
        if not _looks_like_planning_request(user_text):
            return {
                "blocked": True,
                "final_text": (
                    "This workflow is for daily planning and prioritization. "
                    "Try: 'What should I do today?' or 'Plan my day from my tasks'."
                ),
            }
        return {"blocked": False}

    def route_after_guard(state: DailyPlanState) -> str:
        return "final_response" if state.get("blocked") else "gather_context"

    def gather_context_node(_: DailyPlanState) -> dict[str, Any]:
        # Explicit workflow step: gather task facts first (deterministic, no LLM here).
        task_summary_text = tools["task_summary"].invoke({})
        today_candidates_text = tools["plan_today"].invoke({"limit": 5})
        return {
            "task_summary_text": task_summary_text,
            "today_candidates_text": today_candidates_text,
        }

    def planner_node(state: DailyPlanState) -> dict[str, Any]:
        user_text = _last_user_text(state)
        ai = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "You are a daily planning assistant. "
                        "Use the provided task summary and focus candidates to create a practical plan. "
                        "Keep it concise. Include: top 3 priorities, suggested order, and one risk note."
                    )
                ),
                SystemMessage(content=f"Task summary:\n{state.get('task_summary_text', '')}"),
                SystemMessage(content=f"Focus candidates:\n{state.get('today_candidates_text', '')}"),
                HumanMessage(content=user_text or "Create my plan for today."),
            ]
        )
        return {"messages": [ai]}

    def final_response_node(state: DailyPlanState) -> dict[str, Any]:
        if state.get("final_text"):
            return {}
        last = state["messages"][-1]
        if isinstance(last, AIMessage):
            return {"final_text": _message_text(last)}
        return {"final_text": "No plan generated."}

    graph = StateGraph(DailyPlanState)
    graph.add_node("guard", guard_node)
    graph.add_node("gather_context", gather_context_node)
    graph.add_node("planner", planner_node)
    graph.add_node("final_response", final_response_node)

    graph.add_edge(START, "guard")
    graph.add_conditional_edges(
        "guard",
        route_after_guard,
        {
            "gather_context": "gather_context",
            "final_response": "final_response",
        },
    )
    graph.add_edge("gather_context", "planner")
    graph.add_edge("planner", "final_response")
    graph.add_edge("final_response", END)

    return graph.compile()


def show_graph(db_path: str = "tasks.db", model_name: str | None = None, *, fmt: str = "ascii") -> None:
    app = build_daily_plan_workflow(db_path=db_path, model_name=model_name)
    graph = app.get_graph()
    if fmt == "ascii":
        try:
            print(graph.draw_ascii())
        except ImportError as exc:
            raise SystemExit(
                "ASCII graph rendering requires 'grandalf'. "
                "Install it or use `--graph-format mermaid`."
            ) from exc
        return
    if fmt == "mermaid":
        print(graph.draw_mermaid())
        return
    raise ValueError(f"Unsupported graph format: {fmt}")


def chat_loop(db_path: str = "tasks.db", model_name: str | None = None) -> None:
    app = build_daily_plan_workflow(db_path=db_path, model_name=model_name)
    messages: list[Any] = []
    print("Daily Plan Workflow (LangGraph) - type 'exit' to quit")
    print("Try: 'What should I do today?'")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue
        messages = [*messages, HumanMessage(content=user_input)]
        state = app.invoke({"messages": messages})
        messages = list(state.get("messages", messages))
        print(f"Agent: {state.get('final_text', '')}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="tasks.db", help="SQLite database path")
    parser.add_argument("--model", default=None, help="OpenAI model name")
    parser.add_argument("--show-graph", action="store_true", help="Print workflow graph and exit")
    parser.add_argument(
        "--graph-format",
        choices=["ascii", "mermaid"],
        default="ascii",
        help="Graph format when using --show-graph",
    )
    args = parser.parse_args()
    if args.show_graph:
        show_graph(db_path=args.db, model_name=args.model, fmt=args.graph_format)
        return
    chat_loop(db_path=args.db, model_name=args.model)


if __name__ == "__main__":
    main()

