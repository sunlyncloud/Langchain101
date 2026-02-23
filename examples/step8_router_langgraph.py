"""Step 8: Router LangGraph that delegates to specialized workflows."""

from __future__ import annotations

import argparse
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from examples.step5_langgraph import build_langgraph_task_agent
from examples.step7_daily_plan_langgraph import build_daily_plan_workflow


class RouterState(MessagesState):
    route: str
    final_text: str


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


def _last_user_text(state: RouterState) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            return _message_text(msg)
    return ""


def _looks_like_daily_planning_request(text: str) -> bool:
    normalized = text.strip().lower()
    return any(
        phrase in normalized
        for phrase in (
            "what should i do",
            "plan my day",
            "daily plan",
            "prioritize my tasks",
            "prioritize my work",
            "focus today",
            "what should i focus on",
            "workload today",
            "today",
        )
    )


def build_router_workflow(db_path: str = "tasks.db", model_name: str | None = None):
    task_graph = build_langgraph_task_agent(db_path=db_path, model_name=model_name)
    daily_plan_graph = build_daily_plan_workflow(db_path=db_path, model_name=model_name)

    def route_intent_node(state: RouterState) -> dict[str, Any]:
        user_text = _last_user_text(state)
        route = "daily_plan" if _looks_like_daily_planning_request(user_text) else "task_agent"
        return {"route": route}

    def route_after_intent(state: RouterState) -> str:
        return "daily_plan_subgraph" if state.get("route") == "daily_plan" else "task_agent_subgraph"

    def task_agent_subgraph_node(state: RouterState) -> dict[str, Any]:
        result = task_graph.invoke({"messages": state["messages"]})
        return {
            "messages": list(result.get("messages", state["messages"])),
            "final_text": result.get("final_text", ""),
        }

    def daily_plan_subgraph_node(state: RouterState) -> dict[str, Any]:
        result = daily_plan_graph.invoke({"messages": state["messages"]})
        return {
            "messages": list(result.get("messages", state["messages"])),
            "final_text": result.get("final_text", ""),
        }

    graph = StateGraph(RouterState)
    graph.add_node("route_intent", route_intent_node)
    graph.add_node("task_agent_subgraph", task_agent_subgraph_node)
    graph.add_node("daily_plan_subgraph", daily_plan_subgraph_node)

    graph.add_edge(START, "route_intent")
    graph.add_conditional_edges(
        "route_intent",
        route_after_intent,
        {
            "task_agent_subgraph": "task_agent_subgraph",
            "daily_plan_subgraph": "daily_plan_subgraph",
        },
    )
    graph.add_edge("task_agent_subgraph", END)
    graph.add_edge("daily_plan_subgraph", END)

    return graph.compile()


def show_graph(db_path: str = "tasks.db", model_name: str | None = None, *, fmt: str = "ascii") -> None:
    app = build_router_workflow(db_path=db_path, model_name=model_name)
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
    app = build_router_workflow(db_path=db_path, model_name=model_name)
    messages: list[Any] = []
    print("Router Workflow (LangGraph) - type 'exit' to quit")
    print("Routes planning requests to daily_plan_workflow, others to task_agent.")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue
        messages = [*messages, HumanMessage(content=user_input)]
        state = app.invoke({"messages": messages})
        messages = list(state.get("messages", messages))
        route_used = state.get("route", "unknown")
        print(f"[route={route_used}]")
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

