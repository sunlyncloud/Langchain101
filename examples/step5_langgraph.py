"""Step 5: Small LangGraph task agent with guard + tools + delete approval."""

from __future__ import annotations

import argparse
import os
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from task_agent.agent import NON_TASK_REPLY, is_task_related_request
from task_agent.store import SQLiteTaskStore
from task_agent.tools import build_task_tools


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


class LangGraphTaskState(MessagesState):
    final_text: str
    blocked: bool
    delete_approved: bool | None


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


def _last_user_text(state: LangGraphTaskState) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            return _message_text(msg)
    return ""


def _last_ai_tool_calls(state: LangGraphTaskState) -> list[dict[str, Any]]:
    for msg in reversed(state["messages"]):
        if isinstance(msg, AIMessage):
            return list(getattr(msg, "tool_calls", []) or [])
    return []


def _last_ai_text(state: LangGraphTaskState) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, AIMessage):
            return _message_text(msg).lower()
    return ""


def _looks_like_delete_request(text: str) -> bool:
    normalized = text.strip().lower()
    if not normalized:
        return False
    return bool(
        re.search(r"\b(delete|remove)\b", normalized)
        and re.search(r"\b(task|tasks|it|that|weekly report|report|\d+)\b", normalized)
    )


def _is_contextual_followup(state: LangGraphTaskState, user_text: str) -> bool:
    """
    Allow short follow-ups like "yes" / "did you delete it?" if the prior assistant turn
    was clearly about tasks. This avoids false rejections from the keyword guard.
    """
    text = user_text.strip().lower()
    if not text:
        return False
    if text in {"yes", "y", "no", "n", "okay", "ok", "sure", "do it"}:
        last_ai = _last_ai_text(state)
        return any(
            token in last_ai
            for token in ("task", "delete", "remove", "approve", "confirm", "list", "update")
        )
    if re.search(r"\b(delete|removed?)\b", text) and re.search(r"\b(it|that)\b", text):
        return True
    return False


def build_langgraph_task_agent(db_path: str = "tasks.db", model_name: str | None = None):
    _load_env()
    store = SQLiteTaskStore(db_path)
    tools = build_task_tools(store)
    tool_node = ToolNode(tools)

    model_name = model_name or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    llm = ChatOpenAI(model=model_name, temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    planner_system = SystemMessage(
        content=(
            "You are a task management assistant. "
            "Only help with task-related requests. "
            "Use tools for task facts and task changes. "
            "If the request is unrelated to task management, refuse politely."
        )
    )
    final_system = SystemMessage(
        content=(
            "You are a task management assistant. "
            "Write the final user-facing answer using the conversation and tool results. "
            "Be concise and action-oriented."
        )
    )

    def guard_node(state: LangGraphTaskState) -> dict[str, Any]:
        user_text = _last_user_text(state)
        if not is_task_related_request(user_text) and not _is_contextual_followup(state, user_text):
            return {"blocked": True, "final_text": NON_TASK_REPLY}
        return {"blocked": False}

    def route_after_guard(state: LangGraphTaskState) -> str:
        return "final_response" if state.get("blocked") else "planner"

    def planner_node(state: LangGraphTaskState) -> dict[str, Any]:
        user_text = _last_user_text(state)
        ai_msg = llm_with_tools.invoke([planner_system, *state["messages"]])
        if _looks_like_delete_request(user_text) and not getattr(ai_msg, "tool_calls", None):
            # Prevent false claims like "I deleted it" without an actual tool call.
            return {
                "messages": [ai_msg],
                "final_text": (
                    "I have not deleted anything yet. "
                    "Please specify the task ID (for example: `delete task 2`) "
                    "or ask me to list tasks first."
                ),
            }
        return {"messages": [ai_msg]}

    def route_after_planner(state: LangGraphTaskState) -> str:
        if state.get("final_text"):
            return "final_response"
        tool_calls = _last_ai_tool_calls(state)
        if not tool_calls:
            return "final_response"
        if any(call.get("name") == "delete_task" for call in tool_calls):
            return "delete_approval"
        return "tools"

    def delete_approval_node(state: LangGraphTaskState) -> dict[str, Any]:
        tool_calls = _last_ai_tool_calls(state)
        delete_calls = [call for call in tool_calls if call.get("name") == "delete_task"]
        if not delete_calls:
            return {"delete_approved": True}

        # We cancel the whole tool batch if delete is denied (simpler and safer for learning).
        requested_ids: list[str] = []
        for call in delete_calls:
            args = call.get("args", {}) or {}
            requested_ids.append(str(args.get("task_id", "?")))
        prompt = (
            f"Approve delete_task for task id(s) {', '.join(requested_ids)}? "
            "[y/N]: "
        )
        decision = input(prompt).strip().lower()
        if decision not in {"y", "yes"}:
            return {
                "delete_approved": False,
                "final_text": (
                    "Deletion cancelled by user. No task was deleted. "
                    "You can ask me to list tasks or delete a specific task again."
                ),
            }
        return {"delete_approved": True}

    def route_after_delete_approval(state: LangGraphTaskState) -> str:
        return "tools" if state.get("delete_approved") else "final_response"

    def final_response_node(state: LangGraphTaskState) -> dict[str, Any]:
        if state.get("final_text"):
            return {}

        tool_results: list[str] = []
        for msg in reversed(state["messages"]):
            if isinstance(msg, ToolMessage):
                tool_results.append(_message_text(msg))
                continue
            break
        if tool_results:
            tool_results.reverse()
            return {"final_text": "\n".join(tool_results)}

        last = state["messages"][-1]
        # If planner already answered directly (no tool call), use that text.
        if isinstance(last, AIMessage) and not getattr(last, "tool_calls", None):
            return {"final_text": _message_text(last)}

        # If tools ran, ask model to turn tool outputs into a natural response.
        ai_msg = llm.invoke([final_system, *state["messages"]])
        return {"final_text": _message_text(ai_msg)}

    graph = StateGraph(LangGraphTaskState)
    graph.add_node("guard", guard_node)
    graph.add_node("planner", planner_node)
    graph.add_node("delete_approval", delete_approval_node)
    graph.add_node("tools", tool_node)
    graph.add_node("final_response", final_response_node)

    graph.add_edge(START, "guard")
    graph.add_conditional_edges(
        "guard",
        route_after_guard,
        {
            "planner": "planner",
            "final_response": "final_response",
        },
    )
    graph.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "tools": "tools",
            "delete_approval": "delete_approval",
            "final_response": "final_response",
        },
    )
    graph.add_conditional_edges(
        "delete_approval",
        route_after_delete_approval,
        {
            "tools": "tools",
            "final_response": "final_response",
        },
    )
    graph.add_edge("tools", "final_response")
    graph.add_edge("final_response", END)

    return graph.compile()


def chat_loop(db_path: str = "tasks.db", model_name: str | None = None) -> None:
    app = build_langgraph_task_agent(db_path=db_path, model_name=model_name)
    print("LangGraph Task Agent (type 'exit' to quit)")
    print("Delete requests require approval in the terminal.")
    messages: list[Any] = []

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


def show_graph(
    db_path: str = "tasks.db",
    model_name: str | None = None,
    *,
    fmt: str = "ascii",
) -> None:
    app = build_langgraph_task_agent(db_path=db_path, model_name=model_name)
    graph = app.get_graph()
    if fmt == "ascii":
        try:
            print(graph.draw_ascii())
        except ImportError as exc:
            raise SystemExit(
                "ASCII graph rendering requires optional dependency 'grandalf'. "
                "Install it with `pip install grandalf` or use "
                "`--graph-format mermaid`."
            ) from exc
        return
    if fmt == "mermaid":
        print(graph.draw_mermaid())
        return
    raise ValueError(f"Unsupported graph format: {fmt}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="tasks.db", help="SQLite database path")
    parser.add_argument("--model", default=None, help="OpenAI model name, e.g. gpt-4.1-mini")
    parser.add_argument(
        "--show-graph",
        action="store_true",
        help="Print the LangGraph workflow and exit",
    )
    parser.add_argument(
        "--graph-format",
        choices=["ascii", "mermaid"],
        default="ascii",
        help="Graph output format when using --show-graph",
    )
    args = parser.parse_args()
    if args.show_graph:
        show_graph(db_path=args.db, model_name=args.model, fmt=args.graph_format)
        return
    chat_loop(db_path=args.db, model_name=args.model)


if __name__ == "__main__":
    main()
