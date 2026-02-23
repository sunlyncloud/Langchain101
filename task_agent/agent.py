from __future__ import annotations

import os
import re
from typing import Any

from .store import SQLiteTaskStore
from .tools import build_task_tools


SYSTEM_PROMPT = """
You are a task management assistant.
Use tools to create, update, inspect, and prioritize tasks.

Rules:
- Always use tools for task data; do not invent task IDs or statuses.
- If the user gives an invalid date, ask for YYYY-MM-DD.
- When the user asks "what should I do now", call plan_today and explain why.
- Keep responses concise and action-oriented.
- Only handle task-management requests (tasks, priorities, deadlines, planning, workload).
- If a request is unrelated to task management, politely refuse and ask for a task-related request.
- Do not answer general knowledge, coding, math, or chit-chat questions.
""".strip()


NON_TASK_REPLY = (
    "I only handle task management requests. "
    "Please ask me to add/list/update/complete/prioritize tasks."
)


TASK_KEYWORDS = {
    "task",
    "tasks",
    "taks",
    "todo",
    "to-do",
    "priority",
    "priorities",
    "deadline",
    "deadlines",
    "due",
    "schedule",
    "plan",
    "planning",
    "workload",
    "focus",
    "complete",
    "completed",
    "done",
    "status",
    "remind",
    "reminder",
}


TASK_ACTION_HINTS = (
    "add ",
    "create ",
    "update ",
    "mark ",
    "delete ",
    "remove ",
    "finish ",
    "prioritize ",
    "what should i do",
)


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def is_task_related_request(user_input: str) -> bool:
    """Heuristic guard for strict mode; prompt rules remain the primary control."""
    text = user_input.strip().lower()
    if not text:
        return True
    if any(keyword in text for keyword in TASK_KEYWORDS):
        return True
    if any(hint in text for hint in TASK_ACTION_HINTS):
        return True
    if re.search(r"\btask\s*#?\d+\b", text):
        return True
    if re.search(r"\b\d{4}-\d{2}-\d{2}\b", text) and any(
        word in text for word in ("add", "due", "deadline", "task")
    ):
        return True
    return False


def build_task_agent(store: SQLiteTaskStore, model_name: str | None = None) -> Any:
    """Create a basic LangChain agent with the task tools."""
    _load_env()
    try:
        from langchain.agents import create_agent
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise ImportError(
            "LangChain is not installed. Run: pip install -r requirements.txt"
        ) from exc

    tools = build_task_tools(store)
    model_name = model_name or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    # Using provider-prefixed model string keeps setup simple for learners.
    return create_agent(
        model=f"openai:{model_name}",
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )


def extract_text(agent_result: dict[str, Any]) -> str:
    """Best-effort extraction of the final assistant text from LangChain agent output."""
    messages = agent_result.get("messages", [])
    for msg in reversed(messages):
        content = getattr(msg, "content", msg.get("content") if isinstance(msg, dict) else None)
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, list):
            text_parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(str(item.get("text", "")))
            if text_parts:
                return "\n".join(text_parts)
    return str(agent_result)


def chat_loop(
    db_path: str = "tasks.db",
    model_name: str | None = None,
    *,
    strict_task_only: bool = True,
) -> None:
    """Interactive terminal chat with the task agent."""
    store = SQLiteTaskStore(db_path)
    agent = build_task_agent(store, model_name=model_name)

    print("Task Agent (type 'exit' to quit)")
    print("Examples: 'add a high priority task to renew passport by 2026-03-01'")
    if strict_task_only:
        print("Strict mode: only task-related requests are allowed.")

    messages: list[dict[str, str]] = []
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue
        if strict_task_only and not is_task_related_request(user_input):
            print(f"Agent: {NON_TASK_REPLY}")
            continue
        messages.append({"role": "user", "content": user_input})
        result = agent.invoke({"messages": messages})
        answer = extract_text(result)
        print(f"Agent: {answer}")
        messages = result.get("messages", messages)
