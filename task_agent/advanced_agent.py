from __future__ import annotations

import os
from typing import Any

from .store import SQLiteTaskStore
from .tools import build_task_tools


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def _langchain_imports() -> dict[str, Any]:
    try:
        from langchain.agents import create_agent
        from langchain.agents.middleware import wrap_tool_call
        from langchain.messages import ToolMessage
        from pydantic import BaseModel, Field
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise ImportError(
            "Install runtime dependencies first: pip install -r requirements.txt"
        ) from exc
    return {
        "create_agent": create_agent,
        "wrap_tool_call": wrap_tool_call,
        "ToolMessage": ToolMessage,
        "BaseModel": BaseModel,
        "Field": Field,
    }


def build_advanced_task_agent(store: SQLiteTaskStore, model_name: str | None = None) -> Any:
    """
    Advanced agent:
    - middleware wraps tool failures into a user-friendly tool result
    - supports streaming and structured output examples
    """
    _load_env()
    imports = _langchain_imports()
    create_agent = imports["create_agent"]
    wrap_tool_call = imports["wrap_tool_call"]
    ToolMessage = imports["ToolMessage"]

    @wrap_tool_call
    def handle_tool_errors(request: Any, handler: Any) -> Any:
        try:
            return handler(request)
        except Exception as exc:  # noqa: BLE001
            return ToolMessage(
                content=(
                    "Tool error while managing tasks. "
                    f"Please fix the input and retry. Details: {exc}"
                ),
                tool_call_id=request.tool_call["id"],
            )

    model_name = model_name or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    tools = build_task_tools(store)
    return create_agent(
        model=f"openai:{model_name}",
        tools=tools,
        system_prompt=(
            "You are an advanced task management assistant. "
            "Prefer tools for facts, propose a realistic execution order, "
            "and explain tradeoffs when reprioritizing."
        ),
        middleware=[handle_tool_errors],
    )


def build_daily_plan_agent(store: SQLiteTaskStore, model_name: str | None = None) -> Any:
    """
    Separate agent demonstrating structured output for a daily plan.
    """
    _load_env()
    imports = _langchain_imports()
    create_agent = imports["create_agent"]
    BaseModel = imports["BaseModel"]
    Field = imports["Field"]

    class PlannedTask(BaseModel):
        task_id: int | None = Field(default=None, description="Task ID if known")
        title: str = Field(description="Task title")
        reason: str = Field(description="Why this task is placed here")
        duration_minutes: int = Field(description="Estimated focus duration")

    class DailyPlan(BaseModel):
        top_focus: list[PlannedTask] = Field(description="Ordered list of tasks for today")
        risk_notes: list[str] = Field(description="Risks, blockers, or follow-ups")

    model_name = model_name or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    tools = build_task_tools(store)
    return create_agent(
        model=f"openai:{model_name}",
        tools=tools,
        system_prompt=(
            "Create a practical plan for today using the task database. "
            "Use tools first, then return structured output."
        ),
        response_format=DailyPlan,
    )


def stream_once(agent: Any, user_prompt: str) -> None:
    """Simple streaming demo for learners."""
    print("\nStreaming events (compact):")
    for chunk in agent.stream({"messages": [{"role": "user", "content": user_prompt}]}):
        if "messages" not in chunk:
            continue
        last = chunk["messages"][-1]
        content = getattr(last, "content", "")
        if isinstance(content, str) and content.strip():
            print(content)
