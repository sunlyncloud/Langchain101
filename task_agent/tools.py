from __future__ import annotations

from typing import Any

from .store import SQLiteTaskStore, format_task_list


def build_task_tools(store: SQLiteTaskStore) -> list[Any]:
    """Create LangChain tools bound to a task store instance."""
    try:
        from langchain.tools import tool
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise ImportError(
            "LangChain is not installed. Run: pip install -r requirements.txt"
        ) from exc

    @tool
    def add_task(
        title: str,
        description: str = "",
        priority: str = "medium",
        due_date: str = "",
        tags: str = "",
    ) -> str:
        """Create a new task. due_date must be YYYY-MM-DD or empty."""
        task = store.add_task(
            title=title,
            description=description,
            priority=priority,
            due_date=due_date or None,
            tags=tags,
        )
        return f"Created task: {task.to_display()}"

    @tool
    def get_task(task_id: int) -> str:
        """Get one task by ID."""
        return store.get_task(task_id).to_display()

    @tool
    def list_tasks(
        status: str = "all",
        priority: str = "",
        search: str = "",
    ) -> str:
        """List tasks. status can be all/todo/in_progress/done."""
        tasks = store.list_tasks(
            status=status,
            priority=priority or None,
            search=search or None,
        )
        return format_task_list(tasks)

    @tool
    def update_task_fields(
        task_id: int,
        title: str = "",
        description: str = "",
        due_date: str = "",
        tags: str = "",
    ) -> str:
        """Update title, description, due_date (YYYY-MM-DD), or tags. Leave fields empty to keep unchanged."""
        kwargs: dict[str, Any] = {}
        if title:
            kwargs["title"] = title
        if description:
            kwargs["description"] = description
        if tags:
            kwargs["tags"] = tags
        if due_date:
            if due_date.lower() == "none":
                kwargs["clear_due_date"] = True
            else:
                kwargs["due_date"] = due_date
        task = store.update_task(task_id, **kwargs)
        return f"Updated task: {task.to_display()}"

    @tool
    def set_task_status(task_id: int, status: str) -> str:
        """Set task status to todo, in_progress, or done."""
        task = store.update_task(task_id, status=status)
        return f"Updated status: {task.to_display()}"

    @tool
    def set_task_priority(task_id: int, priority: str) -> str:
        """Set task priority to low, medium, high, or urgent."""
        task = store.update_task(task_id, priority=priority)
        return f"Updated priority: {task.to_display()}"

    @tool
    def complete_task(task_id: int) -> str:
        """Mark a task as done."""
        task = store.complete_task(task_id)
        return f"Completed: {task.to_display()}"

    @tool
    def delete_task(task_id: int) -> str:
        """Delete a task by ID."""
        store.delete_task(task_id)
        return f"Deleted task #{task_id}"

    @tool
    def plan_today(limit: int = 5) -> str:
        """Suggest the best tasks to focus on today, ordered by urgency and priority."""
        return format_task_list(store.plan_today(limit=limit))

    @tool
    def task_summary() -> str:
        """Return a quick overview of workload and upcoming due dates."""
        return store.summary()

    return [
        add_task,
        get_task,
        list_tasks,
        update_task_fields,
        set_task_status,
        set_task_priority,
        complete_task,
        delete_task,
        plan_today,
        task_summary,
    ]
