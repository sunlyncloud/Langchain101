"""Step 1: Use the task manager without any LLM or LangChain."""

from task_agent.store import SQLiteTaskStore, format_task_list


def main() -> None:
    store = SQLiteTaskStore("tasks.db")

    print("Adding sample tasks...")
    t1 = store.add_task(
        title="Prepare weekly report",
        description="Collect metrics and draft highlights",
        priority="high",
        due_date="2026-02-24",
        tags="work,report",
    )
    t2 = store.add_task(
        title="Book doctor appointment",
        priority="medium",
        due_date="2026-02-28",
        tags="personal,health",
    )
    store.update_task(t2.id, status="in_progress")

    print("\nCurrent tasks:")
    print(format_task_list(store.list_tasks()))

    print("\nSuggested focus for today:")
    print(format_task_list(store.plan_today(limit=3)))

    print("\nSummary:")
    print(store.summary())

    print(f"\nCompleting task #{t1.id}...")
    store.complete_task(t1.id)
    print(format_task_list(store.list_tasks()))


if __name__ == "__main__":
    main()
