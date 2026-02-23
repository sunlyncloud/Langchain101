"""Step 2: Test LangChain tools directly (without agent reasoning yet)."""

from task_agent.store import SQLiteTaskStore
from task_agent.tools import build_task_tools


def main() -> None:
    store = SQLiteTaskStore("tasks.db")
    tools = {tool.name: tool for tool in build_task_tools(store)}

    print("Calling tools directly...")
    print(
        tools["add_task"].invoke(
            {
                "title": "Finish LangChain practice",
                "priority": "high",
                "due_date": "2026-02-25",
                "tags": "learning,langchain",
            }
        )
    )
    print(tools["task_summary"].invoke({}))
    print(tools["plan_today"].invoke({"limit": 3}))


if __name__ == "__main__":
    main()
