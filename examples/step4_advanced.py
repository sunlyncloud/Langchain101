"""Step 4: Advanced examples (streaming + structured output)."""

import argparse
import pprint

from task_agent.advanced_agent import build_advanced_task_agent, build_daily_plan_agent, stream_once
from task_agent.store import SQLiteTaskStore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="tasks.db", help="SQLite database path")
    parser.add_argument("--model", default=None, help="OpenAI model name")
    args = parser.parse_args()

    store = SQLiteTaskStore(args.db)

    advanced_agent = build_advanced_task_agent(store, model_name=args.model)
    stream_once(advanced_agent, "List my open tasks and tell me what I should do first.")

    print("\nStructured daily plan example:")
    plan_agent = build_daily_plan_agent(store, model_name=args.model)
    result = plan_agent.invoke(
        {"messages": [{"role": "user", "content": "Create my best plan for today from current tasks."}]}
    )
    # LangChain returns structured output in the "structured_response" key.
    pprint.pp(result.get("structured_response", result))


if __name__ == "__main__":
    main()
