"""Step 3: Interactive task agent chat (requires OpenAI API key and LangChain deps)."""

import argparse

from task_agent.agent import chat_loop


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="tasks.db", help="SQLite database path")
    parser.add_argument("--model", default=None, help="OpenAI model name, e.g. gpt-4.1-mini")
    parser.add_argument(
        "--allow-general",
        action="store_true",
        help="Allow non-task questions (disables strict task-only input filter)",
    )
    args = parser.parse_args()
    chat_loop(
        db_path=args.db,
        model_name=args.model,
        strict_task_only=not args.allow_general,
    )


if __name__ == "__main__":
    main()
