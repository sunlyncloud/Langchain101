"""LangGraph Studio entrypoint for the Step 5 task workflow graph."""

from examples.step5_langgraph import build_langgraph_task_agent

# Compiled graph object consumed by `langgraph dev` via langgraph.json
graph = build_langgraph_task_agent()

