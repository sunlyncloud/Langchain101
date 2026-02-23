# LangChain Task Manager Agent (Learn by Building)

This project teaches you how to build a task-managing AI agent with LangChain in 6 steps:

1. Plain Python + SQLite task manager (no AI)
2. Wrap task functions as LangChain tools
3. Build a LangChain agent that uses those tools
4. Add advanced features (tool-error middleware, streaming, structured output)
5. Build a LangGraph workflow version
6. Add a Web UI (Streamlit)

The idea is simple: learn the fundamentals first, then add AI on top.

## Project Structure

- `task_agent/store.py` - Core task database + task logic (CRUD, planning, summary)
- `task_agent/tools.py` - LangChain tools that call the core task logic
- `task_agent/agent.py` - Basic task agent and interactive chat loop
- `task_agent/advanced_agent.py` - Advanced LangChain features
- `examples/step1_core.py` - Step 1 demo
- `examples/step2_langchain_tools.py` - Step 2 demo
- `examples/step3_agent_chat.py` - Step 3 demo
- `examples/step4_advanced.py` - Step 4 demo
- `examples/step5_langgraph.py` - Step 5 LangGraph workflow demo
- `examples/step6_web_ui.py` - Step 6 Streamlit Web UI

## Setup

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your OpenAI key (for Steps 3-6)

```bash
cp .env.example .env
```

Then edit `.env` and set:

- `OPENAI_API_KEY`
- optionally `OPENAI_MODEL` (default: `gpt-4.1-mini`)

## Step 1: Build the Core Task Manager (No LLM)

Run:

```bash
PYTHONPATH=. python examples/step1_core.py
```

### What you learn in this step

- How to model a `Task`
- How to store tasks in SQLite (`CREATE`, `READ`, `UPDATE`, `DELETE`)
- How to add business logic (`plan_today`, `summary`)

### Why this matters

If you skip this and start with an agent first, the agent will have nothing reliable to act on.
Good agents are built on good tools, and good tools are built on solid business logic.

## Step 2: Turn Task Functions Into LangChain Tools

Run:

```bash
PYTHONPATH=. python examples/step2_langchain_tools.py
```

### What changes here

- We wrap Python functions with LangChain `@tool`
- The LLM can now call these functions later
- You can still test tools directly without using an agent

### Key concept

LangChain tools are the bridge between language reasoning and your real application logic.

## Step 3: Build a Basic Task Agent

Run:

```bash
PYTHONPATH=. python examples/step3_agent_chat.py
```

Try prompts like:

- `Add a high priority task to renew passport by 2026-03-01`
- `Show all open tasks`
- `Mark task 1 as done`
- `What should I do today?`
- `Summarize my workload`

### What you learn here

- `create_agent(...)`
- System prompts for behavior rules
- How agents choose and call tools
- How to keep conversation history in a loop

## Step 4: Advanced LangChain Features

Run:

```bash
PYTHONPATH=. python examples/step4_advanced.py
```

### What you learn here

- Middleware (`wrap_tool_call`) for safer tool failures
- Streaming agent output (`agent.stream(...)`)
- Structured output (Pydantic schema) for reliable daily plans

This is the step where your agent becomes easier to integrate into apps and UIs.

## Step 5: LangGraph Workflow (Guard + Tools + Delete Approval)

Run:

```bash
PYTHONPATH=. python examples/step5_langgraph.py
```

What you learn:

- explicit graph nodes and edges
- task-only guard before model call
- tool execution node (`ToolNode`)
- human approval before `delete_task`
- final response node

## Step 6: Web UI (Streamlit)

Run:

```bash
PYTHONPATH=. streamlit run examples/step6_web_ui.py
```

What you get:

- browser chat UI for the task agent
- strict task-only mode toggle
- quick prompt buttons
- task DB snapshot in the sidebar

## How the Agent Actually Works (Important)

The agent does **not** directly store tasks in its "memory".

Instead:

1. You ask in natural language
2. The LLM decides which tool to call
3. The tool reads/writes the SQLite database
4. The LLM reads tool results and responds

This design is more reliable than asking the LLM to remember task state in chat alone.

## Exercises (Recommended)

Learn faster by modifying the code yourself:

1. Add a `category` field (`work`, `personal`, `finance`, etc.)
2. Add recurring tasks (`daily`, `weekly`)
3. Add a `snooze_task` tool to postpone due dates
4. Add a `bulk_complete_tasks` tool
5. Build a small web UI (Streamlit/FastAPI + frontend)

## Next Level Ideas (After This)

- Add calendar integration (Google Calendar tool)
- Add reminders (email/Slack/WhatsApp)
- Add user authentication and multi-user task lists
- Switch from SQLite to PostgreSQL
- Add LangGraph for multi-step workflows and durable execution

## Debugging Tips

- If the agent gives wrong task details, verify it actually called a tool.
- If dates fail, use `YYYY-MM-DD`.
- If Steps 3-6 fail, check `.env` and `OPENAI_API_KEY`.
- Start by testing Step 2 tools before debugging the agent.

## Learning Path Summary (Basic -> Advanced)

1. `store.py`: application logic
2. `tools.py`: LangChain tool interface
3. `agent.py`: basic tool-calling agent
4. `advanced_agent.py`: middleware, streaming, structured output
5. `step5_langgraph.py`: explicit workflow orchestration (LangGraph)
6. `step6_web_ui.py`: browser UI for agent interaction

If you want, the next step can be upgrading the Web UI to use the LangGraph delete-approval flow with on-screen approve/deny buttons.
