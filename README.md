# LangChain Task Manager Agent (Learn by Building)

This project teaches you how to build a task-managing AI agent with LangChain in 4 steps:

1. Plain Python + SQLite task manager (no AI)
2. Wrap task functions as LangChain tools
3. Build a LangChain agent that uses those tools
4. Add advanced features (tool-error middleware, streaming, structured output)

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

### 3. Add your OpenAI key (for Steps 3-4)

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
- If Steps 3-4 fail, check `.env` and `OPENAI_API_KEY`.
- Start by testing Step 2 tools before debugging the agent.

## Learning Path Summary (Basic -> Advanced)

1. `store.py`: application logic
2. `tools.py`: LangChain tool interface
3. `agent.py`: reasoning + tool usage
4. `advanced_agent.py`: production-oriented improvements

If you want, the next step can be building a web UI for this agent (Streamlit or FastAPI + React).
