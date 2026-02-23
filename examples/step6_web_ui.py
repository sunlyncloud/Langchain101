"""Step 6: Streamlit Web UI for chatting with the task agent."""

from __future__ import annotations

from typing import Any

import streamlit as st

from task_agent.agent import NON_TASK_REPLY, build_task_agent, extract_text, is_task_related_request
from task_agent.store import SQLiteTaskStore, format_task_list


def _default_suggestions() -> list[str]:
    return [
        "Show all open tasks",
        "What should I do today?",
        "Add a high priority task to renew passport by 2026-03-01",
        "Summarize my workload",
    ]


@st.cache_resource(show_spinner=False)
def _build_agent_cached(db_path: str, model_name: str | None):
    store = SQLiteTaskStore(db_path)
    agent = build_task_agent(store, model_name=model_name)
    return agent


def _ensure_session_state() -> None:
    st.session_state.setdefault("ui_messages", [])
    st.session_state.setdefault("lc_messages", [])


def _reset_chat() -> None:
    st.session_state["ui_messages"] = []
    st.session_state["lc_messages"] = []


def _add_ui_message(role: str, content: str) -> None:
    st.session_state["ui_messages"].append({"role": role, "content": content})


def _render_chat() -> None:
    for msg in st.session_state["ui_messages"]:
        with st.chat_message("assistant" if msg["role"] == "assistant" else "user"):
            st.markdown(msg["content"])


def _task_snapshot(db_path: str) -> None:
    store = SQLiteTaskStore(db_path)
    st.caption("Task DB snapshot")
    status_filter = st.selectbox("Status", ["all", "todo", "in_progress", "done"], index=0)
    tasks = store.list_tasks(status=status_filter)
    st.code(format_task_list(tasks), language=None)


def main() -> None:
    st.set_page_config(page_title="Task Agent Web UI", page_icon="🗂️", layout="wide")
    _ensure_session_state()

    st.title("Task Agent Web UI")
    st.caption("Chat with your LangChain task manager agent in the browser")

    with st.sidebar:
        st.subheader("Settings")
        db_path = st.text_input("SQLite DB path", value="tasks.db")
        model_name_raw = st.text_input("OpenAI model (optional)", value="")
        model_name = model_name_raw.strip() or None
        strict_task_only = st.toggle("Strict task-only mode", value=True)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Reset Chat", use_container_width=True):
                _reset_chat()
                st.rerun()
        with col2:
            if st.button("Refresh View", use_container_width=True):
                st.rerun()

        st.divider()
        _task_snapshot(db_path)

    # Build once per db/model combo
    try:
        agent = _build_agent_cached(db_path, model_name)
    except Exception as exc:  # noqa: BLE001
        st.error(
            "Failed to initialize the agent. Check dependencies/.env/API key.\n\n"
            f"Details: {exc}"
        )
        return

    suggestions = _default_suggestions()
    cols = st.columns(len(suggestions))
    for idx, suggestion in enumerate(suggestions):
        if cols[idx].button(suggestion, key=f"suggestion_{idx}", use_container_width=True):
            st.session_state["_pending_prompt"] = suggestion

    _render_chat()

    prompt = st.chat_input("Ask the task agent...")
    if st.session_state.get("_pending_prompt") and not prompt:
        prompt = st.session_state.pop("_pending_prompt")

    if not prompt:
        return

    _add_ui_message("user", prompt)
    with st.chat_message("user"):
        st.markdown(prompt)

    if strict_task_only and not is_task_related_request(prompt):
        reply = NON_TASK_REPLY
        _add_ui_message("assistant", reply)
        with st.chat_message("assistant"):
            st.markdown(reply)
        return

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        response_placeholder.markdown("Thinking...")
        try:
            lc_messages = st.session_state["lc_messages"]
            lc_messages.append({"role": "user", "content": prompt})
            result = agent.invoke({"messages": lc_messages})
            reply = extract_text(result)
            st.session_state["lc_messages"] = result.get("messages", lc_messages)
        except Exception as exc:  # noqa: BLE001
            reply = f"Agent error: {exc}"
        response_placeholder.markdown(reply)

    _add_ui_message("assistant", reply)


if __name__ == "__main__":
    main()
