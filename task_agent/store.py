from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterable


ALLOWED_PRIORITIES = {"low": 1, "medium": 2, "high": 3, "urgent": 4}
ALLOWED_STATUSES = {"todo", "in_progress", "done"}


@dataclass
class Task:
    id: int
    title: str
    description: str
    status: str
    priority: str
    due_date: str | None
    tags: str
    created_at: str
    updated_at: str

    def to_display(self) -> str:
        due = self.due_date or "No due date"
        tags = self.tags or "-"
        return (
            f"[#{self.id}] {self.title} | status={self.status} | "
            f"priority={self.priority} | due={due} | tags={tags}"
        )


class SQLiteTaskStore:
    """Simple persistent task store used by the LangChain tools."""

    def __init__(self, db_path: str = "tasks.db") -> None:
        self.db_path = str(Path(db_path))
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'todo',
                    priority TEXT NOT NULL DEFAULT 'medium',
                    due_date TEXT,
                    tags TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _row_to_task(self, row: sqlite3.Row) -> Task:
        return Task(
            id=row["id"],
            title=row["title"],
            description=row["description"],
            status=row["status"],
            priority=row["priority"],
            due_date=row["due_date"],
            tags=row["tags"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def add_task(
        self,
        title: str,
        description: str = "",
        priority: str = "medium",
        due_date: str | None = None,
        tags: str = "",
    ) -> Task:
        title = title.strip()
        if not title:
            raise ValueError("title cannot be empty")
        priority = priority.lower().strip()
        if priority not in ALLOWED_PRIORITIES:
            raise ValueError(f"priority must be one of: {sorted(ALLOWED_PRIORITIES)}")
        if due_date:
            self._validate_due_date(due_date)
        now = datetime.utcnow().isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO tasks (title, description, status, priority, due_date, tags, created_at, updated_at)
                VALUES (?, ?, 'todo', ?, ?, ?, ?, ?)
                """,
                (title, description.strip(), priority, due_date, tags.strip(), now, now),
            )
            conn.commit()
            task_id = int(cur.lastrowid)
        return self.get_task(task_id)

    def get_task(self, task_id: int) -> Task:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            raise ValueError(f"task {task_id} not found")
        return self._row_to_task(row)

    def list_tasks(
        self,
        status: str = "all",
        priority: str | None = None,
        search: str | None = None,
    ) -> list[Task]:
        clauses: list[str] = []
        params: list[object] = []
        status = status.strip().lower()
        if status != "all":
            if status not in ALLOWED_STATUSES:
                raise ValueError(f"status must be one of: {sorted(ALLOWED_STATUSES)} or 'all'")
            clauses.append("status = ?")
            params.append(status)
        if priority:
            priority = priority.strip().lower()
            if priority not in ALLOWED_PRIORITIES:
                raise ValueError(f"priority must be one of: {sorted(ALLOWED_PRIORITIES)}")
            clauses.append("priority = ?")
            params.append(priority)
        if search:
            clauses.append("(title LIKE ? OR description LIKE ? OR tags LIKE ?)")
            q = f"%{search.strip()}%"
            params.extend([q, q, q])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        # Order by status, priority, due date (closest first), then most recent updates.
        sql = f"""
            SELECT * FROM tasks
            {where}
            ORDER BY
                CASE status
                    WHEN 'todo' THEN 1
                    WHEN 'in_progress' THEN 2
                    WHEN 'done' THEN 3
                    ELSE 4
                END,
                CASE priority
                    WHEN 'urgent' THEN 1
                    WHEN 'high' THEN 2
                    WHEN 'medium' THEN 3
                    WHEN 'low' THEN 4
                    ELSE 5
                END,
                CASE WHEN due_date IS NULL OR due_date = '' THEN 1 ELSE 0 END,
                due_date ASC,
                updated_at DESC
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_task(row) for row in rows]

    def update_task(
        self,
        task_id: int,
        *,
        title: str | None = None,
        description: str | None = None,
        status: str | None = None,
        priority: str | None = None,
        due_date: str | None = None,
        tags: str | None = None,
        clear_due_date: bool = False,
    ) -> Task:
        updates: list[str] = []
        params: list[object] = []

        if title is not None:
            title = title.strip()
            if not title:
                raise ValueError("title cannot be empty")
            updates.append("title = ?")
            params.append(title)
        if description is not None:
            updates.append("description = ?")
            params.append(description.strip())
        if status is not None:
            status = status.strip().lower()
            if status not in ALLOWED_STATUSES:
                raise ValueError(f"status must be one of: {sorted(ALLOWED_STATUSES)}")
            updates.append("status = ?")
            params.append(status)
        if priority is not None:
            priority = priority.strip().lower()
            if priority not in ALLOWED_PRIORITIES:
                raise ValueError(f"priority must be one of: {sorted(ALLOWED_PRIORITIES)}")
            updates.append("priority = ?")
            params.append(priority)
        if clear_due_date:
            updates.append("due_date = NULL")
        elif due_date is not None:
            if due_date != "":
                self._validate_due_date(due_date)
                updates.append("due_date = ?")
                params.append(due_date)
            else:
                updates.append("due_date = NULL")
        if tags is not None:
            updates.append("tags = ?")
            params.append(tags.strip())

        if not updates:
            raise ValueError("no fields to update")

        updates.append("updated_at = ?")
        params.append(datetime.utcnow().isoformat(timespec="seconds"))
        params.append(task_id)
        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE tasks SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            conn.commit()
            if cur.rowcount == 0:
                raise ValueError(f"task {task_id} not found")
        return self.get_task(task_id)

    def complete_task(self, task_id: int) -> Task:
        return self.update_task(task_id, status="done")

    def delete_task(self, task_id: int) -> None:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            conn.commit()
            if cur.rowcount == 0:
                raise ValueError(f"task {task_id} not found")

    def plan_today(self, limit: int = 5) -> list[Task]:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        tasks = [t for t in self.list_tasks(status="all") if t.status != "done"]
        today = date.today().isoformat()

        def rank(task: Task) -> tuple[int, int, str, str]:
            overdue_or_due_today = 0
            if task.due_date and task.due_date <= today:
                overdue_or_due_today = -1
            priority_rank = -ALLOWED_PRIORITIES.get(task.priority, 0)
            due_rank = task.due_date or "9999-12-31"
            in_progress_rank = 0 if task.status == "in_progress" else 1
            return (overdue_or_due_today, priority_rank, due_rank, str(in_progress_rank))

        return sorted(tasks, key=rank)[:limit]

    def summary(self) -> str:
        tasks = self.list_tasks(status="all")
        if not tasks:
            return "No tasks yet."
        counts = {"todo": 0, "in_progress": 0, "done": 0}
        for task in tasks:
            counts[task.status] = counts.get(task.status, 0) + 1
        upcoming = [t for t in tasks if t.status != "done" and t.due_date]
        upcoming.sort(key=lambda t: t.due_date or "9999-12-31")
        lines = [
            f"Total tasks: {len(tasks)}",
            f"Todo: {counts['todo']}, In progress: {counts['in_progress']}, Done: {counts['done']}",
        ]
        if upcoming:
            lines.append("Next due tasks:")
            lines.extend(f"- {t.to_display()}" for t in upcoming[:3])
        return "\n".join(lines)

    @staticmethod
    def _validate_due_date(value: str) -> None:
        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError("due_date must be in YYYY-MM-DD format") from exc


def format_task_list(tasks: Iterable[Task]) -> str:
    task_list = list(tasks)
    if not task_list:
        return "No matching tasks."
    return "\n".join(task.to_display() for task in task_list)
