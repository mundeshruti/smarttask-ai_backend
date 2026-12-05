"""AI features of SmartTask, powered by the local LLM (see llm.py).

Ask AI (chat) answers from two sources:
  1. the user's tasks, loaded from MySQL and given to the model as a list
     (cited as [#id]);
  2. the stored document chunks most relevant to the question, found by
     embedding similarity (see rag_service.py, cited as [D1], [D2], ...).
The model is told to answer only from these, in natural language.
"""

import json
import os
import re
from collections.abc import Iterator
from datetime import date, timedelta

from sqlalchemy.orm import Session

import llm
import rag_service
from models import Task

MAX_CONTEXT_TASKS = int(os.getenv("AI_MAX_CONTEXT_TASKS", "150"))
MAX_DESCRIPTION_CHARS = 300
MAX_HISTORY_MESSAGES = 10
# How many document chunks Ask AI may use, and how similar they must be.
# Below ~0.5 a chunk is usually unrelated (e.g. a task question).
CHAT_DOC_TOP_K = int(os.getenv("CHAT_DOC_TOP_K", "4"))
CHAT_DOC_MIN_SCORE = float(os.getenv("CHAT_DOC_MIN_SCORE", "0.5"))
NOT_FOUND_REPLY = "I couldn't find that in your tasks or documents."


# ---------------------------------------------------------------------------
# Database -> text
# ---------------------------------------------------------------------------

def load_tasks(db: Session, pending_only: bool = False) -> list[Task]:
    query = db.query(Task)
    if pending_only:
        query = query.filter(Task.completed.is_(False))
    # Pending first, then by due date (no due date last), newest first.
    query = query.order_by(
        Task.completed.asc(),
        Task.due_date.is_(None),
        Task.due_date.asc(),
        Task.id.desc(),
    )
    return query.limit(MAX_CONTEXT_TASKS).all()


def _due_label(due: date | None, completed: bool, today: date) -> str:
    if due is None:
        return "no due date"
    days = (due - today).days
    if completed:
        return f"due {due.isoformat()}"
    if days < 0:
        return f"due {due.isoformat()} (OVERDUE by {-days} day{'s' if days != -1 else ''})"
    if days == 0:
        return f"due {due.isoformat()} (due TODAY)"
    if days == 1:
        return f"due {due.isoformat()} (due tomorrow)"
    return f"due {due.isoformat()} (in {days} days)"


def format_task(task: Task, today: date) -> str:
    description = (task.description or "").strip().replace("\n", " ")
    if len(description) > MAX_DESCRIPTION_CHARS:
        description = description[:MAX_DESCRIPTION_CHARS] + "..."
    parts = [
        f'[#{task.id}] "{task.title}"',
        f"priority: {task.priority or 'Medium'}",
        _due_label(task.due_date, bool(task.completed), today),
        "status: completed" if task.completed else "status: pending",
    ]
    if description:
        parts.append(f"description: {description}")
    return " | ".join(parts)


def build_task_context(tasks: list[Task], today: date) -> str:
    if not tasks:
        return "(The user has no tasks.)"
    return "\n".join(format_task(t, today) for t in tasks)


def compute_stats(tasks: list[Task], today: date) -> dict:
    pending = [t for t in tasks if not t.completed]
    week_end = today + timedelta(days=7)
    return {
        "total": len(tasks),
        "pending": len(pending),
        "completed": len(tasks) - len(pending),
        "overdue": sum(1 for t in pending if t.due_date and t.due_date < today),
        "due_today": sum(1 for t in pending if t.due_date == today),
        "due_this_week": sum(
            1 for t in pending if t.due_date and today <= t.due_date <= week_end
        ),
        "high_priority_pending": sum(1 for t in pending if t.priority == "High"),
    }


def extract_task_ids(text: str, tasks: list[Task]) -> list[int]:
    known = {t.id for t in tasks}
    found: list[int] = []
    for match in re.findall(r"#(\d+)", text):
        task_id = int(match)
        if task_id in known and task_id not in found:
            found.append(task_id)
    return found


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

def _assistant_system_prompt(tasks: list[Task], today: date) -> str:
    stats = compute_stats(tasks, today)
    return (
        "You are SmartTask AI, an assistant inside a task management app.\n"
        f"Today is {today.strftime('%A, %d %B %Y')} ({today.isoformat()}).\n\n"
        "Below is the user's task list from the database. "
        "Answer ONLY using this list. Do not invent tasks, dates or details. "
        "If the answer is not in the list, say so briefly.\n"
        "Whenever you mention a task, cite it as [#id] right after its title, "
        'for example: "Write report [#12]".\n'
        "Keep answers short and practical. Use plain text; short bullet "
        "lists with '-' are fine. No markdown headings or tables.\n\n"
        "EXACT COUNTS (always use these numbers, never count yourself): "
        f"{stats['total']} tasks listed, {stats['pending']} pending, "
        f"{stats['completed']} completed, {stats['overdue']} overdue, "
        f"{stats['due_today']} due today, "
        f"{stats['due_this_week']} due in the next 7 days (including today), "
        f"{stats['high_priority_pending']} high priority pending.\n\n"
        "TASKS:\n"
        f"{build_task_context(tasks, today)}"
    )


def _clean_history(history: list[dict] | None) -> list[dict]:
    cleaned = []
    for item in (history or [])[-MAX_HISTORY_MESSAGES:]:
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            cleaned.append({"role": role, "content": content})
    return cleaned


def _find_document_chunks(
    db: Session, message: str, history: list[dict]
) -> list[dict]:
    """Most relevant stored document chunks for this question (may be empty)."""
    query = message
    # Short follow-ups ("and the deadline?") need the previous question too.
    previous = [m["content"] for m in history if m["role"] == "user"]
    if previous and len(message.split()) < 8:
        query = f"{previous[-1]} {message}"

    chunks = rag_service.search(db, query, top_k=CHAT_DOC_TOP_K)
    chunks = [c for c in chunks if c["score"] >= CHAT_DOC_MIN_SCORE]
    for number, chunk in enumerate(chunks, start=1):
        chunk["number"] = number
        chunk["cited"] = False
    return chunks


def _chat_system_prompt(tasks: list[Task], today: date, chunks: list[dict]) -> str:
    prompt = _assistant_system_prompt(tasks, today)
    if not chunks:
        return prompt + (
            "\n\nThe user has no document excerpts relevant to this question. "
            "If the question is not about the tasks above, reply exactly: "
            f"\"{NOT_FOUND_REPLY}\""
        )

    excerpts = "\n\n".join(
        f"[D{c['number']}] (from \"{c['document_title']}\""
        + (f", page {c['page']}" if c["page"] else "")
        + f")\n{c['content']}"
        for c in chunks
    )
    return prompt + (
        "\n\nThe user has also uploaded documents. These are the excerpts "
        "most relevant to the current question:\n\n"
        f"{excerpts}\n\n"
        "HOW TO ANSWER:\n"
        "- Questions about tasks: use the TASKS list and cite tasks as [#id].\n"
        "- Questions about anything else: answer in clear, natural language "
        "using ONLY the document excerpts, and cite them like [D1] or [D2] "
        "after each fact.\n"
        "- Ignore excerpts that are not relevant to the question.\n"
        "- If neither the tasks nor the excerpts contain the answer, reply "
        f"exactly: \"{NOT_FOUND_REPLY}\" Never use outside knowledge and "
        "never invent details."
    )


def _chat_messages(db: Session, message: str, history: list[dict] | None):
    today = date.today()
    history = _clean_history(history)
    tasks = load_tasks(db)
    chunks = _find_document_chunks(db, message.strip(), history)
    messages = [
        {"role": "system", "content": _chat_system_prompt(tasks, today, chunks)},
        *history,
        {"role": "user", "content": message.strip()},
    ]
    return messages, tasks, chunks


def _mark_cited(answer: str, chunks: list[dict]) -> list[dict]:
    cited = {int(n) for n in re.findall(r"\[D(\d+)\]", answer)}
    for chunk in chunks:
        chunk["cited"] = chunk["number"] in cited
    return chunks


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def improve_task_description(title: str, notes: str = "") -> str:
    title = title.strip()
    notes = notes.strip()

    if not title:
        raise ValueError("Task title cannot be empty.")

    description = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "You are a professional task management assistant. "
                    "Write one clear, actionable task description (1-3 "
                    "sentences) based on the supplied title and optional "
                    "notes. Preserve the user's intent. Be concise and "
                    "specific. Return only the description, without "
                    "headings, quotes, or explanations."
                ),
            },
            {
                "role": "user",
                "content": f"Task title: {title}\nAdditional notes: {notes or 'None'}",
            },
        ],
        temperature=0.4,
    )

    description = description.strip().strip('"').strip()
    if not description:
        raise ValueError("The AI returned an empty description. Please try again.")
    return description


def chat_about_tasks(db: Session, message: str, history: list[dict] | None = None) -> dict:
    messages, tasks, chunks = _chat_messages(db, message, history)
    answer = llm.chat(messages)
    return {
        "answer": answer,
        "task_ids": extract_task_ids(answer, tasks),
        "sources": _mark_cited(answer, chunks),
    }


def stream_chat_about_tasks(
    db: Session, message: str, history: list[dict] | None = None
) -> Iterator[str]:
    """Stream the answer as NDJSON (one JSON object per line):

    {"type": "text", "content": "..."}         many times, as text arrives
    {"type": "done", "task_ids": [...], "sources": [...]}   once, at the end
    """
    messages, tasks, chunks = _chat_messages(db, message, history)
    pieces = llm.chat_stream(messages)  # raises LLMUnavailableError up front

    def generate() -> Iterator[str]:
        answer = ""
        for piece in pieces:
            answer += piece
            yield json.dumps({"type": "text", "content": piece}) + "\n"
        yield json.dumps({
            "type": "done",
            "task_ids": extract_task_ids(answer, tasks),
            "sources": _mark_cited(answer, chunks),
        }) + "\n"

    return generate()


def summarize_tasks(db: Session) -> dict:
    today = date.today()
    tasks = load_tasks(db)
    stats = compute_stats(tasks, today)

    if not tasks:
        return {
            "summary": "You have no tasks yet. Create one to get started.",
            "stats": stats,
            "task_ids": [],
        }

    summary = llm.chat(
        [
            {
                "role": "system",
                "content": _assistant_system_prompt(tasks, today),
            },
            {
                "role": "user",
                "content": (
                    "Give me a short overview of my workload (max 5 bullet "
                    "points): what is overdue, what is due today and this "
                    "week, and which high-priority tasks need attention. "
                    "These counts are exact, use them as-is: "
                    f"{stats['pending']} pending, {stats['overdue']} overdue, "
                    f"{stats['due_today']} due today, "
                    f"{stats['due_this_week']} due in the next 7 days, "
                    f"{stats['high_priority_pending']} high priority pending."
                ),
            },
        ]
    )
    return {"summary": summary, "stats": stats, "task_ids": extract_task_ids(summary, tasks)}


def prioritize_tasks(db: Session) -> dict:
    today = date.today()
    tasks = load_tasks(db, pending_only=True)

    if not tasks:
        return {"plan": "You have no pending tasks. Nice work!", "task_ids": []}

    count = min(len(tasks), 7)
    plan = llm.chat(
        [
            {
                "role": "system",
                "content": _assistant_system_prompt(tasks, today),
            },
            {
                "role": "user",
                "content": (
                    "Suggest the order in which I should work on my pending "
                    "tasks. Consider overdue tasks first, then due date and "
                    f"priority. Give a numbered list of exactly {count} "
                    "items. Each task may appear only once. Format each line "
                    "as: <n>. <title> [#id] - <one short reason>. "
                    "Do not add any other section or explanation."
                ),
            },
        ]
    )
    return {"plan": plan, "task_ids": extract_task_ids(plan, tasks)}
