"""Persistent state for JARVIS — facts, notes, reminders, tasks, and
saved conversations — all surviving restarts.

Two JSON files:
  memory.json        — facts, tasks, notes, reminders (lightweight)
  conversations.json — saved multi-turn conversation histories (can be large)

Both are written atomically via a .tmp rename.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


class Store:
    def __init__(self, path: str | Path, conversations_path: str | Path | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.data: dict[str, Any] = {
            "facts": {},
            "tasks": [],
            "notes": [],
            "reminders": [],
            "_next_task_id": 1,
            "_next_note_id": 1,
            "_next_reminder_id": 1,
        }
        self._load()

        # Separate file for saved conversations (may be large)
        if conversations_path is None:
            conversations_path = self.path.parent / "conversations.json"
        self._conv_path = Path(conversations_path)
        self._conversations: dict[str, Any] = {}
        self._load_conversations()

    # ── internal ─────────────────────────────────────────────────────────────

    def _load(self) -> None:
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text())
                if isinstance(loaded, dict):
                    self.data.update(loaded)
            except (json.JSONDecodeError, OSError):
                pass
        for key, default in (
            ("facts", {}),
            ("tasks", []),
            ("notes", []),
            ("reminders", []),
            ("_next_task_id", 1),
            ("_next_note_id", 1),
            ("_next_reminder_id", 1),
        ):
            self.data.setdefault(key, default)

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False))
        tmp.replace(self.path)

    def _load_conversations(self) -> None:
        if self._conv_path.exists():
            try:
                loaded = json.loads(self._conv_path.read_text())
                if isinstance(loaded, dict):
                    self._conversations = loaded
            except (json.JSONDecodeError, OSError):
                pass

    def _save_conversations(self) -> None:
        self._conv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._conv_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._conversations, indent=2, ensure_ascii=False))
        tmp.replace(self._conv_path)

    # ── facts (key/value memory) ──────────────────────────────────────────────

    def set_fact(self, key: str, value: str) -> None:
        with self._lock:
            self.data["facts"][key] = value
            self._save()

    def get_fact(self, key: str) -> str | None:
        return self.data["facts"].get(key)

    def delete_fact(self, key: str) -> bool:
        with self._lock:
            existed = key in self.data["facts"]
            self.data["facts"].pop(key, None)
            if existed:
                self._save()
            return existed

    def all_facts(self) -> dict[str, str]:
        return dict(self.data["facts"])

    def clear_facts(self) -> int:
        with self._lock:
            count = len(self.data["facts"])
            self.data["facts"] = {}
            self._save()
            return count

    # ── tasks ─────────────────────────────────────────────────────────────────

    def add_task(self, text: str) -> int:
        with self._lock:
            tid = self.data["_next_task_id"]
            self.data["_next_task_id"] += 1
            self.data["tasks"].append(
                {"id": tid, "text": text, "done": False, "created": time.time()}
            )
            self._save()
            return tid

    def complete_task(self, task_id: int) -> bool:
        with self._lock:
            for t in self.data["tasks"]:
                if t["id"] == task_id:
                    t["done"] = True
                    self._save()
                    return True
            return False

    def remove_task(self, task_id: int) -> bool:
        with self._lock:
            before = len(self.data["tasks"])
            self.data["tasks"] = [t for t in self.data["tasks"] if t["id"] != task_id]
            if len(self.data["tasks"]) != before:
                self._save()
                return True
            return False

    def all_tasks(self) -> list[dict[str, Any]]:
        return list(self.data["tasks"])

    def open_tasks(self) -> list[dict[str, Any]]:
        return [t for t in self.data["tasks"] if not t["done"]]

    # ── notes ─────────────────────────────────────────────────────────────────

    def add_note(self, title: str, content: str) -> int:
        with self._lock:
            nid = self.data["_next_note_id"]
            self.data["_next_note_id"] += 1
            self.data["notes"].append(
                {
                    "id": nid,
                    "title": title,
                    "content": content,
                    "created": time.time(),
                    "updated": time.time(),
                }
            )
            self._save()
            return nid

    def update_note(self, note_id: int, title: str | None, content: str | None) -> bool:
        with self._lock:
            for n in self.data["notes"]:
                if n["id"] == note_id:
                    if title is not None:
                        n["title"] = title
                    if content is not None:
                        n["content"] = content
                    n["updated"] = time.time()
                    self._save()
                    return True
            return False

    def delete_note(self, note_id: int) -> bool:
        with self._lock:
            before = len(self.data["notes"])
            self.data["notes"] = [n for n in self.data["notes"] if n["id"] != note_id]
            if len(self.data["notes"]) != before:
                self._save()
                return True
            return False

    def search_notes(self, query: str) -> list[dict[str, Any]]:
        q = query.lower()
        return [
            n for n in self.data["notes"]
            if q in n["title"].lower() or q in n["content"].lower()
        ]

    def all_notes(self) -> list[dict[str, Any]]:
        return list(self.data["notes"])

    # ── reminders ─────────────────────────────────────────────────────────────

    def add_reminder(self, text: str, trigger_time: float) -> int:
        with self._lock:
            rid = self.data["_next_reminder_id"]
            self.data["_next_reminder_id"] += 1
            self.data["reminders"].append(
                {
                    "id": rid,
                    "text": text,
                    "trigger_time": trigger_time,
                    "done": False,
                    "created": time.time(),
                }
            )
            self._save()
            return rid

    def get_due_reminders(self) -> list[dict[str, Any]]:
        """Return reminders that are due (trigger_time <= now) and not yet done."""
        now = time.time()
        return [r for r in self.data["reminders"] if not r["done"] and r["trigger_time"] <= now]

    def dismiss_reminder(self, reminder_id: int) -> bool:
        with self._lock:
            for r in self.data["reminders"]:
                if r["id"] == reminder_id:
                    r["done"] = True
                    self._save()
                    return True
            return False

    def all_reminders(self) -> list[dict[str, Any]]:
        return [r for r in self.data["reminders"] if not r["done"]]

    # ── saved conversations ───────────────────────────────────────────────────

    def save_conversation(self, name: str, messages: list[dict[str, Any]]) -> None:
        with self._lock:
            self._conversations[name] = {
                "messages": messages,
                "saved": time.time(),
            }
            self._save_conversations()

    def load_conversation(self, name: str) -> list[dict[str, Any]] | None:
        entry = self._conversations.get(name)
        return entry["messages"] if entry else None

    def delete_conversation(self, name: str) -> bool:
        with self._lock:
            if name in self._conversations:
                del self._conversations[name]
                self._save_conversations()
                return True
            return False

    def list_conversations(self) -> list[dict[str, Any]]:
        result = []
        for name, entry in self._conversations.items():
            msgs = entry.get("messages", [])
            result.append(
                {
                    "name": name,
                    "saved": entry.get("saved", 0),
                    "message_count": len(msgs),
                }
            )
        return sorted(result, key=lambda x: x["saved"], reverse=True)
