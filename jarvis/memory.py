"""Persistent state for JARVIS — facts, notes, and tasks that survive restarts.

Backed by a single JSON file written atomically. This is what lets JARVIS
remember who you are and what you asked it to track across sessions.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.data: dict[str, Any] = {
            "facts": {},
            "tasks": [],
            "notes": [],
            "_next_task_id": 1,
            "_next_note_id": 1,
        }
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text())
                if isinstance(loaded, dict):
                    self.data.update(loaded)
            except (json.JSONDecodeError, OSError):
                pass
        self.data.setdefault("facts", {})
        self.data.setdefault("tasks", [])
        self.data.setdefault("notes", [])
        self.data.setdefault("_next_task_id", 1)
        self.data.setdefault("_next_note_id", 1)

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False))
        tmp.replace(self.path)

    # --- facts (key/value memory) ---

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

    # --- tasks (to-do list) ---

    def add_task(self, text: str) -> int:
        with self._lock:
            task_id = self.data["_next_task_id"]
            self.data["_next_task_id"] += 1
            self.data["tasks"].append(
                {"id": task_id, "text": text, "done": False, "created": time.time()}
            )
            self._save()
            return task_id

    def complete_task(self, task_id: int) -> bool:
        with self._lock:
            for task in self.data["tasks"]:
                if task["id"] == task_id:
                    task["done"] = True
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

    # --- notes (titled, timestamped, searchable) ---

    def add_note(self, title: str, content: str) -> int:
        with self._lock:
            note_id = self.data["_next_note_id"]
            self.data["_next_note_id"] += 1
            self.data["notes"].append(
                {
                    "id": note_id,
                    "title": title,
                    "content": content,
                    "created": time.time(),
                    "updated": time.time(),
                }
            )
            self._save()
            return note_id

    def get_note(self, note_id: int) -> dict[str, Any] | None:
        for note in self.data["notes"]:
            if note["id"] == note_id:
                return dict(note)
        return None

    def update_note(self, note_id: int, content: str) -> bool:
        with self._lock:
            for note in self.data["notes"]:
                if note["id"] == note_id:
                    note["content"] = content
                    note["updated"] = time.time()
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

    def all_notes(self) -> list[dict[str, Any]]:
        return list(self.data["notes"])

    def search_notes(self, query: str) -> list[dict[str, Any]]:
        q = query.lower()
        return [
            dict(n)
            for n in self.data["notes"]
            if q in n["title"].lower() or q in n["content"].lower()
        ]
