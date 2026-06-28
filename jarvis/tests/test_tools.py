"""Tests for the JARVIS tool and memory layers.

Exercises everything that doesn't require the Anthropic SDK or a live
network connection, so tests run fast and offline.
Run with: pytest  or  python jarvis/tests/test_tools.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from jarvis.config import Config
from jarvis.memory import Store
from jarvis.tools import build_registry


def _setup(tmp_path: str):
    config = Config()
    store = Store(
        os.path.join(tmp_path, "memory.json"),
        os.path.join(tmp_path, "conversations.json"),
    )
    registry = build_registry(config, store)
    return registry, store


# ── Memory (facts) ────────────────────────────────────────────────────────────

def test_memory_store_roundtrip(tmp_path):
    store = Store(os.path.join(tmp_path, "m.json"))
    store.set_fact("name", "Tony")
    assert store.get_fact("name") == "Tony"
    fresh = Store(os.path.join(tmp_path, "m.json"))
    assert fresh.get_fact("name") == "Tony"
    assert store.delete_fact("name") is True
    assert store.get_fact("name") is None


def test_memory_clear(tmp_path):
    store = Store(os.path.join(tmp_path, "m.json"))
    store.set_fact("a", "1")
    store.set_fact("b", "2")
    assert store.clear_facts() == 2
    assert store.all_facts() == {}


# ── Tasks ─────────────────────────────────────────────────────────────────────

def test_tasks(tmp_path):
    store = Store(os.path.join(tmp_path, "m.json"))
    tid = store.add_task("buy milk")
    assert len(store.open_tasks()) == 1
    assert store.complete_task(tid) is True
    assert store.open_tasks() == []
    assert store.remove_task(tid) is True
    assert store.all_tasks() == []


# ── Notes ─────────────────────────────────────────────────────────────────────

def test_notes(tmp_path):
    store = Store(os.path.join(tmp_path, "m.json"))
    nid = store.add_note("Meeting notes", "Discussed Q3 roadmap.")
    assert len(store.all_notes()) == 1
    results = store.search_notes("roadmap")
    assert len(results) == 1
    assert results[0]["id"] == nid
    assert store.update_note(nid, "Updated title", None)
    assert store.all_notes()[0]["title"] == "Updated title"
    assert store.delete_note(nid)
    assert store.all_notes() == []


# ── Reminders ─────────────────────────────────────────────────────────────────

def test_reminders(tmp_path):
    store = Store(os.path.join(tmp_path, "m.json"))
    past = time.time() - 1  # already due
    rid = store.add_reminder("Take medication", past)
    due = store.get_due_reminders()
    assert len(due) == 1 and due[0]["id"] == rid
    assert store.dismiss_reminder(rid)
    assert store.get_due_reminders() == []


# ── Saved conversations ───────────────────────────────────────────────────────

def test_saved_conversations(tmp_path):
    store = Store(
        os.path.join(tmp_path, "m.json"),
        os.path.join(tmp_path, "conv.json"),
    )
    msgs = [{"role": "user", "content": "hello"}]
    store.save_conversation("test-session", msgs)
    loaded = store.load_conversation("test-session")
    assert loaded == msgs
    convs = store.list_conversations()
    assert any(c["name"] == "test-session" for c in convs)
    assert store.delete_conversation("test-session")
    assert store.list_conversations() == []


# ── Tool handlers ─────────────────────────────────────────────────────────────

def test_manage_memory_tool(tmp_path):
    registry, _ = _setup(tmp_path)
    mem = registry.get("manage_memory")
    assert "Remembered" in mem.handler({"action": "set", "key": "color", "value": "red"})
    assert "red" in mem.handler({"action": "get", "key": "color"})
    assert "Forgotten" in mem.handler({"action": "delete", "key": "color"})
    mem.handler({"action": "set", "key": "x", "value": "1"})
    assert "Cleared" in mem.handler({"action": "clear"})


def test_manage_tasks_tool(tmp_path):
    registry, _ = _setup(tmp_path)
    tasks = registry.get("manage_tasks")
    assert "Added task #1" in tasks.handler({"action": "add", "text": "ship it"})
    assert "ship it" in tasks.handler({"action": "list"})
    assert tasks.handler({"action": "complete", "id": 1}) == "Done."


def test_manage_notes_tool(tmp_path):
    registry, _ = _setup(tmp_path)
    notes = registry.get("manage_notes")
    result = notes.handler({"action": "add", "title": "Ideas", "content": "Build a rocket."})
    assert "Note #1" in result
    assert "Ideas" in notes.handler({"action": "list"})
    assert "rocket" in notes.handler({"action": "get", "id": 1})
    assert "rocket" in notes.handler({"action": "search", "query": "rocket"})
    assert "Deleted" in notes.handler({"action": "delete", "id": 1})


def test_manage_reminders_tool(tmp_path):
    registry, _ = _setup(tmp_path)
    rem = registry.get("manage_reminders")
    result = rem.handler({"action": "set", "text": "Check email", "minutes": 60})
    assert "Reminder #1" in result
    assert "Check email" in rem.handler({"action": "list"})
    assert "Cancelled" in rem.handler({"action": "cancel", "id": 1})


def test_run_python_tool(tmp_path):
    registry, _ = _setup(tmp_path)
    out = registry.get("run_python").handler({"code": "print(6 * 7)"})
    assert "42" in out


def test_datetime_tool(tmp_path):
    registry, _ = _setup(tmp_path)
    out = registry.get("get_datetime").handler({})
    assert any(ch.isdigit() for ch in out)


def test_file_tools(tmp_path):
    registry, _ = _setup(tmp_path)
    target = os.path.join(tmp_path, "note.txt")
    assert "Wrote" in registry.get("write_file").handler({"path": target, "content": "hello"})
    assert registry.get("read_file").handler({"path": target}) == "hello"
    assert "Replaced" in registry.get("edit_file").handler(
        {"path": target, "old_text": "hello", "new_text": "world"}
    )
    assert registry.get("read_file").handler({"path": target}) == "world"
    listing = registry.get("list_directory").handler({"path": str(tmp_path)})
    assert "note.txt" in listing


def test_confirmation_flags(tmp_path):
    registry, _ = _setup(tmp_path)
    assert registry.get("run_shell").requires_confirmation is True
    assert registry.get("write_file").requires_confirmation is True
    assert registry.get("edit_file").requires_confirmation is True
    assert registry.get("run_python").requires_confirmation is False
    assert registry.get("get_weather").requires_confirmation is False
    assert registry.get("fetch_url").requires_confirmation is False


if __name__ == "__main__":
    import tempfile
    import traceback

    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for test in tests:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                test(tmp)
                print(f"PASS {test.__name__}")
            except Exception:
                failures += 1
                print(f"FAIL {test.__name__}")
                traceback.print_exc()
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)
