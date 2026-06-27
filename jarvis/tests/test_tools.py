"""Tests for the JARVIS tool and memory layers.

These exercise everything that doesn't require the Anthropic SDK or a network,
so they run fast and offline. Run with `pytest`, or directly with
`python jarvis/tests/test_tools.py`.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from jarvis.config import Config  # noqa: E402
from jarvis.memory import Store  # noqa: E402
from jarvis.tools import build_registry  # noqa: E402


def _registry(tmp_path):
    config = Config()
    store = Store(os.path.join(tmp_path, "memory.json"))
    return build_registry(config, store), store


# --------------------------------------------------------------------------- #
# Memory (facts)
# --------------------------------------------------------------------------- #


def test_memory_store_roundtrip(tmp_path):
    store = Store(os.path.join(tmp_path, "m.json"))
    store.set_fact("name", "Tony")
    assert store.get_fact("name") == "Tony"
    # Persistence: a fresh Store sees the same data.
    assert Store(os.path.join(tmp_path, "m.json")).get_fact("name") == "Tony"
    assert store.delete_fact("name") is True
    assert store.get_fact("name") is None


def test_manage_memory_tool(tmp_path):
    registry, _ = _registry(tmp_path)
    mem = registry.get("manage_memory")
    assert "Remembered" in mem.handler({"action": "set", "key": "color", "value": "red"})
    assert "red" in mem.handler({"action": "get", "key": "color"})
    assert "Forgotten" in mem.handler({"action": "delete", "key": "color"})


# --------------------------------------------------------------------------- #
# Tasks
# --------------------------------------------------------------------------- #


def test_tasks(tmp_path):
    store = Store(os.path.join(tmp_path, "m.json"))
    tid = store.add_task("buy milk")
    assert len(store.open_tasks()) == 1
    assert store.complete_task(tid) is True
    assert store.open_tasks() == []
    assert store.remove_task(tid) is True
    assert store.all_tasks() == []


def test_manage_tasks_tool(tmp_path):
    registry, _ = _registry(tmp_path)
    tasks = registry.get("manage_tasks")
    assert "Added task #1" in tasks.handler({"action": "add", "text": "ship it"})
    assert "ship it" in tasks.handler({"action": "list"})
    assert tasks.handler({"action": "complete", "id": 1}) == "Done."


# --------------------------------------------------------------------------- #
# Notes
# --------------------------------------------------------------------------- #


def test_notes_roundtrip(tmp_path):
    store = Store(os.path.join(tmp_path, "m.json"))
    nid = store.add_note("Meeting summary", "Agreed on Q3 roadmap.")
    note = store.get_note(nid)
    assert note is not None
    assert note["title"] == "Meeting summary"
    assert "Q3" in note["content"]
    assert store.update_note(nid, "Updated content.") is True
    assert store.get_note(nid)["content"] == "Updated content."
    results = store.search_notes("Updated")
    assert any(n["id"] == nid for n in results)
    assert store.delete_note(nid) is True
    assert store.get_note(nid) is None


def test_manage_notes_tool(tmp_path):
    registry, _ = _registry(tmp_path)
    notes = registry.get("manage_notes")
    result = notes.handler({"action": "add", "title": "Ideas", "content": "Use more tools."})
    assert "Note #1 saved" in result
    listing = notes.handler({"action": "list"})
    assert "Ideas" in listing
    got = notes.handler({"action": "get", "id": 1})
    assert "Use more tools" in got
    search = notes.handler({"action": "search", "query": "tools"})
    assert "Use more tools" in search
    assert notes.handler({"action": "delete", "id": 1}) == "Deleted."


# --------------------------------------------------------------------------- #
# Core tools
# --------------------------------------------------------------------------- #


def test_run_python_tool(tmp_path):
    registry, _ = _registry(tmp_path)
    out = registry.get("run_python").handler({"code": "print(6 * 7)"})
    assert "42" in out


def test_datetime_tool(tmp_path):
    registry, _ = _registry(tmp_path)
    out = registry.get("get_datetime").handler({})
    assert any(ch.isdigit() for ch in out)


def test_file_tools(tmp_path):
    registry, _ = _registry(tmp_path)
    target = os.path.join(tmp_path, "note.txt")
    assert "Wrote" in registry.get("write_file").handler({"path": target, "content": "hello"})
    assert registry.get("read_file").handler({"path": target}) == "hello"
    assert "Replaced" in registry.get("edit_file").handler(
        {"path": target, "old_text": "hello", "new_text": "world"}
    )
    assert registry.get("read_file").handler({"path": target}) == "world"
    listing = registry.get("list_directory").handler({"path": str(tmp_path)})
    assert "note.txt" in listing


def test_delete_file_tool(tmp_path):
    registry, _ = _registry(tmp_path)
    target = os.path.join(tmp_path, "to_delete.txt")
    registry.get("write_file").handler({"path": target, "content": "bye"})
    assert os.path.exists(target)
    result = registry.get("delete_file").handler({"path": target})
    assert "Deleted" in result
    assert not os.path.exists(target)
    # Deleting a non-existent file returns an error message.
    result = registry.get("delete_file").handler({"path": target})
    assert "No such file" in result


def test_find_files_tool(tmp_path):
    registry, _ = _registry(tmp_path)
    # Create some files.
    for name in ("a.py", "b.py", "c.txt"):
        open(os.path.join(tmp_path, name), "w").close()
    result = registry.get("find_files").handler({"pattern": "*.py", "directory": str(tmp_path)})
    assert "a.py" in result
    assert "b.py" in result
    assert "c.txt" not in result


def test_search_files_tool(tmp_path):
    registry, _ = _registry(tmp_path)
    target = os.path.join(tmp_path, "code.py")
    with open(target, "w") as f:
        f.write("def hello():\n    print('Hello, world!')\n")
    result = registry.get("search_files").handler(
        {"pattern": "Hello", "directory": str(tmp_path), "file_pattern": "**/*.py"}
    )
    assert "Hello" in result
    assert "code.py" in result


# --------------------------------------------------------------------------- #
# Confirmation flags
# --------------------------------------------------------------------------- #


def test_confirmation_flags(tmp_path):
    registry, _ = _registry(tmp_path)
    assert registry.get("run_shell").requires_confirmation is True
    assert registry.get("write_file").requires_confirmation is True
    assert registry.get("edit_file").requires_confirmation is True
    assert registry.get("delete_file").requires_confirmation is True
    assert registry.get("run_python").requires_confirmation is False
    assert registry.get("read_file").requires_confirmation is False
    assert registry.get("find_files").requires_confirmation is False
    assert registry.get("search_files").requires_confirmation is False
    assert registry.get("http_request").requires_confirmation is False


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
            except Exception:  # noqa: BLE001
                failures += 1
                print(f"FAIL {test.__name__}")
                traceback.print_exc()
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)
