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


def test_memory_store_roundtrip(tmp_path):
    store = Store(os.path.join(tmp_path, "m.json"))
    store.set_fact("name", "Tony")
    assert store.get_fact("name") == "Tony"
    # Persistence: a fresh Store sees the same data.
    assert Store(os.path.join(tmp_path, "m.json")).get_fact("name") == "Tony"
    assert store.delete_fact("name") is True
    assert store.get_fact("name") is None


def test_tasks(tmp_path):
    store = Store(os.path.join(tmp_path, "m.json"))
    tid = store.add_task("buy milk")
    assert len(store.open_tasks()) == 1
    assert store.complete_task(tid) is True
    assert store.open_tasks() == []
    assert store.remove_task(tid) is True
    assert store.all_tasks() == []


def test_manage_memory_tool(tmp_path):
    registry, _ = _registry(tmp_path)
    mem = registry.get("manage_memory")
    assert "Remembered" in mem.handler({"action": "set", "key": "color", "value": "red"})
    assert "red" in mem.handler({"action": "get", "key": "color"})
    assert "Forgotten" in mem.handler({"action": "delete", "key": "color"})


def test_manage_tasks_tool(tmp_path):
    registry, _ = _registry(tmp_path)
    tasks = registry.get("manage_tasks")
    assert "Added task #1" in tasks.handler({"action": "add", "text": "ship it"})
    assert "ship it" in tasks.handler({"action": "list"})
    assert tasks.handler({"action": "complete", "id": 1}) == "Done."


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


def test_confirmation_flags(tmp_path):
    registry, _ = _registry(tmp_path)
    assert registry.get("run_shell").requires_confirmation is True
    assert registry.get("write_file").requires_confirmation is True
    assert registry.get("run_python").requires_confirmation is False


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
