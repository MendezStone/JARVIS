"""JARVIS's hands: the tools it can actually call.

Each tool exposes a JSON-schema definition for the Claude API plus a local
handler that runs on this machine. The registry builds the API tool list and
dispatches `tool_use` blocks back to the handlers.

Only the standard library is imported here so the tool layer can be tested
without the Anthropic SDK installed.
"""

from __future__ import annotations

import datetime as _dt
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .config import Config
from .memory import Store

Handler = Callable[[dict[str, Any]], str]

_MAX_OUTPUT = 8000  # cap tool output so a runaway command can't flood the context


def _truncate(text: str, limit: int = _MAX_OUTPUT) -> str:
    if len(text) > limit:
        return text[:limit] + f"\n…[truncated, {len(text) - limit} more characters]"
    return text


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Handler
    requires_confirmation: bool = False

    def definition(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def all(self) -> list[Tool]:
        return list(self._tools.values())

    def api_tools(self) -> list[dict[str, Any]]:
        return [t.definition() for t in self._tools.values()]


# --------------------------------------------------------------------------- #
# Tool handlers
# --------------------------------------------------------------------------- #


def _handle_datetime(_: dict[str, Any]) -> str:
    now = _dt.datetime.now().astimezone()
    return now.strftime("%A, %d %B %Y, %H:%M:%S %Z")


def _handle_system_info(_: dict[str, Any]) -> str:
    return (
        f"OS: {platform.system()} {platform.release()}\n"
        f"Platform: {platform.platform()}\n"
        f"Python: {platform.python_version()}\n"
        f"Machine: {platform.machine()}\n"
        f"Working directory: {Path.cwd()}"
    )


def _handle_run_python(inp: dict[str, Any]) -> str:
    code = inp["code"]
    timeout = int(inp.get("timeout", 30))
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"Timed out after {timeout}s."
    out = proc.stdout
    if proc.stderr:
        out += ("\n" if out else "") + "[stderr]\n" + proc.stderr
    if not out.strip():
        out = f"(no output; exit code {proc.returncode})"
    return _truncate(out)


def _handle_run_shell(inp: dict[str, Any]) -> str:
    command = inp["command"]
    timeout = int(inp.get("timeout", 60))
    try:
        proc = subprocess.run(
            command, shell=True, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return f"Timed out after {timeout}s."
    out = proc.stdout
    if proc.stderr:
        out += ("\n" if out else "") + "[stderr]\n" + proc.stderr
    if not out.strip():
        out = f"(no output; exit code {proc.returncode})"
    return _truncate(out)


def _handle_read_file(inp: dict[str, Any]) -> str:
    path = Path(inp["path"]).expanduser()
    if not path.exists():
        return f"No such file: {path}"
    if not path.is_file():
        return f"Not a file: {path}"
    try:
        data = path.read_text(errors="replace")
    except OSError as exc:
        return f"Could not read {path}: {exc}"
    return _truncate(data, 20000)


def _handle_write_file(inp: dict[str, Any]) -> str:
    path = Path(inp["path"]).expanduser()
    content = inp["content"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return f"Wrote {len(content)} characters to {path}"


def _handle_edit_file(inp: dict[str, Any]) -> str:
    path = Path(inp["path"]).expanduser()
    if not path.is_file():
        return f"No such file: {path}"
    old, new = inp["old_text"], inp["new_text"]
    text = path.read_text()
    count = text.count(old)
    if count == 0:
        return "The text to replace was not found. Read the file and try again."
    if count > 1:
        return f"Found {count} matches; the text must be unique. Add more context."
    path.write_text(text.replace(old, new, 1))
    return f"Replaced 1 occurrence in {path}"


def _handle_list_directory(inp: dict[str, Any]) -> str:
    path = Path(inp.get("path", ".")).expanduser()
    if not path.is_dir():
        return f"Not a directory: {path}"
    entries = []
    for child in sorted(path.iterdir()):
        marker = "/" if child.is_dir() else ""
        entries.append(f"{child.name}{marker}")
    return "\n".join(entries) if entries else "(empty directory)"


def _make_memory_handler(store: Store) -> Handler:
    def handler(inp: dict[str, Any]) -> str:
        action = inp["action"]
        if action == "set":
            store.set_fact(inp["key"], inp["value"])
            return f"Remembered '{inp['key']}'."
        if action == "get":
            key = inp.get("key")
            if key:
                value = store.get_fact(key)
                return f"{key}: {value}" if value is not None else f"Nothing stored for '{key}'."
            facts = store.all_facts()
            return "\n".join(f"{k}: {v}" for k, v in facts.items()) or "Memory is empty."
        if action == "delete":
            return "Forgotten." if store.delete_fact(inp["key"]) else "Nothing to forget."
        if action == "list":
            facts = store.all_facts()
            return "\n".join(f"{k}: {v}" for k, v in facts.items()) or "Memory is empty."
        return f"Unknown action: {action}"

    return handler


def _make_task_handler(store: Store) -> Handler:
    def _format(tasks: list[dict[str, Any]]) -> str:
        if not tasks:
            return "No tasks."
        lines = []
        for task in tasks:
            box = "[x]" if task["done"] else "[ ]"
            lines.append(f"{box} #{task['id']} {task['text']}")
        return "\n".join(lines)

    def handler(inp: dict[str, Any]) -> str:
        action = inp["action"]
        if action == "add":
            task_id = store.add_task(inp["text"])
            return f"Added task #{task_id}."
        if action == "list":
            return _format(store.all_tasks())
        if action == "complete":
            return "Done." if store.complete_task(int(inp["id"])) else "No such task."
        if action == "remove":
            return "Removed." if store.remove_task(int(inp["id"])) else "No such task."
        return f"Unknown action: {action}"

    return handler


# --------------------------------------------------------------------------- #
# Registry assembly
# --------------------------------------------------------------------------- #


def build_registry(config: Config, store: Store) -> ToolRegistry:
    registry = ToolRegistry()

    registry.register(
        Tool(
            "get_datetime",
            "Get the current local date and time.",
            {"type": "object", "properties": {}},
            _handle_datetime,
        )
    )
    registry.register(
        Tool(
            "system_info",
            "Get information about the machine JARVIS is running on.",
            {"type": "object", "properties": {}},
            _handle_system_info,
        )
    )
    registry.register(
        Tool(
            "run_python",
            "Execute Python 3 code and return its output. Use this for any "
            "calculation, data manipulation, unit conversion, or quick scripting. "
            "Code runs in a fresh subprocess; print() what you want to see.",
            {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python source to execute."},
                    "timeout": {
                        "type": "integer",
                        "description": "Seconds before giving up (default 30).",
                    },
                },
                "required": ["code"],
            },
            _handle_run_python,
        )
    )
    registry.register(
        Tool(
            "run_shell",
            "Run a shell command on this machine and return its output. Use for "
            "system tasks (git, package managers, process inspection). The user "
            "approves each call unless auto-approve is on.",
            {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                    "timeout": {
                        "type": "integer",
                        "description": "Seconds before giving up (default 60).",
                    },
                },
                "required": ["command"],
            },
            _handle_run_shell,
            requires_confirmation=True,
        )
    )
    registry.register(
        Tool(
            "read_file",
            "Read a text file from disk.",
            {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            _handle_read_file,
        )
    )
    registry.register(
        Tool(
            "write_file",
            "Create or overwrite a file with the given content.",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            _handle_write_file,
            requires_confirmation=True,
        )
    )
    registry.register(
        Tool(
            "edit_file",
            "Replace exactly one unique occurrence of old_text with new_text in a file.",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
            _handle_edit_file,
            requires_confirmation=True,
        )
    )
    registry.register(
        Tool(
            "list_directory",
            "List the contents of a directory (defaults to the current directory).",
            {"type": "object", "properties": {"path": {"type": "string"}}},
            _handle_list_directory,
        )
    )
    registry.register(
        Tool(
            "manage_memory",
            "Store, retrieve, or delete persistent facts about the user that "
            "survive across sessions. Use 'set' to remember something the user "
            "tells you (preferences, names, context), 'get'/'list' to recall.",
            {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["set", "get", "delete", "list"]},
                    "key": {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["action"],
            },
            _make_memory_handler(store),
        )
    )
    registry.register(
        Tool(
            "manage_tasks",
            "Manage the user's persistent to-do list.",
            {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["add", "list", "complete", "remove"]},
                    "text": {"type": "string", "description": "Task text (for 'add')."},
                    "id": {"type": "integer", "description": "Task id (for 'complete'/'remove')."},
                },
                "required": ["action"],
            },
            _make_task_handler(store),
        )
    )
    return registry
