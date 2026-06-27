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


def _human_size(size: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024  # type: ignore[assignment]
    return f"{size:.1f} TB"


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


def _handle_delete_file(inp: dict[str, Any]) -> str:
    path = Path(inp["path"]).expanduser()
    if not path.exists():
        return f"No such file: {path}"
    if path.is_dir():
        return f"That's a directory. Use run_shell with `rm -rf` only if you're certain."
    path.unlink()
    return f"Deleted {path}"


def _handle_list_directory(inp: dict[str, Any]) -> str:
    path = Path(inp.get("path", ".")).expanduser()
    show_hidden = bool(inp.get("show_hidden", False))
    if not path.is_dir():
        return f"Not a directory: {path}"
    entries = []
    for child in sorted(path.iterdir(), key=lambda p: (p.is_file(), p.name.lower())):
        if not show_hidden and child.name.startswith("."):
            continue
        try:
            stat = child.stat()
            mtime = _dt.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
            if child.is_dir():
                entries.append(f"{child.name}/  {mtime}")
            else:
                entries.append(f"{child.name}  {_human_size(stat.st_size):>10}  {mtime}")
        except OSError:
            entries.append(child.name)
    return "\n".join(entries) if entries else "(empty directory)"


def _handle_find_files(inp: dict[str, Any]) -> str:
    pattern = inp["pattern"]
    directory = Path(inp.get("directory", ".")).expanduser()
    max_results = int(inp.get("max_results", 200))
    if not directory.is_dir():
        return f"Not a directory: {directory}"
    paths = []
    for p in sorted(directory.rglob(pattern)):
        paths.append(p)
        if len(paths) >= max_results:
            break
    if not paths:
        return "No files found."
    lines = []
    for p in paths:
        try:
            rel = p.relative_to(directory)
        except ValueError:
            rel = p
        if p.is_dir():
            lines.append(f"{rel}/")
        else:
            try:
                lines.append(f"{rel}  ({_human_size(p.stat().st_size)})")
            except OSError:
                lines.append(str(rel))
    result = "\n".join(lines)
    if len(paths) == max_results:
        result += f"\n[truncated at {max_results} results]"
    return result


def _handle_search_files(inp: dict[str, Any]) -> str:
    import re as _re

    pattern = inp["pattern"]
    directory = Path(inp.get("directory", ".")).expanduser()
    glob_pattern = inp.get("file_pattern", "**/*")
    case_sensitive = bool(inp.get("case_sensitive", True))
    context = int(inp.get("context_lines", 2))
    max_results = int(inp.get("max_results", 40))

    try:
        regex = _re.compile(pattern, 0 if case_sensitive else _re.IGNORECASE)
    except _re.error as exc:
        return f"Invalid regex: {exc}"
    if not directory.is_dir():
        return f"Not a directory: {directory}"

    results: list[str] = []
    count = 0
    for filepath in sorted(directory.glob(glob_pattern)):
        if not filepath.is_file():
            continue
        try:
            if filepath.stat().st_size > 5_000_000:
                continue
            lines = filepath.read_text(errors="replace").splitlines()
        except OSError:
            continue
        for lineno, line in enumerate(lines):
            if not regex.search(line):
                continue
            if count >= max_results:
                results.append(f"… stopped at {max_results} matches.")
                return "\n\n".join(results)
            start = max(0, lineno - context)
            end = min(len(lines), lineno + context + 1)
            block = [f"{filepath}:{lineno + 1}"]
            for i in range(start, end):
                marker = ">" if i == lineno else " "
                block.append(f"  {marker} {i + 1:4d}: {lines[i]}")
            results.append("\n".join(block))
            count += 1

    return "\n\n".join(results) if results else "No matches found."


def _handle_http_request(inp: dict[str, Any]) -> str:
    import urllib.error
    import urllib.request

    url = inp["url"]
    method = inp.get("method", "GET").upper()
    headers = inp.get("headers") or {}
    body = inp.get("body", "")
    timeout = int(inp.get("timeout", 30))

    data = body.encode() if body else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            resp_headers = dict(resp.headers)
            content = resp.read().decode(errors="replace")
    except urllib.error.HTTPError as exc:
        status = exc.code
        resp_headers = {}
        try:
            content = exc.read().decode(errors="replace")
        except Exception:  # noqa: BLE001
            content = str(exc.reason)
    except urllib.error.URLError as exc:
        return f"Request failed: {exc.reason}"
    except Exception as exc:  # noqa: BLE001
        return f"Request error: {exc}"

    lines = [f"HTTP {status}"]
    for k, v in resp_headers.items():
        lines.append(f"{k}: {v}")
    lines.append("")
    lines.append(content)
    return _truncate("\n".join(lines))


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


def _make_notes_handler(store: Store) -> Handler:
    def _fmt(note: dict[str, Any]) -> str:
        created = _dt.datetime.fromtimestamp(note["created"]).strftime("%Y-%m-%d %H:%M")
        updated = _dt.datetime.fromtimestamp(note["updated"]).strftime("%Y-%m-%d %H:%M")
        header = f"Note #{note['id']} — {note['title']}"
        timestamps = f"created {created}" + (f", updated {updated}" if updated != created else "")
        return f"{header}\n[{timestamps}]\n\n{note['content']}"

    def handler(inp: dict[str, Any]) -> str:
        action = inp["action"]
        if action == "add":
            note_id = store.add_note(inp["title"], inp["content"])
            return f"Note #{note_id} saved."
        if action == "get":
            note = store.get_note(int(inp["id"]))
            return _fmt(note) if note else "Note not found."
        if action == "update":
            ok = store.update_note(int(inp["id"]), inp["content"])
            return "Updated." if ok else "Note not found."
        if action == "delete":
            return "Deleted." if store.delete_note(int(inp["id"])) else "Note not found."
        if action == "list":
            notes = store.all_notes()
            if not notes:
                return "No notes."
            lines = []
            for n in notes:
                created = _dt.datetime.fromtimestamp(n["created"]).strftime("%Y-%m-%d")
                lines.append(f"#{n['id']} [{created}] {n['title']}")
            return "\n".join(lines)
        if action == "search":
            matches = store.search_notes(inp["query"])
            if not matches:
                return "No matching notes."
            return "\n\n---\n\n".join(_fmt(n) for n in matches)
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
            "delete_file",
            "Permanently delete a file from disk. Cannot delete directories.",
            {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            _handle_delete_file,
            requires_confirmation=True,
        )
    )
    registry.register(
        Tool(
            "list_directory",
            "List the contents of a directory with file sizes and modification times. "
            "Defaults to the current directory. Set show_hidden=true to include dotfiles.",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "show_hidden": {
                        "type": "boolean",
                        "description": "Include hidden files/dirs (default false).",
                    },
                },
            },
            _handle_list_directory,
        )
    )
    registry.register(
        Tool(
            "find_files",
            "Recursively find files matching a glob pattern (e.g. '*.py', '**/*.json'). "
            "Returns paths with file sizes.",
            {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern to match (e.g. '*.py', '**/*.md').",
                    },
                    "directory": {
                        "type": "string",
                        "description": "Root directory to search (default: current directory).",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum paths to return (default 200).",
                    },
                },
                "required": ["pattern"],
            },
            _handle_find_files,
        )
    )
    registry.register(
        Tool(
            "search_files",
            "Search file contents for a regex pattern (like grep). Returns matching lines "
            "with surrounding context. Use file_pattern to filter which files to search.",
            {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regex pattern to search for.",
                    },
                    "directory": {
                        "type": "string",
                        "description": "Directory to search (default: current directory).",
                    },
                    "file_pattern": {
                        "type": "string",
                        "description": "Glob filter for which files to search "
                        "(e.g. '**/*.py'). Default: '**/*'.",
                    },
                    "case_sensitive": {
                        "type": "boolean",
                        "description": "Case-sensitive matching (default true).",
                    },
                    "context_lines": {
                        "type": "integer",
                        "description": "Lines of context around each match (default 2).",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum matches to return (default 40).",
                    },
                },
                "required": ["pattern"],
            },
            _handle_search_files,
        )
    )
    registry.register(
        Tool(
            "http_request",
            "Make an HTTP request (GET, POST, PUT, PATCH, DELETE) and return the response. "
            "Useful for testing APIs, fetching data, or interacting with web services.",
            {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full URL to request."},
                    "method": {
                        "type": "string",
                        "enum": ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"],
                        "description": "HTTP method (default GET).",
                    },
                    "headers": {
                        "type": "object",
                        "description": "Request headers as key-value pairs.",
                    },
                    "body": {
                        "type": "string",
                        "description": "Request body (for POST/PUT/PATCH).",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Seconds before timing out (default 30).",
                    },
                },
                "required": ["url"],
            },
            _handle_http_request,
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
    registry.register(
        Tool(
            "manage_notes",
            "Create, read, update, delete, and search persistent notes. Notes have a title, "
            "content, and timestamps. Use 'add' to save something worth keeping long-term "
            "(meeting summaries, research findings, instructions). Use 'search' to recall.",
            {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["add", "get", "update", "delete", "list", "search"],
                    },
                    "title": {"type": "string", "description": "Note title (for 'add')."},
                    "content": {
                        "type": "string",
                        "description": "Note body (for 'add' / 'update').",
                    },
                    "id": {"type": "integer", "description": "Note id (for 'get'/'update'/'delete')."},
                    "query": {"type": "string", "description": "Search term (for 'search')."},
                },
                "required": ["action"],
            },
            _make_notes_handler(store),
        )
    )
    return registry
