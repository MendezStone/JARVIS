"""JARVIS's hands — every tool it can actually call.

Each tool exposes a JSON-schema definition for the Claude API and a local
handler that executes on this machine. The registry assembles the API list
and dispatches tool_use blocks back to handlers.

Only the standard library is imported at module level so this layer can be
tested without the Anthropic SDK installed.
"""
from __future__ import annotations

import datetime as _dt
import json
import platform
import subprocess
import sys
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib import request as _urllib_request
from urllib.error import URLError

from .config import Config
from .memory import Store

Handler = Callable[[dict[str, Any]], str]

_MAX_OUTPUT = 8000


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


# ── Handlers ──────────────────────────────────────────────────────────────────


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


def _handle_get_weather(inp: dict[str, Any]) -> str:
    location = inp.get("location", "auto").strip() or "auto"
    units = inp.get("units", "metric").lower()
    unit_char = "m" if units == "metric" else "u"
    # wttr.in provides free weather data, no API key required
    url = f"https://wttr.in/{_urllib_request.quote(location)}?format=j1"
    try:
        req = _urllib_request.Request(
            url, headers={"User-Agent": "JARVIS-CLI/2.0 (weather-tool)"}
        )
        with _urllib_request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
    except (URLError, json.JSONDecodeError, OSError) as exc:
        return f"Could not fetch weather for '{location}': {exc}"

    try:
        cur = data["current_condition"][0]
        area = data["nearest_area"][0]
        city = area["areaName"][0]["value"]
        country = area["country"][0]["value"]

        temp_c = cur["temp_C"]
        temp_f = cur["temp_F"]
        feels_c = cur["FeelsLikeC"]
        feels_f = cur["FeelsLikeF"]
        desc = cur["weatherDesc"][0]["value"]
        humidity = cur["humidity"]
        wind_kmph = cur["windspeedKmph"]
        wind_mph = cur["windspeedMiles"]
        visibility = cur["visibility"]
        uv = cur.get("uvIndex", "N/A")

        # Today's forecast
        today = data["weather"][0]
        max_c = today["maxtempC"]
        min_c = today["mintempC"]
        max_f = today["maxtempF"]
        min_f = today["mintempF"]

        if units == "metric":
            return (
                f"Weather for {city}, {country}\n"
                f"  Condition   : {desc}\n"
                f"  Temperature : {temp_c}°C (feels like {feels_c}°C)\n"
                f"  Today high/low: {max_c}°C / {min_c}°C\n"
                f"  Humidity    : {humidity}%\n"
                f"  Wind        : {wind_kmph} km/h\n"
                f"  Visibility  : {visibility} km\n"
                f"  UV Index    : {uv}"
            )
        else:
            return (
                f"Weather for {city}, {country}\n"
                f"  Condition   : {desc}\n"
                f"  Temperature : {temp_f}°F (feels like {feels_f}°F)\n"
                f"  Today high/low: {max_f}°F / {min_f}°F\n"
                f"  Humidity    : {humidity}%\n"
                f"  Wind        : {wind_mph} mph\n"
                f"  Visibility  : {visibility} km\n"
                f"  UV Index    : {uv}"
            )
    except (KeyError, IndexError) as exc:
        return f"Could not parse weather response: {exc}"


def _handle_fetch_url(inp: dict[str, Any]) -> str:
    url = inp["url"]
    max_chars = int(inp.get("max_chars", 6000))
    try:
        req = _urllib_request.Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (compatible; JARVIS-CLI/2.0; +fetch_url_tool)"
                )
            },
        )
        with _urllib_request.urlopen(req, timeout=15) as resp:
            content_type = resp.headers.get("Content-Type", "")
            raw = resp.read()
    except (URLError, OSError) as exc:
        return f"Failed to fetch {url}: {exc}"

    # Decode
    charset = "utf-8"
    if "charset=" in content_type:
        try:
            charset = content_type.split("charset=")[-1].split(";")[0].strip()
        except Exception:
            pass
    try:
        text = raw.decode(charset, errors="replace")
    except LookupError:
        text = raw.decode("utf-8", errors="replace")

    # Strip HTML tags for readability when content is HTML
    if "html" in content_type.lower() or text.lstrip().startswith("<!"):
        import re
        text = re.sub(r"<script[^>]*>[\s\S]*?</script>", "", text, flags=re.IGNORECASE)
        text = re.sub(r"<style[^>]*>[\s\S]*?</style>", "", text, flags=re.IGNORECASE)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

    return _truncate(text.strip(), max_chars)


def _handle_open_browser(inp: dict[str, Any]) -> str:
    url = inp["url"]
    try:
        webbrowser.open(url)
        return f"Opened {url} in the default browser."
    except Exception as exc:
        # Fallback: try xdg-open, open, start
        for cmd in ("xdg-open", "open", "start"):
            try:
                subprocess.run([cmd, url], timeout=5, capture_output=True)
                return f"Opened {url} via {cmd}."
            except Exception:
                continue
        return f"Could not open browser: {exc}"


def _make_speak_handler() -> Handler:
    def handler(inp: dict[str, Any]) -> str:
        from . import voice  # imported lazily to avoid hard dependency
        text = inp["text"]
        if not voice.is_tts_available():
            return (
                "Text-to-speech is not available. Install pyttsx3 (`pip install pyttsx3`) "
                "or enable JARVIS_TTS=1 to activate voice output."
            )
        voice.speak(text)
        return f"Spoken: {text[:80]}{'…' if len(text) > 80 else ''}"

    return handler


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
        if action == "clear":
            count = store.clear_facts()
            return f"Cleared {count} memory entries."
        return f"Unknown action: {action}"

    return handler


def _make_task_handler(store: Store) -> Handler:
    def _fmt(tasks: list[dict[str, Any]]) -> str:
        if not tasks:
            return "No tasks."
        lines = []
        for t in tasks:
            box = "[x]" if t["done"] else "[ ]"
            lines.append(f"{box} #{t['id']} {t['text']}")
        return "\n".join(lines)

    def handler(inp: dict[str, Any]) -> str:
        action = inp["action"]
        if action == "add":
            tid = store.add_task(inp["text"])
            return f"Added task #{tid}."
        if action == "list":
            return _fmt(store.all_tasks())
        if action == "complete":
            return "Done." if store.complete_task(int(inp["id"])) else "No such task."
        if action == "remove":
            return "Removed." if store.remove_task(int(inp["id"])) else "No such task."
        return f"Unknown action: {action}"

    return handler


def _make_notes_handler(store: Store) -> Handler:
    def handler(inp: dict[str, Any]) -> str:
        action = inp["action"]
        if action == "add":
            title = inp.get("title", "Untitled")
            content = inp.get("content", "")
            nid = store.add_note(title, content)
            return f"Note #{nid} saved: '{title}'."
        if action == "list":
            notes = store.all_notes()
            if not notes:
                return "No notes saved."
            lines = []
            for n in notes:
                ts = _dt.datetime.fromtimestamp(n["created"]).strftime("%Y-%m-%d")
                lines.append(f"#{n['id']} [{ts}] {n['title']}")
            return "\n".join(lines)
        if action == "get":
            nid = int(inp.get("id", 0))
            notes = [n for n in store.all_notes() if n["id"] == nid]
            if not notes:
                return f"No note with id #{nid}."
            n = notes[0]
            return f"# {n['title']}\n\n{n['content']}"
        if action == "search":
            query = inp.get("query", "")
            results = store.search_notes(query)
            if not results:
                return f"No notes matching '{query}'."
            lines = []
            for n in results:
                ts = _dt.datetime.fromtimestamp(n["created"]).strftime("%Y-%m-%d")
                snippet = n["content"][:100].replace("\n", " ")
                lines.append(f"#{n['id']} [{ts}] {n['title']}: {snippet}…")
            return "\n".join(lines)
        if action == "delete":
            nid = int(inp.get("id", 0))
            return "Deleted." if store.delete_note(nid) else f"No note #{nid}."
        if action == "update":
            nid = int(inp.get("id", 0))
            ok = store.update_note(nid, inp.get("title"), inp.get("content"))
            return "Updated." if ok else f"No note #{nid}."
        return f"Unknown action: {action}"

    return handler


def _make_reminder_handler(store: Store) -> Handler:
    def handler(inp: dict[str, Any]) -> str:
        action = inp["action"]
        if action == "set":
            text = inp["text"]
            minutes = float(inp.get("minutes", 5))
            trigger = time.time() + minutes * 60
            rid = store.add_reminder(text, trigger)
            eta = _dt.datetime.fromtimestamp(trigger).strftime("%H:%M")
            return f"Reminder #{rid} set for {eta} — '{text}'."
        if action == "list":
            reminders = store.all_reminders()
            if not reminders:
                return "No pending reminders."
            lines = []
            for r in reminders:
                eta = _dt.datetime.fromtimestamp(r["trigger_time"]).strftime("%H:%M")
                lines.append(f"#{r['id']} at {eta}: {r['text']}")
            return "\n".join(lines)
        if action == "cancel":
            rid = int(inp.get("id", 0))
            return "Cancelled." if store.dismiss_reminder(rid) else f"No reminder #{rid}."
        return f"Unknown action: {action}"

    return handler


# ── Registry assembly ──────────────────────────────────────────────────────────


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
            "Get information about the machine JARVIS is running on (OS, Python version, etc.).",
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
            "system tasks (git, package managers, process inspection, etc.). "
            "The user approves each call unless auto-approve is on.",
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
            "Read a text file from disk and return its contents.",
            {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Absolute or relative file path."}},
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
            "Replace exactly one unique occurrence of old_text with new_text in a file. "
            "Read the file first if unsure of the exact text.",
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
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory to list (default: current)."}
                },
            },
            _handle_list_directory,
        )
    )
    registry.register(
        Tool(
            "get_weather",
            "Get the current weather and today's forecast for any location. "
            "Use 'auto' for the user's current location.",
            {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City name, postal code, or 'auto' for current location.",
                    },
                    "units": {
                        "type": "string",
                        "enum": ["metric", "imperial"],
                        "description": "Unit system (default: metric).",
                    },
                },
                "required": ["location"],
            },
            _handle_get_weather,
        )
    )
    registry.register(
        Tool(
            "fetch_url",
            "Fetch the text content of a web page or URL. HTML is stripped to plain "
            "text. Useful for reading articles, documentation, or any web resource.",
            {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The URL to fetch."},
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters to return (default 6000).",
                    },
                },
                "required": ["url"],
            },
            _handle_fetch_url,
        )
    )
    registry.register(
        Tool(
            "open_browser",
            "Open a URL in the user's default web browser.",
            {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL to open."}
                },
                "required": ["url"],
            },
            _handle_open_browser,
        )
    )
    registry.register(
        Tool(
            "speak_text",
            "Speak text aloud using text-to-speech. Requires pyttsx3 installed "
            "or espeak/say available on the system. Strips markdown before speaking.",
            {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The text to speak aloud."}
                },
                "required": ["text"],
            },
            _make_speak_handler(),
        )
    )
    registry.register(
        Tool(
            "manage_memory",
            "Store, retrieve, or delete persistent facts about the user that "
            "survive across sessions. Use 'set' to remember (preferences, names, context), "
            "'get'/'list' to recall, 'delete' to forget, 'clear' to wipe all.",
            {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["set", "get", "delete", "list", "clear"],
                    },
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
            "Manage the user's persistent to-do list across sessions.",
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
            "Create, read, search, update, and delete persistent notes. "
            "Notes differ from memory facts — they store longer, structured content with titles.",
            {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["add", "list", "get", "search", "update", "delete"],
                    },
                    "title": {"type": "string", "description": "Note title (for 'add'/'update')."},
                    "content": {"type": "string", "description": "Note body (for 'add'/'update')."},
                    "id": {"type": "integer", "description": "Note id (for 'get'/'update'/'delete')."},
                    "query": {"type": "string", "description": "Search term (for 'search')."},
                },
                "required": ["action"],
            },
            _make_notes_handler(store),
        )
    )
    registry.register(
        Tool(
            "manage_reminders",
            "Set, list, and cancel time-based reminders. "
            "Due reminders are surfaced at the start of each exchange.",
            {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["set", "list", "cancel"]},
                    "text": {"type": "string", "description": "Reminder message (for 'set')."},
                    "minutes": {
                        "type": "number",
                        "description": "Minutes from now when the reminder fires (for 'set').",
                    },
                    "id": {"type": "integer", "description": "Reminder id (for 'cancel')."},
                },
                "required": ["action"],
            },
            _make_reminder_handler(store),
        )
    )
    return registry
