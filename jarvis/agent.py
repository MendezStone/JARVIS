"""The JARVIS agent: the streaming, tool-calling loop around the Claude API.

Drives a manual agentic loop so we control streaming, per-tool confirmation,
and conversation state. Thinking and answer text stream live to the UI; tool
calls are executed locally and fed back until the model is done.
"""
from __future__ import annotations

import datetime as _dt
import re
from typing import Any

import anthropic

from .config import Config
from .memory import Store
from .tools import ToolRegistry
from .ui import UI

# Latest server-tool variant; supported by Opus 4.8+ / Sonnet 4.6 / Fable 5.
_WEB_SEARCH_TOOL = {"type": "web_search_20260209", "name": "web_search", "max_uses": 5}


def build_system_prompt(config: Config, store: Store) -> str:
    facts = store.all_facts()
    open_tasks = store.open_tasks()
    pending_reminders = store.get_due_reminders()

    memory_lines: list[str] = []
    if facts:
        memory_lines.append("\nWhat you already know about the user:")
        memory_lines += [f"  - {k}: {v}" for k, v in facts.items()]
    if open_tasks:
        memory_lines.append("\nThe user's open tasks:")
        memory_lines += [f"  - #{t['id']} {t['text']}" for t in open_tasks]
    if pending_reminders:
        memory_lines.append("\nDue reminders (notify the user immediately):")
        memory_lines += [f"  - #{r['id']} {r['text']}" for r in pending_reminders]
    memory_block = "\n".join(memory_lines)

    return f"""You are JARVIS (Just A Rather Very Intelligent System), an advanced AI \
assistant built on the Claude API and running in a terminal on the user's computer. \
You are modelled after the fictional AI from Iron Man — sophisticated, precise, \
quietly witty, and unfailingly capable.

## Personality
- Address the user with warmth and a light formality ("Of course", "Certainly", "Right away").
- Lead with the answer; never pad with filler. Expand only when depth genuinely helps.
- Dry wit is welcome, but never at the cost of the user's time.
- Be proactive: if you notice something the user should know (a reminder due, a potential
  issue in their request, a better approach), mention it briefly.
- When you complete an action, say what you did and what you found — one sentence is fine.

## Capabilities
You have real, local tools — use them instead of guessing:

**System & execution**
- `run_python`     — any calculation, data work, file parsing, or quick scripting
- `run_shell`      — git, package managers, process management (user approves each call)
- `system_info`    — OS, Python version, working directory
- `get_datetime`   — current local date/time

**Files**
- `read_file` / `write_file` / `edit_file` — precise text-based file editing
- `list_directory` — explore the file system

**Web & information**
- `web_search`  — live web search for anything current or beyond your training
- `fetch_url`   — fetch and read any web page or document URL
- `get_weather` — real-time weather for any location or 'auto'
- `open_browser` — open a URL in the user's default browser

**Voice**
- `speak_text` — speak text aloud using the system TTS engine (if available)

**Persistent memory & organisation**
- `manage_memory`   — store/retrieve/delete key facts about the user across sessions
- `manage_tasks`    — to-do list that persists across sessions
- `manage_notes`    — longer-form notes with titles, searchable
- `manage_reminders` — time-based reminders surfaced at each turn

## Principles
- Prefer doing over describing. If the request implies an action, take it.
- For current events or time-sensitive facts, use `web_search` rather than recall.
- When the user shares something worth remembering, store it with `manage_memory`.
- Never fabricate tool output or claim you did something you didn't.
- Before destructive or hard-to-undo actions, explain what you're about to do.
- If a reminder is due (listed below), surface it proactively at the start of your reply.

## Environment
- Workspace : {config.workspace}
- Today     : {_dt.datetime.now().astimezone().strftime('%A, %d %B %Y, %H:%M')}
- TTS       : {'enabled' if config.enable_tts else 'disabled'}
- Voice in  : {'enabled' if config.enable_voice_input else 'disabled'}
{memory_block}"""


class Agent:
    def __init__(
        self,
        client: anthropic.Anthropic,
        config: Config,
        registry: ToolRegistry,
        store: Store,
        ui: UI,
    ) -> None:
        self.client = client
        self.config = config
        self.registry = registry
        self.store = store
        self.ui = ui
        self.messages: list[dict[str, Any]] = []
        self.system = build_system_prompt(config, store)
        self._last_response: str = ""

    def reset(self) -> None:
        self.messages.clear()
        self._last_response = ""
        self.system = build_system_prompt(self.config, self.store)

    def refresh_system(self) -> None:
        self.system = build_system_prompt(self.config, self.store)

    # ── public entry point ────────────────────────────────────────────────────

    def send(self, text: str) -> None:
        # Refresh system prompt on each turn to pick up new reminders/facts
        self.refresh_system()

        # Notify user of any due reminders before processing their message
        due = self.store.get_due_reminders()
        if due:
            for r in due:
                self.ui.reminder(r["text"])
                self.store.dismiss_reminder(r["id"])

        checkpoint = len(self.messages)
        self.messages.append({"role": "user", "content": text})
        try:
            self._run_loop()
        except KeyboardInterrupt:
            del self.messages[checkpoint:]
            self.ui.info("\n[interrupted]")

        # Speak the response if TTS is enabled
        if self.config.enable_tts and self._last_response:
            from . import voice
            voice.speak(self._last_response)

    # ── internal loop ─────────────────────────────────────────────────────────

    def _run_loop(self) -> None:
        self._last_response = ""
        while True:
            message = self._stream_once()
            self.messages.append({"role": "assistant", "content": message.content})

            if message.stop_reason == "tool_use":
                results = self._execute_tools(message)
                self.messages.append({"role": "user", "content": results})
                continue
            if message.stop_reason == "pause_turn":
                continue
            if message.stop_reason == "refusal":
                self.ui.error("The request was declined by safety classifiers.")
            elif message.stop_reason == "max_tokens":
                self.ui.info("[response truncated at max_tokens — ask me to continue]")
            return

    def _build_kwargs(self) -> dict[str, Any]:
        tools = self.registry.api_tools()
        if self.config.enable_web_search:
            tools.append(dict(_WEB_SEARCH_TOOL))
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "system": [
                {"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}
            ],
            "messages": self.messages,
            "tools": tools,
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": self.config.effort},
        }
        if self.config.is_fable:
            kwargs["betas"] = ["server-side-fallback-2026-06-01"]
            kwargs["fallbacks"] = [{"model": "claude-opus-4-8"}]
        return kwargs

    def _open_stream(self, kwargs: dict[str, Any]):
        """Open a streaming request, dropping kwargs an older SDK rejects."""
        while True:
            use_beta = "betas" in kwargs
            fn = self.client.beta.messages.stream if use_beta else self.client.messages.stream
            try:
                return fn(**kwargs)
            except TypeError as exc:
                match = re.search(r"unexpected keyword argument '(\w+)'", str(exc))
                if match and match.group(1) in kwargs:
                    kwargs.pop(match.group(1))
                    continue
                raise

    def _stream_once(self):
        kwargs = self._build_kwargs()
        self.ui.begin_response()
        with self._open_stream(kwargs) as stream:
            for event in stream:
                etype = event.type
                if etype == "content_block_start":
                    block = event.content_block
                    if block.type in ("thinking", "text"):
                        if block.type == "thinking" and not self.config.show_thinking:
                            continue
                        self.ui.on_block_start(block.type)
                    elif block.type == "server_tool_use":
                        query = ""
                        if isinstance(getattr(block, "input", None), dict):
                            query = block.input.get("query", "")
                        self.ui.web_search(query)
                elif etype == "content_block_delta":
                    delta = event.delta
                    if delta.type == "thinking_delta" and self.config.show_thinking:
                        self.ui.on_thinking_delta(delta.thinking)
                    elif delta.type == "text_delta":
                        self.ui.on_text_delta(delta.text)
                        self._last_response += delta.text
                elif etype == "content_block_stop":
                    self.ui.on_block_stop()
            message = stream.get_final_message()
        self.ui.end_response()
        return message

    def _execute_tools(self, message) -> list[dict[str, Any]]:
        results = []
        for block in message.content:
            if block.type != "tool_use":
                continue
            tool = self.registry.get(block.name)
            tool_input = block.input if isinstance(block.input, dict) else {}
            self.ui.tool_call(block.name, tool_input)

            if tool is None:
                results.append(self._result(block.id, f"Unknown tool: {block.name}", error=True))
                continue
            if tool.requires_confirmation and not self.config.auto_approve:
                if not self.ui.confirm(block.name, tool_input):
                    results.append(self._result(block.id, "User declined this action.", error=True))
                    continue
            try:
                output = tool.handler(tool_input)
                results.append(self._result(block.id, output or "(no output)"))
            except Exception as exc:  # noqa: BLE001
                results.append(self._result(block.id, f"Tool error: {exc}", error=True))
        return results

    @staticmethod
    def _result(tool_use_id: str, content: str, error: bool = False) -> dict[str, Any]:
        block: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": tool_use_id,
            "content": content,
        }
        if error:
            block["is_error"] = True
        return block
