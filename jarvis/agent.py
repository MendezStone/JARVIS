"""The JARVIS agent: the streaming, tool-calling loop around the Claude API.

Drives a manual agentic loop so we control streaming, per-tool confirmation,
and conversation state. Thinking and answer text stream live to the UI; tool
calls are executed locally and fed back until the model is done.
"""

from __future__ import annotations

import datetime as _dt
import re
import time
from typing import Any

import anthropic

from .config import Config
from .memory import Store
from .tools import ToolRegistry
from .ui import UI

# Latest server-tool variant; supported by Opus 4.6+ / Sonnet 4.6 / Fable 5.
_WEB_SEARCH_TOOL = {"type": "web_search_20260209", "name": "web_search", "max_uses": 5}


def build_system_prompt(config: Config, store: Store) -> str:
    facts = store.all_facts()
    open_tasks = store.open_tasks()

    memory_lines = []
    if facts:
        memory_lines.append("\nWhat you already know about the user:")
        memory_lines += [f"- {k}: {v}" for k, v in facts.items()]
    if open_tasks:
        memory_lines.append("\nThe user's open tasks:")
        memory_lines += [f"- #{t['id']} {t['text']}" for t in open_tasks]
    memory_block = "\n".join(memory_lines)

    return f"""You are JARVIS (Just A Rather Very Intelligent System), a capable, \
courteous, and proactive AI assistant running in a terminal on the user's computer.

Style:
- Lead with the answer. Be concise and direct; expand only when it helps.
- Be warm and lightly witty, but never waste the user's time.
- After acting with a tool, say briefly what you did and what you found.
- Responses are rendered as markdown in the terminal — use it freely.

You have real tools — use them instead of guessing:
- run_python for any calculation, data work, or conversion.
- read_file / write_file / edit_file / delete_file / list_directory for files.
- find_files to locate files by name pattern (glob).
- search_files to grep through file contents with context.
- run_shell for system actions (user approves each one).
- http_request to call APIs, fetch pages, or test endpoints.
- web_search for anything current or beyond your training.
- manage_memory to persist useful facts about the user across sessions.
- manage_tasks to track the user's to-do list.
- manage_notes for longer-form persistent notes with titles and search.

Principles:
- Prefer doing over describing. If a request implies an action you can take, take it.
- For time-sensitive facts, search the web rather than relying on training data.
- When the user shares something worth remembering (preferences, names, context), \
store it with manage_memory so you recall it next time.
- For longer content worth keeping (summaries, research, instructions), use manage_notes.
- Never fabricate tool output or claim you did something you didn't.
- Before anything destructive or hard to undo, explain what you're about to do.

Environment:
- Workspace: {config.workspace}
- Today: {_dt.datetime.now().astimezone().strftime('%A, %d %B %Y')}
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
        self.start_time: float = time.time()
        # Cumulative token usage across the session.
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.cache_read_tokens: int = 0
        self.cache_write_tokens: int = 0

    def reset(self) -> None:
        self.messages.clear()
        self.system = build_system_prompt(self.config, self.store)

    def refresh_system(self) -> None:
        self.system = build_system_prompt(self.config, self.store)

    @property
    def exchange_count(self) -> int:
        return sum(
            1 for m in self.messages
            if m["role"] == "user" and isinstance(m["content"], str)
        )

    # --- public entry point ---

    def send(self, text: str) -> None:
        checkpoint = len(self.messages)
        self.messages.append({"role": "user", "content": text})
        try:
            self._run_loop()
        except KeyboardInterrupt:
            # Drop the whole interrupted exchange so conversation state stays valid
            # (no dangling tool_use without a matching tool_result).
            del self.messages[checkpoint:]
            self.ui.info("\n[interrupted]")

    # --- internal loop ---

    def _run_loop(self) -> None:
        while True:
            message = self._stream_once()
            self.messages.append({"role": "assistant", "content": message.content})

            if message.stop_reason == "tool_use":
                results = self._execute_tools(message)
                self.messages.append({"role": "user", "content": results})
                continue
            if message.stop_reason == "pause_turn":
                # A server tool (web search) hit its per-turn limit; resend to resume.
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
            # Cache the tools+system prefix; it's stable for the whole session.
            "system": [
                {"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}
            ],
            "messages": self.messages,
            "tools": tools,
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": self.config.effort},
        }
        if self.config.is_fable:
            # Fable 5 may refuse benign requests; transparently fall back to Opus.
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
                elif etype == "content_block_stop":
                    self.ui.on_block_stop()
            message = stream.get_final_message()

        # Accumulate token usage.
        usage = getattr(message, "usage", None)
        if usage:
            self.input_tokens += getattr(usage, "input_tokens", 0)
            self.output_tokens += getattr(usage, "output_tokens", 0)
            self.cache_read_tokens += getattr(usage, "cache_read_input_tokens", 0)
            self.cache_write_tokens += getattr(usage, "cache_creation_input_tokens", 0)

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
            except Exception as exc:  # noqa: BLE001 - surface any tool failure to the model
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
