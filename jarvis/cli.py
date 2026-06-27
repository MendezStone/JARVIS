"""JARVIS command-line entry point: the interactive REPL and slash commands."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from .config import Config
from .memory import Store
from .tools import build_registry
from .ui import UI

if TYPE_CHECKING:
    from .agent import Agent

_HELP = """\
Commands:
  /help                  Show this help
  /memory                Show stored facts and tasks
  /tasks                 Show the to-do list
  /notes [query]         List notes, or search with a keyword
  /tools                 List available tools
  /model <id>            Switch model (e.g. claude-opus-4-8, claude-fable-5)
  /effort <level>        Set reasoning effort (low|medium|high|xhigh|max)
  /thinking              Toggle showing the model's reasoning
  /render                Toggle markdown rendering of responses
  /approve               Toggle auto-approval of shell/file-write tools
  /history [n]           Show last n exchanges (default 6)
  /save [filename]       Save conversation to a markdown file
  /stats                 Show session statistics
  /forget <key>          Delete a memory fact by key
  /reset                 Start a fresh conversation
  /quit, /exit           Leave JARVIS

Input tips:
  End a line with \\ to continue typing on the next line (multi-line input).
  Anything else is sent to JARVIS as a request."""


def _setup_readline(data_dir: str) -> None:
    """Enable up-arrow history and tab completion if readline is available."""
    try:
        import readline

        readline.set_history_length(2000)
        history_file = os.path.join(data_dir, "history")
        try:
            readline.read_history_file(history_file)
        except FileNotFoundError:
            pass
        import atexit

        atexit.register(readline.write_history_file, history_file)
    except ImportError:
        pass  # Windows without pyreadline — silently skip


def _read_input(ui: UI) -> str:
    """Read user input, supporting backslash-continuation for multi-line entry."""
    line = ui.prompt()
    while line.endswith("\\"):
        line = line[:-1] + "\n" + ui.prompt_continue()
    return line


def _save_conversation(agent: "Agent", ui: UI, filename: str = "") -> None:
    if not filename:
        filename = f"jarvis-{time.strftime('%Y%m%d-%H%M%S')}.md"
    lines = [
        f"# JARVIS Conversation\n",
        f"*Saved {time.strftime('%Y-%m-%d %H:%M:%S')} — model: {agent.config.model}*\n\n",
    ]
    for msg in agent.messages:
        role = msg["role"]
        content = msg["content"]
        if role == "user":
            if isinstance(content, str):
                lines.append(f"## You\n\n{content}\n\n")
        elif role == "assistant":
            text = _extract_text(content)
            if text:
                lines.append(f"## JARVIS\n\n{text}\n\n")
    path = Path(filename)
    path.write_text("".join(lines))
    ui.info(f"Saved to {path.resolve()}")


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                return block["text"]
            if hasattr(block, "type") and block.type == "text":
                return block.text  # type: ignore[attr-defined]
    return ""


def _show_history(agent: "Agent", ui: UI, n: int = 6) -> None:
    pairs: list[tuple[str, str]] = []
    for msg in agent.messages:
        role = msg["role"]
        content = msg["content"]
        if role == "user" and isinstance(content, str):
            snippet = content[:300] + ("…" if len(content) > 300 else "")
            pairs.append(("you", snippet))
        elif role == "assistant":
            text = _extract_text(content)
            if text:
                snippet = text[:400] + ("…" if len(text) > 400 else "")
                pairs.append(("jarvis", snippet))

    recent = pairs[-n:]
    if not recent:
        ui.info("No conversation history.")
        return
    for role, snippet in recent:
        if role == "you":
            ui.console.print(f"[bold green]You:[/bold green] {snippet}")
        else:
            ui.console.print(f"[bold cyan]JARVIS:[/bold cyan] {snippet}")


def _show_stats(agent: "Agent", ui: UI) -> None:
    elapsed = time.time() - agent.start_time
    hours, rem = divmod(int(elapsed), 3600)
    mins, secs = divmod(rem, 60)
    duration = (f"{hours}h {mins}m {secs}s" if hours else f"{mins}m {secs}s")

    ui.console.print("[bold]Session stats[/bold]")
    ui.console.print(f"  Model:           {agent.config.model}")
    ui.console.print(f"  Effort:          {agent.config.effort}")
    ui.console.print(f"  Duration:        {duration}")
    ui.console.print(f"  Exchanges:       {agent.exchange_count}")
    ui.console.print(f"  Messages in ctx: {len(agent.messages)}")
    ui.console.print(f"  Input tokens:    {agent.input_tokens:,}")
    ui.console.print(f"  Output tokens:   {agent.output_tokens:,}")
    if agent.cache_read_tokens or agent.cache_write_tokens:
        ui.console.print(f"  Cache read:      {agent.cache_read_tokens:,}")
        ui.console.print(f"  Cache write:     {agent.cache_write_tokens:,}")
    facts = len(agent.store.all_facts())
    tasks = len(agent.store.all_tasks())
    notes = len(agent.store.all_notes())
    ui.console.print(f"  Memory:          {facts} facts, {tasks} tasks, {notes} notes")
    ui.console.print(f"  Markdown render: {agent.ui.render_markdown}")
    ui.console.print(f"  Auto-approve:    {agent.config.auto_approve}")


def _show_tasks(agent: "Agent", ui: UI) -> None:
    tasks = agent.store.all_tasks()
    if not tasks:
        ui.info("No tasks.")
        return
    ui.console.print("[bold]Tasks:[/bold]")
    for task in tasks:
        box = "[green][x][/green]" if task["done"] else "[ ]"
        ui.console.print(f"  {box} #{task['id']} {task['text']}")


def _show_notes(agent: "Agent", ui: UI, query: str = "") -> None:
    import datetime

    if query:
        notes = agent.store.search_notes(query)
        label = f'Notes matching "{query}"'
    else:
        notes = agent.store.all_notes()
        label = "Notes"
    if not notes:
        ui.info("No notes." if not query else f'No notes matching "{query}".')
        return
    ui.console.print(f"[bold]{label}:[/bold]")
    for note in notes:
        created = datetime.datetime.fromtimestamp(note["created"]).strftime("%Y-%m-%d")
        preview = note["content"][:80].replace("\n", " ")
        if len(note["content"]) > 80:
            preview += "…"
        ui.console.print(f"  [cyan]#{note['id']}[/cyan] [{created}] {note['title']}")
        ui.console.print(f"       [dim]{preview}[/dim]")


def _handle_command(line: str, agent: "Agent", config: Config, ui: UI) -> bool:
    """Run a /command. Returns True to keep the REPL running, False to exit."""
    parts = line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/quit", "/exit"):
        return False

    if cmd == "/help":
        ui.console.print(_HELP)
    elif cmd == "/memory":
        facts = agent.store.all_facts()
        if facts:
            ui.console.print("[bold]Memory:[/bold]")
            for key, value in facts.items():
                ui.console.print(f"  [cyan]{key}[/cyan]: {value}")
        else:
            ui.info("Memory is empty.")
        _show_tasks(agent, ui)
    elif cmd == "/tasks":
        _show_tasks(agent, ui)
    elif cmd == "/notes":
        _show_notes(agent, ui, query=arg)
    elif cmd == "/tools":
        for tool in agent.registry.all():
            flag = " [yellow](asks first)[/yellow]" if tool.requires_confirmation else ""
            ui.console.print(
                f"  [cyan]{tool.name}[/cyan]{flag} — {tool.description.splitlines()[0]}"
            )
        if config.enable_web_search:
            ui.console.print("  [cyan]web_search[/cyan] — search the web (server-side)")
    elif cmd == "/model":
        if arg:
            config.model = arg
            agent.refresh_system()
            ui.info(f"Model set to {arg}.")
        else:
            ui.info(f"Current model: {config.model}")
    elif cmd == "/effort":
        if arg:
            config.effort = arg
            ui.info(f"Effort set to {arg}.")
        else:
            ui.info(f"Current effort: {config.effort}")
    elif cmd == "/thinking":
        config.show_thinking = not config.show_thinking
        ui.info(f"Show thinking: {config.show_thinking}")
    elif cmd == "/render":
        ui.render_markdown = not ui.render_markdown
        state = "on" if ui.render_markdown else "off"
        ui.info(f"Markdown rendering: {state}")
    elif cmd == "/approve":
        config.auto_approve = not config.auto_approve
        ui.info(f"Auto-approve tools: {config.auto_approve}")
    elif cmd == "/history":
        try:
            n = int(arg) if arg else 6
        except ValueError:
            n = 6
        _show_history(agent, ui, n)
    elif cmd == "/save":
        _save_conversation(agent, ui, filename=arg)
    elif cmd == "/stats":
        _show_stats(agent, ui)
    elif cmd == "/forget":
        if not arg:
            ui.error("Usage: /forget <key>")
        else:
            if agent.store.delete_fact(arg):
                ui.info(f"Forgotten: {arg}")
            else:
                ui.info(f"No memory entry for '{arg}'.")
    elif cmd == "/reset":
        agent.reset()
        ui.info("Conversation cleared.")
    else:
        ui.error(f"Unknown command: {cmd}. Try /help.")
    return True


def main() -> int:
    config = Config()
    ui = UI()
    ui.render_markdown = config.render_markdown
    ui.banner(config.model)

    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        ui.error("No API credentials found. Set ANTHROPIC_API_KEY and try again.")
        return 1

    try:
        import anthropic
    except ImportError:
        ui.error("The 'anthropic' package is not installed. Run: pip install anthropic")
        return 1

    from .agent import Agent  # imported here so tool tests don't require the SDK

    os.makedirs(config.data_dir, exist_ok=True)
    _setup_readline(config.data_dir)

    client = anthropic.Anthropic()
    store = Store(config.memory_path)
    registry = build_registry(config, store)
    agent = Agent(client, config, registry, store, ui)

    while True:
        try:
            line = _read_input(agent.ui)
        except (EOFError, KeyboardInterrupt):
            break
        if not line.strip():
            continue
        if line.startswith("/"):
            if not _handle_command(line, agent, config, ui):
                break
            continue
        try:
            agent.send(line)
        except anthropic.APIError as exc:
            ui.error(f"API error: {exc}")

    ui.console.print("\n[dim]Goodbye.[/dim]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
