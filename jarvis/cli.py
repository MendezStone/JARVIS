"""JARVIS command-line entry point: the interactive REPL and slash commands."""

from __future__ import annotations

import os
import sys

from .config import Config
from .memory import Store
from .tools import build_registry
from .ui import UI

_HELP = """\
Commands:
  /help              Show this help
  /memory            Show stored facts and tasks
  /tasks             Show the to-do list
  /tools             List available tools
  /model <id>        Switch model (e.g. claude-opus-4-8, claude-fable-5)
  /effort <level>    Set reasoning effort (low|medium|high|xhigh|max)
  /thinking          Toggle showing the model's reasoning
  /approve           Toggle auto-approval of shell/file-write tools
  /reset             Start a fresh conversation
  /quit, /exit       Leave JARVIS
Anything else is sent to JARVIS as a request."""


def _handle_command(line: str, agent, config: Config, ui: UI) -> bool:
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
                ui.console.print(f"  {key}: {value}")
        else:
            ui.info("Memory is empty.")
        _show_tasks(agent, ui)
    elif cmd == "/tasks":
        _show_tasks(agent, ui)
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
    elif cmd == "/approve":
        config.auto_approve = not config.auto_approve
        ui.info(f"Auto-approve tools: {config.auto_approve}")
    elif cmd == "/reset":
        agent.reset()
        ui.info("Conversation cleared.")
    else:
        ui.error(f"Unknown command: {cmd}. Try /help.")
    return True


def _show_tasks(agent, ui: UI) -> None:
    tasks = agent.store.all_tasks()
    if not tasks:
        ui.info("No tasks.")
        return
    ui.console.print("[bold]Tasks:[/bold]")
    for task in tasks:
        box = "[green][x][/green]" if task["done"] else "[ ]"
        ui.console.print(f"  {box} #{task['id']} {task['text']}")


def main() -> int:
    config = Config()
    ui = UI()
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

    client = anthropic.Anthropic()
    store = Store(config.memory_path)
    registry = build_registry(config, store)
    agent = Agent(client, config, registry, store, ui)

    while True:
        try:
            line = agent.ui.prompt()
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
