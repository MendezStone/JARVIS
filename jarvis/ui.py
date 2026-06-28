"""Terminal presentation for JARVIS, built on `rich`.

Renders the HUD-style banner, streaming thinking/answer text, tool-call
display, confirmation prompts, reminders, and status indicators.
All raw model text is printed with markup disabled to prevent stray
brackets from being interpreted as Rich styles.
"""
from __future__ import annotations

import json
from typing import Any

from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm
from rich.rule import Rule
from rich.text import Text

from . import __version__


class UI:
    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()
        self._section: str | None = None

    # ── chrome ────────────────────────────────────────────────────────────────

    def banner(self, model: str, tts: bool = False, voice_in: bool = False) -> None:
        status_parts = [f"[dim]model[/dim] {model}", f"[dim]v{__version__}[/dim]"]
        if tts:
            status_parts.append("[green]TTS ◉[/green]")
        if voice_in:
            status_parts.append("[green]MIC ◉[/green]")
        status_line = "   ".join(status_parts)

        self.console.print(
            Panel.fit(
                "[bold cyan]J · A · R · V · I · S[/bold cyan]\n"
                "[dim]Just A Rather Very Intelligent System[/dim]\n\n"
                f"{status_line}\n"
                "[dim]Type your request, or [bold]/help[/bold] for commands.[/dim]",
                border_style="cyan",
                padding=(0, 2),
            )
        )

    def info(self, message: str) -> None:
        self.console.print(f"[dim]{message}[/dim]")

    def error(self, message: str) -> None:
        self.console.print(f"[bold red]✗ error[/bold red] {message}")

    def success(self, message: str) -> None:
        self.console.print(f"[bold green]✓[/bold green] {message}")

    def reminder(self, text: str) -> None:
        self.console.print(
            Panel(
                f"[bold yellow]⏰ REMINDER:[/bold yellow] {text}",
                border_style="yellow",
                padding=(0, 1),
            )
        )

    def prompt(self) -> str:
        return self.console.input("\n[bold green]you ›[/bold green] ")

    def section(self, title: str) -> None:
        self.console.print(Rule(f"[dim]{title}[/dim]", style="dim cyan"))

    # ── streaming response ────────────────────────────────────────────────────

    def begin_response(self) -> None:
        self._section = None

    def on_block_start(self, kind: str) -> None:
        if kind == "thinking":
            self.console.print("\n[dim italic]💭 thinking…[/dim italic]")
            self._section = "thinking"
        elif kind == "text":
            self.console.print("\n[bold cyan]⬡ JARVIS[/bold cyan]")
            self._section = "answer"

    def on_thinking_delta(self, text: str) -> None:
        self.console.print(
            text, end="", style="dim italic", markup=False, highlight=False, soft_wrap=True
        )

    def on_text_delta(self, text: str) -> None:
        self.console.print(text, end="", markup=False, highlight=False, soft_wrap=True)

    def on_block_stop(self) -> None:
        self._section = None

    def end_response(self) -> None:
        self.console.print()

    # ── tools ────────────────────────────────────────────────────────────────

    def tool_call(self, name: str, tool_input: dict[str, Any]) -> None:
        preview = json.dumps(tool_input, ensure_ascii=False)
        if len(preview) > 200:
            preview = preview[:200] + "…"
        self.console.print(f"  [yellow]⚙ {name}[/yellow] [dim]{preview}[/dim]")

    def web_search(self, query: str) -> None:
        self.console.print(f"  [yellow]🌐 web_search[/yellow] [dim]{query}[/dim]")

    def confirm(self, name: str, tool_input: dict[str, Any]) -> bool:
        body = json.dumps(tool_input, indent=2, ensure_ascii=False)
        self.console.print(
            Panel(
                body,
                title=f"[bold yellow]Approve: {name}[/bold yellow]",
                border_style="yellow",
            )
        )
        try:
            return Confirm.ask("[yellow]Run this?[/yellow]", default=False, console=self.console)
        except (EOFError, KeyboardInterrupt):
            return False

    # ── status display ───────────────────────────────────────────────────────

    def show_memory(self, facts: dict[str, str]) -> None:
        if not facts:
            self.info("Memory is empty.")
            return
        self.console.print("[bold cyan]JARVIS MEMORY[/bold cyan]")
        for k, v in facts.items():
            self.console.print(f"  [cyan]{k}[/cyan]: {v}")

    def show_tasks(self, tasks: list[dict[str, Any]]) -> None:
        if not tasks:
            self.info("No tasks.")
            return
        self.console.print("[bold cyan]TASKS[/bold cyan]")
        for t in tasks:
            box = "[green]✓[/green]" if t["done"] else "[ ]"
            self.console.print(f"  {box} #{t['id']} {t['text']}")

    def show_notes(self, notes: list[dict[str, Any]]) -> None:
        import datetime as _dt
        if not notes:
            self.info("No notes saved.")
            return
        self.console.print("[bold cyan]NOTES[/bold cyan]")
        for n in notes:
            ts = _dt.datetime.fromtimestamp(n["created"]).strftime("%Y-%m-%d")
            self.console.print(f"  #{n['id']} [{ts}] [cyan]{n['title']}[/cyan]")

    def show_reminders(self, reminders: list[dict[str, Any]]) -> None:
        import datetime as _dt
        if not reminders:
            self.info("No pending reminders.")
            return
        self.console.print("[bold cyan]REMINDERS[/bold cyan]")
        for r in reminders:
            eta = _dt.datetime.fromtimestamp(r["trigger_time"]).strftime("%H:%M")
            self.console.print(f"  #{r['id']} at {eta}: {r['text']}")

    def show_conversations(self, convs: list[dict[str, Any]]) -> None:
        import datetime as _dt
        if not convs:
            self.info("No saved conversations.")
            return
        self.console.print("[bold cyan]SAVED CONVERSATIONS[/bold cyan]")
        for c in convs:
            ts = _dt.datetime.fromtimestamp(c["saved"]).strftime("%Y-%m-%d %H:%M")
            self.console.print(
                f"  [cyan]{c['name']}[/cyan] — {c['message_count']} messages  [dim]{ts}[/dim]"
            )
