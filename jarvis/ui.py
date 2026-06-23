"""Terminal presentation for JARVIS, built on `rich`.

Handles the banner, the streaming render of thinking/answer text, tool-call
display, and confirmation prompts. All raw model text is printed with markup
disabled so stray brackets never get interpreted as styling.
"""

from __future__ import annotations

import json
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm

from . import __version__


class UI:
    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()
        self._section: str | None = None  # "thinking" | "answer" | None

    # --- chrome ---

    def banner(self, model: str) -> None:
        self.console.print(
            Panel.fit(
                "[bold cyan]J A R V I S[/bold cyan]\n"
                "[dim]Just A Rather Very Intelligent System[/dim]\n\n"
                f"[dim]model[/dim] {model}   [dim]v{__version__}[/dim]\n"
                "[dim]Type your request, or /help for commands.[/dim]",
                border_style="cyan",
            )
        )

    def info(self, message: str) -> None:
        self.console.print(f"[dim]{message}[/dim]")

    def error(self, message: str) -> None:
        self.console.print(f"[bold red]error[/bold red] {message}")

    def prompt(self) -> str:
        return self.console.input("\n[bold green]you ›[/bold green] ")

    # --- streaming response ---

    def begin_response(self) -> None:
        self._section = None

    def on_block_start(self, kind: str) -> None:
        if kind == "thinking":
            self.console.print("\n[dim italic]💭 ", end="")
            self._section = "thinking"
        elif kind == "text":
            self.console.print("\n[bold cyan]⬢ JARVIS[/bold cyan]")
            self._section = "answer"

    def on_thinking_delta(self, text: str) -> None:
        self.console.print(
            text, end="", style="dim italic", markup=False, highlight=False, soft_wrap=True
        )

    def on_text_delta(self, text: str) -> None:
        self.console.print(text, end="", markup=False, highlight=False, soft_wrap=True)

    def on_block_stop(self) -> None:
        if self._section == "thinking":
            self.console.print("[/dim italic]")
        self._section = None

    def end_response(self) -> None:
        self.console.print()

    # --- tools ---

    def tool_call(self, name: str, tool_input: dict[str, Any]) -> None:
        preview = json.dumps(tool_input, ensure_ascii=False)
        if len(preview) > 160:
            preview = preview[:160] + "…"
        self.console.print(f"  [yellow]⚙ {name}[/yellow] [dim]{preview}[/dim]")

    def web_search(self, query: str) -> None:
        self.console.print(f"  [yellow]🌐 web_search[/yellow] [dim]{query}[/dim]")

    def confirm(self, name: str, tool_input: dict[str, Any]) -> bool:
        body = json.dumps(tool_input, indent=2, ensure_ascii=False)
        self.console.print(
            Panel(
                body,
                title=f"[bold yellow]Approve {name}?[/bold yellow]",
                border_style="yellow",
            )
        )
        try:
            return Confirm.ask("[yellow]Run this?[/yellow]", default=False, console=self.console)
        except (EOFError, KeyboardInterrupt):
            return False
