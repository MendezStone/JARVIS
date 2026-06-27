"""Terminal presentation for JARVIS, built on `rich`.

Handles the banner, streaming render of thinking/answer text, markdown
rendering via Live display, tool-call display, and confirmation prompts.
"""

from __future__ import annotations

import json
from typing import Any

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm

from . import __version__

# Minimum characters buffered before the Live display starts updating,
# to avoid flickering on very fast streams.
_MARKDOWN_REFRESH_HZ = 12


class UI:
    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()
        self._section: str | None = None  # "thinking" | "answer" | None
        self._text_buffer: str = ""       # accumulated answer text for markdown render
        self._live: Live | None = None
        # Exposed so cli.py can toggle and save conversation text.
        self.render_markdown: bool = True
        self.last_response: str = ""      # full text of most recent assistant reply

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

    def prompt_continue(self) -> str:
        """Secondary prompt for multi-line input continuation."""
        return self.console.input("[dim]    … ›[/dim] ")

    # --- streaming response ---

    def begin_response(self) -> None:
        self._section = None
        self._text_buffer = ""
        self.last_response = ""

    def on_block_start(self, kind: str) -> None:
        if kind == "thinking":
            self.console.print("\n[dim italic]💭 thinking… ", end="")
            self._section = "thinking"
        elif kind == "text":
            self.console.print("\n[bold cyan]⬢ JARVIS[/bold cyan]")
            self._section = "answer"
            self._text_buffer = ""
            if self.render_markdown:
                self._live = Live(
                    console=self.console,
                    refresh_per_second=_MARKDOWN_REFRESH_HZ,
                    vertical_overflow="visible",
                )
                self._live.start()

    def on_thinking_delta(self, text: str) -> None:
        self.console.print(
            text, end="", style="dim italic", markup=False, highlight=False, soft_wrap=True
        )

    def on_text_delta(self, text: str) -> None:
        if self._section == "answer" and self.render_markdown and self._live is not None:
            self._text_buffer += text
            self._live.update(Markdown(self._text_buffer))
        else:
            self.console.print(text, end="", markup=False, highlight=False, soft_wrap=True)

    def on_block_stop(self) -> None:
        if self._section == "thinking":
            self.console.print("[/dim italic]")
        elif self._section == "answer":
            if self.render_markdown and self._live is not None:
                self._live.stop()
                self._live = None
            self.last_response = self._text_buffer
        self._section = None

    def end_response(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None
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
