"""JARVIS command-line entry point: the interactive REPL and slash commands.

New commands in v2.0:
  /voice, /listen, /wake    — voice / TTS toggles
  /save, /load, /history    — conversation management
  /notes                    — view all notes
  /reminders                — view pending reminders
  /forget [key]             — clear a memory fact or all facts
  /weather [location]       — quick weather lookup
  /version                  — show build info
"""
from __future__ import annotations

import os
import sys

from .config import Config
from .memory import Store
from .tools import build_registry
from .ui import UI

_HELP = """\
[bold cyan]JARVIS — Commands[/bold cyan]

[bold]Conversation[/bold]
  /help                  Show this help
  /reset, /new           Start a fresh conversation
  /save [name]           Save current conversation (default: timestamp)
  /load <name>           Load a saved conversation
  /history               List saved conversations
  /delete <name>         Delete a saved conversation

[bold]Information[/bold]
  /memory                Show stored facts and tasks
  /tasks                 Show the to-do list
  /notes                 Show all saved notes
  /reminders             Show pending reminders
  /tools                 List available tools

[bold]Settings[/bold]
  /model <id>            Switch model (e.g. claude-opus-4-8, claude-fable-5)
  /effort <level>        Set reasoning effort (low|medium|high|xhigh|max)
  /thinking              Toggle showing the model's reasoning
  /approve               Toggle auto-approval of shell/file-write tools
  /voice                 Toggle text-to-speech output
  /listen                Toggle voice input (requires speech_recognition)
  /wake                  Toggle wake-word listener (requires speech_recognition)

[bold]Utilities[/bold]
  /forget [key]          Delete one memory fact, or all facts if no key given
  /weather [location]    Quick weather lookup (default: auto-detect)
  /version               Show JARVIS version and build info
  /quit, /exit           Leave JARVIS

Anything else is sent to JARVIS as a request."""


def _handle_command(line: str, agent, config: Config, ui: UI, wake_listener=None) -> bool:
    """Run a /command. Returns True to keep the REPL running, False to exit."""
    parts = line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/quit", "/exit"):
        return False

    # ── Help ─────────────────────────────────────────────────────────────────
    if cmd == "/help":
        ui.console.print(_HELP)

    # ── Conversation management ───────────────────────────────────────────────
    elif cmd in ("/reset", "/new"):
        agent.reset()
        ui.info("Conversation cleared. Ready for your next request.")

    elif cmd == "/save":
        import datetime as _dt
        name = arg or _dt.datetime.now().strftime("session_%Y%m%d_%H%M%S")
        if not agent.messages:
            ui.info("Nothing to save — conversation is empty.")
        else:
            agent.store.save_conversation(name, agent.messages)
            ui.success(f"Saved as '{name}' ({len(agent.messages)} messages).")

    elif cmd == "/load":
        if not arg:
            ui.error("Usage: /load <name>  (use /history to see saved conversations)")
        else:
            msgs = agent.store.load_conversation(arg)
            if msgs is None:
                ui.error(f"No saved conversation named '{arg}'.")
            else:
                agent.messages = msgs
                agent.refresh_system()
                ui.success(f"Loaded '{arg}' ({len(msgs)} messages).")

    elif cmd == "/history":
        convs = agent.store.list_conversations()
        ui.show_conversations(convs)

    elif cmd == "/delete":
        if not arg:
            ui.error("Usage: /delete <name>")
        else:
            ok = agent.store.delete_conversation(arg)
            ui.success(f"Deleted '{arg}'.") if ok else ui.error(f"No conversation '{arg}'.")

    # ── Information ────────────────────────────────────────────────────────────
    elif cmd == "/memory":
        ui.show_memory(agent.store.all_facts())
        ui.show_tasks(agent.store.all_tasks())

    elif cmd == "/tasks":
        ui.show_tasks(agent.store.all_tasks())

    elif cmd == "/notes":
        ui.show_notes(agent.store.all_notes())

    elif cmd == "/reminders":
        ui.show_reminders(agent.store.all_reminders())

    elif cmd == "/tools":
        for tool in agent.registry.all():
            flag = " [yellow](asks first)[/yellow]" if tool.requires_confirmation else ""
            ui.console.print(
                f"  [cyan]{tool.name}[/cyan]{flag} — {tool.description.splitlines()[0]}"
            )
        if config.enable_web_search:
            ui.console.print("  [cyan]web_search[/cyan] — live web search (server-side)")

    # ── Settings ──────────────────────────────────────────────────────────────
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

    elif cmd == "/voice":
        from . import voice as _voice
        if not _voice.is_tts_available():
            ui.error(
                "TTS unavailable. Install pyttsx3 (`pip install pyttsx3`) "
                "or espeak on your system."
            )
        else:
            config.enable_tts = not config.enable_tts
            state = "ON" if config.enable_tts else "OFF"
            ui.info(f"Text-to-speech: {state}")
            if config.enable_tts:
                _voice.speak("Text-to-speech activated. At your service.")

    elif cmd == "/listen":
        from . import voice as _voice
        if not _voice.is_stt_available():
            ui.error(
                "Voice input unavailable. Install speech_recognition "
                "(`pip install SpeechRecognition`) and PyAudio."
            )
        else:
            config.enable_voice_input = not config.enable_voice_input
            state = "ON" if config.enable_voice_input else "OFF"
            ui.info(f"Voice input: {state}")

    elif cmd == "/wake":
        from . import voice as _voice
        if not _voice.is_stt_available():
            ui.error("Wake-word listener requires speech_recognition to be installed.")
        else:
            config.enable_wake_word = not config.enable_wake_word
            if config.enable_wake_word:
                if wake_listener and wake_listener.start():
                    ui.info('Wake-word listener ON — say "Hey JARVIS" to activate.')
                else:
                    ui.error("Could not start wake-word listener.")
            else:
                if wake_listener:
                    wake_listener.stop()
                ui.info("Wake-word listener OFF.")

    # ── Utilities ─────────────────────────────────────────────────────────────
    elif cmd == "/forget":
        if arg:
            ok = agent.store.delete_fact(arg)
            ui.success(f"Forgotten: {arg}") if ok else ui.info(f"No fact '{arg}' in memory.")
        else:
            count = agent.store.clear_facts()
            ui.success(f"Cleared {count} memory entries.")
            agent.refresh_system()

    elif cmd == "/weather":
        location = arg or "auto"
        ui.info(f"Fetching weather for '{location}'…")
        tool = agent.registry.get("get_weather")
        if tool:
            result = tool.handler({"location": location, "units": "metric"})
            ui.console.print(result)
        else:
            ui.error("Weather tool not available.")

    elif cmd == "/version":
        from . import __version__
        ui.console.print(
            f"[bold cyan]JARVIS[/bold cyan] v{__version__}\n"
            f"Model: {config.model}   Effort: {config.effort}\n"
            f"TTS: {config.enable_tts}   Voice input: {config.enable_voice_input}"
        )

    else:
        ui.error(f"Unknown command: {cmd}. Try /help.")

    return True


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="jarvis", description="JARVIS — Claude-powered terminal assistant"
    )
    parser.add_argument("--model", help="Override the Claude model to use.")
    parser.add_argument(
        "--effort",
        choices=["low", "medium", "high", "xhigh", "max"],
        help="Reasoning effort level.",
    )
    parser.add_argument("--voice", action="store_true", help="Enable TTS from startup.")
    parser.add_argument(
        "--listen", action="store_true", help="Enable voice input from startup."
    )
    parser.add_argument(
        "--wake", action="store_true", help="Enable wake-word listener from startup."
    )
    parser.add_argument(
        "--approve", action="store_true", help="Auto-approve all tool confirmations."
    )
    parser.add_argument(
        "--no-thinking", action="store_true", help="Hide the model's reasoning."
    )
    args = parser.parse_args(argv)

    config = Config()
    if args.model:
        config.model = args.model
    if args.effort:
        config.effort = args.effort
    if args.voice:
        config.enable_tts = True
    if args.listen:
        config.enable_voice_input = True
    if args.wake:
        config.enable_wake_word = True
    if args.approve:
        config.auto_approve = True
    if args.no_thinking:
        config.show_thinking = False

    ui = UI()
    ui.banner(config.model, tts=config.enable_tts, voice_in=config.enable_voice_input)

    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        ui.error("No API credentials found. Set ANTHROPIC_API_KEY and try again.")
        return 1

    try:
        import anthropic
    except ImportError:
        ui.error("The 'anthropic' package is not installed. Run: pip install anthropic")
        return 1

    from .agent import Agent

    client = anthropic.Anthropic()
    store = Store(config.memory_path, config.conversations_path)
    registry = build_registry(config, store)
    agent = Agent(client, config, registry, store, ui)

    # Optionally start wake-word listener
    wake_listener = None
    if config.enable_wake_word:
        from . import voice as _voice
        if _voice.is_stt_available():
            import threading
            _wake_event = threading.Event()

            def _on_wake():
                _wake_event.set()

            wake_listener = _voice.WakeWordListener(_on_wake)
            if wake_listener.start():
                ui.info('Wake-word listener active — say "Hey JARVIS" to activate.')
            else:
                wake_listener = None

    while True:
        try:
            # If wake-word listener is active and event fires, prompt user via voice
            line = agent.ui.prompt()
        except (EOFError, KeyboardInterrupt):
            break

        if not line.strip():
            # Check if voice input is enabled — listen for one utterance
            if config.enable_voice_input:
                from . import voice as _voice
                ui.info("Listening…")
                transcript = _voice.listen_once()
                if transcript:
                    ui.console.print(f"[dim](heard: {transcript})[/dim]")
                    line = transcript
                else:
                    ui.info("Could not hear anything. Please try again.")
                    continue
            else:
                continue

        if line.startswith("/"):
            if not _handle_command(line, agent, config, ui, wake_listener):
                break
            continue

        try:
            agent.send(line)
        except anthropic.APIError as exc:
            ui.error(f"API error: {exc}")

    if wake_listener:
        wake_listener.stop()
    ui.console.print("\n[dim]Good day. JARVIS signing off.[/dim]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
