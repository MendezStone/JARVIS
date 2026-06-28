"""Runtime configuration for JARVIS.

All settings are overridable by environment variable so the assistant can be
tuned without editing code. New voice and conversation settings are included
for the full-capability build.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    v = os.environ.get(name)
    return v if v else default


# The latest and most capable Claude models. JARVIS defaults to Opus 4.8 and
# understands Fable 5 (which needs adaptive thinking + refusal fallbacks).
FABLE_MODELS = {"claude-fable-5", "claude-mythos-5"}


@dataclass
class Config:
    """All knobs JARVIS reads at startup."""

    model: str = field(default_factory=lambda: _env("JARVIS_MODEL", "claude-opus-4-8"))
    effort: str = field(default_factory=lambda: _env("JARVIS_EFFORT", "high"))
    max_tokens: int = field(default_factory=lambda: int(_env("JARVIS_MAX_TOKENS", "16000")))
    workspace: str = field(default_factory=lambda: _env("JARVIS_WORKSPACE", os.getcwd()))
    data_dir: str = field(
        default_factory=lambda: _env("JARVIS_DATA_DIR", os.path.expanduser("~/.jarvis"))
    )
    enable_web_search: bool = field(
        default_factory=lambda: _env("JARVIS_WEB_SEARCH", "1") not in ("0", "false", "no")
    )
    auto_approve: bool = field(
        default_factory=lambda: _env("JARVIS_AUTO_APPROVE", "0") in ("1", "true", "yes")
    )
    show_thinking: bool = field(
        default_factory=lambda: _env("JARVIS_SHOW_THINKING", "1") not in ("0", "false", "no")
    )
    # ── Voice / TTS ───────────────────────────────────────────────────────────
    enable_tts: bool = field(
        default_factory=lambda: _env("JARVIS_TTS", "0") in ("1", "true", "yes")
    )
    enable_voice_input: bool = field(
        default_factory=lambda: _env("JARVIS_VOICE_INPUT", "0") in ("1", "true", "yes")
    )
    enable_wake_word: bool = field(
        default_factory=lambda: _env("JARVIS_WAKE_WORD", "0") in ("1", "true", "yes")
    )

    @property
    def is_fable(self) -> bool:
        return self.model in FABLE_MODELS

    @property
    def memory_path(self) -> str:
        return os.path.join(self.data_dir, "memory.json")

    @property
    def conversations_path(self) -> str:
        return os.path.join(self.data_dir, "conversations.json")
