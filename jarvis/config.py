"""Runtime configuration for JARVIS.

Everything is overridable by environment variable so the assistant can be
tuned without editing code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value else default


# The latest and most capable Claude models. JARVIS defaults to Opus 4.8 and
# also understands Fable 5 (which needs adaptive thinking + refusal fallbacks).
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
    # When true, tools that change the system run without asking first.
    auto_approve: bool = field(
        default_factory=lambda: _env("JARVIS_AUTO_APPROVE", "0") in ("1", "true", "yes")
    )
    # Show the model's summarized reasoning as it thinks.
    show_thinking: bool = field(
        default_factory=lambda: _env("JARVIS_SHOW_THINKING", "1") not in ("0", "false", "no")
    )
    # Render model responses as markdown (uses Rich Live display).
    render_markdown: bool = field(
        default_factory=lambda: _env("JARVIS_RENDER_MARKDOWN", "1") not in ("0", "false", "no")
    )

    @property
    def is_fable(self) -> bool:
        return self.model in FABLE_MODELS

    @property
    def memory_path(self) -> str:
        return os.path.join(self.data_dir, "memory.json")
