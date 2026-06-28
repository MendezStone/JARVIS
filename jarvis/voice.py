"""Optional voice layer — TTS output and microphone input.

Falls back silently when pyttsx3 / speech_recognition are absent or when
audio hardware is unavailable. All callers check is_tts_available() /
is_stt_available() before relying on these functions.
"""
from __future__ import annotations

import re
import subprocess
import sys
import threading
from typing import Callable

# ── Text-to-Speech ────────────────────────────────────────────────────────────

_tts_engine = None
_tts_lock = threading.Lock()
_tts_available = False
_tts_backend: str = "none"

_MD_STRIP = [
    (re.compile(r"\*\*([^*]+)\*\*"), r"\1"),
    (re.compile(r"\*([^*]+)\*"), r"\1"),
    (re.compile(r"#{1,6}\s+"), ""),
    (re.compile(r"`[^`]*`"), ""),
    (re.compile(r"```[\s\S]*?```"), ""),
    (re.compile(r"\[([^\]]+)\]\([^\)]+\)"), r"\1"),
]


def _strip_md(text: str) -> str:
    for pat, repl in _MD_STRIP:
        text = pat.sub(repl, text)
    return text.strip()


def _init_tts() -> None:
    global _tts_engine, _tts_available, _tts_backend

    # 1. Try pyttsx3 (cross-platform, offline)
    try:
        import pyttsx3  # type: ignore[import]
        engine = pyttsx3.init()
        voices = engine.getProperty("voices") or []
        brit = None
        for v in voices:
            lang = (
                (v.languages[0] if v.languages else b"")
                .decode("utf-8", errors="ignore")
                .lower()
            )
            name = (v.name or "").lower()
            if any(k in lang or k in name for k in ("en_gb", "en-gb", "british", "daniel", "george", "ryan")):
                brit = v.id
                break
        if brit:
            engine.setProperty("voice", brit)
        engine.setProperty("rate", 172)
        engine.setProperty("volume", 1.0)
        _tts_engine = engine
        _tts_available = True
        _tts_backend = "pyttsx3"
        return
    except Exception:
        pass

    # 2. Fallback: espeak / espeak-ng system command
    for cmd in ("espeak-ng", "espeak"):
        try:
            subprocess.run([cmd, "--version"], capture_output=True, timeout=3)
            _tts_available = True
            _tts_backend = cmd
            return
        except Exception:
            pass

    # 3. macOS say
    if sys.platform == "darwin":
        try:
            subprocess.run(["say", "test"], capture_output=True, timeout=3)
            _tts_available = True
            _tts_backend = "say"
            return
        except Exception:
            pass


_init_tts()


def is_tts_available() -> bool:
    return _tts_available


def speak(text: str) -> None:
    """Speak *text* aloud; no-op when TTS is unavailable."""
    if not _tts_available:
        return
    clean = _strip_md(text)
    if not clean:
        return
    with _tts_lock:
        if _tts_backend == "pyttsx3" and _tts_engine is not None:
            try:
                _tts_engine.say(clean)
                _tts_engine.runAndWait()
            except Exception:
                pass
        elif _tts_backend in ("espeak-ng", "espeak"):
            try:
                subprocess.run(
                    [_tts_backend, "-v", "en-gb", "-s", "160", "-p", "40", clean],
                    capture_output=True,
                    timeout=60,
                )
            except Exception:
                pass
        elif _tts_backend == "say":
            try:
                subprocess.run(["say", "-v", "Daniel", "-r", "170", clean], timeout=60)
            except Exception:
                pass


# ── Speech-to-Text ────────────────────────────────────────────────────────────

_stt_available = False
_recognizer = None


def _init_stt() -> None:
    global _stt_available, _recognizer
    try:
        import speech_recognition as sr  # type: ignore[import]
        _recognizer = sr.Recognizer()
        _stt_available = True
    except Exception:
        pass


_init_stt()


def is_stt_available() -> bool:
    return _stt_available


def listen_once(timeout: int = 8) -> str | None:
    """Capture one utterance from the microphone; returns transcript or None."""
    if not _stt_available or _recognizer is None:
        return None
    try:
        import speech_recognition as sr  # type: ignore[import]
        with sr.Microphone() as src:
            _recognizer.adjust_for_ambient_noise(src, duration=0.4)
            audio = _recognizer.listen(src, timeout=timeout, phrase_time_limit=20)
        return _recognizer.recognize_google(audio)
    except Exception:
        return None


# ── Wake-word listener ────────────────────────────────────────────────────────

_WAKE_WORDS = frozenset({"jarvis", "hey jarvis", "ok jarvis", "hey j a r v i s"})


class WakeWordListener:
    """Background daemon thread that fires *callback* when a wake word is heard."""

    def __init__(self, callback: Callable[[], None]) -> None:
        self._cb = callback
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        """Start listening; returns False if STT is unavailable."""
        if not _stt_available:
            return False
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._running = False

    def _loop(self) -> None:
        import speech_recognition as sr  # type: ignore[import]
        r = sr.Recognizer()
        while self._running:
            try:
                with sr.Microphone() as src:
                    r.adjust_for_ambient_noise(src, duration=0.3)
                    audio = r.listen(src, timeout=4, phrase_time_limit=4)
                text = r.recognize_google(audio).lower().strip()
                if any(text == ww or text.startswith(ww) for ww in _WAKE_WORDS):
                    self._cb()
            except Exception:
                pass
