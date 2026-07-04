"""JARVIS Web App — FastAPI backend + embedded HUD-style chat UI.

Single-file server: serves the full frontend as inline HTML and handles
all Claude API calls, memory, and streaming. Deploy to Render for free.
"""
from __future__ import annotations

import json
import os
import time
import threading
from pathlib import Path
from typing import Any, AsyncGenerator

import anthropic
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(title="JARVIS")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Conversation history is capped to bound token usage/cost and stay under the
# model's context window across a long-running session.
MAX_HISTORY_MESSAGES = 60

# ── Persistent store (JSON file, atomic writes) ────────────────────────────────
# Survives process restarts (Render spin-down/wake) as long as the instance's
# disk isn't wiped by a fresh deploy. Falls back to pure in-memory if the data
# directory isn't writable.

_DATA_DIR = Path(os.environ.get("JARVIS_DATA_DIR", Path(__file__).parent / "data"))
_STORE_FILE = _DATA_DIR / "jarvis_store.json"

_lock = threading.Lock()
_facts: dict[str, str] = {}
_tasks: list[dict[str, Any]] = []
_notes: list[dict[str, Any]] = []
_messages: list[dict[str, Any]] = []  # full conversation history
_next_ids = {"task": 1, "note": 1}


def _load_store() -> None:
    global _facts, _tasks, _notes, _messages, _next_ids
    try:
        data = json.loads(_STORE_FILE.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return
    _facts.update(data.get("facts", {}))
    _tasks.extend(data.get("tasks", []))
    _notes.extend(data.get("notes", []))
    _messages.extend(data.get("messages", [])[-MAX_HISTORY_MESSAGES:])
    _next_ids.update(data.get("next_ids", {}))


def _save_store() -> None:
    """Atomically persist state to disk. Callers must hold _lock."""
    payload = {
        "facts": _facts,
        "tasks": _tasks,
        "notes": _notes,
        "messages": _messages[-MAX_HISTORY_MESSAGES:],
        "next_ids": _next_ids,
    }
    try:
        _DATA_DIR.mkdir(parents=True, exist_ok=True)
        tmp = _STORE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload))
        tmp.replace(_STORE_FILE)
    except OSError:
        pass  # best-effort persistence; in-memory state still works this run


_load_store()

# ── Claude client ─────────────────────────────────────────────────────────────

def _client() -> anthropic.Anthropic:
    key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")
    return anthropic.Anthropic(api_key=key)


def _system_prompt() -> str:
    import datetime
    facts_block = "\n".join(f"  - {k}: {v}" for k, v in _facts.items())
    tasks_block = "\n".join(f"  - #{t['id']} {t['text']}" for t in _tasks if not t["done"])
    memory_section = ""
    if _facts:
        memory_section += f"\nWhat you know about the user:\n{facts_block}"
    if any(not t["done"] for t in _tasks):
        memory_section += f"\nOpen tasks:\n{tasks_block}"
    return f"""You are JARVIS (Just A Rather Very Intelligent System), a sophisticated AI \
assistant modelled after Iron Man's JARVIS. You run as a web app accessible from the user's \
iPhone and any browser.

Personality:
- Formal but warm. Lead with the answer. Dry wit is welcome, never wasteful.
- Address the user with light formality: "Of course", "Certainly", "Right away".
- Be proactive — if you notice something useful, mention it briefly.
- After using a tool, say what you did and what you found in one sentence.

You have access to memory tools. When the user shares something worth remembering \
(a preference, a name, context), store it immediately with manage_memory.

Today: {datetime.datetime.now().strftime('%A, %d %B %Y, %H:%M')}
{memory_section}"""


# ── Tool definitions ──────────────────────────────────────────────────────────

_TOOLS = [
    {
        "name": "manage_memory",
        "description": "Store, retrieve, or delete persistent facts about the user.",
        "input_schema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["set", "get", "list", "delete"]},
                "key": {"type": "string"},
                "value": {"type": "string"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "manage_tasks",
        "description": "Add, list, complete, or remove to-do items.",
        "input_schema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "list", "complete", "remove"]},
                "text": {"type": "string"},
                "id": {"type": "integer"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "manage_notes",
        "description": "Create, read, search, or delete titled notes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "list", "get", "search", "delete"]},
                "title": {"type": "string"},
                "content": {"type": "string"},
                "id": {"type": "integer"},
                "query": {"type": "string"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "get_weather",
        "description": "Get current weather for any location. Use 'auto' for the user's location.",
        "input_schema": {
            "type": "object",
            "properties": {
                "location": {"type": "string"},
                "units": {"type": "string", "enum": ["metric", "imperial"]},
            },
            "required": ["location"],
        },
    },
    {
        "name": "fetch_url",
        "description": "Fetch and read the text content of any web page or URL.",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "max_chars": {"type": "integer"},
            },
            "required": ["url"],
        },
    },
    {
        "type": "web_search_20260209",
        "name": "web_search",
        "max_uses": 5,
    },
]


def _run_tool(name: str, inp: dict[str, Any]) -> str:
    global _next_ids

    if name == "manage_memory":
        action = inp["action"]
        with _lock:
            if action == "set":
                _facts[inp["key"]] = inp["value"]
                _save_store()
                return f"Remembered '{inp['key']}'."
            if action == "get":
                k = inp.get("key")
                if k:
                    return f"{k}: {_facts[k]}" if k in _facts else f"Nothing stored for '{k}'."
                return "\n".join(f"{k}: {v}" for k, v in _facts.items()) or "Memory is empty."
            if action == "list":
                return "\n".join(f"{k}: {v}" for k, v in _facts.items()) or "Memory is empty."
            if action == "delete":
                existed = _facts.pop(inp["key"], None)
                _save_store()
                return "Forgotten." if existed else "Nothing to forget."

    elif name == "manage_tasks":
        action = inp["action"]
        with _lock:
            if action == "add":
                tid = _next_ids["task"]
                _next_ids["task"] += 1
                _tasks.append({"id": tid, "text": inp["text"], "done": False})
                _save_store()
                return f"Added task #{tid}."
            if action == "list":
                if not _tasks:
                    return "No tasks."
                return "\n".join(
                    f"{'[x]' if t['done'] else '[ ]'} #{t['id']} {t['text']}" for t in _tasks
                )
            if action == "complete":
                for t in _tasks:
                    if t["id"] == int(inp["id"]):
                        t["done"] = True
                        _save_store()
                        return "Done."
                return "No such task."
            if action == "remove":
                before = len(_tasks)
                _tasks[:] = [t for t in _tasks if t["id"] != int(inp["id"])]
                if len(_tasks) < before:
                    _save_store()
                    return "Removed."
                return "No such task."

    elif name == "manage_notes":
        action = inp["action"]
        with _lock:
            if action == "add":
                nid = _next_ids["note"]
                _next_ids["note"] += 1
                _notes.append({
                    "id": nid,
                    "title": inp.get("title", "Untitled"),
                    "content": inp.get("content", ""),
                    "created": time.time(),
                })
                _save_store()
                return f"Note #{nid} saved."
            if action == "list":
                if not _notes:
                    return "No notes."
                return "\n".join(f"#{n['id']} {n['title']}" for n in _notes)
            if action == "get":
                nid = int(inp.get("id", 0))
                found = [n for n in _notes if n["id"] == nid]
                if not found:
                    return f"No note #{nid}."
                return f"# {found[0]['title']}\n\n{found[0]['content']}"
            if action == "search":
                q = inp.get("query", "").lower()
                hits = [n for n in _notes if q in n["title"].lower() or q in n["content"].lower()]
                return "\n".join(f"#{n['id']} {n['title']}" for n in hits) or "No matches."
            if action == "delete":
                nid = int(inp.get("id", 0))
                before = len(_notes)
                _notes[:] = [n for n in _notes if n["id"] != nid]
                if len(_notes) < before:
                    _save_store()
                    return "Deleted."
                return f"No note #{nid}."

    elif name == "get_weather":
        from urllib import request as _req
        from urllib.error import URLError
        location = inp.get("location", "auto")
        units = inp.get("units", "metric")
        url = f"https://wttr.in/{_req.quote(location)}?format=j1"
        try:
            req = _req.Request(url, headers={"User-Agent": "JARVIS-Web/2.0"})
            with _req.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read())
            cur = data["current_condition"][0]
            area = data["nearest_area"][0]
            city = area["areaName"][0]["value"]
            country = area["country"][0]["value"]
            desc = cur["weatherDesc"][0]["value"]
            if units == "metric":
                return (
                    f"{city}, {country}: {desc}, {cur['temp_C']}°C "
                    f"(feels {cur['FeelsLikeC']}°C), humidity {cur['humidity']}%, "
                    f"wind {cur['windspeedKmph']} km/h"
                )
            return (
                f"{city}, {country}: {desc}, {cur['temp_F']}°F "
                f"(feels {cur['FeelsLikeF']}°F), humidity {cur['humidity']}%, "
                f"wind {cur['windspeedMiles']} mph"
            )
        except (URLError, KeyError, json.JSONDecodeError) as e:
            return f"Could not fetch weather: {e}"

    elif name == "fetch_url":
        from urllib import request as _req
        from urllib.error import URLError
        import re
        url = inp["url"]
        max_chars = int(inp.get("max_chars", 5000))
        try:
            req = _req.Request(url, headers={"User-Agent": "Mozilla/5.0 (JARVIS-Web/2.0)"})
            with _req.urlopen(req, timeout=15) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except (URLError, OSError) as e:
            return f"Failed to fetch {url}: {e}"
        raw = re.sub(r"<script[^>]*>[\s\S]*?</script>", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"<style[^>]*>[\s\S]*?</style>", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"<[^>]+>", " ", raw)
        raw = re.sub(r"\s{2,}", " ", raw).strip()
        return raw[:max_chars] + ("…" if len(raw) > max_chars else "")

    return f"Unknown tool: {name}"


# ── Chat endpoint ─────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str


def _trim_messages() -> None:
    """Drop oldest turns once history exceeds the cap, cutting only at a clean
    user-text boundary so a tool_use block is never separated from its
    matching tool_result (which the API requires to stay paired)."""
    if len(_messages) <= MAX_HISTORY_MESSAGES:
        return
    idx = len(_messages) - MAX_HISTORY_MESSAGES
    while idx < len(_messages):
        m = _messages[idx]
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            _messages[:] = _messages[idx:]
            return
        idx += 1
    # No safe boundary found this round; leave history as-is and retry later.


async def _stream_response(user_message: str) -> AsyncGenerator[str, None]:
    with _lock:
        _trim_messages()
    _messages.append({"role": "user", "content": user_message})

    client = _client()
    # Separate server tools from local tools
    local_tools = [t for t in _TOOLS if isinstance(t, dict) and t.get("name") != "web_search" and "type" not in t]
    server_tools = [t for t in _TOOLS if isinstance(t, dict) and t.get("type") == "web_search_20260209"]
    api_tools = local_tools + server_tools

    while True:
        with client.messages.stream(
            model=os.environ.get("JARVIS_MODEL", "claude-opus-4-8"),
            max_tokens=int(os.environ.get("JARVIS_MAX_TOKENS", "4096")),
            system=_system_prompt(),
            messages=_messages,
            tools=api_tools,
        ) as stream:
            full_text = ""
            content_blocks = []
            stop_reason = None

            for event in stream:
                etype = event.type
                if etype == "content_block_start":
                    block = event.content_block
                    content_blocks.append(block)
                    if block.type == "server_tool_use":
                        query = getattr(block, "input", {}).get("query", "")
                        yield f"data: {json.dumps({'type': 'search', 'query': query})}\n\n"
                    elif block.type == "tool_use":
                        yield f"data: {json.dumps({'type': 'tool', 'name': block.name})}\n\n"
                elif etype == "content_block_delta":
                    delta = event.delta
                    if delta.type == "text_delta":
                        full_text += delta.text
                        yield f"data: {json.dumps({'type': 'text', 'content': delta.text})}\n\n"
                elif etype == "message_stop":
                    msg = stream.get_final_message()
                    stop_reason = msg.stop_reason
                    # Store plain dicts (not SDK objects) so history round-trips
                    # cleanly through the JSON persistence layer.
                    content = [b.model_dump() for b in msg.content]
                    _messages.append({"role": "assistant", "content": content})

            if stop_reason == "tool_use":
                tool_results = []
                for block in _messages[-1]["content"]:
                    if block.get("type") == "tool_use":
                        result = _run_tool(block["name"], block.get("input") if isinstance(block.get("input"), dict) else {})
                        yield f"data: {json.dumps({'type': 'tool_result', 'name': block['name'], 'result': result[:200]})}\n\n"
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block["id"],
                            "content": result,
                        })
                _messages.append({"role": "user", "content": tool_results})
                continue  # loop back to get final response

            if stop_reason == "pause_turn":
                continue

            break

    with _lock:
        _trim_messages()
        _save_store()

    yield f"data: {json.dumps({'type': 'done'})}\n\n"


@app.post("/api/chat")
async def chat(req: ChatRequest):
    return StreamingResponse(
        _stream_response(req.message),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Memory API ────────────────────────────────────────────────────────────────

@app.get("/api/memory")
def get_memory():
    return {
        "facts": [{"key": k, "value": v} for k, v in _facts.items()],
        "tasks": _tasks,
        "notes": [{"id": n["id"], "title": n["title"]} for n in _notes],
    }


@app.delete("/api/memory/{key}")
def delete_fact(key: str):
    with _lock:
        _facts.pop(key, None)
        _save_store()
    return {"ok": True}


@app.post("/api/reset")
def reset_conversation():
    with _lock:
        _messages.clear()
        _save_store()
    return {"ok": True}


# ── Frontend ──────────────────────────────────────────────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1, viewport-fit=cover">
<title>JARVIS</title>

<!-- PWA / Add to Home Screen (iOS Safari + standard) -->
<link rel="manifest" href="/static/manifest.json">
<meta name="theme-color" content="#050a0a">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="JARVIS">
<link rel="icon" href="/static/icon-192.png" sizes="192x192" type="image/png">
<link rel="icon" href="/static/icon-512.png" sizes="512x512" type="image/png">
<link rel="apple-touch-icon" href="/static/icon-180.png">
<style>
  :root {
    --primary: #00ffff;
    --primary-dim: rgba(0,255,255,0.15);
    --primary-glow: 0 0 8px rgba(0,255,255,0.5);
    --bg: #050a0a;
    --surface: #0a1515;
    --text: #c0f0f0;
    --text-dim: rgba(192,240,240,0.4);
    --danger: #ff4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { height: 100%; background: var(--bg); color: var(--text); font-family: 'Courier New', monospace; overflow: hidden; }

  /* scanline overlay */
  body::before {
    content: ''; position: fixed; inset: 0; z-index: 9999; pointer-events: none;
    background: repeating-linear-gradient(0deg, transparent, transparent 2px, rgba(0,0,0,0.03) 2px, rgba(0,0,0,0.03) 4px);
  }

  .app {
    display: flex; flex-direction: column; height: 100vh; height: 100dvh; max-width: 700px; margin: 0 auto;
    padding-left: env(safe-area-inset-left); padding-right: env(safe-area-inset-right);
  }

  /* Header — padded for the iPhone status bar / notch when installed standalone */
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: calc(10px + env(safe-area-inset-top)) 16px 10px;
    border-bottom: 1px solid rgba(0,255,255,0.2);
    background: rgba(0,20,20,0.9); backdrop-filter: blur(8px);
    position: sticky; top: 0; z-index: 10;
  }
  .logo { font-size: 14px; font-weight: bold; letter-spacing: 6px; color: var(--primary); text-shadow: var(--primary-glow); }
  .logo span { font-size: 9px; display: block; letter-spacing: 3px; color: var(--text-dim); margin-top: 1px; }
  .header-btns { display: flex; gap: 8px; }
  .icon-btn {
    background: none; border: 1px solid rgba(0,255,255,0.25); color: var(--text-dim);
    padding: 6px 10px; cursor: pointer; font-size: 14px; border-radius: 2px;
    transition: all 0.2s;
  }
  .icon-btn:hover, .icon-btn.active { border-color: var(--primary); color: var(--primary); box-shadow: var(--primary-glow); }

  /* Messages */
  .messages { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 14px; }
  .messages::-webkit-scrollbar { width: 4px; }
  .messages::-webkit-scrollbar-thumb { background: rgba(0,255,255,0.2); }

  .msg { max-width: 88%; animation: fadeIn 0.2s ease; }
  .msg.user { align-self: flex-end; }
  .msg.assistant { align-self: flex-start; }

  .msg-label { font-size: 9px; letter-spacing: 3px; color: var(--text-dim); margin-bottom: 4px; }
  .msg.user .msg-label { text-align: right; }

  .msg-bubble {
    padding: 10px 14px; font-size: 13px; line-height: 1.6; border-radius: 2px;
    white-space: pre-wrap; word-break: break-word;
  }
  .msg.user .msg-bubble {
    background: rgba(0,255,255,0.08); border: 1px solid rgba(0,255,255,0.25);
    border-right: 3px solid var(--primary);
  }
  .msg.assistant .msg-bubble {
    background: rgba(0,255,255,0.04); border: 1px solid rgba(0,255,255,0.12);
    border-left: 3px solid var(--primary);
  }

  .cursor { display: inline-block; width: 8px; height: 13px; background: var(--primary); margin-left: 2px; animation: blink 1s step-end infinite; vertical-align: text-bottom; }
  @keyframes blink { 50% { opacity: 0; } }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } }

  /* Tool status */
  .tool-status {
    font-size: 10px; letter-spacing: 2px; color: var(--text-dim);
    padding: 4px 0; display: flex; align-items: center; gap-6px;
  }
  .tool-status::before { content: '⚙'; margin-right: 6px; color: var(--primary); }

  /* Input — padded for the iPhone home indicator when installed standalone */
  .input-area {
    padding: 12px 16px calc(12px + env(safe-area-inset-bottom));
    border-top: 1px solid rgba(0,255,255,0.2);
    background: rgba(0,20,20,0.95); display: flex; gap: 8px; align-items: flex-end;
  }
  textarea {
    flex: 1; background: rgba(0,255,255,0.05); border: 1px solid rgba(0,255,255,0.2);
    color: var(--text); padding: 10px 12px; font-family: inherit; font-size: 13px;
    resize: none; outline: none; border-radius: 2px; line-height: 1.5; max-height: 120px;
    transition: border-color 0.2s;
  }
  textarea:focus { border-color: var(--primary); box-shadow: var(--primary-glow); }
  textarea::placeholder { color: var(--text-dim); }
  textarea:disabled { opacity: 0.5; }

  .send-btn {
    background: var(--primary-dim); border: 1px solid var(--primary); color: var(--primary);
    padding: 10px 16px; cursor: pointer; font-size: 16px; border-radius: 2px;
    transition: all 0.2s; flex-shrink: 0; align-self: flex-end;
    height: 42px; display: flex; align-items: center;
  }
  .send-btn:hover:not(:disabled) { background: rgba(0,255,255,0.25); box-shadow: var(--primary-glow); }
  .send-btn:disabled { opacity: 0.4; cursor: not-allowed; }

  .mic-btn {
    background: none; border: 1px solid rgba(0,255,255,0.25); color: var(--text-dim);
    padding: 0 12px; cursor: pointer; font-size: 18px; border-radius: 2px;
    transition: all 0.2s; flex-shrink: 0; height: 42px; display: flex; align-items: center;
  }
  .mic-btn.listening { border-color: var(--danger); color: var(--danger); animation: pulse 1s infinite; }
  @keyframes pulse { 50% { box-shadow: 0 0 10px rgba(255,68,68,0.5); } }

  /* Memory panel */
  .memory-panel {
    position: fixed; top: 0; right: -320px; width: 300px; height: 100vh;
    background: rgba(5,15,15,0.97); border-left: 1px solid rgba(0,255,255,0.2);
    transition: right 0.3s ease; z-index: 100; display: flex; flex-direction: column;
    overflow-y: auto; padding: 16px;
  }
  .memory-panel.open { right: 0; }
  .memory-panel h3 { font-size: 10px; letter-spacing: 4px; color: var(--primary); margin-bottom: 12px; }
  .memory-section { margin-bottom: 16px; }
  .memory-section h4 { font-size: 9px; letter-spacing: 3px; color: var(--text-dim); margin-bottom: 6px; border-bottom: 1px solid rgba(0,255,255,0.1); padding-bottom: 4px; }
  .fact-item { font-size: 11px; padding: 5px 0; border-bottom: 1px solid rgba(0,255,255,0.06); display: flex; justify-content: space-between; gap: 8px; }
  .fact-key { color: var(--primary); flex-shrink: 0; }
  .fact-val { color: var(--text); flex: 1; word-break: break-all; }
  .fact-del { color: var(--danger); cursor: pointer; opacity: 0; transition: opacity 0.2s; flex-shrink: 0; background: none; border: none; font-size: 12px; }
  .fact-item:hover .fact-del { opacity: 1; }
  .task-item { font-size: 11px; padding: 4px 0; color: var(--text); }
  .task-done { text-decoration: line-through; color: var(--text-dim); }
  .empty-msg { font-size: 10px; color: var(--text-dim); letter-spacing: 2px; text-align: center; padding: 8px 0; }
  .panel-close { position: absolute; top: 12px; right: 12px; background: none; border: none; color: var(--text-dim); cursor: pointer; font-size: 18px; }
  .panel-close:hover { color: var(--primary); }

  /* One-time toast (e.g. dictation tip, install prompt) */
  .voice-tip {
    position: fixed; bottom: 80px; left: 50%; transform: translateX(-50%);
    max-width: 90%; text-align: center;
    background: rgba(0,20,20,0.97); border: 1px solid var(--primary);
    color: var(--text); padding: 8px 16px; font-size: 11px; letter-spacing: 0.5px;
    opacity: 0; transition: opacity 0.3s; border-radius: 2px; z-index: 50;
  }
  .voice-tip.show { opacity: 1; }

  /* Bracket corners */
  .bracket { position: relative; }
  .bracket::before, .bracket::after,
  .bracket > .br::before, .bracket > .br::after {
    content: ''; position: absolute; width: 12px; height: 12px;
    border-color: var(--primary); border-style: solid;
  }
  .bracket::before { top: 0; left: 0; border-width: 1px 0 0 1px; }
  .bracket::after  { top: 0; right: 0; border-width: 1px 1px 0 0; }
  .bracket > .br::before { bottom: 0; left: 0; border-width: 0 0 1px 1px; }
  .bracket > .br::after  { bottom: 0; right: 0; border-width: 0 1px 1px 0; }

  /* Welcome */
  .welcome { text-align: center; padding: 40px 20px; color: var(--text-dim); }
  .welcome .big { font-size: 32px; font-weight: bold; letter-spacing: 8px; color: var(--primary); text-shadow: var(--primary-glow); margin-bottom: 8px; }
  .welcome .sub { font-size: 10px; letter-spacing: 3px; margin-bottom: 24px; }
  .welcome .hint { font-size: 11px; line-height: 1.8; }
  .welcome .hint kbd { background: rgba(0,255,255,0.1); border: 1px solid rgba(0,255,255,0.25); padding: 1px 6px; border-radius: 2px; font-size: 10px; }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="logo">JARVIS <span>JUST A RATHER VERY INTELLIGENT SYSTEM</span></div>
    <div class="header-btns">
      <button class="icon-btn" id="ttsBtn" title="Toggle voice output">🔊</button>
      <button class="icon-btn" id="memBtn" title="Memory panel">🧠</button>
      <button class="icon-btn" id="resetBtn" title="New conversation">↺</button>
    </div>
  </header>

  <div class="messages" id="messages">
    <div class="welcome">
      <div class="big">J·A·R·V·I·S</div>
      <div class="sub">ONLINE — READY FOR YOUR COMMAND</div>
      <div class="hint" id="welcomeHint">
        Type a message or tap 🎤 to speak<br>
        Try: <kbd>What's the weather?</kbd> &nbsp; <kbd>Set a reminder</kbd> &nbsp; <kbd>Remember my name is ___</kbd>
      </div>
    </div>
  </div>

  <div class="input-area">
    <button class="mic-btn" id="micBtn" title="Voice input">🎤</button>
    <textarea id="input" placeholder="Ask JARVIS anything…" rows="1"></textarea>
    <button class="send-btn" id="sendBtn">▶</button>
  </div>
</div>

<!-- Memory panel -->
<div class="memory-panel" id="memPanel">
  <button class="panel-close" id="panelClose">✕</button>
  <h3>JARVIS MEMORY</h3>
  <div class="memory-section">
    <h4>STORED FACTS</h4>
    <div id="factsList"><p class="empty-msg">NO FACTS STORED</p></div>
  </div>
  <div class="memory-section">
    <h4>TASKS</h4>
    <div id="tasksList"><p class="empty-msg">NO TASKS</p></div>
  </div>
  <div class="memory-section">
    <h4>NOTES</h4>
    <div id="notesList"><p class="empty-msg">NO NOTES</p></div>
  </div>
</div>

<div class="voice-tip" id="voiceTip"></div>

<script>
const $ = id => document.getElementById(id);
const msgs = $('messages');
const input = $('input');
const sendBtn = $('sendBtn');
const micBtn = $('micBtn');
const ttsBtn = $('ttsBtn');
const memBtn = $('memBtn');
const memPanel = $('memPanel');

let ttsEnabled = false;
let isStreaming = false;
let recognition = null;
let isListening = false;

// ── Auto-resize textarea ──────────────────────────────────────────────────
input.addEventListener('input', () => {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 120) + 'px';
});

// ── Send on Enter (not Shift+Enter) ──────────────────────────────────────
input.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
});
sendBtn.addEventListener('click', sendMessage);

// ── TTS toggle ────────────────────────────────────────────────────────────
ttsBtn.addEventListener('click', () => {
  ttsEnabled = !ttsEnabled;
  ttsBtn.classList.toggle('active', ttsEnabled);
  ttsBtn.title = ttsEnabled ? 'Voice ON' : 'Voice OFF';
});

// ── Memory panel ──────────────────────────────────────────────────────────
memBtn.addEventListener('click', () => { memPanel.classList.toggle('open'); loadMemory(); });
$('panelClose').addEventListener('click', () => memPanel.classList.remove('open'));

// ── Reset ─────────────────────────────────────────────────────────────────
$('resetBtn').addEventListener('click', async () => {
  await fetch('/api/reset', { method: 'POST' });
  msgs.innerHTML = `<div class="welcome">
    <div class="big">J·A·R·V·I·S</div>
    <div class="sub">CONVERSATION CLEARED — READY</div>
  </div>`;
});

// ── One-time toast helper (used for the dictation + install tips below) ────
function showTipOnce(key, text, delayMs, durationMs = 6000) {
  if (localStorage.getItem(key)) return;
  localStorage.setItem(key, '1');
  const tip = $('voiceTip');
  setTimeout(() => {
    tip.textContent = text;
    tip.classList.add('show');
    setTimeout(() => tip.classList.remove('show'), durationMs);
  }, delayMs);
}
function showVoiceTipOnce(text) {
  showTipOnce('jarvis_voice_tip_seen', text, 7000);
}

// ── Add to Home Screen nudge (Safari tab, not yet installed) ───────────────
const isStandalone = window.navigator.standalone === true
  || window.matchMedia('(display-mode: standalone)').matches;
const isIOS = /iP(hone|ad|od)/.test(navigator.userAgent);
if (isIOS && !isStandalone) {
  showTipOnce(
    'jarvis_a2hs_tip_seen',
    'Tip: tap Share → Add to Home Screen to install JARVIS as an app on your iPhone.',
    900,
  );
}

// ── Voice input (Web Speech API) ───────────────────────────────────────────
// iOS Safari (the primary target here) does not implement SpeechRecognition,
// so the custom mic button is unavailable there. iOS still has a real,
// on-device dictation mic built into the keyboard itself — point users at
// that instead of leaving them with a silently vanished button.
function setupVoice() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) {
    micBtn.style.display = 'none';
    const hint = $('welcomeHint');
    if (hint) {
      hint.innerHTML = `Type a message, or tap the 🎤 on your keyboard to dictate<br>
        Try: <kbd>What's the weather?</kbd> &nbsp; <kbd>Set a reminder</kbd> &nbsp; <kbd>Remember my name is ___</kbd>`;
    }
    input.placeholder = 'Ask JARVIS, or tap 🎤 on your keyboard to dictate…';
    showVoiceTipOnce('Tip: tap the 🎤 on your keyboard to dictate — JARVIS listens for text either way.');
    return;
  }
  recognition = new SR();
  recognition.lang = 'en-US';
  recognition.continuous = false;
  recognition.interimResults = false;
  recognition.onresult = e => {
    const t = e.results[0][0].transcript;
    input.value = t;
    input.style.height = 'auto';
    sendMessage();
  };
  recognition.onend = () => { isListening = false; micBtn.classList.remove('listening'); };
  recognition.onerror = () => { isListening = false; micBtn.classList.remove('listening'); };
}
setupVoice();

micBtn.addEventListener('click', () => {
  if (!recognition) return;
  if (isListening) { recognition.stop(); return; }
  isListening = true;
  micBtn.classList.add('listening');
  recognition.start();
});

// ── TTS via Web Speech Synthesis ──────────────────────────────────────────
function speak(text) {
  if (!ttsEnabled || !window.speechSynthesis) return;
  const clean = text.replace(/\*\*/g,'').replace(/\*/g,'').replace(/#{1,6} /g,'').replace(/`[^`]+`/g,'').trim();
  if (!clean) return;
  const utt = new SpeechSynthesisUtterance(clean);
  // Prefer a British male voice (JARVIS-like)
  const voices = speechSynthesis.getVoices();
  const pref = [
    v => /ryan.*natural.*uk|microsoft ryan online/i.test(v.name),
    v => /george.*natural.*uk|microsoft george online/i.test(v.name),
    v => /google uk english male/i.test(v.name),
    v => /daniel/i.test(v.name) && v.lang.startsWith('en-GB'),
    v => v.lang === 'en-GB',
    v => v.lang.startsWith('en') && !/female/i.test(v.name),
  ];
  for (const test of pref) {
    const v = voices.find(test);
    if (v) { utt.voice = v; break; }
  }
  utt.lang = 'en-GB'; utt.rate = 0.92; utt.pitch = 0.88;
  speechSynthesis.speak(utt);
}
// Load voices asynchronously
if (window.speechSynthesis) {
  speechSynthesis.getVoices();
  speechSynthesis.onvoiceschanged = () => speechSynthesis.getVoices();
}

// ── Append message bubble ─────────────────────────────────────────────────
function appendMsg(role, text, streaming = false) {
  const wrap = document.createElement('div');
  wrap.className = `msg ${role}`;
  const label = document.createElement('div');
  label.className = 'msg-label';
  label.textContent = role === 'user' ? 'YOU //' : 'J.A.R.V.I.S //';
  const bubble = document.createElement('div');
  bubble.className = 'msg-bubble';
  if (streaming) {
    const cursor = document.createElement('span');
    cursor.className = 'cursor';
    bubble.appendChild(cursor);
    bubble._cursor = cursor;
  } else {
    bubble.textContent = text;
  }
  wrap.appendChild(label);
  wrap.appendChild(bubble);
  msgs.appendChild(wrap);
  msgs.scrollTop = msgs.scrollHeight;
  return bubble;
}

function appendTool(text) {
  const el = document.createElement('div');
  el.className = 'tool-status';
  el.textContent = text;
  msgs.appendChild(el);
  msgs.scrollTop = msgs.scrollHeight;
  return el;
}

// ── Send message ──────────────────────────────────────────────────────────
async function sendMessage() {
  const text = input.value.trim();
  if (!text || isStreaming) return;
  input.value = ''; input.style.height = 'auto';

  // Remove welcome screen on first message
  const welcome = msgs.querySelector('.welcome');
  if (welcome) welcome.remove();

  appendMsg('user', text);
  isStreaming = true;
  sendBtn.disabled = true;
  input.disabled = true;

  const bubble = appendMsg('assistant', '', true);
  let fullText = '';
  let toolEl = null;

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text }),
    });

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop() || '';
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const evt = JSON.parse(line.slice(6));
        if (evt.type === 'text') {
          fullText += evt.content;
          if (bubble._cursor) {
            bubble._cursor.insertAdjacentText('beforebegin', evt.content);
          }
          if (toolEl) { toolEl.remove(); toolEl = null; }
          msgs.scrollTop = msgs.scrollHeight;
        } else if (evt.type === 'tool') {
          toolEl = appendTool(evt.name.replace(/_/g,' ').toUpperCase());
        } else if (evt.type === 'search') {
          toolEl = appendTool(`WEB SEARCH: ${evt.query}`);
        } else if (evt.type === 'tool_result') {
          if (toolEl) { toolEl.remove(); toolEl = null; }
        } else if (evt.type === 'done') {
          if (bubble._cursor) bubble._cursor.remove();
          speak(fullText);
          loadMemory();
        }
      }
    }
  } catch (err) {
    if (bubble._cursor) bubble._cursor.remove();
    bubble.textContent = '⚠ Connection error. Please try again.';
  }

  isStreaming = false;
  sendBtn.disabled = false;
  input.disabled = false;
  input.focus();
}

// ── Memory panel ──────────────────────────────────────────────────────────
async function loadMemory() {
  try {
    const data = await (await fetch('/api/memory')).json();

    const fl = $('factsList');
    if (data.facts.length === 0) {
      fl.innerHTML = '<p class="empty-msg">NO FACTS STORED</p>';
    } else {
      fl.innerHTML = data.facts.map(f => `
        <div class="fact-item">
          <span class="fact-key">${esc(f.key)}</span>
          <span class="fact-val">${esc(f.value)}</span>
          <button class="fact-del" onclick="deleteFact('${esc(f.key)}')">✕</button>
        </div>`).join('');
    }

    const tl = $('tasksList');
    const open = data.tasks.filter(t => !t.done);
    tl.innerHTML = open.length === 0
      ? '<p class="empty-msg">NO TASKS</p>'
      : open.map(t => `<div class="task-item">#${t.id} ${esc(t.text)}</div>`).join('');

    const nl = $('notesList');
    nl.innerHTML = data.notes.length === 0
      ? '<p class="empty-msg">NO NOTES</p>'
      : data.notes.map(n => `<div class="task-item">#${n.id} ${esc(n.title)}</div>`).join('');
  } catch {}
}

async function deleteFact(key) {
  await fetch(`/api/memory/${encodeURIComponent(key)}`, { method: 'DELETE' });
  loadMemory();
}

function esc(s) { return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

loadMemory();
</script>
</body>
</html>"""


@app.get("/")
def index():
    return HTMLResponse(HTML)


@app.get("/favicon.ico")
def favicon():
    return FileResponse(STATIC_DIR / "favicon.png")
