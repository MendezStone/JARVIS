#!/usr/bin/env python3
"""Jarvis phone-command server.

Flask server that accepts commands from a phone client, answers them via
the Gemini API (OpenAI-compatible endpoint), keeps a short rolling memory
on disk, and optionally speaks replies through ElevenLabs TTS.

Environment variables:
    JARVIS_API_KEY          Gemini API key (required for LLM replies)
    JARVIS_ELEVENLABS_KEY   ElevenLabs API key (optional, enables voice)
    JARVIS_MODEL            Gemini model id (default: gemini-2.5-flash)
    JARVIS_VOICE_ID         ElevenLabs voice id (default: built-in voice)
"""
import os
import json
import requests
from flask import Flask, request, jsonify
from jarvis_voice import stream_jarvis_voice

# --- CONFIGURATION ---
JARVIS_DIR = os.path.join(os.path.expanduser("~"), "jarvis_system")
MEMORY_PATH = os.path.join(JARVIS_DIR, "memory.json")
# Use Environment Variables for security
ELEVENLABS_API_KEY = os.environ.get("JARVIS_ELEVENLABS_KEY")
VOICE_ID = os.environ.get("JARVIS_VOICE_ID", "av1BMOR1GPgThz9p4fLo")
# gemini-1.5-flash was retired by Google in 2025 — default to a live model
MODEL = os.environ.get("JARVIS_MODEL", "gemini-2.5-flash")

os.makedirs(JARVIS_DIR, exist_ok=True)
app = Flask(__name__)


# --- MEMORY ---
def load_memory():
    if os.path.exists(MEMORY_PATH):
        try:
            with open(MEMORY_PATH, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"Memory Alert: could not read {MEMORY_PATH}: {e}")
    return {"history": []}


def save_memory(data):
    with open(MEMORY_PATH, 'w') as f:
        json.dump(data, f, indent=4)


# --- ENGINE ---
def call_llm_api(command, history):
    api_key = os.environ.get("JARVIS_API_KEY")
    if not api_key:
        print("Engine Alert: JARVIS_API_KEY is not set.")
        return None

    # Gemini's OpenAI-compatible endpoint lives under /openai/
    url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    # Minimalist history to reduce latency
    messages = [{"role": "system", "content": "You are Jarvis, a helpful AI."}]
    for session in history[-4:]:
        messages.append({"role": "user", "content": session["user"]})
        messages.append({"role": "assistant", "content": session["jarvis"]})
    messages.append({"role": "user", "content": command})

    try:
        # Timeouts are critical: (connection_timeout, read_timeout)
        response = requests.post(
            url,
            json={"model": MODEL, "messages": messages, "temperature": 0.7},
            headers=headers,
            timeout=(3, 25),
        )
        response.raise_for_status()
        return response.json()['choices'][0]['message']['content'].strip()
    except (requests.RequestException, KeyError, IndexError, ValueError) as e:
        print(f"Engine Alert: {e}")
        return None


def execute_brain(command):
    mem = load_memory()
    history = mem.get("history", [])

    if "clear memory" in command.lower():
        save_memory({"history": []})
        return "Memory purged."

    api_reply = call_llm_api(command, history)
    reply = api_reply or "I'm experiencing a temporary network delay."

    if api_reply:
        history.append({"user": command, "jarvis": reply})
        save_memory({"history": history[-10:]})  # Keep memory lean
    return reply


# --- SERVER ---
@app.route("/api/command", methods=["POST"])
def handle_phone_command():
    data = request.get_json(silent=True)
    if not data or "command" not in data:
        return jsonify({"error": "Bad Request: expected JSON with a 'command' field"}), 400

    reply = execute_brain(data["command"])

    # If audio fails, we still return the text response
    if ELEVENLABS_API_KEY:
        try:
            audio = stream_jarvis_voice(reply, ELEVENLABS_API_KEY, VOICE_ID)
            if audio is not None:
                return audio
        except Exception as e:
            print(f"Voice Alert: {e}")

    return jsonify({"response": reply})


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "online"})


if __name__ == '__main__':
    print("[Server] Jarvis is now stabilized.")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
