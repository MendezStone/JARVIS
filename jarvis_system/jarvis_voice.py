"""ElevenLabs text-to-speech streaming for Jarvis.

Provides stream_jarvis_voice(), which converts a text reply into a
streamed MP3 Flask response. Returns None on any failure so the caller
can fall back to a plain JSON text response.
"""
import requests
from flask import Response


def stream_jarvis_voice(text, api_key, voice_id):
    """Stream ElevenLabs TTS audio for `text` as a Flask Response.

    Returns a Response with mimetype audio/mpeg, or None if the request
    fails (bad key, quota exhausted, network error, empty text).
    """
    if not text or not api_key or not voice_id:
        return None

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream"
    headers = {
        "xi-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    payload = {
        "text": text,
        "model_id": "eleven_turbo_v2_5",
        "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
    }

    try:
        # (connection_timeout, read_timeout) — don't hang the phone client
        upstream = requests.post(url, json=payload, headers=headers,
                                 stream=True, timeout=(3, 30))
        upstream.raise_for_status()
    except requests.RequestException as e:
        print(f"Voice Alert: ElevenLabs request failed: {e}")
        return None

    return Response(
        upstream.iter_content(chunk_size=4096),
        mimetype="audio/mpeg",
        direct_passthrough=True,
    )
