# Jarvis Phone-Command Server

A small Flask server that accepts commands from a phone client, answers them
with Gemini, remembers the last few exchanges, and (optionally) speaks the
reply through ElevenLabs.

## Setup (Linux terminal)

```bash
cd jarvis_system
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Set your API keys as environment variables (add these to `~/.bashrc` to make
them permanent):

```bash
export JARVIS_API_KEY="your-gemini-api-key"           # required
export JARVIS_ELEVENLABS_KEY="your-elevenlabs-key"    # optional (voice)
export JARVIS_MODEL="gemini-2.5-flash"                # optional (default shown)
export JARVIS_VOICE_ID="av1BMOR1GPgThz9p4fLo"         # optional (default shown)
```

## Run

```bash
python3 jarvis_server.py
```

The server listens on `http://0.0.0.0:5000`.

## Test it

```bash
curl -s http://localhost:5000/api/health

curl -s -X POST http://localhost:5000/api/command \
  -H "Content-Type: application/json" \
  -d '{"command": "Hello Jarvis"}'
```

With `JARVIS_ELEVENLABS_KEY` set, the command endpoint streams back MP3 audio
(`audio/mpeg`); otherwise it returns JSON: `{"response": "..."}`. Say
"clear memory" to purge the conversation history stored in
`~/jarvis_system/memory.json`.
