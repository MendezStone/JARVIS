# JARVIS Web App

A single-file FastAPI server that puts JARVIS in your pocket — deploy it once,
then add it to your iPhone's home screen and it behaves like a real app:
own icon, no Safari chrome, status bar themed to match the HUD.

## Deploy (free, via Render)

1. Push this repo to GitHub (already done if you're reading this from a clone).
2. On [render.com](https://render.com), **New → Blueprint**, point it at this
   repo. It picks up `render.yaml` automatically.
3. Set the `ANTHROPIC_API_KEY` environment variable (Render will prompt for
   it since it's marked `sync: false`).
4. Deploy. Render gives you a URL like `https://jarvis-xxxx.onrender.com`.

## Install on iPhone (tested target: iPhone 16e, iOS 18+)

1. Open the Render URL in **Safari** (must be Safari, not Chrome — only
   Safari can install home-screen apps on iOS).
2. Tap **Share** → **Add to Home Screen**.
3. Launch JARVIS from the home screen icon. It opens full-screen, themed
   dark/cyan to match the status bar, with safe-area padding so nothing sits
   under the notch or the home indicator.

The app also shows a one-time in-app tip nudging you to do this if you open
it in a regular Safari tab first.

## Voice

- **Output**: tap the 🔊 button to enable spoken replies (Safari's built-in
  `speechSynthesis`, no server round-trip).
- **Input**: iOS Safari does not implement the `SpeechRecognition` Web API,
  so there's no custom mic button on iPhone. Use the **microphone key built
  into the iOS keyboard** instead — tap it, dictate, and the transcript lands
  in the input box like any other text. JARVIS shows a one-time tip about
  this on first load.

## Persistence

Facts, tasks, notes, and recent conversation history are written to a local
JSON file (`web_app/data/jarvis_store.json` by default, override with
`JARVIS_DATA_DIR`) so a restart doesn't wipe what JARVIS knows about you.

Caveat: Render's **free** web service plan uses ephemeral disk — it survives
the service spinning down from inactivity, but a fresh deploy (a new push,
or Render recycling the instance) starts with a clean disk. If you want
memory that survives every deploy, attach a
[Render Disk](https://render.com/docs/disks) (small paid add-on) mounted at
the path you set `JARVIS_DATA_DIR` to.

Conversation history is capped at the last 60 messages per session so token
usage and cost don't grow unbounded the longer you use it.

## Local development

```bash
cd web_app
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
uvicorn app:app --reload
```

Open `http://localhost:8000`.
