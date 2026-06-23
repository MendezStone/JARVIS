# JARVIS

**Just A Rather Very Intelligent System** — a Claude-powered agentic assistant
that lives in your terminal. It plans, calls real tools on your machine,
remembers you across sessions, and streams its reasoning as it works.

This is a modern, self-contained take on the JARVIS idea: instead of an LLM that
only talks, this one *acts* — running Python, editing files, searching the web,
and keeping a to-do list — through Claude's tool use.

```
╭──────────────────────────────────────╮
│  J A R V I S                          │
│  Just A Rather Very Intelligent System│
│                                       │
│  model claude-opus-4-8   v1.0.0       │
│  Type your request, or /help.         │
╰──────────────────────────────────────╯

you › what's 17! and remember my name is Tony

💭 The user wants a factorial and to store a fact…
⬢ JARVIS
  ⚙ run_python {"code": "import math; print(math.factorial(17))"}
  ⚙ manage_memory {"action": "set", "key": "name", "value": "Tony"}
17! is 355,687,428,096,000. Got it, Tony — I'll remember that.
```

## What it can do

JARVIS has real tools and prefers using them over guessing:

| Tool | Purpose |
|------|---------|
| `run_python` | Any calculation, data wrangling, or conversion |
| `read_file` / `write_file` / `edit_file` / `list_directory` | Work with files |
| `run_shell` | System actions — git, processes, package managers (asks first) |
| `web_search` | Current information beyond the model's training |
| `manage_memory` | Persist facts about you across sessions |
| `manage_tasks` | A durable to-do list |

It also streams **summarized reasoning** so you can see how it's approaching a
problem, and it asks for confirmation before anything destructive (shell
commands, file writes) unless you turn that off.

## Setup

```bash
pip install -r jarvis/requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...      # see jarvis/.env.example for all options
python -m jarvis                          # run from the repo root
```

Or install as a package (gets you the `jarvis` command):

```bash
pip install -e .
jarvis
```

Requires Python 3.10+.

## Slash commands

```
/help              Show help
/memory            Show stored facts and tasks
/tasks             Show the to-do list
/tools             List available tools
/model <id>        Switch model (claude-opus-4-8, claude-fable-5, …)
/effort <level>    Reasoning effort: low | medium | high | xhigh | max
/thinking          Toggle showing the model's reasoning
/approve           Toggle auto-approval of shell/file-write tools
/reset             Start a fresh conversation
/quit              Leave
```

## Configuration

Everything is set by environment variable (see `jarvis/.env.example`):

- `JARVIS_MODEL` — defaults to `claude-opus-4-8`. Also understands
  `claude-fable-5` (Anthropic's most capable model), for which JARVIS
  automatically enables refusal fallbacks to Opus 4.8.
- `JARVIS_EFFORT` — reasoning effort (`high` by default).
- `JARVIS_WEB_SEARCH`, `JARVIS_SHOW_THINKING`, `JARVIS_AUTO_APPROVE` — toggles.
- `JARVIS_DATA_DIR` — where persistent memory lives (`~/.jarvis`).

## How it works

JARVIS runs a manual agentic loop against Claude's Messages API:

1. Your message is streamed to Claude with the full tool set and a persona
   system prompt (including everything it remembers about you).
2. Claude's thinking and answer stream live to your terminal.
3. When Claude requests tools, JARVIS executes them locally — pausing for your
   approval on anything that changes the system — and feeds the results back.
4. The loop continues until Claude has a final answer.

The tools+system prefix is prompt-cached, persistent memory is stored as JSON
and atomically written, and conversation state is kept valid even if you
interrupt a response with Ctrl-C.

## Design notes & safety

- `run_python` and `run_shell` execute code on your machine. Shell commands and
  file writes require confirmation by default; Python execution does not (it's
  the calculator), so treat the model's code as you would any code you run.
- Memory is local to your machine. Don't store secrets in it.

## Tests

```bash
python jarvis/tests/test_tools.py     # offline; no API key needed
# or: pytest jarvis/tests/
```
