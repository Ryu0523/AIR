# Running the agent

`run.py` runs one agent on one scene. The agent is Claude Opus 5.5 (`claude-opus-5-5`) inside Claude Code's own loop,
started through the Claude Agent SDK and paid for with an API key. It works the way a person would with the tool set:
it calls the tools from a shell (`client6.py`), opens the pictures they write, and writes small scripts of its own for
geometry.

```
python agent/run.py --scene SCENE --work RUNS/room_1
```

What the program does, in order:

1. fills the task text (`prompt.md`) with the scene's name, the work folder, the line that shows how to call the
   tools, and the three wall-clock times of the time limit;
2. starts the tool server for the scene (`lptk6/server6.py`) and waits until it has loaded;
3. gives the task to the agent and prints what it says and calls;
4. when the agent has finished, saves and exports the state once more (so there is a result also when the agent
   stopped early or a request failed), and stops the server.

There is nothing else in it: no checks of the agent's calls, no bookkeeping of the scene's state.

## Options

| | |
|---|---|
| `--scene DIR`, `--work DIR` | the prepared scene; a new folder for the run |
| `--python EXE`, `--lptk DIR` | only when the tool set lives elsewhere: its Python (default: the one that runs `run.py`) and its folder (default `../lptk6`) |
| `--minutes M`, `--reserve R` | the time limit (default 60) and the part of it kept for the last material fit and the export (default 15) |
| `--from RUN N` | start from saved version N of another run's folder |
| `--key-file FILE`, `--workspace ID` | see "The key" |
| `--dry-run` | print the filled task text and start nothing |

## The key

Set `ANTHROPIC_API_KEY` in the environment, or give `--key-file FILE` (a text file with the key; keep it outside the
repository). A key that is scoped to the organization and not to one workspace needs the workspace on every request:
`--workspace wrkspc_...`, or a second line `wrkspc_...` in the key file. The key is handed to the Claude Code process
only; Claude Code keeps it out of the environment of the commands the agent runs
(`CLAUDE_CODE_SUBPROCESS_ENV_SCRUB`). The first line the program prints after the server is ready names the
credentials in use: it must say `ANTHROPIC_API_KEY`.

## The time limit

The task text gives the agent three times: when it started, when to stop working on the scene, and when it must be
finished. The agent checks the clock itself (`date` in the shell) and keeps them; the program does not stop it. In
our runs with these instructions the agents finished inside their limits (30 to 49 minutes of 60).

## What the agent may do

It has Claude Code's Bash, Read, Write, Edit, Glob and Grep tools, without web access and without helper agents, and
nothing of this machine's Claude Code settings (`CLAUDE.md`, memory, connected servers) is loaded. The task text tells
it to use only the tools' calls and files of its work folder. Nothing enforces that: the agent runs shell commands with
your user's rights. Use a container, a virtual machine or a restricted account where that matters.

## In the work folder

`final.blend` with its texture files (the result), `versions/` (saved states), `prompt.txt` (the task as it was
given), `agent_log.txt` (what the agent said and every tool call, with the time), `final_message.txt` (its report),
`server.log` (every call the tool server carried out, with the seconds it took), and the agent's own notes and
scripts, among them its review list.

## Cost

Measured: the connection test below, 6 requests, 0.09 to 0.22 US dollars; a 5-minute run on a real room (13 requests,
no pictures opened), 0.34 dollars. Claude Code's own prompt and tool descriptions are about 22,000 tokens, written to
the prompt cache once per run (1-hour entries, because single tool calls take longer than five minutes). A whole run
was not measured; from the sizes of our earlier runs (96 to 255 requests, 13 to 50 pictures) we expect several
dollars to somewhat over ten.

## Test

```
python agent/tests/smoke_api.py [--key-file KEY.txt] [--workspace wrkspc_...]
```

Five steps with the real API and a stand-in tool server: a tool call from the shell, a picture opened, a file
written, save, export. It shows that the key is accepted, the model answers and the agent's tools work.
