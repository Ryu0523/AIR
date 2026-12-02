"""Run the agent on one scene.

    python agent/run.py --scene SCENE --work RUNS/room_1 [--minutes 60] [--reserve 15] [--key-file KEY.txt]

It starts the tool server for the scene, gives the task (prompt.md) to Claude Opus 5.5 through the Claude Agent SDK
(Claude Code's own loop, with its Bash, Read and Write tools), and when the agent has finished saves and exports the
state once more and stops the server.

    --scene DIR        the prepared scene folder (see the README)
    --work DIR         a new folder for this run; the agent works in it
    --lptk DIR         the tool set (default: ../lptk6);  --python EXE  the Python that runs it (default: this one)
    --minutes M        the time limit written into the task (default 60);  --reserve R  minutes of it kept for the last
                       material fit and the export (default 15). The agent is told the three wall-clock times and keeps
                       them itself; nothing stops it from outside.
    --from RUN N       start from saved version N of the run folder RUN
    --key-file FILE    a file with the API key (and, for a key scoped to the organization, a line wrkspc_...);
                       without it the environment variable ANTHROPIC_API_KEY is used;  --workspace ID  the same as the line
    --task FILE        another task text (the connection test);  --dry-run  print the task and start nothing

In the work folder afterwards: final.blend with its textures (the result), versions/ (saved states), prompt.txt,
agent_log.txt (what the agent said and called), final_message.txt, server.log.
The agent runs shell commands with your user's rights; the task text tells it to stay in its work folder."""
import os, sys, json, time, shutil, asyncio, argparse, datetime, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = ['Bash', 'Read', 'Write', 'Edit', 'Glob', 'Grep', 'TodoWrite', 'ToolSearch', 'Monitor', 'TaskOutput', 'TaskStop', 'BashOutput', 'KillShell']


def tool(a, method, *args):
    """one call of the tool server, as the agent makes it (client6.py)"""
    r = subprocess.run([a.python, '-X', 'utf8', os.path.join(a.lptk, 'client6.py'), a.work, method, json.dumps(list(args))], capture_output=True, text=True)
    print('%s: %s' % (method, (r.stdout + r.stderr).strip()[-300:]), flush=True)


async def agent(a, task, env):
    from claude_agent_sdk import query, ClaudeAgentOptions, AssistantMessage, ResultMessage, SystemMessage, TextBlock, ToolUseBlock
    opts = ClaudeAgentOptions(
        model=a.model, cwd=a.work, env=env,
        system_prompt={'type': 'preset', 'preset': 'claude_code'},     # Claude Code's own prompt (the SDK's default is a bare one)
        setting_sources=[],                                            # none of this machine's user settings or CLAUDE.md
        allowed_tools=TOOLS, disallowed_tools=['WebFetch', 'WebSearch', 'Agent'],
        max_buffer_size=64 * 1024 * 1024)                              # a picture the agent opens is larger than the default megabyte
    log = open(os.path.join(a.work, 'agent_log.txt'), 'a', encoding='utf-8')

    def note(s):
        log.write(s + '\n'); log.flush()
        print(s[:300], flush=True)

    async for m in query(prompt=task, options=opts):
        if isinstance(m, SystemMessage) and m.subtype == 'init':
            note('[%s] Claude Code %s, model %s, credentials: %s' % (time.strftime('%H:%M'), m.data.get('claude_code_version'), m.data.get('model'), m.data.get('apiKeySource')))
        elif isinstance(m, AssistantMessage):
            for b in m.content:
                if isinstance(b, TextBlock) and b.text.strip():
                    note('[%s] %s' % (time.strftime('%H:%M'), b.text.strip()))
                elif isinstance(b, ToolUseBlock):
                    note('[%s] > %s %s' % (time.strftime('%H:%M'), b.name, json.dumps(b.input, ensure_ascii=False)[:600]))
        elif isinstance(m, ResultMessage):
            with open(os.path.join(a.work, 'final_message.txt'), 'w', encoding='utf-8') as f:
                f.write((m.result or '') + '\n')
            note('[%s] finished: %s, %s turns, %.0f min, about $%.2f' % (time.strftime('%H:%M'), 'error' if m.is_error else 'ok', m.num_turns,
                                                                       (m.duration_ms or 0) / 60000, m.total_cost_usd or 0))
    log.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scene', required=True); ap.add_argument('--work', required=True)
    ap.add_argument('--lptk', default=os.path.join(HERE, '..', 'lptk6')); ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--minutes', type=float, default=60.0); ap.add_argument('--reserve', type=float, default=15.0)
    ap.add_argument('--model', default='claude-opus-5-5'); ap.add_argument('--from', dest='from_', nargs=2, metavar=('RUN', 'N'))
    ap.add_argument('--key-file'); ap.add_argument('--workspace'); ap.add_argument('--task', default=os.path.join(HERE, 'prompt.md'))
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    a.scene, a.lptk, a.python = (os.path.abspath(p).replace('\\', '/') for p in (a.scene, a.lptk, a.python))
    a.work = os.path.abspath(a.work).replace('\\', '/')
    if os.path.exists(a.work) and os.listdir(a.work):
        sys.exit('%s exists: a run needs a new folder' % a.work)

    # the task text: the scene, the folder, how to call the tools, and the three times of the time limit
    t = datetime.datetime.now()
    hm = lambda minutes: (t + datetime.timedelta(minutes=minutes)).strftime('%H:%M')
    task = open(a.task, encoding='utf-8').read()
    for k, v in (('{scene}', os.path.basename(a.scene)), ('{nviews}', str(len(json.load(open(os.path.join(a.scene, 'cameras.json')))['frames']))),
                 ('{work}', a.work), ('{python}', a.python), ('{lptk}', a.lptk),
                 ('{start}', hm(0)), ('{stop}', hm(a.minutes - a.reserve)), ('{end}', hm(a.minutes))):
        task = task.replace(k, v)
    if a.dry_run:
        print(task)
        return

    os.makedirs(os.path.join(a.work, 'versions'), exist_ok=True)
    shutil.copyfile(os.path.join(a.lptk, 'lpgeo.py'), os.path.join(a.work, 'lpgeo.py'))     # for the agent's own geometry scripts
    if a.from_:
        for ext in ('json', 'npz'):
            shutil.copyfile(os.path.join(a.from_[0], 'versions', 'v%03d.%s' % (int(a.from_[1]), ext)), os.path.join(a.work, 'versions', 'v001.%s' % ext))
    with open(os.path.join(a.work, 'prompt.txt'), 'w', encoding='utf-8') as f:
        f.write(task)

    # the credentials go to Claude Code only, which keeps them from the commands the agent runs
    env = {'CLAUDE_CODE_SUBPROCESS_ENV_SCRUB': '1', 'CLAUDE_CODE_DISABLE_AUTO_MEMORY': '1',
           'ENABLE_PROMPT_CACHING_1H': '1'}                            # single tool calls take longer than the 5-minute cache
    if a.key_file:
        words = open(a.key_file, encoding='utf-8').read().split()
        env['ANTHROPIC_API_KEY'] = next(w for w in words if not w.startswith('wrkspc_'))
        a.workspace = a.workspace or next((w for w in words if w.startswith('wrkspc_')), None)
    if a.workspace:
        env['ANTHROPIC_CUSTOM_HEADERS'] = 'anthropic-workspace-id: %s' % a.workspace

    log = os.path.join(a.work, 'server.log')
    server = subprocess.Popen([a.python, '-X', 'utf8', os.path.join(a.lptk, 'server6.py'), a.scene, a.work], cwd=a.lptk,
                              stdout=open(log, 'w', encoding='utf-8'), stderr=subprocess.STDOUT)
    print('tool server starting (it loads the scene; at the first start it builds the caches): %s' % log, flush=True)
    while 'server ready' not in open(log, encoding='utf-8', errors='replace').read():
        if server.poll() is not None:
            sys.exit('the tool server ended while starting: see %s' % log)
        time.sleep(2)
    try:
        if a.from_:
            tool(a, 'rollback', 1)
        asyncio.run(agent(a, task, env))
    finally:                                                           # whatever happened: the state as it is, saved and exported
        tool(a, 'save', 'end of run')
        tool(a, 'export', a.work + '/final.blend')
        tool(a, 'shutdown')
        server.wait()
    print('result: %s' % (a.work + '/final.blend' if os.path.isfile(a.work + '/final.blend') else 'NO final.blend, see server.log'))


if __name__ == '__main__':
    main()
