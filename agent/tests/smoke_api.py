"""A connection test of agent/run.py with the real API (a handful of requests, about ten cents):

    python agent/tests/smoke_api.py [--key-file KEY.txt] [--workspace wrkspc_...]

A stand-in tool server (tests/fake_lptk, with the tool set's client6.py beside it) and the five steps of
smoke_task.md: a tool call from Bash, a picture opened with Read, a file written, save and export. It shows that the
key is accepted, the model answers and the agent's tools work. Everything is made in a temporary folder."""
import os, sys, json, shutil, tempfile, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
AGENT = os.path.dirname(HERE)
tmp = tempfile.mkdtemp(prefix='lp_smoke_').replace('\\', '/')
shutil.copytree(os.path.join(HERE, 'fake_lptk'), tmp + '/lptk')
shutil.copyfile(os.path.join(AGENT, '..', 'lptk6', 'client6.py'), tmp + '/lptk/client6.py')
os.makedirs(tmp + '/scenes/room/images')
json.dump({'frames': [{'view': 'v0000'}, {'view': 'v0001'}]}, open(tmp + '/scenes/room/cameras.json', 'w'))
work = tmp + '/run'
r = subprocess.run([sys.executable, '-X', 'utf8', os.path.join(AGENT, 'run.py'), '--scene', tmp + '/scenes/room', '--work', work,
                    '--lptk', tmp + '/lptk', '--task', os.path.join(HERE, 'smoke_task.md')] + sys.argv[1:])
log = open(work + '/agent_log.txt', encoding='utf-8').read() if os.path.isfile(work + '/agent_log.txt') else ''
checks = {'run.py ended without an error': r.returncode == 0,
          'the model answered and finished': 'finished: ok' in log,
          'a tool was called from Bash': '> Bash' in log and 'client6.py' in log,
          'a picture was opened': '> Read' in log and 'views.png' in log,
          'note.txt written': os.path.isfile(work + '/note.txt'),
          'saved and exported': os.path.isfile(work + '/final.blend') and len(os.listdir(work + '/versions')) >= 2}
print()
for k, v in checks.items():
    print('%s  %s' % ('ok  ' if v else 'FAIL', k))
print('run folder: %s' % work)
sys.exit(0 if all(checks.values()) else 1)
