"""Call the resident lptk6 session (server6.py).
    python client6.py WORK METHOD [ARGS_JSON] [KWARGS_JSON]
e.g. python client6.py C:/work/w point '["v0012", 320, 180]'
     python client6.py C:/work/w points '["v0012", [[320, 180], [330, 180], [340, 180]]]'
     python client6.py C:/work/w region '["wall", "v0003"]' '{"box": [10, 20, 200, 180]}'
     python client6.py C:/work/w fit '[[["sun", "x"], ["world", "x"]]]'
     python client6.py C:/work/w help            (the manual)
     python client6.py C:/work/w help '["points"]'   (one tool's docstring)
Prints what the tool printed, then the result (lists of numbers and small records one per line). On an error it prints
the server's traceback and exits with 1."""
import os, sys, json
from multiprocessing.connection import Client


def call(work, method, *args, **kwargs):
    cfg = json.load(open(os.path.join(work, 'server.json')))
    c = Client(('127.0.0.1', cfg['port']), authkey=cfg['key'].encode())
    c.send({'method': method, 'args': list(args), 'kwargs': kwargs})
    out = c.recv(); c.close()
    return out


def _flat(x):
    """a value that fits on one line: a scalar, or a list / dict of scalars and short lists of scalars"""
    sc = lambda v: v is None or isinstance(v, (str, int, float, bool))
    if sc(x):
        return True
    vals = x.values() if isinstance(x, dict) else x if isinstance(x, list) else None
    return vals is not None and all(sc(v) or (isinstance(v, list) and len(v) <= 4 and all(sc(w) for w in v)) for v in vals)


def fmt(x, ind=0):
    """JSON, with every flat value (see _flat) on one line"""
    pad = ' ' * ind
    if _flat(x):
        return json.dumps(x, default=str)
    if isinstance(x, dict):
        return '{\n' + ',\n'.join('%s "%s": %s' % (pad, k, fmt(v, ind + 1)) for k, v in x.items()) + '\n' + pad + '}'
    if isinstance(x, list):
        return '[\n' + ',\n'.join('%s %s' % (pad, fmt(v, ind + 1)) for v in x) + '\n' + pad + ']'
    return json.dumps(x, default=str)


if __name__ == '__main__':
    work, method = sys.argv[1], sys.argv[2]
    args = json.loads(sys.argv[3]) if len(sys.argv) > 3 else []
    kwargs = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
    out = call(work, method, *args, **kwargs)
    if out.get('stdout'):
        print(out['stdout'].rstrip())
    if out['ok']:
        r = out['result']
        # 20000 characters (as before): only how much of a very long result is shown
        print(r if isinstance(r, str) else fmt(r)[:20000])
    else:
        print(out['error'])
        sys.exit(1)
