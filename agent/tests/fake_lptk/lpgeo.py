"""Stand-in for the tool set's lpgeo.py (offline tests): only `call`."""
import os, json
from multiprocessing.connection import Client

WORK = os.path.dirname(os.path.abspath(__file__))


def call(method, *args, **kwargs):
    cfg = json.load(open(os.path.join(WORK, 'server.json')))
    c = Client(('127.0.0.1', cfg['port']), authkey=cfg['key'].encode())
    c.send({'method': method, 'args': list(args), 'kwargs': kwargs})
    out = c.recv(); c.close()
    if not out.get('ok'):
        raise RuntimeError(out.get('error', 'the tool call failed'))
    return out['result']
