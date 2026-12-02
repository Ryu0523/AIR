"""A stand-in for the tool set's server6.py, for the connection test (smoke_api.py): the same protocol
(WORK/server.json, one call per connection, 'server ready' on stdout, 'shutdown'), a handful of tools that do nothing
but write small files. No GPU, no scene data.
    python server6.py SCENE_DIR WORK [--photos DIR]"""
import os, sys, io, json, time, secrets, traceback, contextlib, argparse
from multiprocessing.connection import Listener

MANUAL = """stand-in tool set
s.views()                contact sheet -> {'path'}
s.region(name, view, polygon=None, box=None)
s.regions()
s.long_reply(n)          a reply of n characters
s.big_picture()          a picture larger than the model takes -> {'path'}
s.slow(seconds)
s.fail()
s.save(label='') / s.versions() / s.rollback(n) / s.export(out_blend)"""


class S:
    def __init__(self, scene, work):
        self.scene, self.work, self.regs = scene, work, {}

    def _png(self, name, size, colour):
        from PIL import Image
        p = os.path.join(self.work, name).replace('\\', '/')
        Image.new('RGB', size, colour).save(p)
        return p

    def views(self):
        print('contact sheet of 2 views')
        return {'path': self._png('views.png', (320, 90), (90, 120, 150)), 'views': ['v0000', 'v0001']}

    def region(self, name, view, polygon=None, box=None):
        self.regs[name] = {'view': view, 'polygon': polygon, 'box': box}
        return {'region': name, 'texels': 100 * len(self.regs)}

    def regions(self):
        return sorted(self.regs)

    def long_reply(self, n):
        return 'x' * int(n)

    def big_picture(self):
        return {'path': self._png('big.png', (6000, 900), (200, 180, 40))}

    def slow(self, seconds):
        time.sleep(float(seconds)); return {'slept': seconds}

    def fail(self):
        raise RuntimeError('this tool always fails')

    def _vdir(self):
        d = os.path.join(self.work, 'versions'); os.makedirs(d, exist_ok=True); return d

    def versions(self):
        return sorted(f[:4] for f in os.listdir(self._vdir()) if f.endswith('.json'))

    def save(self, label=''):
        n = len(self.versions()) + 1
        json.dump({'label': label, 'regions': self.regs}, open(os.path.join(self._vdir(), 'v%03d.json' % n), 'w'))
        open(os.path.join(self._vdir(), 'v%03d.npz' % n), 'wb').write(b'npz')
        return 'saved version %d (%s)' % (n, label)

    def rollback(self, version):
        self.regs = json.load(open(os.path.join(self._vdir(), 'v%03d.json' % int(version))))['regions']
        return 'version %d loaded: %d regions' % (int(version), len(self.regs))

    def export(self, out_blend):
        open(out_blend, 'w').write('blend with regions %s' % sorted(self.regs))
        return {'ok': True, 'path': out_blend, 'regions': len(self.regs)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('work'); ap.add_argument('--photos', default=None)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    key = secrets.token_hex(16)
    lst = Listener(('127.0.0.1', 0), authkey=key.encode())
    json.dump({'port': lst.address[1], 'key': key, 'pid': os.getpid(), 'scene': os.path.abspath(a.scene), 'photos': a.photos},
              open(os.path.join(a.work, 'server.json'), 'w'))
    s = S(a.scene, a.work)
    print('lptk6 server ready on port %d (stand-in)' % lst.address[1], flush=True)
    while True:
        conn = lst.accept()
        try:
            msg = conn.recv(); m = msg.get('method')
            if m == 'shutdown':
                conn.send({'ok': True, 'result': 'bye', 'stdout': ''}); break
            buf = io.StringIO(); t0 = time.time()
            try:
                with contextlib.redirect_stdout(buf):
                    if m == 'help':
                        res = MANUAL
                    elif not isinstance(m, str) or m.startswith('_') or not hasattr(s, m):
                        raise AttributeError('no such tool: %s' % m)
                    else:
                        res = getattr(s, m)(*msg.get('args', []), **msg.get('kwargs', {}))
                out = {'ok': True, 'result': res, 'stdout': buf.getvalue(), 'seconds': time.time() - t0}
            except Exception:
                out = {'ok': False, 'error': traceback.format_exc(), 'stdout': buf.getvalue(), 'seconds': time.time() - t0}
            print('[%s] %s %s' % (time.strftime('%H:%M:%S'), m, 'ok' if out['ok'] else 'ERROR'), flush=True)
            conn.send(out)
        except (EOFError, OSError):
            pass
        finally:
            conn.close()


if __name__ == '__main__':
    main()
