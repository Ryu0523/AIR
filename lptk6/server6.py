"""Resident lptk6 session (STEP15 section 6, STEP19 section G): loads the scene once and keeps it, so the agent's calls
do not reload.
    python server6.py SCENE_DIR WORK [--photos PHOTO_DIR | --photos none]
--photos: another folder of the same views' photos (the renders before denoising), see session6.Session6. Without it,
the photo folder recorded in WORK/server.json by an earlier server for the same scene is used again, so a restart in
the same work folder keeps the photos its versions were made with; 'none' uses the scene's own photos.
It writes WORK/server.json (port, key, scene, photos) and serves until a client sends 'shutdown'. Calls: see client6.py
and the methods of session6.Session6 ('help' prints the manual, 'help' with a tool name prints that tool's docstring).
A call that fails is logged with its arguments and the full traceback; the client gets the traceback."""
import os, sys, io, json, time, secrets, traceback, contextlib, argparse
from multiprocessing.connection import Listener

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import session6


def _photos(a):
    """--photos, else the photo folder an earlier server recorded for this scene in the work folder"""
    if a.photos:
        return None if a.photos.lower() == 'none' else os.path.abspath(a.photos)
    p = os.path.join(a.work, 'server.json')
    if os.path.exists(p):
        try:
            old = json.load(open(p))
        except ValueError:
            return None
        if old.get('photos') and os.path.abspath(old.get('scene', '')) == os.path.abspath(a.scene):
            print('photos from the earlier server in this work folder: %s' % old['photos'], flush=True)
            return old['photos']
    return None


def _help(name=None):
    if not name:
        return session6.__doc__
    if isinstance(name, (list, tuple)):                    # several tools at once: each one's part of the manual
        return '\n\n'.join(_help(n) for n in name)
    if not isinstance(name, str):
        return 'help takes a tool name (or a list of names), not %r' % (name,)
    f = getattr(session6.Session6, name, None)
    if f is None or name.startswith('_'):
        return 'no such tool: %s' % name
    # the tool's part of the manual: the entry whose head names it ("s.name(") and the lines under it, up to the
    # next entry or heading (most tools are described there and have no docstring of their own)
    out, take = [], False
    for ln in session6.__doc__.splitlines():
        st = ln.strip()
        if st.startswith('s.'):
            head = st.split(')  ')[0]
            take = ('s.%s(' % name) in head
        elif st and not ln.startswith(' '):
            take = False                                   # a heading
        if take:
            out.append(ln)
    txt = '\n'.join(out).rstrip()
    return '%s%s%s' % (name, (': ' + f.__doc__ + '\n') if f.__doc__ else '\n', txt if txt else '(see the manual: help)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scene'); ap.add_argument('work')
    ap.add_argument('--photos', default=None)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    photos = _photos(a)
    key = secrets.token_hex(16)
    lst = Listener(('127.0.0.1', 0), authkey=key.encode())
    json.dump({'port': lst.address[1], 'key': key, 'pid': os.getpid(), 'scene': os.path.abspath(a.scene), 'photos': photos},
              open(os.path.join(a.work, 'server.json'), 'w'))
    s = session6.Session6(a.scene, a.work, photos=photos)     # calls wait in the listener until loaded
    print('lptk6 server ready on port %d (photos: %s)' % (lst.address[1], photos or "the scene's own"), flush=True)
    while True:
        try:
            conn = lst.accept()
        except Exception as ex_:           # a client that went away during the handshake: the server goes on
            print('[%s] a connection was not completed (%s: %s)' % (time.strftime('%H:%M:%S'), type(ex_).__name__, ex_), flush=True)
            continue
        try:
            try:
                msg = conn.recv()
            except (EOFError, OSError) as ex_:     # connected and went away before sending a call
                print('[%s] a client connected and left without a call (%s)' % (time.strftime('%H:%M:%S'), type(ex_).__name__), flush=True)
                continue
            m = msg.get('method')
            if m == 'shutdown':
                conn.send({'ok': True, 'result': 'bye', 'stdout': ''}); conn.close(); break
            buf = io.StringIO(); t0 = time.time()
            args, kwargs = msg.get('args', []), msg.get('kwargs', {})
            try:
                with contextlib.redirect_stdout(buf):
                    if m == 'help':
                        res = _help(*args, **kwargs)
                    elif not isinstance(m, str) or m.startswith('_') or not hasattr(s, m):
                        raise AttributeError('no such tool: %s' % m)
                    else:
                        if m not in session6.REGION_CALLS:
                            s._flush_glass()          # glass outlines and facts given in a row: one reload, before this call
                        if m not in session6.LIGHT_CALLS:
                            s._ensure()               # region calls in a row: the light model brought up to date once
                        res = getattr(s, m)(*args, **kwargs)
                out = {'ok': True, 'result': session6._js(res), 'stdout': buf.getvalue(), 'seconds': time.time() - t0}
            except Exception:
                out = {'ok': False, 'error': traceback.format_exc(), 'stdout': buf.getvalue(), 'seconds': time.time() - t0}
            print('[%s] %s %.1fs %s' % (time.strftime('%H:%M:%S'), m, out['seconds'], 'ok' if out['ok'] else 'ERROR'), flush=True)
            if not out['ok']:
                # args may be long (many points): 4000 characters is only how much of them the log shows
                print('    args %s kwargs %s' % (json.dumps(args, default=str)[:4000], json.dumps(kwargs, default=str)[:4000]), flush=True)
                if out['stdout']:
                    print('    printed before the error:\n' + out['stdout'].rstrip()[-4000:], flush=True)
                print(out['error'].rstrip(), flush=True)
            try:
                conn.send(out)
            except (OSError, EOFError, ValueError) as ex_:
                # the client was stopped while its call ran (a Bash time limit, a stopped script). The call itself was
                # done and the session holds its result; the server must go on (it died here in a full test, and the
                # regions of twenty minutes with it)
                print('    the client was gone before the reply could be sent (%s); the call was done, the session keeps its result'
                      % type(ex_).__name__, flush=True)
        finally:
            try:
                conn.close()
            except Exception:
                pass


if __name__ == '__main__':
    main()
