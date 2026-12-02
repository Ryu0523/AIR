"""build the caches of one scene folder (after lptk3/prep.py) and print their size and timings; the tool server
builds them itself at its first start when they are missing, this does it ahead of time.

    python build_caches.py SCENE_DIR [PHOTO_DIR]

PHOTO_DIR: another folder with the same views' photos, as for server6.py --photos; default: the scene's own images."""
import sys, os, time, threading
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
t0 = time.time()
import core4
sd = os.path.abspath(sys.argv[1])
S = core4.Scene4(sd, verbose=True, photos=os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else None)
print("faces %d, observed texels %d, observations %d, cell median %.4f m"
      % (len(S.F), S.nobs, len(S.obs_row), float(np.median(S.cell))))
print('total %.0fs' % (time.time() - t0))
os._exit(0)
