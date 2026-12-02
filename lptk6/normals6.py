"""The shading normals of the input mesh (2026-12-01).

The scene's geometry comes with a normal for every corner of every polygon (smooth-shaded faces, custom normals): the
photos were rendered with them, the BSDF and the cosine of the incoming light read them, and only visibility goes by
the flat triangles. Until now the tool set read vertices and triangles alone and shaded every texel with its
triangle's own normal (classroom: tubes of six to eight flat sides), and the export set the mesh to flat shading.
corner_normals(scene_dir) returns the corner normals of the base mesh's triangles, (faces, 3, 3), in the order of
lptk3/mesh.npz, read from lptk3/normals.npz; None if the scene has no such file (then everything stays flat, as
before). The file is made by the scene's preparation, from the geometry before stitching: the stitched scene.blend's
own corner normals are not the geometry's (stitching made them anew: a flat mirror got corners 29 degrees off its
plane, and showed the whole room like a convex one). LP_FLAT=1: None (for tests against the old behaviour)."""
import os
import numpy as np

_cache = {}


def corner_normals(scene_dir, verbose=True):
    if os.environ.get('LP_FLAT'):
        return None
    key = os.path.abspath(scene_dir)
    if key not in _cache:
        p = os.path.join(scene_dir, 'lptk3', 'normals.npz')
        N = None
        if os.path.exists(p):
            with np.load(p) as z:
                N = z['N']
            with np.load(os.path.join(scene_dir, 'lptk3', 'mesh.npz')) as m:
                nF = len(m['F'])
            if len(N) != nF:
                N = None
        _cache[key] = N
    return _cache[key]


def texel_normals(Nc_faces, cb, Nf_faces):
    """the shading normal of texels: the corner normals of each texel's face (k, 3, 3) at the weights cb (k, 3) of the
    texel's own point, normalised; where that leans to the far side of the face's own normal Nf_faces (k, 3), the
    face's normal (a hemisphere through the face would look into the solid). float64 (k, 3)."""
    Ns = (np.asarray(cb, np.float64)[:, :, None] * np.asarray(Nc_faces, np.float64)).sum(1)
    Ns /= np.maximum(np.linalg.norm(Ns, axis=1, keepdims=True), 1e-30)
    Nf = np.asarray(Nf_faces, np.float64)
    return np.where(((Ns * Nf).sum(1) > 0)[:, None], Ns, Nf)
