"""lptk6 bake (STEP26): every observed texel's material under the current lights. One fixed order inside the call,
each step reading only the photos, the lights and what the steps before it fixed:

1. the translucent sheets: (a, tau_s, tau_d) of each, the one result every step uses (Model.sheets). Taken from the
   last light fit when it was made under the present lights and regions, else fitted now with the lights held
   (trans4.fit_sheet; the same evidence and solve as the light fit's);
2. face fill (the sides no photo saw; adjust4.Model.face_fill: the sheets' backs first, then the rest), with the albedo
   of the last material fit when there is one;
3. irradiance, one pass (irr4: 1024 gather rays + 256 per light per texel, the gathered part borrowed between
   neighbours of one region); rays read by core4.lookup_t: photos on the seen sides (through mirrors along the
   reflection), the face fill on unseen sides, the lower bound of the photos on texels saturated in every view, 0 on
   lamps;
4. materials of the opaque regions (mat6; units = regions, the agent's facts);
5. mirrors (mirror6: reflectance measured against the surfaces they show, no diffuse layer, roughness 0); the sheets' texels (reflectance a, one value
   per sheet); texels saturated in every view (their lower bound / E).
STEP26 removed the second irradiance pass (the highlight of glossy texels toward each ray: 70% of the bake's time for
changes of the regions' irradiance within 2%) and the overexposed blocks."""
import time
import numpy as np
import torch

DEV = 'cuda'


def ensure_sheets(model, translucent, quiet=False):
    """Model.sheets for every translucent region under the present lights and regions: kept when the last light fit
    (or an earlier call) made them under this state, else fitted with the lights held. Returns the names fitted now."""
    import trans4
    key = model.sheet_key()
    done = []
    if getattr(model, 'sheets_key', None) != key:
        model.sheets = {}
    for name, gr in (translucent or {}).items():
        if name in model.sheets or len(gr) < 50:
            continue
        try:
            tf = trans4.fit_sheet(model, np.asarray(gr), name=name, quiet=quiet)
        except Exception as ex_:           # too few usable observations for the three-term fit
            model.sheets[name] = {'note': 'translucent fit not possible (%s: %s)' % (type(ex_).__name__, str(ex_)[:120])}
            continue
        model.sheets[name] = {k_: tf[k_] for k_ in ('a', 'tau_s', 'tau_d', 'se', 'undetermined')}
        model.tau_s[name] = list(tf['tau_s'])
        done.append(name)
    model.sheets_key = key      # (the gathers keep the sheets' parts apart from tau_s: nothing to recompute for the new values)
    return done


def bake(model, rows, facts=None, translucent=None, mirrors=None, emit_x=None, quiet=False, borrow=True, albedo_prev=None,
         second_pass=True):
    """rows: observed texel rows to fit. facts: {region id: facts}. translucent: {region name: all its rows}. mirrors:
    {region name: all its rows}. albedo_prev: (rows, albedo) of an earlier fit for the face fill. Returns per-texel
    arrays (indexed like rows), the regions' parameters and reports, the translucent and mirror results, timings."""
    import irr4, mat6, trans4, mirror6
    t0 = time.time()
    S = model.S
    rows = np.asarray(rows)
    times = {}
    model.refresh()
    fitted_now = ensure_sheets(model, translucent, quiet=quiet)
    times['sheets'] = time.time() - t0
    t = time.time()
    model.fill_all(albedo=albedo_prev)
    times['face_fill'] = time.time() - t
    t = time.time()
    # with a second pass the first one's irradiance only bounds the metal weight in the material fit (a median over a
    # region's texels; every albedo is divided by the second pass's): a quarter of the gather rays (work, not a
    # parameter of the estimate) and no borrowing between neighbours (a median does not need it); the lights' direct
    # part is sampled in full once and shared by both passes
    special = [np.asarray(r) for r in list((translucent or {}).values()) + list((mirrors or {}).values())]
    srows = np.unique(np.concatenate(special)) if special else np.zeros(0, np.int64)
    opaque = rows[~np.isin(rows, srows)]
    two = bool(second_pass) and len(opaque) > 0
    E, irr_rep = irr4.irradiance_rule(model, rows, borrow_gather=borrow and not two, quiet=quiet, n_gather=256 if two else 1024)
    direct1 = irr_rep.pop('direct', None)
    E = E.cpu().numpy()
    torch.cuda.empty_cache()          # the cached blocks back to the card between the steps (no number changes)
    times['irradiance'] = time.time() - t
    t = time.time()
    io = np.searchsorted(rows, opaque) if len(opaque) else np.zeros(0, np.int64)
    mat = mat6.fit_materials(model, opaque, E[io], facts=facts, emit_x=emit_x, quiet=quiet)
    torch.cuda.empty_cache()
    times['materials'] = time.time() - t
    k = len(rows)
    out = {'albedo': np.zeros((k, 3), np.float32), 'diffuse': np.zeros((k, 3), np.float32), 'metallic': np.zeros(k, np.float32),
           'metal_colour': np.zeros((k, 3), np.float32), 'roughness': np.ones(k, np.float32), 'F0': np.zeros(k, np.float32)}
    for key in out:
        out[key][io] = mat[key]
    kind = np.full(k, 'opaque', dtype=object)
    # second pass (STEP26 section 44; lptk6's first version had it): the texels with a fitted highlight layer now read as
    # their diffuse part plus the highlight toward each ray (core4.set_gloss), not as the cameras' average; the face
    # fill with the albedo just fitted; the irradiance once more; each texel's albedo = its diffuse part / ((1 - m) E)
    # with the new E (the diffuse part, the photo minus the fitted highlights, does not depend on E). The highlight
    # parameters are not fitted again.
    passes = [{'E_median': np.median(E, 0).tolist()}]
    if len(opaque) and second_pass:
        t = time.time()
        m_o = np.asarray(mat['metallic'], np.float32)
        S.set_gloss(opaque, mat['diffuse'], m_o, m_o[:, None] * np.asarray(mat['metal_colour'], np.float32), mat['F0'],
                    np.asarray(mat['roughness'], np.float32) ** 2, model.lights, model.world, keep=True)
        model.fill_all(albedo=(opaque, mat['albedo']))
        E2, irr_rep = irr4.irradiance_rule(model, rows, borrow_gather=borrow, quiet=quiet, direct=direct1)
        irr_rep.pop('direct', None)
        E2 = E2.cpu().numpy()
        out['albedo'][io] = out['diffuse'][io] / (np.maximum(1 - out['metallic'][io], 1e-3)[:, None] * np.maximum(E2[io], 1e-9))
        ratio = E2.mean(1) / np.maximum(E.mean(1), 1e-9)
        reg = S.part_row[rows]
        o_ = np.argsort(reg, kind='stable'); u_, st_ = np.unique(reg[o_], return_index=True)
        by = {S.names[int(r_)]: [int(len(seg)), *np.round(np.percentile(seg, [10, 50, 90]), 4).tolist()]
              for r_, seg in zip(u_, np.split(ratio[o_], st_[1:]))}
        passes.append({'E_median': np.median(E2, 0).tolist(), 'E_ratio_median': float(np.median(ratio)), 'E_ratio_by_region': by})
        if not quiet:
            top = sorted(by.items(), key=lambda q_: -abs(np.log(max(q_[1][2], 1e-9))))[:8]
            print('bake: irradiance with the highlights read toward each ray / as the cameras saw them, by region (texels, 10/50/90%%): %s'
                  % ', '.join('%s %s' % (r_, v) for r_, v in top))
        E = E2
        times['irradiance_2'] = time.time() - t
    t = time.time()
    # mirrors: the reflectance measured against what each mirror shows; no diffuse layer, perfectly smooth
    mir = {}
    rp = mat['region_params']
    hshare = np.zeros(len(S.names), np.float32)      # the share of each region's photos that its highlight makes
    for u_, q_ in mat['regions'].items():            # {region id: its report}
        hshare[int(u_)] = float(q_.get('highlight_share_of_photo') or 0.0)
    for gname, gr in (mirrors or {}).items():
        res = mirror6.measure(model, np.asarray(gr), highlight_share=hshare, quiet=quiet)
        mir[gname] = {k_: v_ for k_, v_ in res.items() if k_ != 'rows'}
        idx = np.searchsorted(rows, np.intersect1d(np.asarray(gr), rows))
        out['albedo'][idx] = 0; out['diffuse'][idx] = 0; out['metallic'][idx] = 1; out['roughness'][idx] = 0; out['F0'][idx] = 0
        out['metal_colour'][idx] = np.asarray(res['reflectance'], np.float32)
        kind[idx] = 'mirror'
    times['mirrors'] = time.time() - t
    t = time.time()
    # the sheets' texels: the reflectance of their sheet (one value per sheet); the faces behind a sheet that only the
    # cameras' views through it saw (trans4._seen_through), for the export
    trans = {}
    for gname, gr in (translucent or {}).items():
        q = model.sheets.get(gname)
        if q is None or 'a' not in q:
            trans[gname] = dict(q or {'note': 'no fit'}, texels=int(len(gr)))
            continue
        gi = np.intersect1d(np.asarray(gr), rows)
        idx = np.searchsorted(rows, gi)
        a_ = np.asarray(q['a'], np.float32)
        out['albedo'][idx] = a_; out['diffuse'][idx] = a_[None] * E[idx]; kind[idx] = 'translucent'
        trans[gname] = dict({k_: q[k_] for k_ in ('a', 'tau_s', 'tau_d', 'se', 'undetermined')}, texels=int(len(gr)),
                            fitted='now, with the lights held' if gname in fitted_now else 'by the light fit')
        try:
            st_ = trans4.fit_sheet(model, np.asarray(gr), name=gname, quiet=True, coef=q).get('seen_through')
        except Exception:
            st_ = None
        fe = getattr(model, 'face_E', None)
        if st_ is not None and fe is not None:
            # STEP19: faces behind the sheet that only the cameras' views through it saw: radiance / irradiance on the
            # side the views met, with its relative error (the export uses them where better known than the fill)
            fs = st_['faces']
            E_side = np.where((st_['front_share'] >= 0.5)[:, None], fe[0][fs], fe[1][fs])
            with np.errstate(divide='ignore', invalid='ignore'):     # no light reached that side in the fill: unknown
                alb_ = np.where(E_side > 0, st_['L'] / E_side, np.nan)
            rel = np.sqrt(((st_['sd'] / np.maximum(st_['L'], 1e-9)) ** 2).mean(1))
            trans[gname]['seen_through'] = {'faces': fs.tolist(), 'albedo': np.round(alb_, 5).tolist(), 'rel_sd': np.round(rel, 4).tolist(),
                                            'views': st_['views'].astype(int).tolist()}
    times['translucent'] = time.time() - t
    # texels saturated in every view: their lower bound / E (STEP19). "In every view" as the fit counts it: no view of
    # the texel is without a saturated pixel (S.fnv: the views the fit uses), so the fit had nothing for it. (Until
    # 2026-12-01 the test was "no unsaturated pixel at all": a texel with one in a view that also held a saturated
    # pixel had no view in the fit and no bound here, and came out with albedo 0: black specks in sunlit patches.)
    sat_all = (S.fnv[rows] == 0) & S.cens[rows] & (kind == 'opaque')
    if sat_all.any():
        out['albedo'][sat_all] = S.cbound[rows][sat_all] / np.maximum(E[sat_all], 1e-9)
        kind[sat_all] = 'clipped'
    direct1 = None; irr_rep.pop('direct', None)
    out.update({'passes': passes, 'rows': rows, 'E': E.astype(np.float32), 'kind': kind, 'clipped': S.cens[rows], 'regions': mat['regions'],
                'region_params': mat['region_params'], 'translucent': trans, 'mirrors': mir, 'irradiance': irr_rep,
                'E_median': np.median(E, 0).tolist(), 'seconds': time.time() - t0, 'times': times})
    torch.cuda.empty_cache()
    if not quiet:
        print('bake: %d texels in %.0fs %s' % (k, out['seconds'], {k_: round(v, 1) for k_, v in times.items()}))
    return out
