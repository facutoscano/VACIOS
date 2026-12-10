"""
Websky counterpart of the measurement: voids identified in the Websky halo catalogue,
stacked on the Websky convergence with the same pipeline as the data (same selection,
coverage criterion, multi-seed merging, randoms, background subtraction and covariances).
The configuration inherits Pipeline_voids.config; only the Websky-specific keys are added.
Websky distances use the Websky cosmology (flat LCDM, h = 0.68, Omega_m = 0.31).

Voids ('void_catalogs': 'WH' | 'BOSS' | 'BOTH')
    The same Websky voids are cut to the angular footprint of the WH or BOSS survey: a void
    is kept if a fraction footprint_min_cov of its disc of radius footprint_rv_frac * R_v lies
    inside it. The same footprint defines the region of the randoms.

Convergence fields ('surveys': any of 'FULL', 'PR4', 'ACT', 'ACT-PR4')
    FULL     raw_FULL       noiseless convergence, full sky, all the voids
    PR4      raw_PR4        noiseless convergence on the PR4 mask
             obsPR4_PR4     convergence + PR4 reconstruction noise + PR4 Wiener filter
                            (PR4-like map; one Gaussian noise realization)
             wfPR4_PR4      noiseless convergence + PR4 Wiener filter (template of the data)
    ACT      raw_ACT        noiseless convergence on the ACT footprint
             noiseACT_ACT   lensing-free map: Websky extragalactic foregrounds processed through
                            the ACT DR6 reconstruction and filter (foreground bias of ACT)
    ACT-PR4  obsPR4_ACTPR4  PR4-like map on the ACT footprint
             wfPR4_ACTPR4   template on the ACT footprint
    The runs on the ACT footprint use the common ACT x PR4 coverage (same voids), as in the
    'ACT-PR4' mode of the data. Partial-sky runs have no rotated-catalogue null test.

Coordinates
    The Websky voids and convergence share the native frame of the simulation, treated as
    galactic. On the ACT footprint (equatorial), voids and maps are rotated with the same
    rotation; 'act_native_mode' sets whether the ACT-like foreground map was built from the
    native frame without rotation ('identity'), with a rotation ('rotate'), or decides it from
    its correlation with the Websky convergence and tSZ maps ('auto').

Comparison with the data ('compare_data'[catalogue][survey] = 'auto' | pkl | folder | None)
    'auto' looks in the data results for the run with the same selection and profile
    estimator: PLANCK_PR4 (own coverage) for PR4, PLANCK_PR4 on ACT x PR4 for ACT-PR4, and ACT
    on ACT x PR4 for ACT. The comparison figures show the profiles and the chi^2 of data versus
    Websky with the random covariances.

    python Websky.py
"""

#%% Imports
import os
import re
import sys
import glob
import json
import pickle
# Thread limits must be set BEFORE numpy/healpy/sklearn are imported
# (Pipeline_voids and thread_control do not import numpy at module level).
import thread_control as tc
from Pipeline_voids import config as PIPELINE_CONFIG
tc.set_env_threads(tc.resolve_workers(PIPELINE_CONFIG.get('n_workers')))
import numpy as np
import pandas as pd
import healpy as hp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.cosmology import FlatLambdaCDM, Planck18
from astropy.coordinates import SkyCoord
from astropy import units as u

import Functions_module as fm
import void_seed_merge as vsm
import S1_voids_parallel as s1
from match_sample import match_distribution
import settings


#%% Config  (= Pipeline_voids.config + Websky keys)
config = dict(PIPELINE_CONFIG)
config.update({
    'websky_folder': settings.PATHS['websky_folder'],
    'output_folder': settings.results('websky'),
    'data_results':  settings.results('lensing'),     # data runs searched by compare_data='auto'

    # ---------------- What to run ----------------
    'void_catalogs': 'BOTH',                     # 'WH' | 'BOSS' | 'BOTH'
    'surveys': ['FULL','PR4','ACT','ACT-PR4'],

    # ---------------- Websky: void catalogue ----------------
    'cosmology':   'websky',                   # 'websky' (h=0.68, Om=0.31) | 'planck18' (test)
    'single_file': 'voids_d-0.9.dat',          # used if N_seeds = None
    'seed_glob':   'websky_voids2/*.dat',       # used if N_seeds = int
    'websky_cols': {'R_void': 0, 'l': 1, 'b': 2, 'z': 3,
                    'x': 4, 'y': 5, 'z_cart': 6,
                    'delta_int': 7, 'delta_23': 8,
                    'completeness': 11, 'delta_LOS': None},

    # ---------------- Websky maps (relative to websky_folder) ----------------
    'kappa_file':     'CMB/kap.fits',
    'act_noise_map':  'CMB/kappa_niall_foreground_wsky_WF.fits',   # ACT-like foregrounds, no lensing (equatorial)
    'act_native_mode': 'auto',                 # 'auto' | 'identity' | 'rotate' (see the docstring)
    'tsz_check_map':  'CMB/tsz_2048.fits',     # used by 'auto' (with the Websky convergence)
    # ---------------- Planck noise and filter (relative to data_folder) ----------------
    'pr4_noise_file': 'CMB/PLANCK/Lensing/nlkk_PR4_MV.dat',       # (L, N_L, C_L+N_L): noise and Wiener filter
    'noise_seed':     100,
    'wf_noiseless':   True,    # also run wfPR4_*: noiseless convergence + PR4 Wiener filter (template)
    'nside':          2048,
    'lmax':           2048,
    'map2alm_iter':   1,
    'deconvolve_pixwin': False,
    'force_map':      False,                   # recompute the cached alm, masks and footprints

    # ---------------- Masks (relative to data_folder) ----------------
    'masks': {
        'PR4': {'path': 'CMB/PLANCK/Lensing/Common_mask_PR4Lensing_2048.fits', 'coord': 'G'},
        'ACT': {'path': 'CMB/ACT/mask_act_dr6_baseline_ns512.fits',           'coord': 'C'},
    },
    'footprint_sources': {
        'WH':   {'kind': 'points', 'path': 'CATALOGOS/WenHan_Clusters.dat',
                 'cols': (2, 3), 'frame': 'icrs', 'skiprows': 56, 'n_files': None, 'nside': 64},
        'BOSS': {'kind': 'points', 'path': 'CATALOGOS/BOSS_voids_merge/voids_boss_{:03d}.dat',
                 'cols': (1, 2), 'frame': 'icrs', 'skiprows': 0, 'n_files': 100, 'nside': 16},
    },
    'footprint_nside':   256,
    'footprint_rv_frac': 1.0,
    'footprint_min_cov': 0.95,

    # ---------------- Comparison with the data ----------------
    'compare_data': {
        'WH':   {'PR4': 'auto', 'ACT': 'auto', 'ACT-PR4': 'auto'},
        'BOSS': {'PR4': 'auto', 'ACT': 'auto', 'ACT-PR4': 'auto'},
    },
    'only_runs': None,                         # e.g. ['wfPR4_PR4']: run only these, read the rest from disk
    'compare_only': False,                     # True: run nothing, read the saved runs and compare
})
config.update(settings.WEBSKY)                 # personal changes (vacios_config.py)


#%% Optional: Websky voids subsampled to the distribution of the data (config['match_to_data'])
# After merging and the coverage cut, the Websky voids are drawn to reproduce the distribution
# (radius, redshift, ...) of the data sample of the same catalogue and coverage. Only runs with a
# footprint; runs on the same coverage use the same voids. Outputs carry a '_match...' suffix.
MATCH_TO_DATA = {
    'enable':    False,
    'cols':      ('R_void','z'),              # ('R_void',) | ('R_void', 'z') | (..., 'delta_23')
    'n_bins':    {'R_void': 10, 'z': 6, 'delta_23': 5},   # quantiles of the data per property
    'n_target':  'data',                   # 'data' (same N) | 'max' (largest N with the same shape) | int
    'draw_seed': 0,                        # one run per random draw
    'on_short':  'shrink',                 # 'shrink' | 'replace' | 'error'  (see match_sample.py)
}

NATIVE_FRAME = 'G'                             # native frame of Websky, treated as galactic
SURVEY_FRAME = {'FULL': 'G', 'PR4': 'G', 'ACT': 'C', 'ACT-PR4': 'C'}
COV_KEYS = {'ACT': 'WEBSKY_COV_ACT', 'PR4': 'WEBSKY_COV_PR4'}   # coverage_map keys passed to S1
ACT_COV_TAG = 'ACTxPR4'
PIPELINE_COLS = ['R_void', 'l', 'b', 'z', 'x', 'y', 'z_cart',
                 'delta_int', 'delta_23', 'completeness', 'delta_LOS']
WEBSKY_COSMO = FlatLambdaCDM(H0=68.0, Om0=0.31, Ob0=0.049, Tcmb0=0.0, name='Websky')
_ORIG_SPECS = (s1._catalog_spec, s1._map_spec)

RUN_NAMES = {
    'raw_FULL':      'noiseless κ, full sky',
    'raw_PR4':       'noiseless κ, PR4 coverage',
    'raw_ACT':       'noiseless κ, ACT coverage',
    'obsPR4_PR4':    'PR4-like κ (noise + Wiener)',
    'obsPR4_ACTPR4': 'PR4-like κ, ACT coverage',
    'noiseACT_ACT':  'ACT-like foregrounds, no lensing',
    'wfPR4_PR4':     'noiseless κ + PR4 Wiener (template)',
    'wfPR4_ACTPR4':  'noiseless κ + PR4 Wiener, ACT coverage',
}
RUN_COLORS = {
    'raw_FULL': 'xkcd:black', 'raw_PR4': 'xkcd:steel blue', 'raw_ACT': 'xkcd:teal',
    'obsPR4_PR4': 'xkcd:crimson', 'obsPR4_ACTPR4': 'xkcd:orange', 'noiseACT_ACT': 'xkcd:purple',
    'wfPR4_PR4': 'xkcd:dark red', 'wfPR4_ACTPR4': 'xkcd:brown',
}
CAT_COLORS = {'WH': 'xkcd:blue', 'BOSS': 'xkcd:orange'}


#%% Logger
class DualLogger(object):
    """Copy stdout to a log file, with a time stamp on every line of the log."""
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "a")
        self._bol = True
    def write(self, message):
        import time
        self.terminal.write(message)
        out = []
        for part in message.splitlines(keepends=True):
            if self._bol:
                out.append(time.strftime('[%m-%d %H:%M:%S] '))
            out.append(part)
            self._bol = part.endswith('\n')
        self.log.write(''.join(out)); self.log.flush()
    def flush(self):
        self.terminal.flush(); self.log.flush()


#%% Cosmology
def set_cosmology(kind):
    cosmo = WEBSKY_COSMO if kind == 'websky' else Planck18
    fm.Planck18 = cosmo
    vsm.Planck18 = cosmo
    print(f"[cosmo] {cosmo.name}: h={cosmo.h:.4f}, Om0={cosmo.Om0:.4f}")
    return cosmo


#%% Runs
def catalogs_of(cfg):
    vc = str(cfg['void_catalogs']).upper()
    if vc in ('BOTH', 'WH-BOSS'):
        return ['WH', 'BOSS']
    if vc not in ('WH', 'BOSS'):
        raise ValueError(f"unknown void_catalogs: {cfg['void_catalogs']} (WH | BOSS | BOTH)")
    return [vc]


def build_runs(cfg):
    S = [s.upper() for s in cfg['surveys']]
    bad = set(S) - {'FULL', 'PR4', 'ACT', 'ACT-PR4'}
    if bad:
        raise ValueError(f"unknown surveys: {bad}")
    runs = []
    if 'FULL' in S:
        runs.append(dict(key='raw_FULL', survey='FULL', field='raw', mask='full', cov=None, footprint=False))
    if 'PR4' in S:
        runs += [dict(key='raw_PR4', survey='PR4', field='raw', mask='PR4', cov=None, footprint=True),
                 dict(key='obsPR4_PR4', survey='PR4', field='obsPR4', mask='PR4', cov=None, footprint=True)]
        if cfg.get('wf_noiseless', False):
            runs.append(dict(key='wfPR4_PR4', survey='PR4', field='wfPR4', mask='PR4', cov=None, footprint=True))
    if 'ACT' in S:
        runs += [dict(key='raw_ACT', survey='ACT', field='raw', mask='ACT', cov='ACT', footprint=True),
                 dict(key='noiseACT_ACT', survey='ACT', field='noiseACT', mask='ACT', cov='ACT', footprint=True)]
    if 'ACT-PR4' in S:
        runs.append(dict(key='obsPR4_ACTPR4', survey='ACT-PR4', field='obsPR4', mask='PR4', cov='ACT',
                         footprint=True))
        if cfg.get('wf_noiseless', False):
            runs.append(dict(key='wfPR4_ACTPR4', survey='ACT-PR4', field='wfPR4', mask='PR4', cov='ACT',
                             footprint=True))
    for r in runs:
        r['full_sky'] = r['mask'] != 'ACT'          # ACT is partial sky: no rotated catalogues (as in the data)
        r['act_cov'] = r['survey'] in ('ACT', 'ACT-PR4')  # common ACT x PR4 coverage (same voids)
        r['frame'] = SURVEY_FRAME[r['survey']]
    return runs


def cat_label(cat):
    return f"WS-{cat}" if cat else "WS-ALL"


def map_label(cfg, run):
    lab = f"WS{run['field']}"
    if run['field'] == 'obsPR4':
        lab += f"s{cfg['noise_seed']}"
    lab += '_' + run['survey'].replace('-', '')
    if cfg['cosmology'] != 'websky':
        lab += f"_cosmo{cfg['cosmology']}"
    return lab


#%% Masks and footprints in the Websky frame
def _rotator(frame_in, frame_out):
    return hp.Rotator(coord=[frame_in, frame_out])


def _to_frame(m, coord_in, frame):
    if coord_in == frame:
        return m
    return _rotator(coord_in, frame).rotate_map_pixel(m)


def mask_path(cfg, which, frame, maps_dir):
    """Path of the 'full' | 'PR4' | 'ACT' mask in the requested frame (cached if rotated)."""
    if which == 'full':
        path = os.path.join(maps_dir, 'websky_fullsky_mask_ns16.fits')
        if not os.path.exists(path):
            hp.write_map(path, np.ones(hp.nside2npix(16)), overwrite=True, dtype=np.float32)
        return path
    spec = cfg['masks'][which]
    src = os.path.join(cfg['data_folder'], spec['path'])
    if not os.path.exists(src):
        raise FileNotFoundError(f"mask {which} not found: {src}")
    if spec['coord'] == frame:
        return src
    path = os.path.join(maps_dir, f"mask_{which}_in{frame}.fits")
    if os.path.exists(path) and not cfg.get('force_map', False):
        return path
    m = hp.read_map(src, dtype=np.float64)
    mr = _to_frame(m, spec['coord'], frame)
    hp.write_map(path, mr.astype(np.float32), overwrite=True, dtype=np.float32)
    print(f"[mask] {which}: {spec['coord']} -> {frame} (fsky {np.mean(m >= 0.9):.3f} -> "
          f"{np.mean(mr >= 0.9):.3f}) -> {os.path.basename(path)}")
    return path


def _footprint_points(src, cfg, frame):
    files = ([src['path'].format(k + 1) for k in range(src['n_files'])]
             if src.get('n_files') else [src['path']])
    lon, lat = [], []
    for f in files:
        d = pd.read_csv(os.path.join(cfg['data_folder'], f), sep=r'\s+', header=None,
                        skiprows=src.get('skiprows', 0), usecols=list(src['cols']), comment='#')
        lon.append(d[src['cols'][0]].values.astype(float))
        lat.append(d[src['cols'][1]].values.astype(float))
    lon, lat = np.concatenate(lon), np.concatenate(lat)
    fr = 'C' if src['frame'] in ('icrs', 'equatorial') else 'G'
    if fr != frame:
        if fr == 'C':
            c = SkyCoord(ra=lon * u.degree, dec=lat * u.degree, frame='icrs').galactic
            lon, lat = c.l.degree, c.b.degree
        else:
            c = SkyCoord(l=lon * u.degree, b=lat * u.degree, frame='galactic').icrs
            lon, lat = c.ra.degree, c.dec.degree
    print(f"[footprint]   {len(lon)} positions from {os.path.basename(files[0])}"
          f"{' (+%d files)' % (len(files) - 1) if len(files) > 1 else ''}")
    occ = np.zeros(hp.nside2npix(src['nside']))
    occ[hp.ang2pix(src['nside'], lon, lat, lonlat=True)] = 1.0
    occ = fm.fill_small_holes(occ)                   # same criterion as the data (fm.survey_footprint)
    F = hp.ud_grade(occ, nside_out=cfg['footprint_nside'])
    return np.where(F > 0, 1.0, 0.0)


def build_footprint(cfg, cat, frame, maps_dir):
    path = os.path.join(maps_dir, f"footprint_{cat}_in{frame}_ns{cfg['footprint_nside']}.fits")
    if os.path.exists(path) and not cfg.get('force_map', False):
        print(f"[footprint] {cat} ({frame}): cached {os.path.basename(path)}")
        return hp.read_map(path, dtype=np.float64), path
    src = cfg['footprint_sources'][cat]
    print(f"[footprint] {cat} in {frame} ({src['kind']})")
    if src['kind'] == 'points':
        F = _footprint_points(src, cfg, frame)
    else:
        m = hp.read_map(os.path.join(cfg['data_folder'], src['path']), dtype=np.float64)
        F = (hp.ud_grade(_to_frame(m, src.get('coord', 'G'), frame), cfg['footprint_nside']) > 0.5).astype(float)
    hp.write_map(path, F.astype(np.float32), overwrite=True, dtype=np.float32)
    print(f"[footprint] {cat} ({frame}): fsky={F.mean():.3f} ({F.mean() * 41253:.0f} deg2)")
    return F, path


def plot_geometry(F, mask_files, out_png, title):
    """Visual check in the Websky frame: void footprint and map masks."""
    try:
        ns = hp.get_nside(F)
        show = 2.0 * (F > 0.5)
        for mf in mask_files:
            m = hp.ud_grade(hp.read_map(mf, dtype=np.float64), ns)
            show = show + np.where(m >= 0.9, 1.0, 0.0)
            print(f"[footprint]   footprint & {os.path.basename(mf)}: "
                  f"{np.mean((F > 0.5) & (m >= 0.9)) * 41253:.0f} deg2")
        hp.mollview(show, title=title, cmap='Greys', cbar=False)
        hp.graticule(dpar=30, dmer=60, alpha=0.4)
        plt.savefig(out_png, dpi=150, bbox_inches='tight'); plt.close('all')
    except Exception as e:
        print(f"[footprint] (could not plot: {e})")


#%% Catalogues
def _read_websky_raw(path):
    df = pd.read_csv(path, sep=r'\s+', header=None, comment='#')
    df.columns = list(range(df.shape[1]))
    return df


def _to_pipeline(raw, cols):
    ncol = raw.shape[1]
    out = pd.DataFrame(index=raw.index)
    for name in PIPELINE_COLS:
        j = cols.get(name)
        if j is None:
            out[name] = 2.0 if name == 'completeness' else np.nan
        else:
            if j >= ncol:
                raise ValueError(f"websky_cols['{name}']={j} but the file has {ncol} columns")
            out[name] = raw[j].astype(float).values
    return out


def column_summary(raw, label):
    print(f"[catalog] Column summary of {label} (N={len(raw)}):")
    for j in raw.columns:
        v = raw[j].values.astype(float)
        print(f"   col {j:2d}: min={np.nanmin(v):12.5g}  med={np.nanmedian(v):12.5g}  "
              f"max={np.nanmax(v):12.5g}  n_unique(<=2e4 rows)={len(np.unique(v[:20000]))}")


def hp_free_ang2vec(l_deg, b_deg):
    lo, la = np.radians(l_deg), np.radians(b_deg)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def geometry_check(df, cosmo, label, tol_deg=1e-3, tol_chi=1e-3):
    xyz = df[['x', 'y', 'z_cart']].values
    r = np.linalg.norm(xyz, axis=1)
    cosang = np.clip(np.sum(hp_free_ang2vec(df['l'].values, df['b'].values) * xyz / r[:, None], axis=1), -1, 1)
    dang = np.degrees(np.arccos(cosang))
    chi = cosmo.comoving_distance(df['z'].values).value * cosmo.h
    with np.errstate(divide='ignore', invalid='ignore'):
        rel = r / chi - 1.0
        ok_a, ok_c = np.nanmax(dang) < tol_deg, np.nanmax(np.abs(rel)) < tol_chi
    print(f"[geom] {label}: max sep((l,b),xyz)={np.nanmax(dang):.2e} deg | "
          f"|xyz|/chi(z)-1: max|.|={np.nanmax(np.abs(rel)):.2e}  -> {'OK' if (ok_a and ok_c) else 'FAILED'}")
    if not (ok_a and ok_c):
        raise ValueError(f"[geom] {label}: (l,b,z) are not consistent with (x,y,z_cart): check "
                         f"'websky_cols' / 'cosmology'.")
    return True


def _delta_cut(df, delta_value):
    if delta_value is None:
        return df
    if df['delta_23'].isna().all():
        raise ValueError("delta_value is set but websky_cols['delta_23'] is None")
    return df[df['delta_23'] > delta_value] if delta_value >= 0 else df[df['delta_23'] < delta_value]


def rotate_voids(df, frame):
    """(l,b) and (x,y,z_cart) from the native Websky frame to the requested frame, with the
    same rotation as the maps (3D distances, used by the merging, are unchanged)."""
    if frame == NATIVE_FRAME or len(df) == 0:
        return df
    rot = _rotator(NATIVE_FRAME, frame)
    lon, lat = rot(df['l'].values, df['b'].values, lonlat=True)
    df = df.copy()
    df['l'], df['b'] = np.mod(lon, 360.0), lat
    xyz = df[['x', 'y', 'z_cart']].values @ np.asarray(rot.mat).T
    df['x'], df['y'], df['z_cart'] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    return df


def _footprint_cut(df, F, cfg, label, cat):
    if F is None or len(df) == 0:
        return df
    cov = fm.disc_coverage(df['l'].values, df['b'].values, df['z'].values,
                           df['R_void'].values, F, cfg['footprint_rv_frac'])
    keep = cov >= cfg['footprint_min_cov']
    print(f"[footprint] {label}: {keep.sum()}/{len(df)} voids inside {cat}")
    return df[keep]


def prepare_catalogs(cfg, cosmo, out_dir, F=None, cat=None, rot_to=None):
    """Catalogues in the pipeline format (always regenerated).
    rot_to=None: native positions; rot_to='C': voids rotated from NATIVE_FRAME to C."""
    frame = rot_to or NATIVE_FRAME
    os.makedirs(out_dir, exist_ok=True)
    wf, cols, n_seeds = cfg['websky_folder'], cfg['websky_cols'], cfg.get('N_seeds')
    template = os.path.join(out_dir, 'websky_{:03d}.dat')
    single = os.path.join(out_dir, 'websky_single.dat')
    if n_seeds is None:
        src = os.path.join(wf, cfg['single_file'])
        raw = _read_websky_raw(src)
        column_summary(raw, os.path.basename(src))
        df = _to_pipeline(raw, cols)
        geometry_check(df, cosmo, os.path.basename(src))
        df = rotate_voids(df, frame)
        if frame != NATIVE_FRAME:
            geometry_check(df, cosmo, os.path.basename(src) + f' [rotated to {frame}]')
        n0 = len(df)
        if cols.get('completeness') is not None:
            df = df[df['completeness'] > 1.9]
        df = _delta_cut(df, cfg.get('delta_value'))
        df = _footprint_cut(df, F, cfg, os.path.basename(src), cat)
        print(f"[catalog] {os.path.basename(src)}: {n0} -> {len(df)} voids")
        np.savetxt(single, df[['R_void', 'l', 'b', 'z']].values, fmt='%.6f')
        return single, template
    files = sorted(glob.glob(os.path.join(wf, cfg['seed_glob'])))
    if len(files) < n_seeds:
        raise FileNotFoundError(f"N_seeds={n_seeds} but '{cfg['seed_glob']}' matches {len(files)} files")
    files = files[:n_seeds]
    print(f"[catalog] {n_seeds} seeds: {os.path.basename(files[0])} ... {os.path.basename(files[-1])}")
    for k, src in enumerate(files):
        raw = _read_websky_raw(src)
        if k == 0:
            column_summary(raw, os.path.basename(src))
        df = _to_pipeline(raw, cols)
        geometry_check(df, cosmo, os.path.basename(src))
        df = rotate_voids(df, frame)
        if frame != NATIVE_FRAME and k == 0:
            geometry_check(df, cosmo, os.path.basename(src) + f' [rotated to {frame}]')
        df = _footprint_cut(df, F, cfg, os.path.basename(src), cat)
        np.savetxt(template.format(k + 1), df[PIPELINE_COLS].values, fmt='%.6f')
    return single, template


#%% Maps
def _read_cols(path):
    d = np.loadtxt(path)
    return d[:, 0].astype(int), d


def kappa_raw_alm(cfg, maps_dir):
    """Websky convergence map -> alm (L <= lmax, L < 2 set to zero). Cached."""
    src = os.path.join(cfg['websky_folder'], cfg['kappa_file'])
    base = os.path.splitext(os.path.basename(src))[0]
    ptag = '_pwdec' if cfg['deconvolve_pixwin'] else ''
    path = os.path.join(maps_dir, f"websky_{base}_alm_lmax{cfg['lmax']}_it{cfg['map2alm_iter']}{ptag}.fits")
    if os.path.exists(path) and not cfg.get('force_map', False):
        print(f"[map] kappa raw: cached {os.path.basename(path)}")
        return path
    print(f"[map] kappa raw: reading {src} ...")
    m = hp.read_map(src, field=0, dtype=np.float64)
    nside_in = hp.get_nside(m)
    lmax = min(cfg['lmax'], 3 * nside_in - 1)
    print(f"[map] nside_in={nside_in}, mean={np.mean(m):.3e}, std={np.std(m):.3e}, lmax={lmax}")
    alm = hp.map2alm(m, lmax=lmax, iter=cfg['map2alm_iter'])
    del m
    fl = np.ones(lmax + 1); fl[:2] = 0.0
    if cfg['deconvolve_pixwin']:
        fl[2:] /= hp.pixwin(nside_in, lmax=lmax)[2:]
    hp.write_alm(path, hp.almxfl(alm, fl), overwrite=True)
    return path


def kappa_obsPR4_alm(cfg, raw_path, maps_dir):
    """Noiseless alm + a Gaussian realization of the PR4 reconstruction noise N_L (the Wiener
    filter is applied later by the pipeline, as for the data)."""
    nfile = os.path.join(cfg['data_folder'], cfg['pr4_noise_file'])
    L, d = _read_cols(nfile)
    if d.shape[1] < 3:
        raise ValueError(f"{nfile}: 3 columns expected (L, N_L, C_L+N_L) for noise and Wiener filter")
    path = raw_path.replace('.fits', f"_noisePR4s{cfg['noise_seed']}.fits")
    if os.path.exists(path) and not cfg.get('force_map', False):
        print(f"[map] kappa obsPR4: cached {os.path.basename(path)}")
        return path, nfile
    alm = hp.read_alm(raw_path)
    lmax = hp.Alm.getlmax(len(alm))
    NL = np.zeros(lmax + 1)
    ok = L <= lmax
    NL[L[ok]] = d[ok, 1]
    NL[:2] = 0.0
    if L.max() < lmax:
        print(f"[map] (!) {os.path.basename(nfile)} stops at L={L.max()} < lmax={lmax}")
    np.random.seed(cfg['noise_seed'])
    hp.write_alm(path, alm + hp.synalm(NL, lmax=lmax), overwrite=True)
    print(f"[map] kappa obsPR4: + N_L noise from {os.path.basename(nfile)} (seed={cfg['noise_seed']})")
    return path, nfile


def alm_in_frame(path, frame, force=False):
    """alm from the native frame to the requested frame (same rotation as the voids). Cached."""
    if frame == NATIVE_FRAME:
        return path
    out = path.replace('.fits', f'_in{frame}.fits')
    if os.path.exists(out) and not force:
        print(f"[map] {os.path.basename(out)}: cached")
        return out
    alm = hp.read_alm(path)
    hp.write_alm(out, _rotator(NATIVE_FRAME, frame).rotate_alm(alm), overwrite=True)
    print(f"[map] {os.path.basename(path)}: alm rotated {NATIVE_FRAME} -> {frame}")
    return out


def decide_act_rotation(cfg, fg_path, act_mask_path, raw_alm_path):
    """
    Relation between the ACT-like foreground map (equatorial) and the native Websky frame:
    'identity' (the native frame was used as equatorial) or 'rotate' (rotated G -> C).
    'auto' correlates the foreground map with the Websky convergence and tSZ maps (L in
    [100, 1000], inside the ACT mask) under both hypotheses: the reconstructed foregrounds
    trace the simulated structure, so only the right hypothesis gives a significant
    correlation. Returns True if voids and convergence must be rotated to C.
    """
    mode = cfg.get('act_native_mode', 'auto')
    if mode in ('identity', 'rotate'):
        print(f"[act-frame] act_native_mode='{mode}' (set in the configuration)")
        return mode == 'rotate'
    if mode != 'auto':
        raise ValueError(f"unknown act_native_mode: {mode}")
    k = hp.read_map(fg_path, dtype=np.float64)
    ns = hp.get_nside(k)
    msk = (hp.ud_grade(hp.read_map(act_mask_path, dtype=np.float64), ns) >= 0.9).astype(float)
    lmax = min(1000, 3 * ns - 1)
    tracers = {}
    alm = hp.read_alm(raw_alm_path)
    l0 = hp.Alm.getlmax(len(alm))
    tracers['kappa Websky'] = hp.resize_alm(alm, l0, l0, lmax, lmax) if l0 > lmax else alm
    tpath = os.path.join(cfg['websky_folder'], cfg.get('tsz_check_map') or '')
    if cfg.get('tsz_check_map') and os.path.exists(tpath):
        tracers['tSZ Websky'] = hp.map2alm(hp.ud_grade(hp.read_map(tpath, dtype=np.float64), ns), lmax=lmax)
    L = np.arange(lmax + 1)
    sel = L >= 100
    sigma = 1.0 / np.sqrt(np.sum(2 * L[sel] + 1) * msk.mean())   # noise of r without correlation
    ckk = hp.anafast(k * msk, lmax=lmax)
    rot = _rotator(NATIVE_FRAME, 'C')
    score = {'identity': 0.0, 'rotate': 0.0}
    for name, a in tracers.items():
        r = {}
        for hyp, aa in (('identity', a), ('rotate', rot.rotate_alm(a))):
            m = hp.alm2map(aa, ns, lmax=lmax) * msk
            cxy = hp.anafast(k * msk, m, lmax=lmax)
            cyy = hp.anafast(m, lmax=lmax)
            r[hyp] = np.sum(cxy[sel]) / np.sqrt(np.sum(ckk[sel]) * np.sum(cyy[sel]))
            score[hyp] += abs(r[hyp]) / sigma
        print(f"[act-frame] foregrounds x {name:13s}: r(not rotated)={r['identity']:+.4f}  "
              f"r(rotated G->C)={r['rotate']:+.4f}   (noise ~{sigma:.4f})")
    best = max(score, key=score.get)
    other = 'rotate' if best == 'identity' else 'identity'
    if score[best] < 5 * len(tracers) or score[best] < 3 * score[other]:
        raise ValueError("[act-frame] the correlation does not separate the two hypotheses; set "
                         "'act_native_mode' to 'identity' or 'rotate' by hand.")
    print(f"[act-frame] -> '{best}': " + ("voids and kappa ROTATED G->C for ACT/ACT-PR4" if best == 'rotate'
                                         else "voids and kappa NOT rotated for ACT/ACT-PR4 (native = C)"))
    return best == 'rotate'


#%% Websky as a catalogue and a map of the pipeline
def install_websky(cat_spec, map_spec, cov_specs=None):
    """Register 'WEBSKY' as a void catalogue and as a map; cov_specs = {key: mask spec}."""
    orig_cat, orig_map = _ORIG_SPECS
    cov_specs = {k.upper(): v for k, v in (cov_specs or {}).items()}

    def _cat(catalog, data_folder):
        if str(catalog).upper() == 'WEBSKY':
            return dict(cat_spec)
        return orig_cat(catalog, data_folder)

    def _map(cmb_map, data_folder, act_smooth_arcmin=0.0):
        key = str(cmb_map).upper()
        if key == 'WEBSKY':
            return dict(map_spec)
        if key in cov_specs:
            return dict(cov_specs[key])
        return orig_map(cmb_map, data_folder, act_smooth_arcmin)

    s1._catalog_spec, s1._map_spec = _cat, _map


def uninstall_websky():
    s1._catalog_spec, s1._map_spec = _ORIG_SPECS


#%% Saved results
def _resolve_pkl(path):
    if os.path.isdir(path):
        found = sorted(glob.glob(os.path.join(path, 'Data_FullRun_*.pkl')))
        if len(found) != 1:
            raise FileNotFoundError(f"{path}: {len(found)} Data_FullRun_*.pkl files (1 expected)")
        return found[0]
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


def _pick(results, prefer=('merged', 'concat', 'single')):
    for kind in prefer:
        for r in results:
            if r.get('catalog') == kind and int(r.get('bin_id', 0)) == 0:
                return r
    return results[0]


def _index_path(cfg):
    return os.path.join(cfg['output_folder'], 'lensing', f"websky_runs_index_{_sel_tag(cfg)}.json")


def load_saved_websky(cfg, runs, cats):
    """{(cat|'ALL', run_key): {'res','pkl','run'}} from the index written by main()."""
    idx_path = _index_path(cfg)
    if not os.path.exists(idx_path):
        print(f"[load] (!) {idx_path} does not exist: run first with compare_only=False")
        return {}
    with open(idx_path) as f:
        index = json.load(f)
    out = {}
    for run in runs:
        for cat in (cats if run['footprint'] else [None]):
            key = (cat or 'ALL', run['key'])
            pkl = index.get('|'.join(key))
            if not pkl or not os.path.exists(pkl):
                print(f"[load] (!) no saved run for {key}")
                continue
            with open(pkl, 'rb') as f:
                res = _pick(pickle.load(f)['results'])
            out[key] = {'res': res, 'pkl': pkl, 'run': run}
            print(f"[load] {key} <- {os.path.basename(os.path.dirname(pkl))}")
    return out


#%% Data
_SEL_KEYS = ('zmin', 'zmax', 'rmin', 'rmax', 'max_Rvoid', 'Rvoid_bin', 'binning_mode', 'n_bins',
             'delta_value', 'N_seeds', 'seed_mode', 'merge_eps_mpch', 'merge_min_frac',
             'min_footprint_coverage', 'random_pool', 'bkg_mode')
_DATA_TARGET = {'PR4': ('PLANCK_PR4', ''), 'ACT-PR4': ('PLANCK_PR4', ACT_COV_TAG), 'ACT': ('ACT', ACT_COV_TAG)}


def _same(a, b):
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return list(a or []) == list(b or [])
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-9 * max(1.0, abs(b))
    return a == b


def find_data_run(cfg, cat, survey):
    """Most recent Data_FullRun_*.pkl of the data with the same selection as Websky."""
    map_label, cov_tag = _DATA_TARGET[survey]
    best = None
    for pkl in glob.glob(os.path.join(cfg['data_results'], '*', 'Data_FullRun_*.pkl')):
        try:
            with open(pkl, 'rb') as f:
                par = pickle.load(f).get('parameters', {})
        except Exception:
            continue
        if par.get('catalog_label') != cat or par.get('map_label') != map_label:
            continue
        if (par.get('coverage_tag') or '') != cov_tag:
            continue
        if not all(_same(par.get(k), cfg.get(k)) for k in _SEL_KEYS):
            continue
        if s1.profile_method_of(par) != s1.profile_method_of(cfg):      # older runs: 'stamp'
            continue
        if best is None or os.path.getmtime(pkl) > os.path.getmtime(best):
            best = pkl
    if best is None:
        print(f"[compare] (!) no data run {cat} x {map_label}"
              f"{' (cov ' + cov_tag + ')' if cov_tag else ''} with the same selection in {cfg['data_results']}")
    return best


def _load_data(path):
    pkl = _resolve_pkl(path)
    with open(pkl, 'rb') as f:
        dd = pickle.load(f)
    return {'res': _pick(dd['results']), 'pkl': pkl, 'par': dd.get('parameters', {})}


def _data_for(cfg, cat, survey):
    spec = ((cfg.get('compare_data') or {}).get(cat) or {}).get(survey)
    if not spec:
        return None
    path = find_data_run(cfg, cat, survey) if spec == 'auto' else spec
    if not path:
        return None
    D = _load_data(path)
    print(f"[compare] {cat}/{survey}: data <- {os.path.basename(os.path.dirname(D['pkl']))}")
    return D


#%% Figures
def _band(ax, res, color, label, scale=1e3, ls='-'):
    r = np.asarray(res['r_frac'])
    ns = fm.net_signal(res)
    sig = ns['band'] if ns['band'] is not None else np.zeros_like(ns['net'])
    ax.fill_between(r, (ns['net'] - sig) * scale, (ns['net'] + sig) * scale, color=color, alpha=0.22)
    ax.plot(r, ns['net'] * scale, ls, color=color, lw=1.8, label=f"{label} (N={res.get('n_voids', '?')})")


def _frame_axes(ax, cfg, ylabel=r'$\kappa_{\rm net}\;[10^{-3}]$'):
    ax.axhline(0, color='k', ls=':', alpha=0.6); ax.axvline(1, color='gray', ls='--', alpha=0.6)
    ax.set_ylabel(ylabel); ax.grid(alpha=0.25); ax.set_xlim(-0.1, cfg['max_Rvoid'] + 0.1)


def _sel_tag(cfg, with_match=True):
    return (f"{s1._seed_tag(cfg)}_z{cfg['zmin']:g}-{cfg['zmax']:g}_r{cfg['rmin']:g}-{cfg['rmax']:g}_"
            f"{s1._delta_label(cfg.get('delta_value'))}_bkg{cfg.get('bkg_mode', 'randoms').replace('+', '')}"
            f"{s1._method_tag(cfg)}" + (match_tag(cfg) if with_match else ''))


#%% Websky subsample matched to the data
_DATA_COV_KEYS = {'PR4': ['PLANCK_PR4'], 'ACT-PR4': ['PLANCK_PR4', 'ACT'], 'ACT': ['PLANCK_PR4', 'ACT']}
_MATCH_SHORT = {'R_void': 'R', 'z': 'z', 'delta_23': 'd23', 'delta_int': 'dint'}
_REF_CACHE, _MATCH_PLOTTED = {}, set()


def _match_cfg(cfg):
    m = cfg.get('match_to_data', MATCH_TO_DATA) or {}
    return m if m.get('enable') else None


def match_tag(cfg):
    m = _match_cfg(cfg)
    if m is None:
        return ''
    cols = ''.join(_MATCH_SHORT.get(c, c) for c in m['cols'])
    nt = m.get('n_target', 'data')
    return f"_match{cols}-N{nt}-d{m.get('draw_seed', 0)}"


def match_applies(cfg, run):
    return _match_cfg(cfg) is not None and run['footprint'] and run['survey'] in _DATA_COV_KEYS


def data_reference(cfg, cat, survey):
    """
    Data sample (cat x survey) with the same selection and coverage as the data run compared
    with Websky (same loader as the pipeline, with the Planck 2018 cosmology of the data).
    """
    key = (cat, survey)
    if key in _REF_CACHE:
        return _REF_CACHE[key]
    keys = _DATA_COV_KEYS[survey]
    prev = (fm.Planck18, vsm.Planck18, s1._catalog_spec, s1._map_spec)
    fm.Planck18 = vsm.Planck18 = Planck18
    s1._catalog_spec, s1._map_spec = _ORIG_SPECS
    try:
        cov_frac, labels = s1._coverage_region(keys, cfg['data_folder'], cfg.get('coverage_nside', 256),
                                               cfg.get('act_smooth_arcmin', 0.0))
        smp = s1.load_void_samples(cfg, s1._catalog_spec(cat, cfg['data_folder']), cov_frac)
    finally:
        fm.Planck18, vsm.Planck18, s1._catalog_spec, s1._map_spec = prev
    ref = smp['merged'] if smp['merged'] is not None else smp['single']
    if ref is None:
        raise ValueError("match_to_data needs seed_mode='merge' or a single catalogue (not 'concat')")
    print(f"[match] reference: data {cat}, coverage {'x'.join(labels)} -> N={len(ref)}")
    pkl = find_data_run(cfg, cat, survey)
    if pkl:
        with open(pkl, 'rb') as f:
            n_run = _pick(pickle.load(f)['results']).get('n_voids')
        print(f"[match]   data run {os.path.basename(os.path.dirname(pkl))}: N={n_run}"
              + ('  OK' if n_run == len(ref) else '  (!) DIFFERENT: check the selection/coverage'))
    _REF_CACHE[key] = ref
    return ref


def plot_match(ws_all, ws_m, ref, cols, out_png, title):
    show = list(dict.fromkeys(['R_void', 'z'] + [c for c in cols if c in ref.columns]))
    show = [c for c in show if c in ws_all.columns and c in ref.columns]
    fig, axes = plt.subplots(1, len(show), figsize=(5 * len(show), 3.8), squeeze=False)
    for ax, c in zip(axes[0], show):
        lo = min(ws_all[c].min(), ref[c].min()); hi = max(ws_all[c].max(), ref[c].max())
        bins = np.linspace(lo, hi, 26)
        ax.hist(ws_all[c], bins, histtype='step', ls='--', color='xkcd:orange', lw=1.5,
                label=f'Websky, whole coverage (N={len(ws_all)})')
        ax.hist(ws_m[c], bins, histtype='step', color='xkcd:orange', lw=2, label=f'Websky, matched (N={len(ws_m)})')
        ax.hist(ref[c], bins, histtype='step', color='xkcd:blue', lw=2, label=f'Data (N={len(ref)})')
        ax.set_xlabel({'R_void': r'$R_v\ [h^{-1}{\rm Mpc}]$'}.get(c, c))
        ax.set_title(c + ('  (matched)' if c in cols else '  (not matched)'), fontsize=10)
        ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel('N'); axes[0, 0].legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.savefig(out_png, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f"[match] {out_png}")


def _install_match(cfg, cat, survey, out_dir):
    """Replace the pipeline void loader by one that subsamples the final Websky sample."""
    m = _match_cfg(cfg)
    ref = data_reference(cfg, cat, survey)
    orig = s1.load_void_samples
    nt = m.get('n_target', 'data')

    def _load(config, cat_spec, cov_frac):
        out = orig(config, cat_spec, cov_frac)
        which = 'merged' if out['merged'] is not None else 'single'
        if out[which] is None or str(config.get('seed_mode', 'merge')) == 'both':
            raise ValueError("match_to_data: use seed_mode='merge' (or a single catalogue); with "
                             "'concat'/'both' the per-seed stacks would not be matched")
        ws_all = out[which]
        sub, info = match_distribution(ws_all, ref, cols=m['cols'], n_bins=m.get('n_bins', 10),
                                       n_target='ref' if nt == 'data' else nt, seed=m.get('draw_seed', 0),
                                       on_short=m.get('on_short', 'shrink'), label=f' {cat}/{survey}')
        out[which] = sub
        tag = f"{cat}_{survey.replace('-', '')}{match_tag(cfg)}"
        np.savetxt(os.path.join(out_dir, f"websky_matched_{tag}.dat"),
                   sub[['R_void', 'l', 'b', 'z']].values, fmt='%.6f', header='R_void l b z (frame of the run)')
        if tag not in _MATCH_PLOTTED:
            plot_match(ws_all, sub, ref, m['cols'], os.path.join(out_dir, f"Hist_match_{tag}.png"),
                       f"{cat} | {survey} | {match_tag(cfg).lstrip('_')}")
            _MATCH_PLOTTED.add(tag)
        return out

    s1.load_void_samples = _load
    return orig


def plot_overview(ws, cfg, cats, out_dir):
    """Websky runs: noiseless convergence (top) and observed-like maps (bottom); one column per catalogue."""
    cols = []
    for cat in cats:
        top = [k for k in ('raw_FULL', 'raw_PR4', 'raw_ACT') if (cat if k != 'raw_FULL' else 'ALL', k) in ws]
        bot = [k for k in ('obsPR4_PR4', 'obsPR4_ACTPR4', 'noiseACT_ACT') if (cat, k) in ws]
        if top or bot:
            cols.append((cat, top, bot))
    if not cols:
        return
    fig, axes = plt.subplots(2, len(cols), figsize=(7 * len(cols), 8), sharex=True, sharey='row',
                             squeeze=False, gridspec_kw={'hspace': 0.08, 'wspace': 0.06})
    for j, (cat, top, bot) in enumerate(cols):
        for k in top:
            _band(axes[0, j], ws[(cat if k != 'raw_FULL' else 'ALL', k)]['res'], RUN_COLORS[k], RUN_NAMES[k])
        for k in bot:
            _band(axes[1, j], ws[(cat, k)]['res'], RUN_COLORS[k], RUN_NAMES[k])
        for i, t in enumerate(('noiseless κ (no noise, no filter)', 'as observed')):
            _frame_axes(axes[i, j], cfg, ylabel=r'$\kappa_{\rm net}\;[10^{-3}]$' if j == 0 else '')
            axes[i, j].legend(fontsize=8, loc='lower right')
            axes[i, j].set_title(f"footprint {cat} | {t}" if i == 0 else t, fontsize=10)
        axes[1, j].set_xlabel(r'$r/R_v$')
    fig.suptitle(f"Websky | bands: random scatter | {fm.bkg_text(ws[next(iter(ws))]['res'])}", fontsize=11)
    out = os.path.join(out_dir, f"Websky_overview_{'-'.join(c[0] for c in cols)}_{_sel_tag(cfg)}.pdf")
    fig.savefig(out, dpi=200, bbox_inches='tight'); plt.close(fig)
    print(f"[plot] {out}")


def _check_r(a, b, what):
    ok = np.allclose(np.asarray(a['r_frac']), np.asarray(b['r_frac']))
    if not ok:
        print(f"[compare] (!) different r_frac in {what}: check max_Rvoid/Rvoid_bin. Skipped.")
    return ok


def compare_pr4_like(ws, cfg, cats, survey, out_dir):
    """
    PR4 or ACT-PR4: noiseless and PR4-like Websky profiles, and the data if a run with the same
    selection exists (then also the chi^2 of data versus Websky). One column per catalogue.
      PR4     : data = PLANCK_PR4 on its own coverage (cmb_map='PLANCK_PR4'; group runs such
                as 'All_Planck' use a different coverage and are not comparable)
      ACT-PR4 : data = PLANCK_PR4 on the ACT x PR4 coverage (cmb_map='ACT-PR4')
    """
    obs_key = 'obsPR4_PR4' if survey == 'PR4' else 'obsPR4_ACTPR4'
    ref_keys = ['raw_PR4', 'raw_FULL'] if survey == 'PR4' else ['raw_ACT']
    cols = []
    for cat in cats:
        if (cat, obs_key) not in ws:
            print(f"[compare] (!) {cat}/{survey}: Websky run {obs_key} missing")
            continue
        D = _data_for(cfg, cat, survey)
        if D is not None and not _check_r(D['res'], ws[(cat, obs_key)]['res'], f"{cat}/{survey}"):
            D = None
        if D is None:
            print(f"[compare] {cat}/{survey}: Websky only (no comparable data run)")
        cols.append((cat, D))
    if not cols:
        return
    fig, axes = plt.subplots(2, len(cols), figsize=(7.5 * len(cols), 7), sharex=True, squeeze=False,
                             gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.05, 'wspace': 0.12})
    for j, (cat, D) in enumerate(cols):
        ax, axr = axes[0, j], axes[1, j]
        W = ws[(cat, obs_key)]
        r = np.asarray(W['res']['r_frac'])
        NW = fm.net_signal(W['res'])
        for k in ref_keys:
            kk = ('ALL' if k == 'raw_FULL' else cat, k)
            if kk in ws:
                _band(ax, ws[kk]['res'], RUN_COLORS[k], RUN_NAMES[k], ls='--')
        _band(ax, W['res'], RUN_COLORS[obs_key], RUN_NAMES[obs_key])
        if D is not None:
            ND = fm.net_signal(D['res'])
            sd = np.sqrt(np.diag(ND['cov_rand']))
            sw = np.sqrt(np.diag(NW['cov_rand']))
            ax.errorbar(r, ND['net'] * 1e3, yerr=sd * 1e3, fmt='o-', color='k', capsize=3, zorder=5,
                        label=f"Data {cat} x {D['par'].get('map_label', survey)} (N={D['res'].get('n_voids', '?')})")
            ch = fm.chi2_profile(D['res'], W['res'])
            print(f"[chi2] {cat}/{survey} data vs {RUN_NAMES[obs_key]}: {ch['msg']}")
            with np.errstate(divide='ignore', invalid='ignore'):
                axr.plot(r, (ND['net'] - NW['net']) / np.sqrt(sd ** 2 + sw ** 2), 'o-',
                         color=RUN_COLORS[obs_key])
            tag = f"{cat}_{survey.replace('-', '')}_{_sel_tag(cfg)}"
            fm.plot_chi2(ch, os.path.join(out_dir, f"Chi2_WebskyVsData_{tag}.pdf"),
                         f"Data {cat} x {survey} vs {RUN_NAMES[obs_key]}  |  random covariance")
        else:
            axr.text(0.5, 0.5, 'no data run with the same selection', ha='center', va='center',
                     transform=axr.transAxes, color='gray', fontsize=9)
        _frame_axes(ax, cfg, ylabel=r'$\kappa_{\rm net}\;[10^{-3}]$' if j == 0 else '')
        ax.legend(fontsize=8, loc='lower right'); ax.set_title(f"{cat} | {survey}", fontsize=11)
        for y in (-2, 2):
            axr.axhline(y, color='gray', ls='--', alpha=0.7)
        axr.axhline(0, color='k', alpha=0.5); axr.set_ylim(-5, 5); axr.grid(alpha=0.25)
        axr.set_xlabel(r'$r/R_v$')
        if j == 0:
            axr.set_ylabel(r'$\Delta/\sigma_{\rm rand}$')
    out = os.path.join(out_dir, f"WebskyVsData_{'-'.join(c[0] for c in cols)}_{survey.replace('-', '')}_{_sel_tag(cfg)}.pdf")
    fig.savefig(out, dpi=200, bbox_inches='tight'); plt.close(fig)
    print(f"[compare] {out}")


def compare_act(ws, cfg, cats, out_dir):
    """ACT: data vs the lensing-free ACT-like foreground map and the noiseless convergence; ratio of
    the random scatters; chi^2 of the foreground profile against zero."""
    cols = [cat for cat in cats if (cat, 'noiseACT_ACT') in ws]
    for cat in set(cats) - set(cols):
        print(f"[compare] (!) {cat}/ACT: run noiseACT_ACT missing")
    if not cols:
        return
    fig, axes = plt.subplots(2, len(cols), figsize=(7.5 * len(cols), 7), sharex=True, squeeze=False,
                             gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.05, 'wspace': 0.12})
    for j, cat in enumerate(cols):
        ax, axr = axes[0, j], axes[1, j]
        Wn = ws[(cat, 'noiseACT_ACT')]
        r = np.asarray(Wn['res']['r_frac'])
        NN = fm.net_signal(Wn['res'])
        D = _data_for(cfg, cat, 'ACT')
        if D is not None and _check_r(D['res'], Wn['res'], f"{cat}/ACT"):
            ND = fm.net_signal(D['res'])
            sd = np.sqrt(np.diag(ND['cov_rand']))
            ax.errorbar(r, ND['net'] * 1e3, yerr=sd * 1e3, fmt='o-', color='k', capsize=3, zorder=5,
                        label=f"Data {cat} x ACT (N={D['res'].get('n_voids', '?')})")
            ratio = NN['band'] / ND['band']
            axr.plot(r, ratio, 'o-', color=RUN_COLORS['noiseACT_ACT'])
            print(f"[compare] {cat}/ACT: σ_rand(Websky fg)/σ_rand(ACT data) per bin: "
                  f"min={np.nanmin(ratio):.2f} med={np.nanmedian(ratio):.2f} max={np.nanmax(ratio):.2f}")
        if (cat, 'raw_ACT') in ws:
            _band(ax, ws[(cat, 'raw_ACT')]['res'], RUN_COLORS['raw_ACT'],
                  RUN_NAMES['raw_ACT'] + ' [no ACT filter]', ls='--')
        _band(ax, Wn['res'], RUN_COLORS['noiseACT_ACT'], RUN_NAMES['noiseACT_ACT'])
        _frame_axes(ax, cfg, ylabel=r'$\kappa_{\rm net}\;[10^{-3}]$' if j == 0 else '')
        ax.legend(fontsize=8, loc='lower right'); ax.set_title(f"{cat} | ACT ({ACT_COV_TAG})", fontsize=11)
        axr.set_ylim(0, max(1.2, axr.get_ylim()[1])); axr.grid(alpha=0.25); axr.set_xlabel(r'$r/R_v$')
        if j == 0:
            axr.set_ylabel(r'$\sigma^{\rm fg}_{\rm rand}/\sigma^{\rm data}_{\rm rand}$')
        tag = f"{cat}_ACT_{_sel_tag(cfg)}"
        ch = fm.chi2_profile(Wn['res'])
        print(f"[chi2] {cat}/ACT foregrounds against 0: {ch['msg']}")
        fm.plot_chi2(ch, os.path.join(out_dir, f"Chi2_ACTforegrounds_vs0_{tag}.pdf"),
                     f"Websky: lensing-free ACT foregrounds against 0 | voids {cat} | random covariance")
    out = os.path.join(out_dir, f"WebskyVsData_{'-'.join(cols)}_ACT_{_sel_tag(cfg)}.pdf")
    fig.savefig(out, dpi=200, bbox_inches='tight'); plt.close(fig)
    print(f"[compare] {out}")


#%% Main
def run_one(cfg, run, cat, cat_spec, maps):
    lab = map_label(cfg, run)
    fr = run['frame']
    if run['field'] == 'raw':
        spec = {'kind': 'alm', 'klm': maps[('raw', fr)], 'nside': cfg['nside'], 'prefiltered': False, 'nlkk': None}
        filt = 'none'
    elif run['field'] == 'obsPR4':
        spec = {'kind': 'alm', 'klm': maps[('obsPR4', fr)], 'nside': cfg['nside'], 'prefiltered': False,
                'nlkk': maps['pr4_nlkk']}
        filt = 'wiener'
    elif run['field'] == 'wfPR4':   # noiseless alm, same W_L as the data (applied by the pipeline)
        spec = {'kind': 'alm', 'klm': maps[('raw', fr)], 'nside': cfg['nside'], 'prefiltered': False,
                'nlkk': maps['pr4_nlkk']}
        filt = 'wiener'
    else:   # noiseACT: ACT-like foreground map, already filtered as the ACT data
        spec = {'kind': 'map', 'klm': maps['noiseACT'], 'nside': maps['noiseACT_nside'], 'prefiltered': True,
                'nlkk': None}
        filt = 'none'
    spec.update(label=lab, frame='galactic', full_sky=run['full_sky'], mask=maps[('mask', run['mask'], fr)])
    cov_specs, cov_list = {}, None
    if run['act_cov']:
        for m in ('ACT', 'PR4'):
            cov_specs[COV_KEYS[m]] = {'label': f'WS{m}mask', 'kind': 'map', 'frame': 'galactic',
                                      'nside': hp.get_nside(hp.read_map(maps[('mask', m, fr)], dtype=np.float32)),
                                      'full_sky': False, 'prefiltered': True, 'klm': None,
                                      'mask': maps[('mask', m, fr)], 'nlkk': None}
        cov_list = [COV_KEYS['ACT'], COV_KEYS['PR4']]
    print(f"\n================= WEBSKY | {cat_label(cat)} | {run['key']} -> {lab} "
          f"[{filt}{', coverage ' + ACT_COV_TAG if cov_list else ''}, frame {fr}] =================")
    orig_load = None
    if match_applies(cfg, run):
        cat_spec = dict(cat_spec, label=cat_spec['label'] + match_tag(cfg))   # own folders and cache
        orig_load = _install_match(cfg, cat, run['survey'],
                                   os.path.join(cfg['output_folder'], 'catalogs'))
    install_websky(cat_spec, spec, cov_specs)
    c = dict(cfg)
    c.update(void_catalog='WEBSKY', cmb_map='WEBSKY', filter_mode=filt, coverage_map=cov_list,
             coverage_tag=ACT_COV_TAG if cov_list else None)
    try:
        return s1._run_single_map(c)
    finally:
        uninstall_websky()
        if orig_load is not None:
            s1.load_void_samples = orig_load


def main(cfg=config):
    cfg = dict(cfg)
    cats, runs = catalogs_of(cfg), build_runs(cfg)

    lens_out = os.path.join(cfg['output_folder'], 'lensing')
    maps_dir = os.path.join(cfg['output_folder'], 'maps')
    os.makedirs(lens_out, exist_ok=True); os.makedirs(maps_dir, exist_ok=True)
    sys.stdout = DualLogger(os.path.join(lens_out, 'websky_run.log'))
    print(f"\n### WEBSKY | voids={cats} | runs={[r['key'] for r in runs]} | "
          f"frames={sorted({r['frame'] for r in runs})} | compare_only={cfg.get('compare_only')} ###")
    tc.setup_main(cfg)          # main process uses <= n_workers threads

    if not cfg.get('compare_only'):
        with open(os.path.join(lens_out, 'Websky_pipeline_config.json'), 'w') as f:
            json.dump(cfg, f, indent=4, default=str)
        cosmo = set_cosmology(cfg['cosmology'])

        print("\n>>> Maps and masks")
        force = cfg.get('force_map', False)
        raw_G = kappa_raw_alm(cfg, maps_dir)
        maps = {}
        obs_G = None
        if any(r['field'] == 'obsPR4' for r in runs):
            obs_G, maps['pr4_nlkk'] = kappa_obsPR4_alm(cfg, raw_G, maps_dir)
        if any(r['field'] == 'wfPR4' for r in runs) and 'pr4_nlkk' not in maps:
            maps['pr4_nlkk'] = os.path.join(cfg['data_folder'], cfg['pr4_noise_file'])
            if _read_cols(maps['pr4_nlkk'])[1].shape[1] < 3:
                raise ValueError(f"{maps['pr4_nlkk']}: 3 columns expected (L, N_L, C_L+N_L)")
        for r in runs:
            for m in {r['mask']} | ({'ACT', 'PR4'} if r['act_cov'] else set()):
                if ('mask', m, r['frame']) not in maps:
                    maps[('mask', m, r['frame'])] = mask_path(cfg, m, r['frame'], maps_dir)

        rotate_C = False
        if any(r['frame'] == 'C' for r in runs):
            maps['noiseACT'] = os.path.join(cfg['websky_folder'], cfg['act_noise_map'])
            have_fg = os.path.exists(maps['noiseACT'])
            if any(r['field'] == 'noiseACT' for r in runs) and not have_fg:
                raise FileNotFoundError(maps['noiseACT'])
            if have_fg:
                maps['noiseACT_nside'] = hp.get_nside(hp.read_map(maps['noiseACT'], dtype=np.float32))
            if cfg.get('act_native_mode', 'auto') == 'auto' and not have_fg:
                raise ValueError("act_native_mode='auto' needs the ACT-like foreground map; set it by hand.")
            print("\n>>> Native Websky frame <-> ACT frame")
            rotate_C = decide_act_rotation(cfg, maps['noiseACT'], maps[('mask', 'ACT', 'C')], raw_G)

        for r in runs:
            fr = r['frame']
            rot = fr == 'C' and rotate_C
            if r['field'] in ('raw', 'wfPR4') and ('raw', fr) not in maps:
                maps[('raw', fr)] = alm_in_frame(raw_G, 'C', force) if rot else raw_G
            if r['field'] == 'obsPR4' and ('obsPR4', fr) not in maps:
                maps[('obsPR4', fr)] = alm_in_frame(obs_G, 'C', force) if rot else obs_G

        print("\n>>> Catalogues")
        cat_specs = {}

        def _spec(single, tpl, cat, fp_path):
            return {'label': cat_label(cat), 'seed_template': tpl, 'single_file': single,
                    'lon_col': 'l', 'lat_col': 'b', 'frame': 'galactic',      # 'galactic' = no rotation in the pipeline
                    'footprint': ({'kind': 'healpix', 'path': fp_path, 'coord': 'G'} if fp_path else None)}
        if any(not r['footprint'] for r in runs):
            single, tpl = prepare_catalogs(cfg, cosmo, os.path.join(cfg['output_folder'], 'catalogs', 'fullsky_G'))
            cat_specs[(None, 'G')] = _spec(single, tpl, None, None)
        for fr in sorted({r['frame'] for r in runs if r['footprint']}):
            for cat in cats:
                F, fp_path = build_footprint(cfg, cat, fr, maps_dir)
                plot_geometry(F, [maps[('mask', m, fr)] for m in ('PR4', 'ACT') if ('mask', m, fr) in maps],
                              os.path.join(maps_dir, f"geometry_{cat}_in{fr}.png"),
                              f"Websky in {fr}: {cat} footprint + masks")
                rot_to = 'C' if (fr == 'C' and rotate_C) else None
                single, tpl = prepare_catalogs(cfg, cosmo,
                                               os.path.join(cfg['output_folder'], 'catalogs',
                                                            f"{cat}_{fr}{'rot' if rot_to else ''}"),
                                               F, cat, rot_to=rot_to)
                cat_specs[(cat, fr)] = _spec(single, tpl, cat, fp_path)

        index = {}
        if os.path.exists(_index_path(cfg)):
            with open(_index_path(cfg)) as f:
                index = json.load(f)
        only = set(cfg.get('only_runs') or [])
        for run in runs:
            if only and run['key'] not in only:
                print(f"[run] {run['key']}: skipped (only_runs); its saved results are read")
                continue
            for cat in (cats if run['footprint'] else [None]):
                res = run_one(cfg, run, cat, cat_specs[(cat, run['frame'])], maps)
                if res is not None:
                    index['|'.join((cat or 'ALL', run['key']))] = res['pkl_path']
                    with open(_index_path(cfg), 'w') as f:
                        json.dump(index, f, indent=2)

    print("\n>>> Saved results")
    ws = load_saved_websky(cfg, runs, cats)
    if ws:
        plot_overview(ws, cfg, cats, lens_out)

    print("\n>>> Comparison with the data")
    surveys = [s.upper() for s in cfg['surveys']]
    for sv in ('PR4', 'ACT-PR4'):
        if sv in surveys:
            compare_pr4_like(ws, cfg, cats, sv, lens_out)
    if 'ACT' in surveys:
        compare_act(ws, cfg, cats, lens_out)

    if not cfg.get('compare_only'):
        with open(os.path.join(lens_out, 'SUCCESS_websky'), 'w') as f:
            f.write('Done.')
    print("\n=== FINISHED ===")
    return ws


if __name__ == "__main__":
    main()
