#!/usr/bin/env python3
"""
paper_figures.py -- figures for the WHVoidsCMB paper (CMB lensing around WH and BOSS voids).

Reads the `Data_FullRun_*.pkl` files written by S1_voids_parallel / Websky.py and builds
the paper figures in PNG and PDF. Self-contained: needs only numpy, scipy and matplotlib
(healpy/astropy/corner are NOT needed). The net profile and its errors are recomputed here with
exactly the same definitions as `Functions_module.net_signal`.

Usage
-----
    python paper_figures.py                 # every figure in CONFIG['figures']
    python paper_figures.py --figs 2 8      # only some of them
    python paper_figures.py --data_dir ... --websky_dir ... --out_dir ...

Everything that changes a figure lives in CONFIG below.

Figures (numbered as in the paper)                                          width
-------
  1  Stacked PR4 convergence around the WH voids, circles at 1 and 2 R_v.    column
  2  PR4 profiles, WH | BOSS, S/N below.                                     page
  3  ACT and PR4 on the ACT x PR4 coverage, WH | BOSS, S/N below.             page
  4  WH profiles for every Planck lensing product on their common coverage.  column
  5  Profile estimator: gnomonic stamps vs HEALPix pixels (stacked rows).     column
  6  Concatenated vs merged multi-seed catalog (needs a seed_mode='both' run). column
  7  Websky overview: noiseless, PR4-like and template, PR4 and ACT footprints. page
  8  Data vs Websky template, PR4 (WH / BOSS rows), residual below.          column
  9  Data vs Websky template, ACT x PR4 coverage (WH / BOSS rows).           column
 10  Profile fits (HSW, P13): WH x PR4 | BOSS x PR4, residuals below.        page
 11  Posteriors of delta_c and r_s (half-violins + median, 68%), every case.   column
 12  68/95% contours of WH x PR4 with the Websky fits (needs the chains).     page

Colours are fixed across figures: data PR4 black, ACT vermillion, PR4 on the ACT coverage
blue; the Websky TEMPLATE (noiseless kappa + PR4 Wiener filter) is always bluish green, the
PR4-like Websky map sky blue, the noiseless unfiltered Websky reddish purple.

Fits (Figs 10-12): Franco's files in CONFIG['fits']['dir'] (Results/fitted_profiles), found
with CONFIG['fits']['pattern'] (default 'fitprofile_CMB_{case}_*.dat', case e.g. 'WH_PLANCK'):
    6 columns: r, fit_P13, fit_HSW (100 points, to draw the curves) | r_res, residual_P13,
    residual_HSW (the 18 bins, padded with nan), residual = data - model in kappa units;
    footer: '# P13' / '# HSW' blocks with '# name = median +/- -lo, hi' (16/84% - median),
    '(fixed)' parameters and '# chi^2 = ...'.
  The data the fit used are reconstructed as model(r_res) + residual and compared with the run
  drawn in the panel: a WARNING is issued if they differ (the fit and the figure would not be
  on the same voids/mask). The chi^2 of each fit is recomputed with C^rand (Hartlap) and the
  number of free parameters, and written to figure_stats.txt next to the one in the file.
  Posterior samples (Figs 11-12): Franco's emcee HDF5 files fitting_<case>_*.hdf5 in
  <fits dir>/chains (needs h5py and getdist; Gaussian KDE with the prior as boundary).
  (An .npz with r, M_best[, M_lo, M_hi, M_chain, M_params] is also accepted.)

A text file `figure_stats.txt` with the statistics of every curve drawn (chi^2 against
zero, PTE, Gaussian-equivalent significance, chi^2 of data vs Websky, fits) is written next
to the figures. Numbers are NOT printed on the figures.
"""
import argparse
import glob
import time
import difflib
import os
import pickle
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Circle
from matplotlib.colors import to_rgba
from scipy.stats import chi2 as chi2_dist, norm
from scipy.ndimage import gaussian_filter

# =====================================================================================
# CONFIG
# =====================================================================================
CONFIG = {
    # ---- paths (milan01 layout: Results/lensing and Results/websky/lensing) ----------
    'data_dir':   '/home/ftoscano/Doctorado/Proyectos/WHVoidsCMB/Results/lensing',
    'websky_dir': '/home/ftoscano/Doctorado/Proyectos/WHVoidsCMB/Results/websky/lensing',
    'out_dir':    '/home/ftoscano/Doctorado/Proyectos/WHVoidsCMB/Results/paper_figures',

    # 6 needs a seed_mode='both' run; 11 needs the fit chains (skipped with a warning if absent)
    'figures': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    'formats': ('pdf', 'png'),
    'dpi_png': 300,

    # ---- which runs --------------------------------------------------------------------
    # selection token in the run-folder names (seed merge, z, R, max_Rvoid, delta cut)
    'selection': 'merge100e8f0.4_z0.1-0.5_r35-70_maxRv2.5_d23all',
    # profile estimator of the data runs: 'hpx' (HEALPix) or 'stamp'
    'method': 'hpx',
    'websky_noise_seed': 100,          # obsPR4s<seed> in the Websky folder names

    # ---- statistics --------------------------------------------------------------------
    # Error bars and S/N use this error:
    #   'jk'   : jackknife + uncertainty of <randoms> (the `err` of net_signal)
    #   'rand' : 1 sigma of one random stack x sqrt(1+1/N_rand) (diag of the chi^2 cov; paper)
    'error_kind': 'rand',              # paper: C^rand everywhere (Fig. 6 concat is always JK)
    'kappa_scale': 1e3,                # plot kappa in units of 10^-3
    # Comparisons of two profiles on the SAME voids (different maps or estimators) use the
    # covariance of the differences of the paired random stacks (same seeds, same region,
    # same z and R_v -> same random positions). C_a + C_b grossly overestimates it.
    'paired_tests': True,

    # ---- style -------------------------------------------------------------------------
    'use_tex': False,                  # True needs latex + cm-super + dvipng
    'font_size': 8,
    'col_width': 3.4,                  # PRD single column [in]
    'page_width': 7.0,                 # PRD two columns   [in]
    'x_offset': 0.018,                 # horizontal shift between overlapping data sets [r/R_v]
    'snr_ylim': (-4.5, 4.5),
    'colors': {                        # Okabe-Ito (colour-blind safe); black = reference
        'ref': 'k', 'PR4': 'k', 'ACT': '#D55E00', 'PR4xACT': '#0072B2',
        'ws_tmpl': '#009E73',          # Websky template (noiseless + PR4 WF): SAME in Figs 7-9, 12
        'ws_obs': '#56B4E9',           # Websky PR4-like (noise + WF)
        'ws_raw': '#CC79A7',           # Websky noiseless, unfiltered
        'ws_full': '0.35', 'ws_fg': '#E69F00',
        'stamp': '#CC79A7',            # gnomonic-stamp estimator (Fig. 5)
        'concat': '#0072B2',           # concatenated catalog (Fig. 6)
        'HSW': '#999933', 'P13': '#882255',   # olive / wine (Tol muted); CVD-checked pair
        'band': '0.82',
    },
    'labels': {
        'WH': 'WH', 'BOSS': 'BOSS',
        # PR3 names as in the text (Sec. II B 1 and Sec. IV C)
        'PLANCK_PR4': 'Planck PR4', 'PLANCK_PR3': 'PR3 MV', 'PLANCK_inhom': 'PR3 inhom. filtering',
        'PLANCK_SZ': 'PR3 no cluster mask', 'PLANCK_SZ_deproj': 'PR3 tSZ-deproj.',
        'PLANCK_CIBcomb': 'PR3 MV+CIB', 'ACT': 'ACT DR6',
        'HSW': 'HSW', 'P13': 'P13',
    },
    'show_N': True,                    # append (N = ...) to the legend entries of data

    # ---- per-figure options --------------------------------------------------------------
    # layout: 'horizontal' (WH | BOSS, page width) or 'vertical' (stacked rows, column width)
    # sharey: same y-range for the WH and BOSS panels (and for their lower panels)
    'fig1': {
        'catalogs': 'WH',              # 'WH', 'BOSS' or 'both'
        'cmb': 'PLANCK_PR4',           # map of the stamps (same run as Fig. 2)
        'cov': '',                     # '' (own mask), 'covACTxPR4', 'covAllPlanck'
        'cmap': 'RdBu_r',              # diverging, centred on 0
        'subtract_randoms': True,      # subtract <randoms>(r) interpolated on the stamp
        'smooth_rv': 0.0,              # Gaussian smoothing for display, sigma in R_v (0: none)
        'shared_scale': True,          # same colour scale for WH and BOSS
        'vlim': None,                  # |kappa|x1e3 limit; None: 99.5th percentile of |map|
        'r_view': 2.5,                 # half side shown, in R_v
    },
    'fig2': {'cmb': 'PLANCK_PR4', 'cov': '', 'catalogs': ['WH', 'BOSS'],
             'layout': 'horizontal', 'sharey': True},
    # band_of: whose 1-sigma randoms band to draw ('ACT', 'PR4xACT', both or none)
    # sharey False: the 20 BOSS voids on ACT reach -10e-3 and would flatten the WH panel
    'fig3': {'catalogs': ['WH', 'BOSS'], 'cov': 'covACTxPR4', 'band_of': ['ACT'],
             'layout': 'horizontal', 'sharey': False},
    'fig4': {
        'catalog': 'WH', 'cov': 'covAllPlanck', 'method': 'stamp',   # only stamp runs exist
        'ref': 'PLANCK_PR4',
        'maps': ['PLANCK_PR4', 'PLANCK_PR3', 'PLANCK_inhom', 'PLANCK_SZ',
                 'PLANCK_SZ_deproj', 'PLANCK_CIBcomb'],
    },
    'fig5': {
        'panels': [  # each panel: same voids, same map, two profile estimators
            {'catalog': 'WH', 'cmb': 'PLANCK_PR4', 'cov': ''},
            {'catalog': 'BOSS', 'cmb': 'ACT', 'cov': ''},
        ],
        'layout': 'vertical',
    },
    # Fig 6: concat vs merge of the 100 seeds. Needs an S1 run with seed_mode='both'
    # (folder token 'both100e8f0.4...'). Concat errors are ALWAYS jackknife: its randoms place one
    # independent centre per concatenated entry, while each void is repeated in ~86 seeds, so the
    # random scatter of the concat stack is underestimated by ~sqrt(86).
    'fig6': {'catalog': 'WH', 'cmb': 'PLANCK_PR4', 'cov': '',
             'selection': 'both100e8f0.4_z0.1-0.5_r35-70_maxRv2.5_d23all',
             'show_seeds': True},          # 16-84% band of the 100 single-seed stacks
    # show_template: the template of Table I (noiseless kappa + PR4 WF, 'wfPR4_*')
    'fig7': {'catalogs': ['WH', 'BOSS'], 'show_full_sky': True, 'sharey': False,
             'show_template': True},
    # template: Websky curve compared with the data ('wfPR4_*' = noiseless kappa + PR4 Wiener =
    #           the template of Table I; 'obsPR4_*' = one noise realization)
    # lower: 'residual' = (data - template)/sqrt(sigma_d^2 + sigma_t^2), i.e. what enters chi^2_WS.
    #        'snr' = S/N of the data; ws_snr adds the S/N of the template, computed with ITS OWN
    #        noise (LSS only, N_WS voids): not comparable with the data, off by default.
    'fig8': {'catalogs': ['WH', 'BOSS'], 'show_raw': True, 'lower': 'residual', 'ws_snr': False,
             'template': 'wfPR4_PR4', 'layout': 'vertical', 'sharey': True},
    # ACT has its own filter: the PR4-filtered template is NOT its model. ACT is compared with
    # a template only if 'act_template' names a Websky run with the ACT filter (e.g. 'wfACT_ACTPR4',
    # once it exists); otherwise ACT is drawn but left out of the residual panel and of chi^2_WS.
    'fig9': {'catalogs': ['WH', 'BOSS'], 'show_raw': True, 'show_fg': False,
             'lower': 'residual', 'ws_snr': False, 'band_of': [], 'template': 'wfPR4_ACTPR4',
             'act_template': None, 'layout': 'vertical',
             'sharey': False},   # True flattens WH: the 20 BOSS voids on ACT reach -10e-3

    # ---- profile fits (Figs 10-12); file format in the module docstring -------------------
    'fits': {
        'dir': '/home/ftoscano/Doctorado/Proyectos/WHVoidsCMB/Results/fitted_profiles',
        'pattern': 'fitprofile_{case}_z*.dat',        # {case} from the panels below
        'models': ['HSW', 'P13'],
        'linestyles': {'HSW': '-', 'P13': '--'},
        # posterior samples (Figs 11-12): emcee HDF5 files, one per case, in <dir>/chains
        'chains_dir': None,                           # None: <dir>/chains
        'chain_pattern': 'fitting_{case}_z*.hdf5',
        'chain_group': 'emcee/{model}/kappa/cov_cmb',          # 'chain' (steps, walkers, npar)
        'summary_group': 'fitedparams/{model}/kappa/cov_cmb',  # attrs <p>_median, _err, _lim, chi2_red
        'chain_params': {'HSW': ['dc', 'rs', 'a', 'b'], 'P13': ['dc', 'rs', 'S']},  # column order
        'burn': 500, 'thin': 5,                       # steps; tau = 30-210 steps, 5000 steps run
        # getdist KDE (Gaussian kernel; the prior limits of the file are the boundaries)
        'kde': {'smooth_scale_1D': 0.3, 'smooth_scale_2D': 0.4, 'fine_bins_2D': 512,
                'boundary_correction_order': 1},
    },
    # panels: case (-> fit_<case>.npz) and data run: catalog/cmb/cov, or catalog/websky key
    # The data run of each panel must be the one the fit used: checked against the residuals.
    'fig10': {'panels': [
        {'case': 'CMB_WH_PLANCK',   'catalog': 'WH',   'cmb': 'PLANCK_PR4', 'cov': ''},
        {'case': 'CMB_BOSS_PLANCK', 'catalog': 'BOSS', 'cmb': 'PLANCK_PR4', 'cov': ''},
    ], 'layout': 'horizontal', 'sharey': True,
        'data_zorder': 1.5},          # < 2: the fitted curves (zorder 2-3) are drawn over the data
    # Fig 11: half-violins (1D posteriors) + median and 68% of delta_c and r_s, one row per case.
    # A plain string starts a group (bold header + separator); tuples are (case, label).
    'fig11': {'params': ['dc', 'rs'],
              'summary': ['PR4 footprint',
                          ('CMB_WH_PLANCK', r'WH $\times$ PR4'),
                          ('CMB_BOSS_PLANCK', r'BOSS $\times$ PR4'),
                          ('SIM_WH_Websky-as-PLANCK-WF', 'Websky, filtered'),
                          ('SIM_WH_Websky-as-PLANCK-RAW', 'Websky, unfiltered'),
                          r'ACT$\cap$PR4 footprint',
                          ('CMB_WH_ACT', r'WH $\times$ ACT'),
                          ('CMB_WH_PLANCK-in-ACT', r'WH $\times$ PR4'),
                          ('CMB_BOSS_ACT', r'BOSS $\times$ ACT'),
                          ('CMB_BOSS_PLANCK-in-ACT', r'BOSS $\times$ PR4'),
                          ('SIM_WH_Websky-as-PLANCK-in-ACT-WF', 'Websky, filtered'),
                          ('SIM_WH_Websky-as-ACT', 'Websky, unfiltered')],
              # x range = prior (HSW r_s prior starts at 0.01: mass below 0.5 is reported in the stats)
              'xlim': {'dc': (-1.0, 0.0), 'rs': (0.5, 2.5)},
              'prior_frac': 0.8,              # 68% wider than prior_frac x 68% of the prior: flagged
              'row_h': 0.5, 'head_gap': 0.7, 'half_height': 0.42, 'marker_offset': 0.13,
              'tex': {'dc': r'$\delta_c$', 'rs': r'$r_s/R_{\rm v}$', 'a': r'$\alpha$',
                      'b': r'$\beta$', 'S': r'$S$'}},
    # Fig 12: 68/95% contours of the data (filled) and the Websky fits (lines) on the same voids'
    # footprint. Websky in grey, NOT the template green of Figs 7-9: green and the olive of
    # HSW are hard to tell apart (Delta E 12.7, normal vision). layout: 'split' (one triangle per
    # model, page width) or 'single' (all models in one triangle, column width).
    'fig12': {'case': 'CMB_WH_PLANCK', 'title': r'WH $\times$ PR4', 'params': ['dc', 'rs'],
              'models': ['HSW', 'P13'], 'layout': 'single',
              'compare': [{'case': 'SIM_WH_Websky-as-PLANCK-WF', 'label': 'Websky, filtered',
                           'color': '0.55', 'ls': '-'}],
                          #{'case': 'SIM_WH_Websky-as-PLANCK-RAW', 'label': 'Websky, unfiltered',
                          #2 'color': '0.5', 'ls': '--'}],
              'ranges': {},                   # e.g. {'dc': (-0.9, 0.0)}; empty: posterior bulk
              # joint (delta_c, r_s) comparison data vs each 'compare' case -> figure_stats.txt:
              # correlation coefficient and parameter-shift probability (independent samples)
              'joint_shift': {'n_pairs': 40000, 'n_eval': 8000, 'seed': 1},
              'tex': {'dc': r'$\delta_c$', 'rs': r'$r_s/R_{\rm v}$'}},
}

DATA_MAPS_FILTER = '*'   # filter token in folder names (wiener/prefiltered/nofilter): matched by glob

# Websky runs: key -> (catalog override, run token, coverage token)
WEBSKY_RUNS = {
    'raw_FULL':      ('ALL', 'WSraw_FULL', ''),
    'raw_PR4':       (None, 'WSraw_PR4', ''),
    'obsPR4_PR4':    (None, 'WSobsPR4s{seed}_PR4', ''),
    'raw_ACT':       (None, 'WSraw_ACT', 'covACTxPR4'),
    'noiseACT_ACT':  (None, 'WSnoiseACT_ACT', 'covACTxPR4'),
    'obsPR4_ACTPR4': (None, 'WSobsPR4s{seed}_ACTPR4', 'covACTxPR4'),
    'wfPR4_PR4':     (None, 'WSwfPR4_PR4', ''),               # noiseless kappa + PR4 Wiener
    'wfPR4_ACTPR4':  (None, 'WSwfPR4_ACTPR4', 'covACTxPR4'),
    # to be run: noiseless kappa + ACT Wiener filter (needs W_L of ACT), template for ACT
    'wfACT_ACTPR4':  (None, 'WSwfACT_ACTPR4', 'covACTxPR4'),
}
# 'PR4-like' = the name used in the text for kappa + PR4 noise + PR4 WF;
# 'template' = noiseless kappa + PR4 WF (Table I)
WEBSKY_LABELS = {
    'raw_FULL':      r'Websky, noiseless $\kappa$, full sky',
    'raw_PR4':       r'Websky, noiseless $\kappa$',
    'obsPR4_PR4':    r'Websky, PR4-like ($\kappa$ + noise + WF)',
    'raw_ACT':       r'Websky, noiseless $\kappa$',
    'obsPR4_ACTPR4': r'Websky, PR4-like ($\kappa$ + noise + WF)',
    'noiseACT_ACT':  r'Websky, ACT-like foregrounds',
    'wfPR4_PR4':     r'Websky template (noiseless $\kappa$ + WF)',
    'wfPR4_ACTPR4':  r'Websky template (noiseless $\kappa$ + WF)',
    'wfACT_ACTPR4':  r'Websky template (noiseless $\kappa$ + ACT WF)',
}

STATS_LINES = []


# =====================================================================================
# Loading and statistics (same definitions as Functions_module.net_signal / chi2_profile)
# =====================================================================================
def _cov_jk(J):
    J = np.asarray(J, float)
    n = len(J)
    d = J - J.mean(0)
    return (n - 1) / n * d.T @ d


class Run:
    """Net profile of one stacking run (background = <randoms>, as in bkg_mode='randoms')."""

    def __init__(self, path, tag, catalog=None, res=None, par=None):
        """catalog: 'merged' | 'concat' | 'single' picks that entry of a multi-result pkl
        (seed_mode='both'); res/par: build directly from a result dict (per-seed stacks)."""
        if res is None:
            with open(path, 'rb') as f:
                obj = pickle.load(f)
            results = obj['results']
            if catalog is not None:
                results = [r for r in results if r.get('catalog') == catalog]
                if not results:
                    raise KeyError(f'{os.path.basename(path)}: no result with catalog={catalog!r}')
            res = results[0]
            if len(results) > 1:
                warnings.warn(f'{os.path.basename(path)}: {len(results)} entries, using the first one')
            par = obj.get('parameters', {})
        self.path, self.tag, self.res, self.par = path, tag, res, par or {}
        mode = res.get('bkg_mode', 'randoms')
        if mode != 'randoms':
            raise NotImplementedError(f'{tag}: bkg_mode={mode!r}; only "randoms" is implemented here')
        self.r = np.asarray(res['r_frac'], float)
        P = np.asarray(res['profile'], float)
        R = np.asarray(res['null_profiles_rand'], float)
        self.R = R                                                     # random stacks (paired tests)
        self.n_rand = len(R)
        self.rbar = np.nanmean(R, 0)
        self.net = P - self.rbar
        self.cov_single = np.cov(R, rowvar=False)
        self.band = np.sqrt(np.diag(self.cov_single))                  # 1 sigma of one random stack
        self.cov_rand = self.cov_single * (1 + 1 / self.n_rand)        # chi^2 covariance
        J = res.get('jk_profiles')
        self.cov_jk = _cov_jk(J) if J is not None and len(J) > 1 else np.full_like(self.cov_single, np.nan)
        self.err_jk = np.sqrt(np.diag(self.cov_jk) + np.diag(self.cov_single) / self.n_rand)
        self.err_rand = np.sqrt(np.diag(self.cov_rand))
        self.n_voids = int(res.get('n_voids', -1))
        self.map = np.asarray(res['map'], float) if res.get('map') is not None else None
        self.max_Rvoid = float(self.par.get('max_Rvoid', 2.5))
        self.method = res.get('profile_method', 'healpix' if str(path).count('_hpx') else 'stamp')

    def err(self, kind=None):
        kind = kind or CONFIG['error_kind']
        return self.err_jk if kind == 'jk' else self.err_rand

    def snr(self, kind=None):
        with np.errstate(divide='ignore', invalid='ignore'):
            return self.net / self.err(kind)


def chi2_test(a, b=None, hartlap=True):
    """chi^2 of net_a (- net_b) with the random covariances (C_a + C_b), Hartlap-corrected."""
    d = a.net if b is None else a.net - b.net
    C = a.cov_rand if b is None else a.cov_rand + b.cov_rand
    N = a.n_rand if b is None else min(a.n_rand, b.n_rand)
    good = np.isfinite(d) & np.isfinite(np.diag(C))
    p = int(good.sum())
    h = (N - p - 2) / (N - 1) if hartlap else 1.0
    c2 = float(h * d[good] @ np.linalg.pinv(C[np.ix_(good, good)]) @ d[good])
    pte = float(chi2_dist.sf(c2, p))
    sig = float(norm.isf(pte / 2)) if pte > 0 else np.inf
    return {'chi2': c2, 'p': p, 'pte': pte, 'sigma': sig, 'h': h}


def paired_cov(a, b):
    """Covariance of net_a - net_b for profiles on the same voids, from the differences of the
    paired random stacks (random j of a and of b have the same positions, z and R_v)."""
    if a.n_rand != b.n_rand or a.R.shape != b.R.shape:
        raise ValueError(f'paired test: {a.tag} and {b.tag} have different random sets')
    if a.n_voids != b.n_voids:
        warnings.warn(f'paired test: {a.tag} ({a.n_voids}) and {b.tag} ({b.n_voids}) '
                      'have different voids; the randoms are probably NOT paired')
    D = a.R - b.R
    return np.cov(D, rowvar=False) * (1 + 1 / a.n_rand)


def chi2_paired(a, b, hartlap=True):
    """chi^2 of net_a - net_b with the paired-random covariance, Hartlap-corrected."""
    d = a.net - b.net
    C = paired_cov(a, b)
    good = np.isfinite(d) & np.isfinite(np.diag(C))
    p = int(good.sum())
    N = a.n_rand
    h = (N - p - 2) / (N - 1) if hartlap else 1.0
    c2 = float(h * d[good] @ np.linalg.pinv(C[np.ix_(good, good)]) @ d[good])
    pte = float(chi2_dist.sf(c2, p))
    sig = float(norm.isf(pte / 2)) if pte > 0 else np.inf
    return {'chi2': c2, 'p': p, 'pte': pte, 'sigma': sig, 'h': h}


def relative_amplitude(a, ref):
    """Fractional amplitude of a relative to ref on the same voids: fits net_a - net_ref = delta *
    net_ref with the paired covariance; delta, sigma_delta. (The noise of ref in the regressor is
    neglected: fine while ref is detected at S/N >> 1.)"""
    d = a.net - ref.net
    Ci = (ref.n_rand - len(d) - 2) / (ref.n_rand - 1) * np.linalg.pinv(paired_cov(a, ref))
    t = ref.net
    F = float(t @ Ci @ t)
    return float(t @ Ci @ d) / F, F ** -0.5


def log_stats(fig, label, a, b=None, paired=False, amplitude=False):
    """paired=True: a and b on the same voids -> paired-random covariance (if CONFIG allows).
    amplitude=True (with b): also log the fractional amplitude of a relative to b."""
    paired = paired and b is not None and CONFIG['paired_tests']
    t = chi2_paired(a, b) if paired else chi2_test(a, b)
    what = 'vs 0' if b is None else f'vs {b.tag}' + (' [paired]' if paired else '')
    line = (f"[Fig {fig}] {label:<48s} {what:<44s} N={a.n_voids:5d}  "
            f"chi2={t['chi2']:6.1f}/{t['p']}  PTE={t['pte']:.2e}  ({t['sigma']:.1f} sigma)")
    if amplitude and paired:
        dA, sA = relative_amplitude(a, b)
        line += f"  A/A_ref - 1 = {100 * dA:+.0f} +- {100 * sA:.0f}%"
    STATS_LINES.append(line)
    print('   ' + line)


def _glob_one(pattern, what):
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise FileNotFoundError(f'{what}: no run matches\n   {pattern}')
    if len(hits) > 1:
        raise RuntimeError(f'{what}: {len(hits)} runs match, make the pattern more specific:\n   '
                           + '\n   '.join(hits))
    return hits[0]


_CACHE = {}


def data_run(cat, cmb, cov='', method=None, selection=None, catalog=None):
    method = method or CONFIG['method']
    sel = selection or CONFIG['selection']
    cov_tok = f'{cov}_' if cov else ''
    suf = '_hpx' if method == 'hpx' else ''
    folder = (f"{cat}_{cmb}_redshift1bins_errors_{sel}_{DATA_MAPS_FILTER}_randfootprint_"
              f"{cov_tok}bkgrandoms{suf}")
    path = _glob_one(os.path.join(CONFIG['data_dir'], folder, 'Data_FullRun_*.pkl'),
                     f'data {cat}/{cmb}/{cov or "own mask"}/{method}')
    key = (path, catalog)
    if key not in _CACHE:
        _CACHE[key] = Run(path, f'{cat}x{cmb}{"/" + cov if cov else ""}/{method}'
                          + (f'/{catalog}' if catalog else ''), catalog=catalog)
    return _CACHE[key]


def websky_run(cat, key, selection=None):
    sel = selection or CONFIG['selection']
    cat_over, tok, cov = WEBSKY_RUNS[key]
    cat = cat_over or cat
    tok = tok.format(seed=CONFIG['websky_noise_seed'])
    cov_tok = f'{cov}_' if cov else ''
    folder = (f"WS-{cat}_{tok}_redshift1bins_errors_{sel}_*_randfootprint_{cov_tok}bkgrandoms_hpx")
    path = _glob_one(os.path.join(CONFIG['websky_dir'], folder, 'Data_FullRun_*.pkl'),
                     f'Websky {cat}/{key}')
    if path not in _CACHE:
        _CACHE[path] = Run(path, f'Websky {cat}/{key}')
    return _CACHE[path]


def websky_run_or_none(cat, key):
    """websky_run, or None (with a warning) if that run does not exist yet."""
    if key is None:
        return None
    try:
        return websky_run(cat, key)
    except FileNotFoundError as e:
        warnings.warn(f'Websky run {cat}/{key} not found, skipped:\n{e}')
        return None


def same_bins(*runs):
    r0 = runs[0].r
    for r in runs[1:]:
        if not np.allclose(r.r, r0):
            raise ValueError(f'radial bins differ: {runs[0].tag} vs {r.tag}')


# =====================================================================================
# Style and drawing helpers
# =====================================================================================
def set_style():
    fs = CONFIG['font_size']
    rc = {
        'font.size': fs, 'axes.labelsize': fs + 1, 'legend.fontsize': fs - 1,
        'xtick.labelsize': fs, 'ytick.labelsize': fs,
        'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
        'xtick.minor.visible': True, 'ytick.minor.visible': True,
        'xtick.major.size': 3.5, 'ytick.major.size': 3.5, 'xtick.minor.size': 2, 'ytick.minor.size': 2,
        'axes.linewidth': 0.7, 'lines.linewidth': 1.1, 'lines.markersize': 3.5,
        'errorbar.capsize': 1.8, 'legend.frameon': False, 'legend.handlelength': 1.8,
        'legend.borderaxespad': 0.4, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': True,
    }
    if CONFIG['use_tex']:
        rc.update({'text.usetex': True, 'font.family': 'serif', 'font.serif': ['Computer Modern Roman']})
    else:
        rc.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
                   'mathtext.fontset': 'stix'})
    plt.rcParams.update(rc)


def lab(key):
    return CONFIG['labels'].get(key, key)


def nlab(text, run):
    return f'{text} ($N={run.n_voids}$)' if CONFIG['show_N'] else text


K_LABEL = r'$\kappa\;[10^{-3}]$'
X_LABEL = r'$r/R_{\rm v}$'


def frame_profile(ax, xmax=2.5):
    ax.axhline(0, color='k', lw=0.6, ls=':', zorder=1)
    ax.axvline(1.0, color='0.5', lw=0.8, ls='--', zorder=1)
    ax.set_xlim(0, xmax)


def frame_lower(ax, kind='snr', xmax=2.5):
    ax.axhline(0, color='k', lw=0.6, zorder=1)
    for y in (-2, 2):
        ax.axhline(y, color='0.6', lw=0.6, ls=':', zorder=1)
    ax.axvline(1.0, color='0.5', lw=0.8, ls='--', zorder=1)
    ax.set_ylim(*CONFIG['snr_ylim'])
    ax.set_xlim(0, xmax)
    ax.set_ylabel('S/N' if kind == 'snr' else r'$\Delta\kappa/\sigma$')
    ax.yaxis.set_major_locator(plt.MultipleLocator(2))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(1))


def fit_lower_ylim(ax):
    """Symmetric y-range of a S/N or residual panel that contains every plotted point."""
    m = 0.0
    for ln in ax.lines:
        y = np.asarray(ln.get_ydata(), float)
        if y.size > 2:
            m = max(m, np.nanmax(np.abs(y[np.isfinite(y)])) if np.isfinite(y).any() else 0)
    lim = max(CONFIG['snr_ylim'][1], np.ceil(m + 0.6))
    ax.set_ylim(-lim, lim)
    step = 2 if lim <= 6 else 4
    ax.yaxis.set_major_locator(plt.MultipleLocator(step))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(step / 2))


def headroom(ax, top=0.0, bottom=0.0):
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - bottom * (hi - lo), hi + top * (hi - lo))


def draw_band(ax, run, color=None, alpha=1.0, label=r'$1\sigma$ randoms'):
    s = CONFIG['kappa_scale']
    ax.fill_between(run.r, -run.band * s, run.band * s, color=color or CONFIG['colors']['band'],
                    alpha=alpha, lw=0, zorder=0, label=label)


def draw_points(ax, run, color, marker='o', label=None, dx=0.0, mfc=None, zorder=5):
    s = CONFIG['kappa_scale']
    ax.errorbar(run.r + dx, run.net * s, yerr=run.err() * s, fmt=marker, color=color, ms=3.5,
                mfc=mfc or color, mew=0.8, elinewidth=0.9, capsize=1.8, zorder=zorder, label=label)


def draw_curve(ax, run, color, ls='-', label=None, shade=True, alpha=0.25, zorder=3):
    s = CONFIG['kappa_scale']
    if shade:
        e = run.err()
        ax.fill_between(run.r, (run.net - e) * s, (run.net + e) * s, color=color, alpha=alpha,
                        lw=0, zorder=zorder - 1)
    ax.plot(run.r, run.net * s, ls=ls, color=color, lw=1.2, zorder=zorder, label=label)


def draw_snr(ax, run, color, marker='o', dx=0.0, mfc=None, line=False, ls='-'):
    if line:
        ax.plot(run.r, run.snr(), ls=ls, color=color, lw=1.1, zorder=3)
    else:
        ax.plot(run.r + dx, run.snr(), marker=marker, ls='-', lw=0.7, color=color, ms=3.2,
                mfc=mfc or color, mew=0.8, zorder=4)


def draw_residual(ax, a, b, color, marker='o', dx=0.0, mfc=None):
    """(net_a - net_b)/sqrt(err_a^2 + err_b^2) per bin, for INDEPENDENT a and b (data vs Websky).
    Bins are correlated: the test is the chi^2 in figure_stats.txt."""
    with np.errstate(divide='ignore', invalid='ignore'):
        y = (a.net - b.net) / np.hypot(a.err(), b.err())
    ax.plot(a.r + dx, y, marker=marker, ls='-', lw=0.7, color=color, ms=3.2,
            mfc=mfc or color, mew=0.8, zorder=4)


def corner_text(ax, text, loc='upper left', **kw):
    x, ha = (0.04, 'left') if 'left' in loc else (0.96, 'right')
    y, va = (0.94, 'top') if 'upper' in loc else (0.06, 'bottom')
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=CONFIG['font_size'], **kw)


def save(fig, name):
    os.makedirs(CONFIG['out_dir'], exist_ok=True)
    for ext in CONFIG['formats']:
        p = os.path.join(CONFIG['out_dir'], f'{name}.{ext}')
        fig.savefig(p, dpi=CONFIG['dpi_png'] if ext == 'png' else None)
        print(f'   -> {p}')
    plt.close(fig)


def profile_with_lower(fig, gs_cell, ratio=(3, 1.15)):
    sub = gs_cell.subgridspec(2, 1, height_ratios=ratio, hspace=0.0)
    ax = fig.add_subplot(sub[0])
    axl = fig.add_subplot(sub[1], sharex=ax)
    ax.tick_params(labelbottom=False)
    return ax, axl



def make_layout(n, layout, row_h=2.35, page_h=3.0, top_pad=0.0, sharey=False):
    """Figure and grid cells for n profile panels (each with a lower panel).
    'horizontal': n columns at page width; 'vertical': n stacked rows at column width.
    top_pad [in]: room on top for a figure legend."""
    if layout == 'horizontal':
        H = page_h + top_pad
        fig = plt.figure(figsize=(CONFIG['page_width'], H))
        gs = fig.add_gridspec(1, n, wspace=0.08 if sharey else (0.26 if n < 3 else 0.42),
                              top=1 - top_pad / H)
        return fig, [gs[0, j] for j in range(n)]
    ratios = []
    for i in range(n):
        ratios += [1] + ([0.12] if i < n - 1 else [])
    H = row_h * n + 0.3 + top_pad
    fig = plt.figure(figsize=(CONFIG['col_width'], H))
    gs = fig.add_gridspec(len(ratios), 1, height_ratios=ratios, hspace=0.0, top=1 - top_pad / H)
    return fig, [gs[k] for k, r in enumerate(ratios) if r == 1]


def finish_panels(tops, lows, layout, sharey, xlabel=X_LABEL):
    """Common y-range (if sharey), x labels and inner tick labels for a set of panels."""
    n = len(tops)
    if sharey and n > 1:
        lo = min(a.get_ylim()[0] for a in tops)
        hi = max(a.get_ylim()[1] for a in tops)
        for a in tops:
            a.set_ylim(lo, hi)
        lim = max(a.get_ylim()[1] for a in lows)
        for a in lows:
            a.set_ylim(-lim, lim)
    for j, (a, al) in enumerate(zip(tops, lows)):
        if layout == 'horizontal':
            al.set_xlabel(xlabel)
            if sharey and j > 0:
                a.tick_params(labelleft=False); al.tick_params(labelleft=False)
                a.set_ylabel(''); al.set_ylabel('')
        else:
            if j < n - 1:
                al.tick_params(labelbottom=False)
            else:
                al.set_xlabel(xlabel)
    fig = tops[0].figure
    if layout == 'horizontal':
        for a, al in zip(tops, lows):
            fig.align_ylabels([a, al])
    else:
        fig.align_ylabels(list(tops) + list(lows))


# =====================================================================================
# Figures
# =====================================================================================
def stamp_image(run, cfg):
    m = run.map.copy()
    n = m.shape[0]
    side = 2 * run.max_Rvoid
    c = 0.5 * (n - 1)
    idx = (np.arange(n) - c) * side / n
    yy, xx = np.meshgrid(idx, idx, indexing='ij')
    rr = np.hypot(xx, yy)
    if cfg['subtract_randoms']:
        m -= np.interp(rr, run.r, run.rbar, left=run.rbar[0], right=run.rbar[-1])
    if cfg['smooth_rv'] > 0:
        m = gaussian_filter(m, cfg['smooth_rv'] * n / side, mode='nearest')
    return m * CONFIG['kappa_scale'], side / 2


def fig1():
    cfg = CONFIG['fig1']
    cats = ['WH', 'BOSS'] if cfg['catalogs'] == 'both' else [cfg['catalogs']]
    runs = [data_run(c, cfg['cmb'], cfg['cov']) for c in cats]
    imgs = [stamp_image(r, cfg) for r in runs]
    rv = cfg['r_view']

    def lim(ims):
        if cfg['vlim'] is not None:
            return cfg['vlim']
        return max(np.nanpercentile(np.abs(im[0]), 99.5) for im in ims)

    ncol = len(cats)
    shared = cfg['shared_scale'] or ncol == 1
    w = CONFIG['col_width'] if ncol == 1 else CONFIG['page_width'] * 0.82
    fig = plt.figure(figsize=(w, w / ncol * 0.93 if ncol > 1 else w * 0.86))
    if shared:
        gs = fig.add_gridspec(1, ncol + 1, width_ratios=[1] * ncol + [0.05], wspace=0.06)
    else:
        gs = fig.add_gridspec(1, 2 * ncol, width_ratios=[1, 0.05] * ncol, wspace=0.12)
    vglob = lim(imgs)
    for j, (cat, run, (im, half)) in enumerate(zip(cats, runs, imgs)):
        ax = fig.add_subplot(gs[0, j if shared else 2 * j])
        v = vglob if shared else lim([(im, half)])
        h = ax.imshow(im, origin='lower', cmap=cfg['cmap'], vmin=-v, vmax=v,
                      extent=[-half, half, -half, half], interpolation='bilinear')
        for rad, ls in ((1.0, '--'), (2.0, ':')):
            ax.add_patch(Circle((0, 0), rad, fill=False, ls=ls, lw=1.0, color='k'))
        ax.set_xlim(-rv, rv); ax.set_ylim(-rv, rv)
        ax.set_aspect('equal')
        ax.set_xlabel(r'$x/R_{\rm v}$')
        if j == 0:
            ax.set_ylabel(r'$y/R_{\rm v}$')
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(color='k')
        corner_text(ax, nlab(f"{lab(cat)} $\\times$ {lab(cfg['cmb'])}", run),
                    bbox=dict(fc='white', ec='none', alpha=0.75, pad=1.5))
        if not shared:
            cb = fig.colorbar(h, cax=fig.add_subplot(gs[0, 2 * j + 1]))
            cb.set_label(K_LABEL)
    if shared:
        cb = fig.colorbar(h, cax=fig.add_subplot(gs[0, -1]))
        cb.set_label(K_LABEL)
    save(fig, 'fig01_stacked_stamps')


def fig2():
    cfg = CONFIG['fig2']
    cats = cfg['catalogs']
    C = CONFIG['colors']
    layout, sharey = cfg.get('layout', 'horizontal'), cfg.get('sharey', False)
    fig, cells = make_layout(len(cats), layout, sharey=sharey)
    tops, lows = [], []
    for cat, cell in zip(cats, cells):
        run = data_run(cat, cfg['cmb'], cfg['cov'])
        log_stats(2, f"{cat} x {cfg['cmb']}", run)
        ax, axl = profile_with_lower(fig, cell)
        frame_profile(ax, run.max_Rvoid)
        draw_band(ax, run)
        draw_points(ax, run, C['ref'], 'o', nlab(f"{lab(cat)} $\\times$ {lab(cfg['cmb'])}", run))
        ax.set_ylabel(K_LABEL)
        ax.legend(loc='lower right')
        frame_lower(axl, 'snr', run.max_Rvoid)
        draw_snr(axl, run, C['ref'])
        fit_lower_ylim(axl)
        tops.append(ax); lows.append(axl)
    finish_panels(tops, lows, layout, sharey)
    save(fig, 'fig02_profiles_PR4')


def _two_dataset_panel(fig, cell, a, b, la, lb, ca, cb, band_of, legend=True, lower='snr'):
    dx = CONFIG['x_offset']
    ax, axl = profile_with_lower(fig, cell)
    frame_profile(ax, a.max_Rvoid)
    two = len(band_of) > 1
    if 'ACT' in band_of:
        draw_band(ax, a, color=ca if two else None, alpha=0.18 if two else 1.0,
                  label=r'$1\sigma$ randoms (ACT)')
    if 'PR4xACT' in band_of:
        draw_band(ax, b, color=cb if two else None, alpha=0.18 if two else 1.0,
                  label=r'$1\sigma$ randoms (PR4)')
    draw_points(ax, a, ca, 'o', la, dx=-dx / 2)
    draw_points(ax, b, cb, 's', lb, dx=+dx / 2, mfc='white')
    ax.set_ylabel(K_LABEL)
    if legend:
        ax.legend(loc='lower right')
    frame_lower(axl, lower, a.max_Rvoid)
    draw_snr(axl, a, ca, 'o', dx=-dx / 2)
    draw_snr(axl, b, cb, 's', dx=+dx / 2, mfc='white')
    fit_lower_ylim(axl)
    return ax, axl


def fig3():
    cfg = CONFIG['fig3']
    C = CONFIG['colors']
    cats = cfg['catalogs']
    layout, sharey = cfg.get('layout', 'horizontal'), cfg.get('sharey', False)
    fig, cells = make_layout(len(cats), layout, sharey=sharey)
    tops, lows = [], []
    for i, (cat, cell) in enumerate(zip(cats, cells)):
        a = data_run(cat, 'ACT', cfg['cov'])
        b = data_run(cat, 'PLANCK_PR4', cfg['cov'])
        same_bins(a, b)
        if a.n_voids != b.n_voids:
            warnings.warn(f'Fig 3 {cat}: ACT and PR4 use different voids ({a.n_voids} vs {b.n_voids})')
        log_stats(3, f'{cat} x ACT ({cfg["cov"]})', a)
        log_stats(3, f'{cat} x PR4 ({cfg["cov"]})', b)
        log_stats(3, f'{cat} ACT - PR4 (same voids)', a, b, paired=True)
        ax, axl = _two_dataset_panel(fig, cell, a, b, lab('ACT'), lab('PLANCK_PR4'), C['ACT'],
                                     C['PR4xACT'], cfg['band_of'], legend=False)
        corner_text(ax, nlab(f'{lab(cat)} voids', a), 'upper right')
        headroom(ax, top=0.12)
        if i == 0:
            ax.legend(loc='lower right')
        tops.append(ax); lows.append(axl)
    finish_panels(tops, lows, layout, sharey)
    save(fig, 'fig03_profiles_ACT_PR4')


def fig4():
    cfg = CONFIG['fig4']
    cat = cfg['catalog']
    runs = {m: data_run(cat, m, cfg['cov'], method=cfg['method']) for m in cfg['maps']}
    same_bins(*runs.values())
    ns = {r.n_voids for r in runs.values()}
    if len(ns) > 1:
        warnings.warn(f'Fig 4: products use different voids {ns}')
    ref = runs[cfg['ref']]
    others = [m for m in cfg['maps'] if m != cfg['ref']]
    palette = ['#0072B2', '#009E73', '#D55E00', '#CC79A7', '#E69F00', '#56B4E9']
    markers = ['s', 'D', '^', 'v', 'P', 'X']
    s = CONFIG['kappa_scale']
    w = CONFIG['col_width']
    fig, ax = plt.subplots(figsize=(w, w * 0.78))
    frame_profile(ax, ref.max_Rvoid)
    draw_band(ax, ref, label=r'$1\sigma$ randoms (PR4)')
    nmax = len(others)
    for k, m in enumerate(others):
        dx = CONFIG['x_offset'] * 0.6 * (k - (nmax - 1) / 2)
        run = runs[m]
        ax.plot(run.r + dx, run.net * s, marker=markers[k], ls='-', lw=0.8, ms=3.0, color=palette[k],
                mfc='white', mew=0.8, zorder=3, label=lab(m))
        log_stats(4, f'{cat} x {m} ({cfg["cov"]})', run)
        log_stats(4, f'{cat} {m} - {cfg["ref"]} (same voids)', run, ref, paired=True, amplitude=True)
    draw_points(ax, ref, 'k', 'o', lab(cfg['ref']), zorder=6)
    log_stats(4, f'{cat} x {cfg["ref"]} ({cfg["cov"]})', ref)
    ax.set_xlabel(X_LABEL); ax.set_ylabel(K_LABEL)
    h, l = ax.get_legend_handles_labels()
    first = lab(cfg['ref'])
    order = [l.index(first)] + [i for i, x in enumerate(l) if x != first]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc='lower center',
              bbox_to_anchor=(0.5, 1.01), ncol=3, columnspacing=0.9, handlelength=1.5,
              fontsize=CONFIG['font_size'] - 1.5)
    corner_text(ax, nlab(f'{lab(cat)} voids', ref).replace(' (', '\n('), 'lower right')
    save(fig, 'fig04_planck_products')


def fig5():
    cfg = CONFIG['fig5']
    C = CONFIG['colors']
    panels = cfg['panels']
    dx = CONFIG['x_offset']
    layout = cfg.get('layout', 'vertical')
    fig, cells = make_layout(len(panels), layout, page_h=2.9)
    tops, lows = [], []
    for j, (p, cell) in enumerate(zip(panels, cells)):
        st = data_run(p['catalog'], p['cmb'], p['cov'], method='stamp')
        hp = data_run(p['catalog'], p['cmb'], p['cov'], method='hpx')
        same_bins(st, hp)
        log_stats(5, f"{p['catalog']} x {p['cmb']} stamp", st)
        log_stats(5, f"{p['catalog']} x {p['cmb']} healpix", hp)
        log_stats(5, f"{p['catalog']} x {p['cmb']} stamp - healpix", st, hp, paired=True)
        ax, axl = profile_with_lower(fig, cell)
        frame_profile(ax, hp.max_Rvoid)
        draw_band(ax, hp)
        draw_points(ax, st, C['stamp'], 'D', 'Gnomonic stamps', dx=-dx / 2, mfc='white')
        draw_points(ax, hp, 'k', 'o', 'HEALPix pixels', dx=+dx / 2)
        ax.set_ylabel(K_LABEL)
        if j == 0:
            ax.legend(loc='lower right')
        corner_text(ax, nlab(f"{lab(p['catalog'])} $\\times$ {lab(p['cmb'])}", hp), 'upper right')
        headroom(ax, top=0.15)
        frame_lower(axl, 'residual', hp.max_Rvoid)
        with np.errstate(divide='ignore', invalid='ignore'):
            axl.plot(hp.r, (st.net - hp.net) / hp.err(), 'D-', color=C['stamp'], ms=3, lw=0.7,
                     mfc='white', mew=0.8)
        fit_lower_ylim(axl)
        axl.set_ylabel(r'$\Delta\kappa/\sigma_{\rm HEALPix}$')
        tops.append(ax); lows.append(axl)
    finish_panels(tops, lows, layout, False)
    save(fig, 'fig05_stamp_vs_healpix')


def fig6():
    """Concatenated vs merged multi-seed catalog."""
    cfg = CONFIG['fig6']
    C = CONFIG['colors']
    s = CONFIG['kappa_scale']
    m = data_run(cfg['catalog'], cfg['cmb'], cfg['cov'], selection=cfg['selection'], catalog='merged')
    c = data_run(cfg['catalog'], cfg['cmb'], cfg['cov'], selection=cfg['selection'], catalog='concat')
    same_bins(m, c)
    log_stats(6, f"{cfg['catalog']} x {cfg['cmb']} merged", m)
    if CONFIG['error_kind'] != 'rand':
        warnings.warn("Fig 6: error_kind != 'rand'; the merged errors will not match Fig. 2")
    w = CONFIG['col_width']
    fig = plt.figure(figsize=(w, w * 0.98))
    ax, axl = profile_with_lower(fig, fig.add_gridspec(1, 1)[0])
    frame_profile(ax, m.max_Rvoid)
    draw_band(ax, m)
    if cfg['show_seeds'] and c.res.get('seed_results'):
        seeds = [Run(None, f'seed{k}', res=r, par=c.par) for k, r in enumerate(c.res['seed_results'])]
        P = np.array([sr.net for sr in seeds])
        lo, hi = np.percentile(P, [16, 84], axis=0)
        ax.fill_between(m.r, lo * s, hi * s, color=C['concat'], alpha=0.18, lw=0, zorder=1,
                        label=f'Single seeds (16-84%, {len(seeds)} seeds)')
    e_c = c.err_jk                                       # see CONFIG['fig6']
    ax.fill_between(c.r, (c.net - e_c) * s, (c.net + e_c) * s, color=C['concat'], alpha=0.30, lw=0,
                    zorder=2)
    ax.plot(c.r, c.net * s, '-', color=C['concat'], lw=1.3, zorder=3,
            label=f'Concatenated ({c.n_voids} entries)')
    draw_points(ax, m, 'k', 'o', nlab('Merged', m), zorder=6)
    ax.set_ylabel(K_LABEL)
    h, l = ax.get_legend_handles_labels()
    k = next(i for i, x in enumerate(l) if x.startswith('Concatenated'))
    h[k] = (Patch(color=C['concat'], alpha=0.30, lw=0), h[k])         # line + its JK band
    ax.legend(h, l, loc='lower right', fontsize=CONFIG['font_size'] - 1)
    corner_text(ax, f"{lab(cfg['catalog'])} $\\times$ {lab(cfg['cmb'])}", 'upper left')
    headroom(ax, top=0.10, bottom=0.10)
    frame_lower(axl, 'residual', m.max_Rvoid)
    with np.errstate(divide='ignore', invalid='ignore'):
        d = (c.net - m.net) / m.err()
    axl.plot(m.r, d, 'o-', color=C['concat'], ms=3, lw=0.7)
    fit_lower_ylim(axl)
    axl.set_ylabel(r'$\Delta\kappa/\sigma_{\rm merged}$')
    axl.set_xlabel(X_LABEL)
    STATS_LINES.append(f"[Fig 6] concat - merged: max |Delta|/sigma_merged = {np.nanmax(np.abs(d)):.2f}, "
                       f"rms = {np.sqrt(np.nanmean(d ** 2)):.2f} (same voids: NOT a chi^2 test)")
    fig.align_ylabels()
    save(fig, 'fig06_concat_vs_merge')


def fig7():
    """Websky overview."""
    cfg = CONFIG['fig7']
    C = CONFIG['colors']
    cats = cfg['catalogs']
    tmpl = {'PR4': 'wfPR4_PR4', 'ACT': 'wfPR4_ACTPR4'} if cfg.get('show_template') else {}
    rows = [
        ('PR4', [('raw_FULL', C['ws_full'], ':'), ('raw_PR4', C['ws_raw'], '--'),
                 ('obsPR4_PR4', C['ws_obs'], '-')]),
        ('ACT', [('raw_ACT', C['ws_raw'], '--'), ('obsPR4_ACTPR4', C['ws_obs'], '-'),
                 ('noiseACT_ACT', C['ws_fg'], '-.')]),
    ]
    w = CONFIG['page_width']
    fig, axes = plt.subplots(2, len(cats), figsize=(w, 5.0), sharex=True, sharey=cfg['sharey'],
                             squeeze=False, gridspec_kw={'hspace': 0.06,
                                                         'wspace': 0.06 if cfg['sharey'] else 0.22})
    for i, (foot, curves) in enumerate(rows):
        for j, cat in enumerate(cats):
            ax = axes[i, j]
            frame_profile(ax)
            runs = {}
            for key, col, ls in curves:
                if key == 'raw_FULL' and not cfg['show_full_sky']:
                    continue
                run = websky_run(cat, key)
                runs[key] = run
                draw_curve(ax, run, col, ls, nlab(WEBSKY_LABELS[key].replace('Websky, ', ''), run),
                           alpha=0.18 if key != 'noiseACT_ACT' else 0.3)
                if j == 0 or key != 'raw_FULL':
                    log_stats(7, f'Websky {cat if key != "raw_FULL" else "ALL"} {key}', run)
            t = websky_run_or_none(cat, tmpl.get(foot))
            if t is not None:          # template: same colour and style as in Figs 8, 9, 12
                draw_curve(ax, t, C['ws_tmpl'], '-', WEBSKY_LABELS[tmpl[foot]].replace('Websky ', ''),
                           shade=False, zorder=4)
                log_stats(7, f'Websky {cat} {tmpl[foot]}', t)
                obs = runs.get('obsPR4_PR4' if foot == 'PR4' else 'obsPR4_ACTPR4')
                if obs is not None:   # same voids, same randoms: paired
                    log_stats(7, f'Websky {cat} PR4-like - template', obs, t, paired=True)
            # subsets of the full-sky voids: C_a + C_b (conservative, NOT paired)
            if 'raw_FULL' in runs and 'raw_PR4' in runs:
                log_stats(7, f'Websky {cat} footprint - full sky (subset: conservative)',
                          runs['raw_PR4'], runs['raw_FULL'])
            foot_txt = 'Planck PR4 mask' if foot == 'PR4' else r'ACT $\cap$ PR4 footprint'
            corner_text(ax, f'{lab(cat)} footprint\n{foot_txt}', 'upper left')
            ax.legend(loc='lower right', fontsize=CONFIG['font_size'] - 1.5)
            if j == 0 or not cfg['sharey']:
                ax.set_ylabel(K_LABEL)
            if i == len(rows) - 1:
                ax.set_xlabel(X_LABEL)
    for ax in (axes[:, 0] if cfg['sharey'] else axes.ravel()):
        headroom(ax, top=0.30, bottom=0.60)          # room for the corner text and the legend
    save(fig, 'fig07_websky_overview')


def _data_vs_websky(fignum, cfg, curves_data, tmpl_key, ws_raw_key, extra=None, name=''):
    """One panel per catalogue (rows or columns): data points, Websky curves; residual w.r.t.
    the template (or S/N) below. A single legend on top; catalogue and N in each panel."""
    C = CONFIG['colors']
    cats = cfg['catalogs']
    dx = CONFIG['x_offset']
    layout, sharey = cfg.get('layout', 'vertical'), cfg.get('sharey', False)
    top_pad = 0.62 if layout == 'vertical' else 0.35
    fig, cells = make_layout(len(cats), layout, row_h=2.25, page_h=3.0, top_pad=top_pad,
                             sharey=sharey)
    tops, lows = [], []
    handles = None
    for j, (cat, cell) in enumerate(zip(cats, cells)):
        ax, axl = profile_with_lower(fig, cell)
        frame_profile(ax); frame_lower(axl, cfg['lower'])
        ws = websky_run(cat, tmpl_key)
        runs = [(spec, data_run(cat, spec['cmb'], spec['cov'])) for spec in curves_data]
        same_bins(ws, *[r for _, r in runs])
        # template of each data set: spec['ws_key'] (missing key -> main template; None -> none)
        tmpl = {}
        for k, (spec, _) in enumerate(runs):
            key = spec.get('ws_key', tmpl_key)
            tmpl[k] = ws if key == tmpl_key else websky_run_or_none(cat, key)
        if len({r.n_voids for _, r in runs}) > 1:
            warnings.warn(f'Fig {fignum} {cat}: data sets with different voids')
        for spec, r in runs:
            if spec.get('band'):
                draw_band(ax, r, label=r'$1\sigma$ randoms' + (f" ({spec['short']})" if len(runs) > 1 else ''))
        if cfg['show_raw']:
            wr = websky_run(cat, ws_raw_key)
            draw_curve(ax, wr, C['ws_raw'], '--', WEBSKY_LABELS[ws_raw_key], shade=False)
            log_stats(fignum, f'Websky {cat} {ws_raw_key}', wr)
        for key, col, ls in (extra or []):
            we = websky_run(cat, key)
            draw_curve(ax, we, col, ls, WEBSKY_LABELS[key], alpha=0.3)
            log_stats(fignum, f'Websky {cat} {key}', we)
        tcol = C['ws_tmpl'] if tmpl_key.startswith('wf') else C['ws_obs']
        draw_curve(ax, ws, tcol, '-', WEBSKY_LABELS[tmpl_key])
        log_stats(fignum, f'Websky {cat} {tmpl_key}', ws)
        for k, (spec, _) in enumerate(runs):        # extra templates (e.g. ACT-filtered)
            t = tmpl[k]
            if t is not None and t is not ws:
                draw_curve(ax, t, spec['color'], '-.', WEBSKY_LABELS[spec['ws_key']], alpha=0.2)
                log_stats(fignum, f"Websky {cat} {spec['ws_key']}", t)
        nd = len(runs)
        for k, (spec, r) in enumerate(runs):
            off = dx * (k - (nd - 1) / 2)
            draw_points(ax, r, spec['color'], spec['marker'], lab(spec['cmb']), dx=off, mfc=spec.get('mfc'))
            log_stats(fignum, f"{cat} x {spec['cmb']} {spec['cov']}", r)
            t = tmpl[k]
            if t is not None:                        # data and Websky are independent: C_a + C_b
                log_stats(fignum, f"{cat} x {spec['cmb']} {spec['cov']}", r, t)
            if cfg['lower'] == 'snr':
                draw_snr(axl, r, spec['color'], spec['marker'], dx=off, mfc=spec.get('mfc'))
            elif t is not None:
                draw_residual(axl, r, t, spec['color'], spec['marker'], dx=off, mfc=spec.get('mfc'))
        if cfg['lower'] == 'snr':
            if cfg.get('ws_snr', False):
                draw_snr(axl, ws, tcol, line=True)
        else:
            axl.set_ylabel(r'$(\kappa-\kappa_{\rm WS})/\sigma$')
        fit_lower_ylim(axl)
        ax.set_ylabel(K_LABEL)
        corner_text(ax, nlab(f'{lab(cat)} voids', runs[0][1]), 'lower right')
        headroom(ax, bottom=0.12)
        tops.append(ax); lows.append(axl)
        if handles is None:
            handles = ax.get_legend_handles_labels()
    finish_panels(tops, lows, layout, sharey)
    # legend order: data first, then Websky, then bands
    h, l = handles
    data_l = [lab(sp['cmb']) for sp in curves_data]
    order = ([l.index(x) for x in data_l] + [k for k, x in enumerate(l) if x.startswith('Websky')]
             + [k for k, x in enumerate(l) if 'randoms' in x])
    H = fig.get_size_inches()[1]
    ncol = 2 if layout == 'vertical' else min(len(order), 4)
    fig.legend([h[k] for k in order], [l[k] for k in order], loc='lower center',
               bbox_to_anchor=(0.5, 1 - top_pad / H + 0.004), ncol=ncol, columnspacing=1.0,
               handlelength=1.6, fontsize=CONFIG['font_size'] - 1)
    save(fig, name)


def fig8():
    cfg = CONFIG['fig8']
    curves = [{'cmb': 'PLANCK_PR4', 'cov': '', 'color': 'k', 'marker': 'o', 'band': True, 'short': 'PR4'}]
    _data_vs_websky(8, cfg, curves, cfg.get('template', 'wfPR4_PR4'), 'raw_PR4',
                    name='fig08_data_vs_websky_PR4')


def fig9():
    cfg = CONFIG['fig9']
    C = CONFIG['colors']
    curves = [
        {'cmb': 'ACT', 'cov': 'covACTxPR4', 'color': C['ACT'], 'marker': 'o',
         'band': 'ACT' in cfg['band_of'], 'short': 'ACT',
         'ws_key': cfg.get('act_template')},       # None: ACT is not compared with a template
        {'cmb': 'PLANCK_PR4', 'cov': 'covACTxPR4', 'color': C['PR4xACT'], 'marker': 's', 'mfc': 'white',
         'band': 'PR4xACT' in cfg['band_of'], 'short': 'PR4'},
    ]
    extra = [('noiseACT_ACT', C['ws_fg'], '-.')] if cfg['show_fg'] else None
    _data_vs_websky(9, cfg, curves, cfg.get('template', 'wfPR4_ACTPR4'), 'raw_ACT', extra=extra,
                    name='fig09_data_vs_websky_ACT')


# =====================================================================================
# Profile fits (Figs 10-12)
# =====================================================================================
def _parse_fit_dat(path):
    """Franco's fitprofile_*.dat -> {model: dict}. See the module docstring."""
    d = np.genfromtxt(path, comments='#')
    r, k_p13, k_hsw, r_res, res_p13, res_hsw = d.T[:6]
    m = np.isfinite(r_res)
    cols = {'P13': (k_p13, res_p13), 'HSW': (k_hsw, res_hsw)}
    summ, cur = {}, None
    with open(path) as f:
        for line in f:
            t = line.lstrip('#').strip()
            if not line.startswith('#') or not t:
                continue
            if t in cols:
                cur = t; summ[cur] = {'free': {}, 'fixed': {}, 'chi2': np.nan}
            elif cur and t.startswith('chi^2'):
                summ[cur]['chi2'] = float(t.split('=')[1])
            elif cur and '=' in t:
                name, val = [x.strip() for x in t.split('=', 1)]
                if '(fixed)' in val:
                    summ[cur]['fixed'][name] = float(val.split()[0])
                else:
                    med, err = val.split('+/-')
                    lo, hi = [abs(float(x)) for x in err.replace(',', ' ').split()]
                    summ[cur]['free'][name] = (float(med), lo, hi)
    out = {}
    for M in CONFIG['fits']['models']:
        if M not in cols:
            continue
        k, res = cols[M]
        sm = summ.get(M, {'free': {}, 'fixed': {}, 'chi2': np.nan})
        out[M] = {'r': r, 'best': k, 'lo': None, 'hi': None, 'chain': None,
                  'params': list(sm['free']), 'summary': sm['free'], 'chi2_file': sm['chi2'],
                  'res_r': r_res[m], 'res': res[m]}
    return out


def load_fit(case):
    """{model: {'r', 'best', 'lo', 'hi', 'chain', 'params', 'summary', ...}} or None."""
    cfg = CONFIG['fits']
    hits = sorted(glob.glob(os.path.join(cfg['dir'], cfg.get('pattern', 'fit_{case}.npz').format(case=case))))
    if len(hits) > 1:
        raise RuntimeError(f'fit {case}: {len(hits)} files match, make the pattern more specific:\n   '
                           + '\n   '.join(hits))
    if not hits:
        npz = os.path.join(cfg['dir'], f'fit_{case}.npz')
        if not os.path.exists(npz):
            have = sorted(os.path.basename(f) for f in glob.glob(os.path.join(cfg['dir'], '*.dat')))
            near = difflib.get_close_matches(f'fitprofile_{case}_z010-050.dat', have, n=3, cutoff=0.6)
            warnings.warn(f'fit {case}: no file matching {cfg.get("pattern")} in {cfg["dir"]}'
                          + (f'; closest names: {near}' if near else '') + '; profile drawn without fits')
            return None
        hits = [npz]
    path = hits[0]
    if path.endswith('.dat'):
        out = _parse_fit_dat(path) or None
        ch = os.path.join(cfg['dir'], f'chains_{case}.npz')        # optional posterior samples
        if out and os.path.exists(ch):
            f = np.load(ch, allow_pickle=False)
            for M, m in out.items():
                if f'{M}_chain' in f and f'{M}_params' in f:
                    m['chain'] = np.asarray(f[f'{M}_chain'], float)
                    m['params'] = [str(p) for p in f[f'{M}_params']]
        return out
    f = np.load(path, allow_pickle=False)
    out = {}
    for M in cfg['models']:
        if f'{M}_best' not in f:
            continue
        out[M] = {'r': np.asarray(f['r'], float), 'best': np.asarray(f[f'{M}_best'], float),
                  'lo': np.asarray(f[f'{M}_lo'], float) if f'{M}_lo' in f else None,
                  'hi': np.asarray(f[f'{M}_hi'], float) if f'{M}_hi' in f else None,
                  'chain': np.asarray(f[f'{M}_chain'], float) if f'{M}_chain' in f else None,
                  'params': [str(p) for p in f[f'{M}_params']] if f'{M}_params' in f else None,
                  'summary': None, 'chi2_file': np.nan, 'res_r': None, 'res': None}
    return out or None


def check_fit_data(case, run, fit, tol=0.3):
    """Compare the data the fit used (model + residual at the bins) with the run of the panel."""
    for M, m in fit.items():
        if m.get('res') is None:
            continue
        if len(m['res_r']) != len(run.r) or not np.allclose(m['res_r'], run.r, atol=1e-3):
            warnings.warn(f'fit {case}: residual bins differ from the run bins')
            return
        implied = np.interp(m['res_r'], m['r'], m['best']) + m['res']
        dev = np.nanmax(np.abs(implied - run.net) / run.err_rand)
        dev_p = np.nanmax(np.abs(implied - np.asarray(run.res['profile'])) / run.err_rand)
        line = (f"[fit check] {case} {M}: max |data_fit - data_panel|/sigma = {dev:.2f} "
                f"({run.tag}, N={run.n_voids})")
        bad = False
        if dev_p < 0.05 < dev:                    # matches the raw profile, not the net one
            line += ' -> fitted on the profile WITHOUT subtracting <kappa_rand>'; bad = True
        elif dev > tol:
            line += ' -> the fit was NOT done on the data of this panel'; bad = True
        STATS_LINES.append(line)
        if bad:
            warnings.warn(line)
        return line                                         # same data for every model


def panel_run(p):
    """Data (or Websky) run of a fit panel."""
    if 'websky' in p:
        return websky_run(p['catalog'], p['websky'])
    return data_run(p['catalog'], p['cmb'], p['cov'])


def panel_label(p, run):
    if 'websky' in p:
        kind = {'raw_PR4': 'noiseless', 'obsPR4_PR4': 'PR4-like', 'wfPR4_PR4': 'template'}.get(
            p['websky'], p['websky'])
        return f"Websky {kind} ({lab(p['catalog'])}, $N={run.n_voids}$)"
    return nlab(f"{lab(p['catalog'])} $\\times$ {lab(p['cmb'])}", run)


def model_on_bins(m, r):
    return np.interp(r, m['r'], m['best'], left=np.nan, right=np.nan)


def chi2_model(run, model_bins, npar):
    """chi^2 of data - model with C^rand (Hartlap), 18 bins; dof = bins - npar."""
    d = run.net - model_bins
    good = np.isfinite(d)
    p = int(good.sum())
    h = (run.n_rand - p - 2) / (run.n_rand - 1)
    c2 = float(h * d[good] @ np.linalg.inv(run.cov_rand[np.ix_(good, good)]) @ d[good])
    dof = p - (npar if npar is not None else 0)
    return c2, dof, float(chi2_dist.sf(c2, dof)) if dof > 0 else np.nan


def _fit_figure(fignum, cfg, name):
    C = CONFIG['colors']
    s = CONFIG['kappa_scale']
    panels = cfg['panels']
    layout, sharey = cfg.get('layout', 'horizontal'), cfg.get('sharey', False)
    fig, cells = make_layout(len(panels), layout, page_h=3.0, top_pad=0.3, sharey=sharey)
    tops, lows = [], []
    any_fit = False
    for j, (p, cell) in enumerate(zip(panels, cells)):
        run = panel_run(p)
        fit = load_fit(p['case'])
        ax, axl = profile_with_lower(fig, cell)
        frame_profile(ax, run.max_Rvoid)
        draw_band(ax, run)
        log_stats(fignum, f"{p['case']} data", run)
        if fit:
            any_fit = True
            check_fit_data(p['case'], run, fit)
            for M, m in fit.items():
                ls = CONFIG['fits']['linestyles'].get(M, '-')
                if m['lo'] is not None and m['hi'] is not None:
                    ax.fill_between(m['r'], m['lo'] * s, m['hi'] * s, color=C[M], alpha=0.22, lw=0, zorder=2)
                ax.plot(m['r'], m['best'] * s, ls=ls, color=C[M], lw=1.3, zorder=3, label=lab(M))
                mb = model_on_bins(m, run.r)
                npar = len(m['params']) if m['params'] else None
                c2, dof, pte = chi2_model(run, mb, npar)
                STATS_LINES.append(f"[Fig {fignum}] {p['case']:<11s} {M:<4s} fit: chi2 = {c2:.1f}/{dof} "
                                   f"(PTE = {pte:.2f}) with C^rand, Hartlap"
                                   + ('' if npar else '  [npar unknown: dof = bins]')
                                   + (f"  | file: chi2 = {m['chi2_file']:.3g}"
                                      if np.isfinite(m.get('chi2_file', np.nan)) else ''))
                with np.errstate(divide='ignore', invalid='ignore'):
                    axl.plot(run.r, (run.net - mb) / run.err(), marker='o' if M == 'HSW' else 's',
                             ls=ls, lw=0.7, ms=3, color=C[M], mfc='white' if M != 'HSW' else C[M], mew=0.8)
            frame_lower(axl, 'residual', run.max_Rvoid)
            axl.set_ylabel(r'$(\kappa-\kappa_{\rm fit})/\sigma$')
        else:
            frame_lower(axl, 'snr', run.max_Rvoid)
            draw_snr(axl, run, 'k')
        draw_points(ax, run, 'k', 'o', 'Data', zorder=cfg.get('data_zorder', 6))
        ax.set_ylabel(K_LABEL)
        corner_text(ax, panel_label(p, run), 'lower right')
        headroom(ax, bottom=0.20)
        fit_lower_ylim(axl)
        tops.append(ax); lows.append(axl)
    finish_panels(tops, lows, layout, sharey)
    h, l = [], []
    for a in tops:                                   # first panel may have no fit
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    rank = {'Data': 0, **{lab(M): 1 + k for k, M in enumerate(CONFIG['fits']['models'])}}
    order = sorted(range(len(l)), key=lambda k: rank.get(l[k], 99))
    h, l = [h[k] for k in order], [l[k] for k in order]
    H = fig.get_size_inches()[1]
    fig.legend(h, l, loc='lower center', bbox_to_anchor=(0.5, 1 - 0.3 / H + 0.004),
               ncol=len(l), columnspacing=1.2)
    if not any_fit:
        warnings.warn(f'Fig {fignum}: no fit files yet; profiles and S/N only')
    save(fig, name)


def fig10():
    _fit_figure(10, CONFIG['fig10'], 'fig10_fits_PR4')




# ---- posterior samples (Figs 11-12): Franco's emcee HDF5 files ---------------------------------
_CHAINS = {}


def _chain_path(case):
    cfg = CONFIG['fits']
    d = cfg.get('chains_dir') or os.path.join(cfg['dir'], 'chains')
    hits = sorted(glob.glob(os.path.join(d, cfg['chain_pattern'].format(case=case))))
    if len(hits) > 1:
        raise RuntimeError(f'chains {case}: {len(hits)} files match:\n   ' + '\n   '.join(hits))
    return hits[0] if hits else None


def load_chain(case, M):
    """Posterior of model M for one case, from fitting_<case>_*.hdf5 (emcee backend):
    {'samples' (n, npar), 'names', 'ranges' {p: prior}, 'summary' {p: (med, lo, hi)}, 'chi2', 'ndof',
    'path'} or None. Burn-in and thinning from CONFIG['fits']; the column order of the chain is
    CONFIG['fits']['chain_params'][M] and is checked against the medians stored in the file."""
    key = (case, M)
    if key in _CHAINS:
        return _CHAINS[key]
    _CHAINS[key] = None
    path = _chain_path(case)
    if path is None:
        cfg = CONFIG['fits']
        warnings.warn(f"chains {case}: no {cfg['chain_pattern'].format(case=case)} in "
                      f"{cfg.get('chains_dir') or os.path.join(cfg['dir'], 'chains')}")
        return None
    import h5py                                       # only Figs 11-12 need it
    cfg = CONFIG['fits']
    with h5py.File(path, 'r') as f:
        grp = cfg['chain_group'].format(model=M)
        if grp not in f:
            warnings.warn(f'chains {case}: no {grp} in {os.path.basename(path)}')
            return None
        raw = np.asarray(f[grp]['chain'])              # (steps, walkers, npar)
        sgrp = cfg['summary_group'].format(model=M)
        att = dict(f[sgrp].attrs) if sgrp in f else {}
    if cfg['burn'] >= raw.shape[0]:
        raise ValueError(f'chains {case} {M}: burn-in {cfg["burn"]} >= {raw.shape[0]} steps')
    flat = raw[cfg['burn']::cfg['thin']].reshape(-1, raw.shape[-1])
    names = list(cfg['chain_params'][M])
    if len(names) != flat.shape[1]:
        raise ValueError(f'chains {case} {M}: {flat.shape[1]} columns, chain_params gives {names}')
    ranges, summary = {}, {}
    for j, p in enumerate(names):
        col = flat[:, j]
        if f'{p}_lim' in att:
            ranges[p] = tuple(float(v) for v in att[f'{p}_lim'])
        if f'{p}_median' in att:                      # Franco's numbers (same as the .dat footer)
            med = float(att[f'{p}_median'])
            lo, hi = (abs(float(v)) for v in att[f'{p}_err'])
            if abs(np.median(col) - med) > 0.1 * np.std(col):
                warnings.warn(f'chains {case} {M}: column {j} median {np.median(col):.3g} != stored '
                              f'{p}_median {med:.3g}; check chain_params order')
        else:
            q = np.percentile(col, [16, 50, 84])
            med, lo, hi = q[1], q[1] - q[0], q[2] - q[1]
        summary[p] = (med, lo, hi)
    out = {'samples': flat, 'names': names, 'ranges': ranges, 'summary': summary, 'path': path,
           'chi2': float(att['chi2_red'] * att['ndof']) if 'chi2_red' in att else np.nan,
           'ndof': int(att['ndof']) if 'ndof' in att else None}
    _CHAINS[key] = out
    return out


def _mcsamples(ch, label=''):
    """getdist MCSamples with the prior ranges (boundary-corrected Gaussian kernels)."""
    from getdist import MCSamples                     # only Figs 11-12 need it
    import contextlib, io as _io
    tex = CONFIG['fig11']['tex']
    with contextlib.redirect_stdout(_io.StringIO()):  # getdist prints 'Removed no burn in'
        return MCSamples(samples=ch['samples'], names=ch['names'],
                         labels=[tex.get(p, p).strip('$') for p in ch['names']],
                         ranges=ch['ranges'], label=label, ignore_rows=0,
                         settings=dict(CONFIG['fits']['kde']))


def density_1d(ch, p):
    """x, P/P_max of the 1D marginal of p (getdist KDE, Gaussian kernel)."""
    key = ('mcs', id(ch))
    if key not in _CHAINS:
        _CHAINS[key] = _mcsamples(ch)
    d = _CHAINS[key].get1DDensity(p)
    return np.asarray(d.x), np.asarray(d.P) / np.max(d.P)


def posterior_flags(ch, p, xlim=None):
    """Words for figure_stats.txt: one-sided (mass piled at a prior edge), prior-dominated, bimodal,
    and the fraction of the posterior outside the plotted range."""
    from scipy.signal import find_peaks
    flags = []
    x, P = density_1d(ch, p)
    a, b = ch['ranges'].get(p, (x[0], x[-1]))
    for edge, val in ((a, P[0]), (b, P[-1])):
        if val > 0.3 and np.isclose(x[0] if edge == a else x[-1], edge, atol=0.02 * (b - a)):
            flags.append(f'{p}: one-sided (P={val:.2f} P_max at the prior edge {edge:g})')
    med, lo, hi = ch['summary'][p]
    if lo + hi > CONFIG['fig11'].get('prior_frac', 0.8) * 0.68 * (b - a):
        flags.append(f'{p}: prior-dominated')
    pk, _ = find_peaks(np.r_[0, P, 0], prominence=0.15)
    if len(pk) > 1:
        flags.append(f'{p}: {len(pk)} modes at {", ".join(f"{x[k - 1]:.2f}" for k in pk)}')
    if xlim is not None:
        s = ch['samples'][:, ch['names'].index(p)]
        out = np.mean((s < xlim[0]) | (s > xlim[1]))
        if out > 0.01:
            flags.append(f'{p}: {100 * out:.0f}% of the posterior outside the plotted range {xlim}')
    return flags


def _fig11_rows(cfg):
    """[('head', text) | ('row', label, case, {M: chain or None}, dat_fit or None)], empty groups out."""
    items = []
    for e in cfg['summary']:
        if isinstance(e, str):
            items.append(('head', e))
            continue
        case, label = e
        chains = {M: load_chain(case, M) for M in CONFIG['fits']['models']}
        dat = load_fit(case)
        if dat:                                      # same Delta-kappa / right-run check as Fig 10
            try:
                check_fit_data(case, run_of_case(case), dat)
            except (FileNotFoundError, KeyError, ValueError) as e:
                warnings.warn(f'Fig 11: data of {case} not checked ({e})')
        if any(chains.values()) or (dat and any(m.get('summary') for m in dat.values())):
            items.append(('row', label, case, chains, dat))
        else:
            warnings.warn(f'Fig 11: neither chains nor .dat for {case}; row dropped')
    return [it for k, it in enumerate(items)
            if it[0] == 'row' or (k + 1 < len(items) and items[k + 1][0] == 'row')]


def fig11():
    """Half-violins of the 1D posteriors of delta_c and r_s (HSW above the line, P13 below; Gaussian
    KDE with boundary correction, each half normalised to its peak) with median and 68% interval,
    for every case of CONFIG['fig11']['summary']. The x range is the prior, so prior-dominated
    posteriors show as flat halves. A case without chains is drawn from its .dat summary only."""
    cfg = CONFIG['fig11']
    C = CONFIG['colors']
    items = _fig11_rows(cfg)
    if not any(it[0] == 'row' for it in items):
        warnings.warn('Fig 11: no fits found; skipped')
        return
    ys, y = [], 0.0
    for k in range(len(items) - 1, -1, -1):          # bottom-up; a header sits close to its rows
        ys.append(y)
        y += cfg['head_gap'] if (k > 0 and items[k - 1][0] == 'head') else 1.0
    ys = ys[::-1]
    pars, models = cfg['params'], CONFIG['fits']['models']
    half, off = cfg['half_height'], cfg['marker_offset']
    side = {models[0]: +1, models[-1]: -1}           # first model above the line
    mk = {'HSW': 'o', 'P13': 's'}
    nrow = sum(it[0] == 'row' for it in items)
    fig, axes = plt.subplots(1, len(pars), figsize=(CONFIG['col_width'], cfg['row_h'] * nrow + 0.9),
                             sharey=True, squeeze=False, gridspec_kw={'wspace': 0.07})
    for ax, P in zip(axes[0], pars):
        xl = cfg['xlim'][P]
        for it, yy in zip(items, ys):
            if it[0] == 'head':
                if yy != ys[0]:                      # separator between groups
                    ax.axhline(yy + 0.5, color='0.55', lw=0.6)
                continue
            _, label, case, chains, dat = it
            ax.axhline(yy, color='k', lw=0.4, alpha=0.3, zorder=1)
            for M in models:
                sgn = side.get(M, +1)
                ch = chains.get(M)
                if ch is not None and P in ch['names']:
                    x, dens = density_1d(ch, P)
                    sel = (x >= xl[0]) & (x <= xl[1])
                    ax.fill_between(x[sel], yy, yy + sgn * half * dens[sel], color=C[M], alpha=0.35,
                                    lw=0, zorder=2)
                    ax.plot(x[sel], yy + sgn * half * dens[sel], color=C[M], lw=0.9, zorder=3)
                    sm = ch['summary']
                else:
                    sm = ((dat or {}).get(M) or {}).get('summary') or {}
                if P not in sm:
                    continue
                med, lo, hi = sm[P]
                ax.errorbar(med, yy + sgn * off, xerr=[[lo], [hi]], fmt=mk.get(M, 'o'), color=C[M],
                            mfc=C[M] if M == models[0] else 'white', ms=3.2, mew=0.9, elinewidth=0.9,
                            capsize=1.6, zorder=4)
        ax.set_xlim(*xl)
        ax.set_xlabel(cfg['tex'].get(P, P))
        ax.tick_params(axis='y', which='both', left=False, right=False)
        if P == 'rs':
            ax.axvline(1, color='0.5', lw=0.8, ls='--', zorder=0)
    axes[0, 0].set_yticks(ys)
    axes[0, 0].set_yticklabels([it[1] for it in items])
    for t, it in zip(axes[0, 0].get_yticklabels(), items):
        if it[0] == 'head':
            t.set_fontweight('bold')
    axes[0, 0].set_ylim(min(ys) - 0.55, max(ys) + 0.55)
    H = fig.get_size_inches()[1]
    fig.subplots_adjust(top=1 - 0.3 / H)
    handles = [Line2D([], [], color=C[M], marker=mk.get(M, 'o'), mfc=C[M] if M == models[0] else 'white',
                      ms=4, lw=1.0, mew=0.9) for M in models]
    fig.legend(handles, [lab(M) for M in models], loc='lower center', ncol=len(models),
               bbox_to_anchor=(0.5, 1 - 0.3 / H))
    for it in items:                                  # numbers and warnings -> figure_stats.txt
        if it[0] != 'row':
            continue
        _, label, case, chains, dat = it
        for M in models:
            ch = chains.get(M)
            if ch is None:
                sm = ((dat or {}).get(M) or {}).get('summary') or {}
                STATS_LINES.append(f"[Fig 11] {case:<34s} {M:<4s} (no chain: .dat) " + '  '.join(
                    f"{k} = {v[0]:.3g} -{v[1]:.2g} +{v[2]:.2g}" for k, v in sm.items() if k in pars))
                continue
            parts, flags = [], []
            for P in pars:
                med, lo, hi = ch['summary'][P]
                s = ch['samples'][:, ch['names'].index(P)]
                q = np.percentile(s, [2.5, 5, 95, 97.5])
                parts.append(f"{P} = {med:.3g} -{lo:.2g} +{hi:.2g} [95%: {q[0]:.2f}, {q[3]:.2f}; "
                             f"5%: {q[1]:.2f}, 95%: {q[2]:.2f}]")
                flags += posterior_flags(ch, P, cfg['xlim'][P])
            chi = f"  chi2 = {ch['chi2']:.1f}/{ch['ndof']}" if np.isfinite(ch['chi2']) else ''
            STATS_LINES.append(f"[Fig 11] {case:<34s} {M:<4s} " + '  '.join(parts) + chi
                               + (f"   [{'; '.join(flags)}]" if flags else ''))
    save(fig, 'fig11_fit_parameters')


def _draw_2d(ax, mcs, px, py, color, ls, filled, lw):
    """68/95% contours of one getdist MCSamples: filled (light 95% band, dark 68% core) or lines."""
    d = mcs.get2DDensityGridData(px, py, num_plot_contours=2)
    lv = sorted(d.contours)                          # [95%, 68%] density levels
    if filled:
        ax.contourf(d.x, d.y, d.P, levels=[lv[0], lv[1], d.P.max() * 1.01],
                    colors=[to_rgba(color, 0.35), to_rgba(color, 0.85)], zorder=2)
    ax.contour(d.x, d.y, d.P, levels=lv, colors=[color], linewidths=lw, linestyles=ls, zorder=3)


def param_shift(a, b, pars, n_pairs=40000, n_eval=8000, seed=1):
    """Joint parameter-shift test of two INDEPENDENT posteriors a and b (e.g. data and Websky):
    the samples of Delta = theta_a - theta_b (random pairs) are smoothed with a Gaussian KDE and
    P = Pr[p(Delta) > p(0)] is the probability mass more likely than no shift; n_sigma =
    sqrt(2) erfinv(P) (two-sided Gaussian equivalent). Depends on the priors where a posterior is
    truncated by them (e.g. r_s of HSW at 2.5)."""
    from scipy.stats import gaussian_kde
    from scipy.special import erfinv
    rng = np.random.default_rng(seed)
    ia = [a['names'].index(p) for p in pars]
    ib = [b['names'].index(p) for p in pars]
    D = (a['samples'][rng.integers(len(a['samples']), size=n_pairs)][:, ia]
         - b['samples'][rng.integers(len(b['samples']), size=n_pairs)][:, ib])
    k = gaussian_kde(D.T)
    sub = D[rng.integers(n_pairs, size=n_eval)]
    P = float(np.mean(k(sub.T) > k(np.zeros((len(pars), 1)))[0]))
    return P, float(np.sqrt(2) * erfinv(min(P, 1 - 1e-12)))


def fig12():
    """Posterior contours (68 and 95%) of delta_c and r_s for CONFIG['fig12']['case'] (filled, model
    colour) with the Websky fits of CONFIG['fig12']['compare'] as lines. layout 'split': one triangle
    per model, side by side (page width); 'single': every model in one triangle (column width), the
    model given by the line style. Gaussian KDE with the prior as boundary (getdist)."""
    cfg = CONFIG['fig12']
    C = CONFIG['colors']
    pars, models = cfg['params'], cfg['models']
    data = {M: load_chain(cfg['case'], M) for M in models}
    if not any(data.values()):
        warnings.warn(f"Fig 12: no chains for {cfg['case']}; skipped")
        return
    comp = [(spec, {M: load_chain(spec['case'], M) for M in models}) for spec in cfg['compare']]
    groups = [[M] for M in models] if cfg['layout'] == 'split' else [models]
    n = len(pars)
    W = CONFIG['page_width'] if len(groups) > 1 else CONFIG['col_width']
    fig = plt.figure(figsize=(W, W / len(groups) * 0.98))
    outer = fig.add_gridspec(1, len(groups), wspace=0.16)
    lw = 1.0
    sets_all = [ch for ch in data.values() if ch] + [ch for _, cc in comp for ch in cc.values() if ch]
    rng = {}
    for P in pars:                                   # common range: posterior bulk, inside the prior
        lo = min(np.percentile(c['samples'][:, c['names'].index(P)], 0.3) for c in sets_all)
        hi = max(np.percentile(c['samples'][:, c['names'].index(P)], 99.7) for c in sets_all)
        pa = min(c['ranges'].get(P, (-np.inf, np.inf))[0] for c in sets_all)
        pb = max(c['ranges'].get(P, (-np.inf, np.inf))[1] for c in sets_all)
        pr = cfg.get('ranges', {}).get(P)
        rng[P] = pr if pr else (max(lo - 0.04 * (hi - lo), pa), min(hi + 0.04 * (hi - lo), pb))
    for g, ms in enumerate(groups):
        sub = outer[g].subgridspec(n, n, hspace=0.05, wspace=0.05)
        axes = [[fig.add_subplot(sub[i, j]) if j <= i else None for j in range(n)] for i in range(n)]
        sets = []                                    # (mcsamples, colour, ls, filled, label)
        for M in ms:
            if data[M] is None:
                continue
            ls_m = '-' if len(ms) == 1 else CONFIG['fits']['linestyles'].get(M, '-')
            sets.append((_mcsamples(data[M]), C[M], ls_m, True,
                         f"{cfg['title']}" + (f' ({lab(M)})' if len(ms) == 1 else f', {lab(M)}')))
            for spec, cc in comp:
                if cc[M] is None:
                    continue
                ls_c = spec['ls'] if len(ms) == 1 else CONFIG['fits']['linestyles'].get(M, '-')
                col = C.get(spec['color'], spec['color'])
                sets.append((_mcsamples(cc[M]), col, ls_c, False,
                             spec['label'] + ('' if len(ms) == 1 else f', {lab(M)}')))
        for mcs, col, ls, filled, _ in sets[::-1]:   # data drawn last (on top)
            for i, Py in enumerate(pars):
                for j, Px in enumerate(pars[:i + 1]):
                    ax = axes[i][j]
                    if i == j:
                        d = mcs.get1DDensity(Px)
                        ax.plot(d.x, d.P / d.P.max(), color=col, ls=ls, lw=lw + (0.3 if filled else 0),
                                zorder=3 if filled else 2)
                    else:
                        _draw_2d(ax, mcs, Px, Py, col, ls, filled, lw)
        for i, Py in enumerate(pars):
            for j, Px in enumerate(pars[:i + 1]):
                ax = axes[i][j]
                ax.set_xlim(*rng[Px])
                if i == j:
                    ax.set_ylim(0, 1.08)
                    ax.set_yticks([])
                    ax.tick_params(axis='y', which='both', left=False, right=False)
                else:
                    ax.set_ylim(*rng[Py])
                if Px == 'rs' or (Py == 'rs' and i != j):
                    (ax.axvline if Px == 'rs' else ax.axhline)(1, color='0.6', lw=0.6, ls=':', zorder=1)
                if i == n - 1:
                    ax.set_xlabel(cfg['tex'].get(Px, Px))
                else:
                    ax.tick_params(labelbottom=False)
                if j == 0 and i > 0:
                    ax.set_ylabel(cfg['tex'].get(Py, Py))
                elif i != j or j > 0:
                    ax.tick_params(labelleft=False)
        lax = fig.add_subplot(sub[0, n - 1])
        lax.axis('off')
        handles = [Patch(fc=col, ec=col, alpha=0.85) if filled else Line2D([], [], color=col, ls=ls, lw=lw)
                   for _, col, ls, filled, _ in sets]
        lax.legend(handles, [s[4] for s in sets], loc='upper right', frameon=False,
                   fontsize=CONFIG['font_size'] - 1, handlelength=1.8)
        fig.align_ylabels([axes[i][0] for i in range(n)])
    js = cfg.get('joint_shift')
    for M in models:
        if data[M] is None:
            continue
        def rho(c):
            s = c['samples'][:, [c['names'].index(P) for P in pars]]
            return np.corrcoef(s.T)[0, 1] if len(pars) == 2 else np.nan
        line = f"[Fig 12] {cfg['case']} {M}: " + '  '.join(
            f"{P} = {data[M]['summary'][P][0]:.3g}" for P in pars) + f"  corr = {rho(data[M]):+.2f}"
        for spec, cc in comp:
            if cc[M] is None:
                continue
            line += (f" | {spec['case']}: " + '  '.join(f"{P} = {cc[M]['summary'][P][0]:.3g}" for P in pars)
                     + f"  corr = {rho(cc[M]):+.2f}")
            if js:
                Pj, ns = param_shift(data[M], cc[M], pars, **js)
                line += f"  joint shift data - this: P = {Pj:.3f} ({ns:.2f} sigma)"
        STATS_LINES.append(line)
    save(fig, 'fig12_fit_posteriors')


_WS_CASE = {'PLANCK-RAW': 'raw_PR4', 'PLANCK-WF': 'wfPR4_PR4', 'ACT': 'raw_ACT',
            'PLANCK-in-ACT-WF': 'wfPR4_ACTPR4', 'ACT-WF': 'wfACT_ACTPR4',
            'PLANCK': 'obsPR4_PR4', 'PLANCK-in-ACT': 'obsPR4_ACTPR4'}


def run_of_case(case):
    """Run a fit case refers to: CMB_<cat>_{PLANCK,ACT,PLANCK-in-ACT}, SIM_<cat>_Websky-as-<X>."""
    kind, cat, rest = case.split('_', 2)
    if kind == 'CMB':
        return {'PLANCK': lambda: data_run(cat, 'PLANCK_PR4', ''),
                'ACT': lambda: data_run(cat, 'ACT', 'covACTxPR4'),
                'PLANCK-in-ACT': lambda: data_run(cat, 'PLANCK_PR4', 'covACTxPR4')}[rest]()
    return websky_run(cat, _WS_CASE[rest.replace('Websky-as-', '')])


def list_fits():
    """Every .dat in the fits dir: date, models, which CONFIG case it serves, and whether its data
    are Delta kappa or the raw profile (needs the case to be a fig10 panel or resolvable below)."""
    cfg = CONFIG['fits']
    cases = {p['case']: p for p in CONFIG['fig10']['panels']}
    wanted = [e[0] for e in CONFIG['fig11']['summary'] if not isinstance(e, str)]
    wanted += [CONFIG['fig12']['case']] + [c['case'] for c in CONFIG['fig12']['compare']]
    files = sorted(glob.glob(os.path.join(cfg['dir'], '*.dat')))
    print(f"fits dir: {cfg['dir']}  ({len(files)} .dat)")
    used = set()
    for case in dict.fromkeys(list(cases) + wanted):
        hits = sorted(glob.glob(os.path.join(cfg['dir'], cfg['pattern'].format(case=case))))
        used.update(hits)
        if not hits:
            print(f"  MISSING  {case}")
            continue
        for h in hits:
            t = time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(h)))
            fit = _parse_fit_dat(h) or {}
            print(f"  {t}  {case:<38s} <- {os.path.basename(h)}  models={sorted(fit)}")
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    line = check_fit_data(case, run_of_case(case), fit)
                print(f"           {line.split('] ', 1)[1] if line else 'no residual column: not checked'}")
            except Exception as e:                    # run not available here, unknown case name
                print(f"           data not checked ({type(e).__name__}: {e})")
    for f in files:
        if f not in used:
            t = time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(f)))
            print(f"  UNUSED   {t}  {os.path.basename(f)}")


FIGS = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6, 7: fig7, 8: fig8, 9: fig9,
        10: fig10, 11: fig11, 12: fig12}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--figs', type=int, nargs='*')
    ap.add_argument('--data_dir'); ap.add_argument('--websky_dir'); ap.add_argument('--out_dir')
    ap.add_argument('--fits_dir')
    ap.add_argument('--list_fits', action='store_true', help='list fit files per case and exit')
    args = ap.parse_args()
    for k in ('data_dir', 'websky_dir', 'out_dir'):
        if getattr(args, k):
            CONFIG[k] = getattr(args, k)
    if args.fits_dir:
        CONFIG['fits']['dir'] = args.fits_dir
    if args.list_fits:
        list_fits()
        return
    set_style()
    for n in (args.figs or CONFIG['figures']):
        print(f'[Fig {n}]')
        try:
            FIGS[n]()
        except (FileNotFoundError, KeyError) as e:      # e.g. Fig 6 without a 'both' run
            warnings.warn(f'Fig {n} skipped: {e}')
    os.makedirs(CONFIG['out_dir'], exist_ok=True)
    head = (f"# error_kind={CONFIG['error_kind']} | chi2 Hartlap-corrected; sigma = two-sided Gaussian "
            f"equivalent of the PTE (chi^2 distribution)\n"
            f"# 'vs 0': C^rand | 'vs X': C_a + C_b (independent profiles, e.g. data vs Websky)\n"
            f"# 'vs X [paired]': same voids, covariance of the differences of the paired random stacks"
            f"{'' if CONFIG['paired_tests'] else ' (DISABLED: paired_tests=False)'}\n"
            f"# A/A_ref - 1: fractional amplitude relative to the reference on the same voids\n")
    with open(os.path.join(CONFIG['out_dir'], 'figure_stats.txt'), 'w') as f:
        f.write(head + '\n'.join(STATS_LINES) + '\n')
    print(f"[stats] {os.path.join(CONFIG['out_dir'], 'figure_stats.txt')}")


if __name__ == '__main__':
    main()
