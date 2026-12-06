#!/usr/bin/env python3
"""
significance_table.py -- detection statistics of the WHVoidsCMB lensing profiles.

For every case in CONFIG['cases'] it computes, with the net profile of the pipeline
(profile - <randoms>) and for each covariance in CONFIG['covariances']:

  chi2_0 (full)    chi^2 against zero, all radial bins (0 - max_Rvoid R_v)
  chi2_0 (inner)   chi^2 against zero, bins with r < r_inner (default 1 R_v)
  A (full/inner)   amplitude w.r.t. a Websky template t:  A = t C^-1 d / t C^-1 t
                   S/N_A = A / sigma_A(stat).  sigma_A(+tmpl) adds the noise of the template
                   (its random covariance), relevant if the template has a noise realization.
  chi2_WS          chi^2 of data - template with C_data + C_template (consistency with Websky)
  PTE_emp          empirical PTE of chi2_0 from the random stacks (leave-one-out), 'rand' only
ACT cases need an ACT-filtered template (wfACT_*); without it A, S/N, chi2_WS are '--'.

Covariances:
  'rand' : covariance of the random stacks x (1 + 1/N_rand)  -> map noise + LSS of the map at
           random positions (no sample variance of the void population). Hartlap with N_rand.
  'jk'   : jackknife covariance + C_rand/N_rand (full-matrix version of the error bars in the
           figures). Includes void sample variance; Hartlap with N_jk (noisy if N_jk ~ N_bins).
PTE -> two-sided Gaussian-equivalent significance for chi^2; A/sigma_A is already in sigma.

Reuses the loaders of paper_figures.py (same folder). Outputs .txt (aligned), .csv and .tex.

    python significance_table.py
    python significance_table.py --data_dir ... --websky_dir ... --out_dir ...
"""
import argparse
import csv
import importlib.util
import os

import numpy as np
from scipy.stats import chi2 as chi2_dist, norm

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('paper_figures', os.path.join(_here, 'paper_figures.py'))
pf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pf)

# =====================================================================================
CONFIG = {
    'data_dir':   '/home/ftoscano/Doctorado/Proyectos/WHVoidsCMB/Results/lensing',
    'websky_dir': '/home/ftoscano/Doctorado/Proyectos/WHVoidsCMB/Results/websky/lensing',
    'out_dir':    '/home/ftoscano/Doctorado/Proyectos/WHVoidsCMB/Results/paper_figures',
    'out_name':   'significance_table',

    'selection': 'merge100e8f0.4_z0.1-0.5_r35-70_maxRv2.5_d23all',
    'method': 'hpx',                   # default profile estimator of the data runs
    'websky_noise_seed': 100,
    'r_inner': 1.0,                    # inner range: r/R_v < r_inner
    'covariances': ['rand', 'jk'],     # first one = main table

    # Websky template per case (keys of paper_figures.WEBSKY_RUNS):
    #   wfPR4_*  = noiseless kappa + PR4 Wiener filter (expectation value; preferred)
    #   obsPR4_* = kappa + one PR4 noise realization + PR4 Wiener filter
    #   wfACT_*  = noiseless kappa + ACT Wiener filter: the ONLY valid template for the ACT map.
    # If a wfPR4_* run is missing, the obsPR4_* one of the same footprint is used (noted in the table).
    # If the wfACT_* run is missing (or template is None), A, S/N and chi2_WS are left as '--':
    # the PR4-filtered template is NOT a model of the ACT-filtered map.
    'cases': [
        # label                 catalog  cmb            coverage       template
        ('WH x PR4',            'WH',   'PLANCK_PR4', '',            'wfPR4_PR4'),
        ('BOSS x PR4',          'BOSS', 'PLANCK_PR4', '',            'wfPR4_PR4'),
        ('WH x ACT',            'WH',   'ACT',        'covACTxPR4',  'wfACT_ACTPR4'),
        ('WH x PR4 (ACT cov.)', 'WH',   'PLANCK_PR4', 'covACTxPR4',  'wfPR4_ACTPR4'),
        ('BOSS x ACT',          'BOSS', 'ACT',        'covACTxPR4',  'wfACT_ACTPR4'),
        ('BOSS x PR4 (ACT cov.)', 'BOSS', 'PLANCK_PR4', 'covACTxPR4', 'wfPR4_ACTPR4'),
    ],
    # empirical PTE of chi2_0 (Sec. III B): each random stack vs mean and covariance of the others
    'empirical_pte': True,
}
# e.g. 'wf_PR4': (None, 'WSwfPR4_PR4', '')  -> folder WS-<cat>_WSwfPR4_PR4_..._bkgrandoms_hpx
EXTRA_WEBSKY_RUNS = {}


# =====================================================================================
def hartlap(n, p):
    return (n - p - 2) / (n - 1) if n - p - 2 > 0 else np.nan


def cov_of(run, kind):
    """(covariance, number of realizations for Hartlap)."""
    if kind == 'rand':
        return run.cov_rand, run.n_rand
    if kind == 'jk':
        return run.cov_jk + run.cov_single / run.n_rand, len(run.res['jk_profiles'])
    raise ValueError(kind)


def chi2_stat(d, C, n, mask):
    p = int(mask.sum())
    h = hartlap(n, p)
    if not np.isfinite(h):
        return dict(chi2=np.nan, p=p, pte=np.nan, sigma=np.nan, h=h)
    Ci = h * np.linalg.inv(C[np.ix_(mask, mask)])
    c2 = float(d[mask] @ Ci @ d[mask])
    pte = float(chi2_dist.sf(c2, p))
    return dict(chi2=c2, p=p, pte=pte, sigma=float(norm.isf(pte / 2)) if pte > 0 else np.inf, h=h)


def amplitude(d, t, C, n, mask, Ct=None):
    p = int(mask.sum())
    h = hartlap(n, p)
    if not np.isfinite(h):
        return dict(A=np.nan, sA=np.nan, sA_t=np.nan, snr=np.nan)
    Ci = h * np.linalg.inv(C[np.ix_(mask, mask)])
    tm, dm = t[mask], d[mask]
    F = float(tm @ Ci @ tm)
    A = float(tm @ Ci @ dm) / F
    sA = F ** -0.5
    sA_t = sA
    if Ct is not None:   # Var(A) ~ [t C^-1 (C + A^2 C_t) C^-1 t] / F^2
        w = Ci @ tm
        sA_t = np.sqrt(sA ** 2 + A ** 2 * float(w @ Ct[np.ix_(mask, mask)] @ w) / F ** 2)
    return dict(A=A, sA=sA, sA_t=sA_t, snr=A / sA)


def empirical_pte(run, chi2_data, mask):
    """PTE of chi2_data from the random stacks: stack j is the 'data', compared with the mean and
    the covariance (Hartlap with N-1) of the other N-1 stacks. Resolution 1/(N+1)."""
    R = run.R[:, mask]
    N, p = R.shape
    h = hartlap(N - 1, p)
    c2 = np.empty(N)
    for j in range(N):
        o = np.delete(R, j, axis=0)
        d = R[j] - o.mean(0)
        C = np.cov(o, rowvar=False) * (1 + 1 / (N - 1))
        c2[j] = h * d @ np.linalg.solve(C, d)
    k = int(np.sum(c2 >= chi2_data))
    return (k + 1) / (N + 1), k == 0          # (PTE, True if only an upper limit)


def get_template(label, cat, tkey):
    """(run or None, key actually used)."""
    if tkey is None:
        return None, None
    try:
        return pf.websky_run(cat, tkey), tkey
    except FileNotFoundError:
        if tkey.startswith('wfPR4'):
            alt = tkey.replace('wfPR4', 'obsPR4')
            print(f'[template] {label}: no noiseless run yet, using {alt}')
            return pf.websky_run(cat, alt), alt
        print(f'[template] {label}: {tkey} not found -> no template (A, S/N, chi2_WS = --)')
        return None, None


def analyse(case, kind):
    label, cat, cmb, cov, tkey = case
    d = pf.data_run(cat, cmb, cov)
    t, tkey = get_template(label, cat, tkey)
    C, n = cov_of(d, kind)
    if t is not None:
        pf.same_bins(d, t)
        Ct, nt = cov_of(t, kind)
    full = np.isfinite(d.net)
    inner = full & (d.r < CONFIG['r_inner'])
    row = dict(case=label, N=d.n_voids, N_ws=t.n_voids if t is not None else None,
               template=tkey or '--', cov=kind)
    nan_a = dict(A=np.nan, sA=np.nan, sA_t=np.nan, snr=np.nan)
    for tag, m in (('full', full), ('inner', inner)):
        s = chi2_stat(d.net, C, n, m)
        a = amplitude(d.net, t.net, C, n, m, Ct) if t is not None else nan_a
        row.update({f'chi2_{tag}': s['chi2'], f'p_{tag}': s['p'], f'pte_{tag}': s['pte'],
                    f'sig_{tag}': s['sigma'], f'A_{tag}': a['A'], f'sA_{tag}': a['sA'],
                    f'sAt_{tag}': a['sA_t'], f'snrA_{tag}': a['snr']})
        if CONFIG['empirical_pte'] and kind == 'rand' and np.isfinite(s['chi2']):
            pe, upper = empirical_pte(d, s['chi2'], m)
            row[f'pte_emp_{tag}'] = pe
            row[f'pte_emp_upper_{tag}'] = upper
        else:
            row[f'pte_emp_{tag}'] = np.nan
            row[f'pte_emp_upper_{tag}'] = False
    if t is not None:
        s = chi2_stat(d.net - t.net, C + Ct, min(n, nt), full)
        row.update(chi2_ws=s['chi2'], p_ws=s['p'], pte_ws=s['pte'], sig_ws=s['sigma'])
    else:
        row.update(chi2_ws=np.nan, p_ws=int(full.sum()), pte_ws=np.nan, sig_ws=np.nan)
    return row


def fmt(x, f='{:.1f}'):
    return '--' if x is None or not np.isfinite(x) else f.format(x)


def fmt_n(x):
    return '--' if x is None else str(int(x))


def fmt_emp(r, tag):
    pe = r.get(f'pte_emp_{tag}', np.nan)
    if not np.isfinite(pe):
        return '--'
    return ('<' if r.get(f'pte_emp_upper_{tag}') else '') + f'{pe:.3f}'


def write_txt(rows, path):
    ri = CONFIG['r_inner']
    head = (f"{'case':<24s}{'N':>5s}{'N_WS':>6s} | {'chi2_0 full':>13s}{'sig':>6s} | "
            f"{'chi2_0 r<' + str(ri):>13s}{'sig':>6s} | {'A full':>14s}{'S/N':>6s} | "
            f"{'A r<' + str(ri):>14s}{'S/N':>6s} | {'chi2 vs WS':>12s}{'PTE':>7s} | "
            f"{'PTE_chi2':>9s}{'PTE_emp':>8s}{'PTE_chi2<':>10s}{'PTE_emp<':>9s}")
    with open(path, 'w') as f:
        f.write(f"# selection: {CONFIG['selection']} | method: {CONFIG['method']} | "
                f"inner: r/R_v < {ri}\n")
        f.write("# chi2 Hartlap-corrected; sig = two-sided Gaussian equivalent of the PTE; "
                "A +- sigma_A(stat) [sigma_A incl. template noise]; S/N = A/sigma_A(stat)\n"
                "# PTE_chi2: chi^2 distribution; PTE_emp: random stacks ('<' = below resolution 1/(N_rand+1))\n")
        first = CONFIG['covariances'][0]
        f.write("# Websky templates: " + '; '.join(f"{r['case']}: {r['template']}"
                                                 for r in rows if r['cov'] == first) + '\n')
        for kind in CONFIG['covariances']:
            f.write(f"\n## covariance: {kind}\n{head}\n{'-' * len(head)}\n")
            for r in (x for x in rows if x['cov'] == kind):
                cf = f"{fmt(r['chi2_full'])}/{r['p_full']}"
                ci = f"{fmt(r['chi2_inner'])}/{r['p_inner']}"
                af = '--' if not np.isfinite(r['A_full']) else \
                    f"{fmt(r['A_full'], '{:.2f}')}+-{fmt(r['sA_full'], '{:.2f}')}"
                ai = '--' if not np.isfinite(r['A_inner']) else \
                    f"{fmt(r['A_inner'], '{:.2f}')}+-{fmt(r['sA_inner'], '{:.2f}')}"
                cw = '--' if not np.isfinite(r['chi2_ws']) else f"{fmt(r['chi2_ws'])}/{r['p_ws']}"
                f.write(f"{r['case']:<24s}{r['N']:>5d}{fmt_n(r['N_ws']):>6s} | {cf:>13s}{fmt(r['sig_full']):>6s} | "
                        f"{ci:>13s}{fmt(r['sig_inner']):>6s} | {af:>14s}{fmt(r['snrA_full']):>6s} | "
                        f"{ai:>14s}{fmt(r['snrA_inner']):>6s} | {cw:>12s}{fmt(r['pte_ws'], '{:.3f}'):>7s} | "
                        f"{fmt(r['pte_full'], '{:.1e}'):>9s}{fmt_emp(r, 'full'):>8s}"
                        f"{fmt(r['pte_inner'], '{:.1e}'):>10s}{fmt_emp(r, 'inner'):>9s}\n")
            f.write("  sigma_A incl. template noise (full / inner): " + '; '.join(
                f"{r['case']}: {fmt(r['sAt_full'], '{:.2f}')} / {fmt(r['sAt_inner'], '{:.2f}')}"
                for r in rows if r['cov'] == kind) + '\n')


def write_tex(rows, path):
    kind = CONFIG['covariances'][0]
    ri = CONFIG['r_inner']
    # same columns as Table I of the paper (to paste inside ruledtabular)
    lines = [r'\begin{tabular}{lccccccccc}',
             r'Case & $N_{\rm v}$ & $N_{\rm WS}$ & $\chi^2$ & Sig $[\sigma]$ & '
             rf'$\chi^2 \ (r <{ri:g}R_{{\rm v}})$ & Sig $[\sigma]$ & $A$ & S/N & $\chi^2_{{\rm WS}}$ \\',
             r'\hline']
    for r in (x for x in rows if x['cov'] == kind):
        case_tex = r['case'].replace(' x ', r' $\times$ ')   # no backslash inside f-string (py<3.12)
        a_tex = '--' if not np.isfinite(r['A_full']) else \
            '$' + fmt(r['A_full'], '{:.2f}') + r' \pm ' + fmt(r['sA_full'], '{:.2f}') + '$'
        cws = '--' if not np.isfinite(r['chi2_ws']) else f"{fmt(r['chi2_ws'])}/{r['p_ws']}"
        lines.append(
            f"{case_tex} & {r['N']} & {fmt_n(r['N_ws'])} & "
            f"{fmt(r['chi2_full'])}/{r['p_full']} & {fmt(r['sig_full'])} & "
            f"{fmt(r['chi2_inner'])}/{r['p_inner']} & {fmt(r['sig_inner'])} & "
            f"{a_tex} & {fmt(r['snrA_full'])} & {cws} \\\\")
    lines += [r'\end{tabular}']
    with open(path, 'w') as f:
        f.write(f"% covariance: {kind}; generated by significance_table.py\n" + '\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser(description='Detection statistics table')
    ap.add_argument('--data_dir'); ap.add_argument('--websky_dir'); ap.add_argument('--out_dir')
    args = ap.parse_args()
    for k in ('data_dir', 'websky_dir', 'out_dir'):
        if getattr(args, k):
            CONFIG[k] = getattr(args, k)
    for k in ('data_dir', 'websky_dir', 'selection', 'method', 'websky_noise_seed'):
        pf.CONFIG[k] = CONFIG[k]
    pf.WEBSKY_RUNS.update(EXTRA_WEBSKY_RUNS)

    rows = []
    for kind in CONFIG['covariances']:
        for case in CONFIG['cases']:
            try:
                rows.append(analyse(case, kind))
            except (FileNotFoundError, RuntimeError, ValueError) as e:
                print(f'[skip] {case[0]} ({kind}): {e}')
    os.makedirs(CONFIG['out_dir'], exist_ok=True)
    base = os.path.join(CONFIG['out_dir'], CONFIG['out_name'])
    write_txt(rows, base + '.txt')
    write_tex(rows, base + '.tex')
    with open(base + '.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(open(base + '.txt').read())
    print(f'-> {base}.txt / .csv / .tex')


if __name__ == '__main__':
    main()
