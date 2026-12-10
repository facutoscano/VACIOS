"""
Random subsampling of a void catalogue (e.g. the Websky voids) so that it reproduces the
distribution of a reference catalogue (e.g. the WH voids) in one or more properties
(radius, redshift, density contrast), with a given total number of voids.

The cells are quantiles of the reference in each property (their Cartesian product for
several properties). Each cell receives a number of voids proportional to its reference
count, drawn at random without replacement; within a cell the sample keeps its own
distribution. Kolmogorov-Smirnov tests before and after the matching are reported. If a cell
has too few voids, the total is reduced so that the reference shape is kept exactly
(on_short='shrink', default), the cell is completed with replacement ('replace'), or an
error is raised ('error').
"""
import numpy as np
from scipy.stats import ks_2samp


def quantile_edges(x, n_bins):
    x = np.asarray(x, float)
    e = np.unique(np.quantile(x[np.isfinite(x)], np.linspace(0.0, 1.0, int(n_bins) + 1)))
    if len(e) < 2:
        e = np.array([e[0], e[0]])
    tol = 1e-9 * max(1.0, abs(e[-1]))
    e[0], e[-1] = e[0] - tol, e[-1] + tol     # support = range of the reference; outside it, never drawn
    return e


def cell_index(df, cols, edges):
    """Cell index (Cartesian product of the bins); -1 outside the range of the reference."""
    idx, mult = np.zeros(len(df), dtype=np.int64), 1
    out = np.zeros(len(df), dtype=bool)
    for c in cols:
        e = edges[c]
        k = np.searchsorted(e, df[c].values.astype(float), side='right') - 1
        bad = (k < 0) | (k > len(e) - 2)
        out |= bad
        idx += np.clip(k, 0, len(e) - 2) * mult
        mult *= len(e) - 1
    idx[out] = -1
    return idx, mult


def _alloc(n_ref_cells, total):
    """Split `total` in proportion to n_ref_cells (largest remainders; exact sum)."""
    raw = n_ref_cells * (total / n_ref_cells.sum())
    n = np.floor(raw).astype(np.int64)
    rest = int(total - n.sum())
    if rest > 0:
        n[np.argsort(-(raw - n), kind='stable')[:rest]] += 1
    return n


def _max_target(nS, nR):
    """Largest N such that _alloc(nR, N) <= nS in every cell."""
    occ = nR > 0
    N = int(np.floor(np.min(nS[occ] / nR[occ]) * nR.sum()))
    while N > 0 and np.any(_alloc(nR, N) > nS):
        N -= 1
    return N


def ks_report(a, b, cols):
    return {c: ks_2samp(a[c].values, b[c].values) for c in cols if c in a.columns and c in b.columns}


def match_distribution(sample, ref, cols=('R_void',), n_bins=10, n_target='ref', seed=0,
                       on_short='shrink', report_cols=('R_void', 'z'), label='', verbose=True):
    """
    sample   : DataFrame to subsample (e.g. Websky voids).
    ref      : reference DataFrame (e.g. the data).
    cols     : properties to match, e.g. ('R_void',) or ('R_void', 'z').
    n_bins   : int or {col: int}; number of reference quantiles per property.
    n_target : 'ref' (size of the reference), 'max' (largest size that keeps the shape) or int.
    seed     : random seed (same input and seed -> same selection).
    Returns (subsample, info).
    """
    cols = list(cols)
    for c in cols:
        for name, d in (('sample', sample), ('ref', ref)):
            if c not in d.columns:
                raise KeyError(f"[match] column '{c}' is not in {name}")
            if not np.all(np.isfinite(d[c].values.astype(float))):
                raise ValueError(f"[match] '{c}' has NaN/inf in {name}")
    nb = n_bins if isinstance(n_bins, dict) else {c: n_bins for c in cols}
    edges = {c: quantile_edges(ref[c].values, nb[c]) for c in cols}
    cs, ncell = cell_index(sample, cols, edges)
    cr, _ = cell_index(ref, cols, edges)
    nS = np.bincount(cs[cs >= 0], minlength=ncell)
    nR = np.bincount(cr[cr >= 0], minlength=ncell)
    n_out = int((cs < 0).sum())
    N_ref, N_max = len(ref), _max_target(nS, nR)

    if n_target == 'ref':
        N_req = N_ref
    elif n_target == 'max':
        N_req = N_max
    else:
        N_req = int(n_target)
    replace = False
    if N_req > N_max:
        msg = (f"[match]{label} (!) the sample is too small for N={N_req} with the shape of the "
               f"reference (largest exact N={N_max})")
        if on_short == 'shrink':
            print(msg + f" -> using N={N_max}")
            N_req = N_max
        elif on_short == 'replace':
            print(msg + " -> completing WITH replacement (repeated voids)")
            replace = True
        else:
            raise ValueError(msg)
    if N_req <= 0:
        raise ValueError(f"[match]{label} target N = {N_req}")

    nT = _alloc(nR, N_req)
    rng = np.random.default_rng(seed)
    order = np.argsort(cs, kind='stable')
    starts = np.searchsorted(cs[order], np.arange(ncell))   # cs = -1 sorts first and is never used
    sel = []
    for k in np.flatnonzero(nT):
        members = order[starts[k]:starts[k] + nS[k]]
        rep = replace and nT[k] > nS[k]
        sel.append(rng.choice(members, size=nT[k], replace=rep))
    sel = np.sort(np.concatenate(sel))
    out = sample.iloc[sel].copy()

    rcols = [c for c in dict.fromkeys(list(report_cols) + cols) if c in sample.columns and c in ref.columns]
    info = {'cols': cols, 'edges': edges, 'n_sample': len(sample), 'N_ref': N_ref, 'N_max': N_max,
            'N': len(out), 'seed': seed, 'replace': replace, 'n_duplicates': int(len(sel) - len(np.unique(sel))),
            'ks_before': ks_report(sample, ref, rcols), 'ks_after': ks_report(out, ref, rcols),
            'n_cells': int((nR > 0).sum()), 'n_outside_ref_range': n_out}
    if verbose:
        print(f"[match]{label} matching {cols} ({info['n_cells']} cells, reference quantiles): "
              f"{len(sample)} -> {len(out)} (ref N={N_ref}, largest exact N={N_max}, seed {seed}; "
              f"{n_out} outside the reference range)")
        for c in rcols:
            b, a = info['ks_before'][c], info['ks_after'][c]
            tag = '' if c in cols else '   <- not matched'
            print(f"[match]{label}   {c:8s}: sample median {np.median(sample[c]):.3f} -> {np.median(out[c]):.3f} "
                  f"(ref {np.median(ref[c]):.3f}) | KS p: {b.pvalue:.2e} -> {a.pvalue:.3f}{tag}")
    return out, info
