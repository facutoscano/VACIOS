"""
Single void catalogue from the multi-seed Sparkling runs.

Sparkling places its candidate spheres from random seeds, so every run is one realization of
the catalogue. The void centres of all the realizations are grouped in comoving space with
DBSCAN: a group (one void) must contain centres from at least a fraction `min_frac` of the
seeds within a linking length `eps_mpch`, much smaller than the void radius. Each void takes
the mean direction, redshift and radius of its members; isolated centres are discarded.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from astropy.cosmology import Planck18
import healpy as hp

COLS_MULTISEED = ['R_void', 'l', 'b', 'z', 'x', 'y', 'z_cart',
                  'delta_int', 'delta_23', 'completeness', 'delta_LOS']


def load_seed_catalogs(path_template, n_seeds, cols=COLS_MULTISEED,
                       base_filter=None):
    """
    Concatenate the catalogues of n_seeds Sparkling runs.

    path_template : file name with a {:03d} field for the seed number (starting at 1).
    base_filter   : optional callable(df) -> df applied to each seed (redshift, radius or
                    completeness cuts).
    """
    frames = []
    for s in range(n_seeds):
        df = pd.read_csv(path_template.format(s + 1), sep=r'\s+',
                         names=cols, header=None)
        if base_filter is not None:
            df = base_filter(df)
        df = df.copy()
        df['seed'] = s
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    print(f"[seed_merge] {n_seeds} seeds loaded -> {len(out)} voids before merging.")
    return out


def _radec_to_cart_comoving(l, b, z, h=None):
    """Galactic (l, b) [deg] and redshift -> comoving Cartesian position [Mpc/h] (Planck 2018)."""
    if h is None:
        h = Planck18.h
    chi = Planck18.comoving_distance(z).value * h        # Mpc/h
    lon, lat = np.radians(l), np.radians(b)
    return np.column_stack([chi * np.cos(lat) * np.cos(lon),
                            chi * np.cos(lat) * np.sin(lon),
                            chi * np.sin(lat)])


def merge_seeds(df, eps_mpch=8.0, min_frac=0.2, n_seeds=None,
                use_catalog_xyz=True, h=None):
    """
    Parameters
    ----------
    df              : concatenated catalogue (output of load_seed_catalogs).
    eps_mpch        : DBSCAN linking length [Mpc/h].
    min_frac        : minimum fraction of the seeds in which a void must be found
                      (min_samples = round(min_frac * n_seeds)).
    use_catalog_xyz : use the comoving x, y, z_cart columns of the catalogue; if False, the
                      positions are recomputed from (l, b, z).

    Returns
    -------
    merged : one void per row (mean l, b, z, R_void, and the scatter among the seeds).
    labels : DBSCAN group of each input centre (-1 = discarded).
    """
    if n_seeds is None:
        n_seeds = df['seed'].nunique()

    if use_catalog_xyz and {'x', 'y', 'z_cart'}.issubset(df.columns):
        XYZ = df[['x', 'y', 'z_cart']].values.astype(float)
    else:
        XYZ = _radec_to_cart_comoving(df['l'].values, df['b'].values,
                                      df['z'].values, h)

    min_samples = max(2, int(round(min_frac * n_seeds)))
    labels = DBSCAN(eps=eps_mpch, min_samples=min_samples).fit_predict(XYZ)

    n_groups = labels.max() + 1
    n_noise = int(np.sum(labels == -1))
    print(f"[seed_merge] DBSCAN eps={eps_mpch} Mpc/h, min_samples={min_samples}: "
          f"{n_groups} real voids, {n_noise} points discarded (noise).")

    rows = []
    for g in range(n_groups):
        m = labels == g
        sub = df[m]
        lon, lat = np.radians(sub['l'].values), np.radians(sub['b'].values)
        ux, uy, uz = (np.mean(np.cos(lat) * np.cos(lon)),
                      np.mean(np.cos(lat) * np.sin(lon)),
                      np.mean(np.sin(lat)))
        norm = np.sqrt(ux * ux + uy * uy + uz * uz)
        # angular scatter of the members around the mean direction (no wrap at l=0)
        cosd = (np.cos(lat) * np.cos(lon) * ux + np.cos(lat) * np.sin(lon) * uy
                + np.sin(lat) * uz) / norm
        row = {
            'void_id': g,
            'l': np.degrees(np.arctan2(uy, ux)) % 360.0,
            'b': np.degrees(np.arcsin(np.clip(uz / norm, -1, 1))),
            'z': sub['z'].mean(),
            'R_void': sub['R_void'].mean(),
            'R_void_std': sub['R_void'].std(),
            'n_seed_members': int(sub['seed'].nunique()),
            'n_points': int(m.sum()),
            'sep_scatter_deg': float(np.degrees(np.sqrt(np.mean(np.arccos(np.clip(cosd, -1, 1)) ** 2)))),
        }
        for extra in ('delta_23', 'completeness', 'delta_LOS'):
            if extra in sub.columns:
                row[extra] = sub[extra].mean()
        rows.append(row)

    merged = pd.DataFrame(rows)
    if len(merged):
        print(f"[seed_merge] Final catalogue: {len(merged)} voids. "
              f"Median seeds per void = {np.median(merged['n_seed_members']):.0f}; "
              f"mean R_void scatter = {np.nanmean(merged['R_void_std']):.2f} Mpc/h.")
    return merged, labels


def weight_map_mollview(df, nside=128, outpath=None,
                        title="Voids Centre Density"):
    """
    Diagnostic sky map of the number of void centres (all seeds) per pixel, showing how
    reproducible the void positions are. It is an angular projection (voids at different
    redshifts overlap), so it is only for inspection; the catalogue is built by merge_seeds.
    """
    import matplotlib.pyplot as plt
    npix = hp.nside2npix(nside)
    wmap = np.zeros(npix)
    pix = hp.ang2pix(nside, df['l'].values, df['b'].values, lonlat=True)
    np.add.at(wmap, pix, 1.0)
    n_per_pix = wmap.copy()
    wmap[wmap == 0] = hp.UNSEEN
    hp.mollview(wmap, title=title, cmap='turbo', min=1)
    hp.graticule()
    if outpath:
        plt.savefig(outpath, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"[seed_merge] weight map saved to {outpath}")
    occ = n_per_pix[n_per_pix > 0]
    print(f"[seed_merge] (diag) occupied pixels={len(occ)}, "
          f"median centres per pixel={np.median(occ):.1f} (compare with n_seeds).")
    return n_per_pix


def sanity_report(merged):
    """Quick diagnostics of the choice of eps."""
    print("\n[seed_merge] === Sanity ===")
    print(f"  N voids                 : {len(merged)}")
    print(f"  seeds per void (min/med/max): "
          f"{merged['n_seed_members'].min()}/"
          f"{int(np.median(merged['n_seed_members']))}/"
          f"{merged['n_seed_members'].max()}")
    susp = merged[merged['n_points'] > 1.5 * merged['n_seed_members']]
    if len(susp):
        print(f"  (!) {len(susp)} voids with n_points >> n_seeds: possibly distinct voids "
              f"merged together (reduce eps).")
    print("  If the median seeds per void << n_seeds, eps is too small (voids are split).")
