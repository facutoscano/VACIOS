#!/usr/bin/env python3
"""
Number of WH and BOSS voids at each selection step, before and after the coverage cut of
the CMB lensing maps, computed with the same functions as the pipeline.

Steps reported per catalogue:
  per seed      : mean N after z, R_v, completeness > 1.9 (and delta_23 if set), no coverage
  merged        : DBSCAN merge of the 100 seeds, no coverage cut
  coverage A    : merged catalogue, then coverage cut          (merge -> cut)
  coverage B    : coverage cut on every seed, then merge       (cut -> merge; as in the pipeline)
for the coverage regions in REGIONS (intersection of the listed masks).
"""
import numpy as np
import S1_voids_parallel as s1
import settings

CONFIG = {
    'data_folder': settings.PATHS['data_folder'],
    'catalogs': ['WH', 'BOSS'],
    'zmin': 0.1, 'zmax': 0.5, 'rmin': 35.0, 'rmax': 70.0, 'delta_value': None,
    'N_seeds': 100, 'seed_mode': 'merge', 'merge_eps_mpch': 8.0, 'merge_min_frac': 0.4,
    'merge_use_catalog_xyz': False,
    'max_Rvoid': 2.5, 'min_footprint_coverage': 0.9, 'coverage_nside': 256, 'act_smooth_arcmin': 0.0,
}
REGIONS = {
    'PR4':        ['PLANCK_PR4'],
    'ACT':        ['ACT'],
    'ACTxPR4':    ['ACT', 'PLANCK_PR4'],
    'AllPlanck':  s1.MAP_GROUPS['ALL_PLANCK'],
}


def main():
    cfg = CONFIG
    min_cov = cfg['min_footprint_coverage']
    nocov = dict(cfg, min_footprint_coverage=0.0)
    covs = {name: s1._coverage_region(keys, cfg['data_folder'], cfg['coverage_nside'],
                                      cfg['act_smooth_arcmin'])[0]
            for name, keys in REGIONS.items()}
    rows = []
    for catname in cfg['catalogs']:
        cat = s1._catalog_spec(catname, cfg['data_folder'])
        print(f'\n===== {catname} =====')
        pre = s1.load_void_samples(nocov, cat, None)            # no coverage cut anywhere
        n_seed = np.mean([len(v) for v in pre['per_seed'].values()])
        n_merged = len(pre['merged'])
        rows.append((catname, 'per seed (mean), no coverage', f'{n_seed:.1f}'))
        rows.append((catname, 'merged, no coverage', n_merged))
        for name, cov in covs.items():
            a = len(s1._coverage_cut(pre['merged'], cov, cfg['max_Rvoid'], min_cov))
            b = len(s1.load_void_samples(cfg, cat, cov)['merged'])
            rows.append((catname, f'{name}: merge -> cut (A)', a))
            rows.append((catname, f'{name}: cut -> merge (B, pipeline)', b))
    print('\n' + '-' * 62)
    print(f"{'catalogue':<8s} {'step':<40s} {'N':>10s}")
    for c, step, n in rows:
        print(f'{c:<8s} {step:<40s} {str(n):>10s}')
    print(f"\nz in [{cfg['zmin']},{cfg['zmax']}), R_v in [{cfg['rmin']},{cfg['rmax']}] Mpc/h, "
          f"coverage >= {min_cov} of the {cfg['max_Rvoid']} R_v disc")


if __name__ == '__main__':
    main()
