"""
VACIOS main pipeline: stacked CMB lensing convergence profiles of cosmic voids.

Selects the voids of a catalogue (WH clusters or BOSS galaxies), stacks one or several
CMB lensing convergence maps at their positions, subtracts the mean profile of random
positions with the same redshifts, radii and footprint, and estimates the covariance from
the random stacks and from a jackknife over the void sample. The analysis options are
the `config` dictionary below (the values of the paper); paths and personal changes go in
vacios_config.py (see settings.py).

    python Pipeline_voids.py
"""
#%% Imports
import sys
import os
import json
import importlib

import settings


#%% Logger
class DualLogger(object):
    """Copy stdout to a log file, with a time stamp on every line of the log."""
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w")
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


#%% Config
config = {
    'data_folder': settings.PATHS['data_folder'],       # set in vacios_config.py
    'output_folder': settings.PATHS['results_folder'],

    # ---------------- Data selection ----------------
    'cmb_map': 'PLANCK_PR4',            # one map:
                                        #   'PLANCK_PR4' | 'PLANCK_PR3' | 'PLANCK_CIBcomb' (lensing+CIB tracer) |
                                        #   'PLANCK_SZ' | 'PLANCK_SZ_deproj' | 'PLANCK_inhom' | 'ACT'
                                        # groups (same voids for every map: common coverage):
                                        #   'All_Planck' (PR4 + PR3 + CIBcomb + inhom + SZ + SZ_deproj)
                                        #   'All'        ('All_Planck' + ACT)
                                        #   'ACT-PR4'    (PR4 vs ACT on the ACT x PR4 footprint)
    'common_coverage': True,            # groups: select voids on the intersection of all the masks

    'void_catalog': 'WH',               # 'WH' (Wen & Han) | 'BOSS' | 'BOTH' (both + comparison in columns)
    'N_seeds': 100,                     # number of Sparkling seed catalogues (None = single catalogue)
    'seed_mode': 'both',               # 'concat' | 'merge' (DBSCAN single catalogue) | 'both'
    'merge_eps_mpch': 8.0,              # DBSCAN linking length [Mpc/h]
    'merge_min_frac': 0.4,              # a void must appear in >= this fraction of the seeds
    'merge_use_catalog_xyz': False,     # False -> comoving xyz recomputed from (l,b,z)

    'delta_value': None,                # None: no cut | v>=0: delta_23 > v | v<0: delta_23 < v
    'zmin': 0.1, 'zmax': 0.5,
    'rmin': 35.0, 'rmax': 70.0,         # Mpc/h

    'min_footprint_coverage': 0.9,      # a void (and a random) is kept if >= 90% of its
                                        # max_Rvoid*Rv disc lies inside the coverage region
    'coverage_nside': 256,              # resolution used for coverage / random regions

    # ---------------- Geometry and filtering ----------------
    'max_Rvoid': 2.5,                   # stamp half-size in units of R_v
    'Rvoid_bin': 0.14,                  # radial bin width in units of R_v
    'profile_method': 'healpix',        # 'healpix': profile from the map pixels at their exact
                                        #            angular distance (independent of npix_stamp/rmin)
                                        # 'stamp'  : profile from the stacked gnomonic stamps
    'npix_stamp': 400,                  # stamp side (capped so that the map is not oversampled);
                                        # with 'healpix' it only sets the stacked image
    'filter_mode': 'wiener',            # 'none' | 'gaussian' | 'wiener' (not applied to pre-filtered maps)
    'smooth_value_arcmin': 0.0,         # FWHM, only for 'gaussian'
    'act_smooth_arcmin': 0.0,           # extra Gaussian FWHM on ACT (0 = none)

    # ---------------- Binning ----------------
    'binning_mode': 'redshift',         # 'redshift' | 'radius'
    'n_bins': 1,

    # ---------------- Errors, nulls and background ----------------
    'exec_mode': 'errors',              # 'errors' (jackknife) | 'no_errors'
    'n_subsamples': 60,                 # jackknife regions
    'n_rand_factor': 300,               # random realizations
    'n_rotations': 30,                  # map rotations (full-sky maps only)
    'random_pool': 'footprint',         # 'footprint': randoms inside map mask x survey footprint,
                                        #              with the same coverage criterion as the voids
                                        # 'mask'     : randoms inside the map mask only (same coverage criterion)
    'random_excl_factor': None,         # exclude discs of value*Rv around real voids (None disables)
    'bkg_mode': 'randoms',              # 'randoms'       : net = P - <P_randoms>
                                        # 'outer'         : net = P - mean(P, r/Rv in bkg_outer)
                                        # 'randoms+outer' : both
    'bkg_outer': (2.0, 2.5),            # r/R_v range used by 'outer'

    # ---------------- Cluster ----------------
    'n_workers': None,                  # worker processes (None = all available cores)
    'threads_per_worker': 1,            # BLAS/OpenMP threads per worker (total = n_workers x this);
                                        # the main process is capped at n_workers threads

    # ---------------- Step control ----------------
    'run_step_1': True,
    'force_rerun': False,               # True: ignore the stacking cache
}
config.update(settings.ANALYSIS)        # personal changes (vacios_config.py)


#%% Main
def main():
    # before numpy/healpy/sklearn are imported (S1 imports them): native thread pools
    # are created with BLAS = 1 and OpenMP <= n_workers threads (see thread_control.py)
    import thread_control as tc
    tc.set_env_threads(tc.resolve_workers(config['n_workers']))
    lensing_out = os.path.join(config['output_folder'], 'lensing')
    os.makedirs(lensing_out, exist_ok=True)
    sys.stdout = DualLogger(os.path.join(lensing_out, "pipeline_run.log"))

    print("### PIPELINE RUN: VOIDS x CMB LENSING PROFILES ###")
    print(f"Output: {lensing_out}")
    with open(os.path.join(lensing_out, "VoidsCMB_pipeline_config.json"), 'w') as f:
        json.dump(config, f, indent=4)

    s1_voids = importlib.import_module('S1_voids_parallel')
    if config['run_step_1']:
        print('\n>>> STACKING (Lensing)')
        s1_voids.run_pipeline(config)
    with open(os.path.join(lensing_out, "SUCCESS"), 'w') as f:
        f.write("Done.")
    print("\n=== FINISHED ===")


if __name__ == "__main__":
    main()
