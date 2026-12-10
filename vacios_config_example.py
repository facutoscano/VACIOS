"""
VACIOS user configuration.

Copy this file to ``vacios_config.py`` (same folder) and edit it. ``vacios_config.py`` is
ignored by git, so your paths and settings stay on your machine. Alternatively, keep the file
anywhere and point the environment variable ``VACIOS_CONFIG`` to it.
"""

# Folders. The expected layout inside data_folder and websky_folder is described in the
# README ("Input data").
PATHS = {
    'data_folder':    '~/data/VACIOS',          # void catalogues, WH clusters, CMB lensing maps
    'websky_folder':  '~/data/Websky',          # Websky halos/voids and convergence maps
    'results_folder': '~/VACIOS_results',       # every output goes here
    'fits_folder':    None,                     # profile fits; None: <results_folder>/fitted_profiles
}

# Changes to the default analysis (keys of the `config` dictionary in Pipeline_voids.py).
# Anything not listed here keeps the value of the paper.
ANALYSIS = {
    # 'cmb_map': 'PLANCK_PR4',       # or 'ACT', 'All_Planck', 'ACT-PR4', ...
    # 'void_catalog': 'WH',          # 'WH', 'BOSS' or 'BOTH'
    # 'zmin': 0.1, 'zmax': 0.5,
    # 'rmin': 35.0, 'rmax': 70.0,
    # 'n_workers': None,             # parallel processes (None: all cores)
}

# Changes to the Websky configuration (keys of the `config` dictionary in Websky.py).
WEBSKY = {
    # 'surveys': ['FULL', 'PR4', 'ACT'],
}
