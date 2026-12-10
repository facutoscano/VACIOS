"""
User settings for VACIOS: where the input data live, where the results go, and any
analysis option that differs from the defaults in the scripts.

The settings are read from ``vacios_config.py`` in the repository folder (not under version
control), or from the file given in the environment variable ``VACIOS_CONFIG``. To create
it, copy ``vacios_config_example.py`` to ``vacios_config.py`` and edit the paths. Without a
configuration file, every folder defaults to a sub-folder of the repository
(``data/``, ``data/Websky/`` and ``Results/``).

Scripts use

    import settings
    settings.PATHS['data_folder']          # input data (catalogues and CMB lensing maps)
    settings.results('lensing')            # <results_folder>/lensing
    settings.ANALYSIS, settings.WEBSKY     # overrides of the pipeline configurations
"""
import importlib.util
import os
import warnings

REPO = os.path.dirname(os.path.abspath(__file__))

_DEFAULT_PATHS = {
    'data_folder':    os.path.join(REPO, 'data'),
    'websky_folder':  os.path.join(REPO, 'data', 'Websky'),
    'results_folder': os.path.join(REPO, 'Results'),
    'fits_folder':    None,            # None: <results_folder>/fitted_profiles
}


def _load_user_module():
    path = os.environ.get('VACIOS_CONFIG') or os.path.join(REPO, 'vacios_config.py')
    if not os.path.exists(path):
        if os.environ.get('VACIOS_CONFIG'):
            raise FileNotFoundError(f'VACIOS_CONFIG points to a missing file: {path}')
        warnings.warn('vacios_config.py not found: using the default folders under '
                      f'{REPO} (copy vacios_config_example.py to vacios_config.py to set yours)',
                      stacklevel=3)
        return None
    spec = importlib.util.spec_from_file_location('vacios_config', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_user = _load_user_module()

PATHS = dict(_DEFAULT_PATHS)
PATHS.update(getattr(_user, 'PATHS', {}) or {})
PATHS = {k: (os.path.abspath(os.path.expanduser(v)) if isinstance(v, str) else v)
         for k, v in PATHS.items()}
if PATHS['fits_folder'] is None:
    PATHS['fits_folder'] = os.path.join(PATHS['results_folder'], 'fitted_profiles')

ANALYSIS = dict(getattr(_user, 'ANALYSIS', {}) or {})   # overrides of Pipeline_voids.config
WEBSKY = dict(getattr(_user, 'WEBSKY', {}) or {})       # overrides of Websky.config


def results(*parts):
    """Path inside the results folder."""
    return os.path.join(PATHS['results_folder'], *parts)


def data(*parts):
    """Path inside the data folder."""
    return os.path.join(PATHS['data_folder'], *parts)
