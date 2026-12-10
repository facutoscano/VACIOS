"""
Number of processes and threads used by the pipeline.

Each worker process runs with a fixed number of native threads (BLAS/OpenMP), so that
n_workers processes do not each open a thread pool as large as the machine. This module does
not import numpy, so the thread limits can be set before the numerical libraries are loaded.
"""
import os
import sys

# BLAS = 1 everywhere (no heavy linear algebra in the main process); OpenMP (healpy spherical
# harmonic transforms, k-means) uses up to n threads in the main process.
_BLAS_VARS = ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
_OMP_VARS = ('OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'DUCC0_NUM_THREADS')
_ENV_VARS = _BLAS_VARS + _OMP_VARS


def available_cores():
    """Cores available to this process (respects taskset/cgroups)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def resolve_workers(n_workers):
    """n_workers of the configuration -> integer in [1, available cores]."""
    n_av = available_cores()
    if n_workers is None:
        return n_av
    n = int(n_workers)
    if n < 1:
        raise ValueError(f'n_workers must be >= 1 (or None), not {n_workers}')
    if n > n_av:
        print(f'[threads] (!) n_workers={n} > available cores ({n_av}): using {n_av}')
        n = n_av
    return n


def set_env_threads(n):
    """
    Thread environment variables (BLAS = 1, OpenMP = n). Call before importing
    numpy/healpy/sklearn; values already exported in the shell are kept.
    """
    n = str(max(1, int(n)))
    for v in _BLAS_VARS:
        os.environ.setdefault(v, '1')
    for v in _OMP_VARS:
        os.environ.setdefault(v, n)
    if 'numpy' in sys.modules:
        print('[threads] (!) numpy was already imported (interactive console?): its thread pool '
              'is already set. Run from a terminal, or export OPENBLAS_NUM_THREADS=1 before '
              'starting the console.')


def limit_threads(n, verbose=False, blas=None):
    """
    Limit the thread pools of the libraries already loaded in this process (OpenMP: n,
    BLAS: `blas`, default n) through threadpoolctl.
    """
    n = max(1, int(n))
    blas = n if blas is None else max(1, int(blas))
    try:
        from threadpoolctl import threadpool_limits, threadpool_info
    except ImportError:
        if verbose:
            print('[threads] (!) threadpoolctl is not installed: only environment variables '
                  'are used (pip install threadpoolctl)')
        return None
    # applied to the whole process (no 'with' block)
    lim = threadpool_limits(limits={'openmp': n, 'blas': blas})
    if verbose:
        libs = ', '.join(f"{d['internal_api']}={d['num_threads']}" for d in threadpool_info())
        print(f'[threads] main process: <= {n} threads ({libs or "no native pools loaded"})')
    return lim


def worker_init(n_threads):
    """Worker initializer: n_threads native threads; tracebacks of crashed workers go to stderr."""
    import faulthandler
    faulthandler.enable()
    for v in _ENV_VARS:
        os.environ[v] = str(n_threads)
    limit_threads(n_threads)


def setup_main(config, verbose=True):
    """Call at the start of each run. Returns the effective (n_workers, threads_per_worker)."""
    n_w = resolve_workers(config.get('n_workers'))
    tpw = max(1, int(config.get('threads_per_worker', 1) or 1))
    limit_threads(n_w, verbose=verbose, blas=1)
    if verbose:
        print(f'[threads] {n_w} workers x {tpw} thread(s) = {n_w * tpw} threads '
              f'(available cores: {available_cores()})')
    return n_w, tpw
