# VACIOS

**Void-Averaged Convergence In ObservationS** (*vacíos* is Spanish for *voids*).

VACIOS measures the mean CMB lensing convergence profile of cosmic voids. Cosmic voids act as
diverging lenses and leave a negative convergence imprint on the CMB. The imprint of a single
void is far below the noise of current lensing maps, so the convergence is stacked around many
voids, in units of the void radius, and compared with the same measurement in a ΛCDM
simulation processed like the data.

The code was developed for the analysis of voids identified in the
[Wen & Han (2024)](https://iopscience.iop.org/article/10.3847/1538-4365/ad409d/pdf) galaxy
cluster catalogue (WH) and in the BOSS DR12 galaxy sample, stacked on the *Planck* PR4, *Planck*
2018 (PR3) and ACT DR6 lensing maps, and on the Websky simulation. It works with any void
catalogue that provides sky positions, redshifts and radii.


## Method

**Void catalogues.** Voids are identified with the
[Sparkling](https://gitlab.com/andresruiz/Sparkling) spherical void finder. Because Sparkling
grows its candidate spheres from random seeds, the finder is run 100 times and the
realizations are combined into a single catalogue: the void centres of all the realizations
are grouped in comoving space (DBSCAN), and a void is kept if it is recovered, at nearly the
same position, in a minimum fraction of the realizations. The realizations can also be
concatenated, which weights each void by the number of realizations in which it appears.
Voids are selected in redshift and radius (and optionally in density contrast).

**Lensing maps.** Quadratic-estimator reconstructions are Wiener filtered,
W_L = C_L / (C_L + N_L), with the noise spectrum of each reconstruction (for PR4, an empirical
N_L measured on the data). Products that are released already filtered are used as delivered.

| Name | Product |
|------|---------|
| `PLANCK_PR4` | *Planck* PR4 (NPIPE) minimum-variance reconstruction (baseline) |
| `PLANCK_PR3` | *Planck* 2018 minimum-variance reconstruction |
| `PLANCK_inhom` | *Planck* 2018, inhomogeneous-noise filtering |
| `PLANCK_SZ` | *Planck* 2018, without the tSZ-cluster mask |
| `PLANCK_SZ_deproj` | *Planck* 2018, from tSZ-deprojected temperature maps |
| `PLANCK_CIBcomb` | *Planck* 2018 lensing tracer combined with the CIB (a different tracer of the matter field, not a CIB-cleaned map) |
| `ACT` | ACT DR6 baseline reconstruction |

Maps can be stacked one at a time or in groups (`'All_Planck'`, `'All'`, `'ACT-PR4'`). Within
a group every map is stacked on the same voids, selected on the intersection of the masks, so
that the differences between profiles come from the maps alone.

**Stacked profile.** A void is used if most of its disc of radius 2.5 R_v lies inside the map
mask. The convergence is averaged in rings of r/R_v out to 2.5 R_v, with every void weighted
equally; by default the rings are filled directly with the HEALPix pixels at their exact
angular distance, and a stacking of gnomonic stamps is available as a cross-check.

**Background and uncertainties.** The mean profile around random positions is subtracted. The
randoms take the redshifts and radii of the voids, lie in the same survey footprint and lensing
mask, and pass the same coverage criterion, so their mean is the mean of the filtered map over
the region where the voids are. The scatter of the random stacks gives the covariance of the
profile (reconstruction noise and uncorrelated structure along the line of sight); a jackknife
over the void sample is computed as a consistency check. Detection significances use the χ²
against zero with the Hartlap correction, and the amplitude relative to a simulation template.

**Null tests.** Stacks at random positions, and the void catalogue rotated in Galactic
longitude over full-sky maps.

**Simulation.** `Websky.py` applies the same pipeline to voids identified in the
[Websky](https://mocks.cita.utoronto.ca/websky) halo catalogue (the most massive
halos, with the number density of the WH clusters) and to the Websky convergence: noiseless,
with the PR4 reconstruction noise and Wiener filter (PR4-like), and noiseless with the PR4
Wiener filter (the template compared with the data). The Websky voids are cut to the footprint
of the WH or BOSS survey. On the ACT footprint, a lensing-free map of the Websky extragalactic
foregrounds processed through the ACT reconstruction measures the foreground bias.

**Void density profiles.** `paper_figures.py` shows fits of the HSW (Hamaus, Sutter & Wandelt
2014) and P13 (Paz et al. 2013) void density profiles to the stacked convergence. The fits
themselves are run separately; their outputs are read from the results folder.


## Installation

```bash
git clone https://github.com/facutoscano/VACIOS.git
cd VACIOS
pip install numpy scipy matplotlib pandas healpy astropy scikit-learn threadpoolctl
pip install camb             # only for make_wiener_PR4.py
pip install h5py getdist     # only for the posterior figures of paper_figures.py
```

The scripts are run from the repository folder.


## Configuration

Paths and personal settings live in `vacios_config.py`, which is not under version control:

```bash
cp vacios_config_example.py vacios_config.py
```

```python
PATHS = {
    'data_folder':    '~/data/VACIOS',     # catalogues and CMB lensing maps (layout below)
    'websky_folder':  '~/data/Websky',     # Websky products
    'results_folder': '~/VACIOS_results',  # all outputs
}
ANALYSIS = {'n_workers': 32}               # changes to the analysis options (Pipeline_voids.py)
WEBSKY = {}                                # changes to the Websky options (Websky.py)
```

The analysis options of the paper are the defaults in `Pipeline_voids.py` (selection, radial
binning, filter, number of randoms, background mode, ...) and `Websky.py`; anything listed in
`ANALYSIS` or `WEBSKY` replaces them. A configuration file elsewhere can be used by setting the
environment variable `VACIOS_CONFIG=/path/to/my_config.py`. Without a configuration file, the
folders default to `data/`, `data/Websky/` and `Results/` inside the repository.


## Input data

Expected layout inside `data_folder` (file names as in the public releases where possible):

```
CATALOGOS/
    WenHan_Clusters.dat                      WH cluster catalogue (survey footprint)
    WenHan_voids_z0.6/voids_z0.6_001.dat ... Sparkling WH voids, one file per seed (001-100)
    WenHan_voids.dat                         single WH catalogue (optional)
    BOSS_voids_merge/voids_boss_001.dat ...  Sparkling BOSS voids, one file per seed
    BOSS_voids.dat                           single BOSS catalogue (optional)
CMB/PLANCK/Lensing/
    KAPPA_PR4klm_MV.fits                     PR4 convergence multipoles
    Common_mask_PR4Lensing_2048.fits         PR4 lensing mask
    nlkk_PR4_MV.dat                          PR4 noise spectrum (from make_wiener_PR4.py)
    KAPPA_PR3klm_MV.fits, Common_mask_Lensing_2048.fits, nlkk_PR3_MV.dat
    Inhf/, Sz/, Szdeproj/                    dat_klm_MV.fits, mask.fits, nlkk.dat
    CIBdeproj/                               dat_klm_MV.fits, mask.fits
CMB/ACT/
    kappa_act_dr6_baseline_ns512_WF.fits     Wiener-filtered ACT DR6 convergence
    mask_act_dr6_baseline_ns512.fits         ACT DR6 lensing mask
```

and inside `websky_folder`:

```
CMB/kap.fits                                 Websky convergence
CMB/tsz_2048.fits                            Websky tSZ (frame check and maps)
CMB/kappa_niall_foreground_wsky_WF.fits      ACT-like reconstruction of the foregrounds (not public)
websky_voids2/*.dat                          Sparkling Websky voids, one file per seed
```

Sources: the WH catalogue (<http://zmtt.bao.ac.cn/galaxy_clusters/>), the *Planck* Legacy
Archive (<https://pla.esac.esa.int>) for PR3, the PR4 lensing release
(<https://github.com/carronj/planck_PR4_lensing>), the ACT DR6 lensing release, the BOSS DR12
large-scale structure catalogues and Websky. The void catalogues are Sparkling outputs (radius,
sky position, redshift, comoving position, density contrasts and completeness per void). The
data products are not distributed with the code.


## Running

```bash
python make_wiener_PR4.py      # once: empirical PR4 noise spectrum for the Wiener filter
python Pipeline_voids.py       # stacked profiles of the data (options: ANALYSIS / Pipeline_voids.py)
python Websky.py               # same measurement on Websky, and comparison with the data
python significance_table.py   # detection statistics (chi^2, amplitudes, Websky consistency)
python paper_figures.py        # figures of the paper and their statistics
```

| Auxiliary script | Purpose |
|------------------|---------|
| `count_voids.py` | number of voids at each selection step and coverage |
| `diagnostic_plots.py` | selected sample, sky coverage, random region, filter and map |
| `null_test_plots.py` | void discs, rotated catalogues and random realizations on the sky |
| `check_map_consistency.py` | relative transfer of the *Planck* products and stacked map differences |
| `websky_maps_plot.py` | Websky voids and maps on the sky |

| Module | Content |
|--------|---------|
| `S1_voids_parallel.py` | stacking step: selection, coverage, randoms, covariances, outputs of a run |
| `Functions_module.py` | filtering, masks, footprints, profiles, χ² statistics, run figures |
| `Parallel_module.py` | parallel stacking, jackknife and caching |
| `void_seed_merge.py` | merging of the multi-seed Sparkling catalogues |
| `match_sample.py` | subsampling of a catalogue to the distribution of another |
| `settings.py` | reads `vacios_config.py` |
| `thread_control.py` | processes and threads |


## Outputs

Every run writes a folder in `<results_folder>/lensing/` (or `<results_folder>/websky/lensing/`)
whose name records the catalogue, map, selection, filter, coverage and background options. It
contains the figures of the run and a `Data_FullRun_*.pkl` file with the stacked profile, the
random and rotated stacks, the jackknife profiles, the covariances and the configuration. The
paper figures, `figure_stats.txt` and the detection table go to `<results_folder>/paper_figures/`.


## Citation

If you use VACIOS, please cite the paper (Toscano et al., in preparation) and the archived
version of the code ([Zenodo DOI]).

The orientation-resolved tSZ analysis of the clusters in the void walls is developed in
[oriented_tSZ](https://github.com/facutoscano/oriented_tSZ).


## License

See [LICENSE](LICENSE).
