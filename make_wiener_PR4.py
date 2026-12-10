"""
Empirical noise spectrum of the Planck PR4 lensing reconstruction, used by the Wiener filter
W_L = C_L^fid / (C_L^fid + N_L):

    N_L = C_L^data - C_L^fid,

with C_L^data the pseudo-power spectrum of the PR4 minimum-variance convergence on the
lensing mask (divided by the mean of the squared mask) and C_L^fid the convergence spectrum of
the Planck 2018 best-fit LCDM cosmology (CAMB). N_L is smoothed over Delta L = 50 and clipped
at zero. Output: (L, N_L, C_L^fid + N_L), in the folder of the PR4 lensing products.
"""
#%% imports
import healpy as hp
import numpy as np
import camb
from scipy.ndimage import uniform_filter1d

import settings

LENS = settings.data('CMB', 'PLANCK', 'Lensing') + '/'
nside = 2048
lmax = 2048

#%% data
cmb_alm = hp.read_alm(LENS + 'KAPPA_PR4klm_MV.fits')
kappa_map = hp.alm2map(cmb_alm, nside)              # no pixel window applied
common_mask = hp.read_map(LENS + 'Common_mask_PR4Lensing_2048.fits')
w2 = np.mean(common_mask ** 2)
cl_tot = hp.anafast(kappa_map * common_mask, lmax=lmax) / w2

#%% fiducial
pars = camb.set_params(H0=67.36, ombh2=0.02237, omch2=0.1200, tau=0.0544, ns=0.9649, As=2.1e-9, mnu=0.06)
pars.set_for_lmax(lmax, lens_potential_accuracy=2)
results = camb.get_results(pars)
clpp = results.get_lens_potential_cls(lmax=lmax)[:, 0]     # [L(L+1)]^2 C_L^phiphi / 2pi
cl_kk_fid = (np.pi / 2.0) * clpp                            # C_L^kk = [L(L+1)]^2 C_L^phiphi / 4

#%% noise
N_smooth = np.clip(uniform_filter1d(cl_tot - cl_kk_fid, size=50, mode='nearest'), 0.0, None)
denom = cl_kk_fid + N_smooth

#%% save
L = np.arange(cl_kk_fid.size)
outpath = LENS + 'nlkk_PR4_MV.dat'
np.savetxt(outpath, np.column_stack([L, N_smooth, denom]),
           header='L\tN_L^kk\t(C_L^kk_fid + N_L^kk)\t[PR4 empirical, no pixel-window division]')
print(f'Saved: {outpath}')
