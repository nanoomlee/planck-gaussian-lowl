"""
planck_gaussian_lowl.py
======================
Combined compressed Gaussian likelihood for Planck low-ell TT and EE data.

Low-ell TT: 2-bin single log-normal from Prince & Dunkley (2021)
            [arXiv:2104.05715], rewritten in consistent Gaussian chi2 form.
Low-ell EE: 6-bin 4-piece piecewise log-normal from Lee (2026)
            [arXiv:2606.05166].

Both likelihoods are expressed as Gaussian chi2 in log-transformed
power spectrum amplitudes, making them directly compatible with
Fisher matrix analyses.

Public interface
----------------
get_log_Dbin_TT(Dl_TT, A_planck=1.0)
    -> log_D, shape (2,): ln(D_bin^TT)
get_log_Dbin_EE(Dl_EE, A_planck=1.0)
    -> log_D, shape (6,): ln(D_bin^EE - D0^central)

chi2_TT(Dl_TT, A_planck=1.0)                  -> float  [for MCMC]
chi2_EE(Dl_EE, A_planck=1.0)                  -> float  [piecewise, for MCMC]

chi2_Fisher_TT(log_D_minus_D0)                 -> float  [for Fisher matrix]
chi2_Fisher_EE(log_D_minus_D0)                 -> float  [for Fisher matrix]

Units
-----
D_ell^TT in uK^2, D_ell^EE in 1e-4 uK^2.

References
----------
Low-ell TT: Prince & Dunkley (2021), arXiv:2104.05715
Low-ell EE: Lee (2026), arXiv:2606.05166

Author: Nanoom Lee (nanoom.lee@jhu.edu)
"""
import numpy as np
from lowl_params import (
    TT_BINS, TT_BIN_NAMES, TT_D0, TT_MU_TILDE, TT_SIG,
    EE_BINS, EE_BIN_NAMES, EE_D0, EE_MU_TILDE, EE_SIG,
    get_Dl_TT, get_Dl_EE, chi2_EE_bin_piecewise,
)


def get_log_Dbin_TT(Dl_TT, A_planck=1.0):
    """Compute ln(D_bin^TT) for each TT bin (D0=0)."""
    Dl     = get_Dl_TT(Dl_TT, A_planck)
    D_bins = np.array([np.mean(Dl[b['lmin']-2:b['lmax']-2+1])
                       for b in TT_BINS.values()])
    if np.any(D_bins <= 0):
        raise ValueError(f"D_bin_TT <= 0: {D_bins}")
    return np.log(D_bins)


def get_log_Dbin_EE(Dl_EE, A_planck=1.0):
    """Compute ln(D_bin^EE - D0^central) for each EE bin."""
    Dl     = get_Dl_EE(Dl_EE, A_planck)
    D_bins = np.array([np.mean(Dl[b]) for b in EE_BINS.values()])
    arg    = D_bins - EE_D0
    if np.any(arg <= 0):
        bad = [EE_BIN_NAMES[i] for i in np.where(arg <= 0)[0]]
        raise ValueError(f"D_bin_EE - D0 <= 0 for bins {bad}")
    return np.log(arg)


def chi2_Fisher_TT(log_D_minus_D0):
    """TT chi2 from ln(D_bin^TT). For Fisher matrix analyses."""
    delta = np.asarray(log_D_minus_D0) - TT_MU_TILDE
    return float(np.sum(delta**2 / TT_SIG**2))


def chi2_Fisher_EE(log_D_minus_D0):
    """EE chi2 from ln(D_bin^EE - D0^central). For Fisher matrix analyses."""
    delta = np.asarray(log_D_minus_D0) - EE_MU_TILDE
    return float(np.sum(delta**2 / EE_SIG**2))


def chi2_TT(Dl_TT, A_planck=1.0):
    """TT chi2 from theoretical spectrum. For MCMC analyses."""
    return chi2_Fisher_TT(get_log_Dbin_TT(Dl_TT, A_planck))


def chi2_EE(Dl_EE, A_planck=1.0):
    """EE chi2 using full piecewise scheme. For MCMC analyses."""
    Dl     = get_Dl_EE(Dl_EE, A_planck)
    D_bins = np.array([np.mean(Dl[b]) for b in EE_BINS.values()])
    total  = 0.0
    for bname, D in zip(EE_BIN_NAMES, D_bins):
        c = chi2_EE_bin_piecewise(D, bname)
        if not np.isfinite(c): return np.inf
        total += c
    return float(total)


if __name__ == '__main__':
    print("planck_gaussian_lowl")
    infile = 'example_data/cl_lensed_0_0.dat'
    Dl_TT_test = np.zeros(30)
    Dl_EE_test = np.zeros(30)
    Dl_TT_test[2:] = np.loadtxt(infile)[:28,1]
    Dl_EE_test[2:] = np.loadtxt(infile)[:28,2]
    try:
        log_D_TT = get_log_Dbin_TT(Dl_TT_test)
        log_D_EE = get_log_Dbin_EE(Dl_EE_test)
        print(f"log_D_TT              = {log_D_TT.round(4)}")
        print(f"log_D_EE              = {log_D_EE.round(4)}")
        print(f"chi2_Fisher_TT        = {chi2_Fisher_TT(log_D_TT):.4f}")
        print(f"chi2_Fisher_EE        = {chi2_Fisher_EE(log_D_EE):.4f}")
        print(f"chi2_TT               = {chi2_TT(Dl_TT_test):.4f}")
        print(f"chi2_EE               = {chi2_EE(Dl_EE_test):.4f}")
    except Exception as e:
        print(f"Code failed: {e}")
