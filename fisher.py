"""
fisher.py
=========
Compute Fisher matrix contribution from the compressed Gaussian low-ell
TT and EE likelihoods using:

    F_ij = (dX/dOmega_i) . M . (dX/dOmega_j)

where X = [ln(D_bin^TT), ln(D_bin^EE - D0^central)] is the effective
data vector (length 2+6=8), M = diag(1/sigma^2) is the inverse covariance
from the central piece parameters, and derivatives are computed numerically
from shifted Cl files.

Cosmological parameters:
    p = [omch2, ombh2, H0, tau, ln10As, ns]

Files:
    cl_lensed_0_0.dat    : fiducial D_ell at P-ACT best-fit
    cl_lensed_0_1{i}.dat : D_ell with parameter i shifted by +step
    cl_lensed_0_2{i}.dat : D_ell with parameter i shifted by -step

File format: columns [ell, TT, EE, BB, TE, ...] in uK^2.
"""
import numpy as np
from planck_gaussian_lowl import (
    get_log_Dbin_TT, get_log_Dbin_EE,
    chi2_Fisher_TT, chi2_Fisher_EE,
)
from lowl_params import TT_SIG, EE_SIG

# ── Settings ──────────────────────────────────────────────────────────────────
stepsize     = np.array([0.0031, 8.0e-4, 0.01, 0.02, 0.045, 0.01])
params       = np.array([0.1193, 0.02250, 0.6762, 0.0603, 3.056, 0.9709])
NPARAMS      = len(params)
PARAM_LABELS = ['omch2', 'ombh2', 'H0', 'tau', 'ln10As', 'ns']

repo    = 'example_data/'
f_fid   = repo + 'cl_lensed_0_0.dat'
f_plus  = lambda i: repo + 'cl_lensed_0_1{}.dat'.format(i)
f_minus = lambda i: repo + 'cl_lensed_0_2{}.dat'.format(i)

# inverse covariance M = diag(1/sigma^2) for TT (2 bins) and EE (6 bins)
M_diag_TT = 1.0 / TT_SIG**2  # shape (2,)
M_diag_EE = 1.0 / EE_SIG**2  # shape (6,)

# ── Load Cl files ─────────────────────────────────────────────────────────────
def load_Dl(filename):
    """
    Load D_ell from file.
    Returns Dl_TT (uK^2) and Dl_EE (uK^2), both length 30 (ell=0..29).
    File format: columns [ell, TT, EE, BB, TE, ...] in uK^2.
    """
    data  = np.loadtxt(filename)
    ell   = data[:, 0].astype(int)
    Dl_TT = np.zeros(30); Dl_EE = np.zeros(30)
    mask  = (ell >= 2) & (ell <= 29)
    Dl_TT[ell[mask]] = data[mask, 1]
    Dl_EE[ell[mask]] = data[mask, 2]
    return Dl_TT, Dl_EE

# ── Compute X at fiducial ─────────────────────────────────────────────────────
Dl_TT_fid, Dl_EE_fid = load_Dl(f_fid)
X_TT_fid = get_log_Dbin_TT(Dl_TT_fid)
X_EE_fid = get_log_Dbin_EE(Dl_EE_fid)
print(f"Fiducial X_TT = {X_TT_fid.round(4)}")
print(f"Fiducial X_EE = {X_EE_fid.round(4)}")
print(f"chi2_Fisher_TT (fiducial) = {chi2_Fisher_TT(X_TT_fid):.4f}")
print(f"chi2_Fisher_EE (fiducial) = {chi2_Fisher_EE(X_EE_fid):.4f}")

# ── Compute dX/dOmega_i via central differences ───────────────────────────────
dX_TT = np.zeros((NPARAMS, 2))
dX_EE = np.zeros((NPARAMS, 6))

for i in range(NPARAMS):
    Dl_TT_p, Dl_EE_p = load_Dl(f_plus(i))
    Dl_TT_m, Dl_EE_m = load_Dl(f_minus(i))
    dX_TT[i] = (get_log_Dbin_TT(Dl_TT_p) - get_log_Dbin_TT(Dl_TT_m)) / (2.0 * stepsize[i])
    dX_EE[i] = (get_log_Dbin_EE(Dl_EE_p) - get_log_Dbin_EE(Dl_EE_m)) / (2.0 * stepsize[i])

# ── Fisher matrices ───────────────────────────────────────────────────────────
F_TT    = np.zeros((NPARAMS, NPARAMS))
F_EE    = np.zeros((NPARAMS, NPARAMS))
F_lowell = np.zeros((NPARAMS, NPARAMS))

for i in range(NPARAMS):
    for j in range(NPARAMS):
        F_TT[i, j]    = np.sum(dX_TT[i] * M_diag_TT * dX_TT[j])
        F_EE[i, j]    = np.sum(dX_EE[i] * M_diag_EE * dX_EE[j])
        F_lowell[i, j] = F_TT[i, j] + F_EE[i, j]

# ── Print 1sigma constraints ──────────────────────────────────────────────────
def print_sigmas(F, label):
    print(f"\n{label}:")
    try:
        sigma_unm = 1.0 / np.sqrt(np.diag(F))
        sigma_mar = np.sqrt(np.diag(np.linalg.inv(F)))
        print(f"  {'param':<10} {'unmarginalized':>18} {'marginalized':>15}")
        print(f"  {'-'*45}")
        for lbl, su, sm in zip(PARAM_LABELS, sigma_unm, sigma_mar):
            print(f"  {lbl:<10} {su:>18.5f} {sm:>15.5f}")
    except np.linalg.LinAlgError:
        print("  Fisher matrix not invertible")

print_sigmas(F_EE,     "1sigma from low-ell EE only")
print_sigmas(F_lowell, "1sigma from low-ell TT + EE")
