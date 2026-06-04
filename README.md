# planck-gaussian-lowl

Compressed Gaussian likelihood for the Planck low-ℓ TT and EE data.

This code accompanies the paper:

N. Lee (2026) [arXiv:2606.05166](https://arxiv.org/abs/2606.05166)

## Overview

This package provides compressed Gaussian likelihoods for the Planck
low-ℓ (ℓ < 30) TT and EE power spectra. The key result is that the χ²
of an offset log-normal likelihood takes a Gaussian form in the
log-transformed power spectrum amplitudes, making it directly compatible
with Fisher matrix analyses without any explicit change of variables.

- **Low-ℓ EE** (this work): A new compressed Gaussian likelihood constructed
  from the Sroll2 likelihood, which provides the tightest constraint on the
  reionization optical depth τ from CMB polarization data. The Sroll2
  likelihood's non-Gaussian, pre-tabulated form makes it incompatible with
  analysis methods that require an analytic Gaussian χ². This code compresses
  it into a small number of piecewise offset log-normal functions, making it
  directly compatible with Fisher matrix analyses.

- **Low-ℓ TT** (Prince & Dunkley 2021): The compressed log-normal likelihood
  of [Prince & Dunkley (2021)](https://arxiv.org/abs/2104.05715), based on the
  Planck Commander likelihood, recast into a consistent Gaussian χ² form
  for use in Fisher matrix analyses.

## Repository structure

```
planck-gaussian-lowl/
├── planck_gaussian_lowl.py    # Core likelihood module (TT + EE)
├── low_params.py              # Fitted parameters and internal helpers
├── likelihood_cobaya.py       # Cobaya likelihood classes for MCMC
├── fisher.py                  # Example Fisher matrix computation
├── example_data/              # Fiducial and shifted C_ell files
│   ├── cl_lensed_0_0.dat      # Fiducial
│   ├── cl_lensed_0_10.dat     # +step in parameter 0
│   ├── cl_lensed_0_20.dat     # -step in parameter 0
│   └── ...
└── README.md
```

## Installation

No installation required. Simply clone the repository and import the module:

```bash
git clone https://github.com/nanoomlee/planck-gaussian-lowl.git
cd planck-gaussian-lowl
```

**Dependencies**: `numpy`. For MCMC, `cobaya` is additionally required.

## Usage

### Core likelihood

```python
import numpy as np
from planck_gaussian_lowl import (
    chi2_TT, chi2_EE,
    chi2_Fisher_TT, chi2_Fisher_EE,
    get_log_Dbin_TT, get_log_Dbin_EE,
)

# Dl_TT: D_ell^TT = ell*(ell+1)*C_ell^TT/(2*pi) in uK^2,      length 30 (ell=0..29)
# Dl_EE: D_ell^EE = ell*(ell+1)*C_ell^EE/(2*pi) in 1e-4 uK^2, length 30 (ell=0..29)

# For MCMC: full piecewise chi2
c2_TT = chi2_TT(Dl_TT, A_planck=1.0)
c2_EE = chi2_EE(Dl_EE, A_planck=1.0)

# For Fisher matrix analyses: central piece only
log_D_TT = get_log_Dbin_TT(Dl_TT, A_planck=1.0)  # ln(D_bin^TT),            shape (2,)
log_D_EE = get_log_Dbin_EE(Dl_EE, A_planck=1.0)  # ln(D_bin^EE - D0^central), shape (6,)
c2_Fisher_TT = chi2_Fisher_TT(log_D_TT)
c2_Fisher_EE = chi2_Fisher_EE(log_D_EE)
```

### MCMC with Cobaya

```python
from cobaya.run import run
from likelihood_cobaya import LowellTTLikelihood, LowellEELikelihood

info = {
    'likelihood': {
        'lowell_TT': LowellTTLikelihood,  # compressed TT (Prince & Dunkley 2021)
        'lowell_EE': LowellEELikelihood,  # compressed EE (this work)
        # add other likelihoods here
    },
    'theory': {'classy': {'extra_args': {...}}},
    'params': {...},
    'sampler': {'mcmc': {...}},
}
run(info)
```

Either likelihood can be used independently. See `likelihood_cobaya.py`
for the full class definitions.

### Fisher matrix

```python
from planck_gaussian_lowl import get_log_Dbin_TT, get_log_Dbin_EE
from low_params import TT_SIG, EE_SIG
import numpy as np

# inverse covariance M = diag(1/sigma^2) from central piece parameters
M_diag_TT = 1.0 / TT_SIG**2  # shape (2,)
M_diag_EE = 1.0 / EE_SIG**2  # shape (6,)

# compute dX/dOmega_i via central differences
X_TT_fid = get_log_Dbin_TT(Dl_TT_fid)
X_EE_fid = get_log_Dbin_EE(Dl_EE_fid)
dX_TT_i  = (get_log_Dbin_TT(Dl_TT_p) - get_log_Dbin_TT(Dl_TT_m)) / (2.0 * step_i)
dX_EE_i  = (get_log_Dbin_EE(Dl_EE_p) - get_log_Dbin_EE(Dl_EE_m)) / (2.0 * step_i)

# Fisher matrix element F_ij = (dX_TT/dOmega_i).M_TT.(dX_TT/dOmega_j)
#                             + (dX_EE/dOmega_i).M_EE.(dX_EE/dOmega_j)
F_ij = np.sum(dX_TT_i * M_diag_TT * dX_TT_j) + np.sum(dX_EE_i * M_diag_EE * dX_EE_j)
```

See `fisher.py` for a complete example.

## Binning scheme

### Low-ℓ EE (this work)

The 28 multipoles ℓ = 2, ..., 29 are grouped into 6 bins:

| Bin | Multipoles | Pieces  |
|-----|-----------|---------|
| 1   | ℓ = 2–3   | 4-piece |
| 2   | ℓ = 4–5   | 4-piece |
| 3   | ℓ = 6–7   | 4-piece |
| 4   | ℓ = 8–11  | 2-piece |
| 5   | ℓ = 12–15 | 2-piece |
| 6   | ℓ = 16–29 | 2-piece |

Each bin is fitted with a piecewise offset log-normal function. The central
piece (piece 2 for bins 1–3, inner piece for bins 4–6) is used for Fisher
matrix analyses.

### Low-ℓ TT (Prince & Dunkley 2021)

The TT spectrum uses 2 bins covering ℓ = 2–15 and ℓ = 16–29, each fitted
with a single offset log-normal function. The parameters are taken directly
from Prince & Dunkley (2021) and recast into the same Gaussian χ² form as
the EE likelihood.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{Lee:2026toh,
    author = "Lee, Nanoom",
    title = "{Compressed {\textbackslash}emph{Gaussian} likelihood for the {\textbackslash}textit{Planck} low-$\ell$ data}",
    eprint = "2606.05166",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    month = "6",
    year = "2026"
}
```

For the compressed TT likelihood, please also cite Prince & Dunkley (2021):

```bibtex
@article{Prince:2021fdv,
  author        = {Prince, Heather and Dunkley, Jo},
  title         = {Compressed Python likelihood for large scale temperature
                   and polarization from Planck},
  eprint        = {2104.05715},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.CO},
  doi           = {10.1103/PhysRevD.105.023518},
  journal       = {Phys. Rev. D},
  volume        = {105},
  number        = {2},
  pages         = {023518},
  year          = {2022},
}
```

## Contact

Nanoom Lee — nanoom.lee@jhu.edu
