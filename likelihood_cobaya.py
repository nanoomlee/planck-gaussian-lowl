"""
likelihood_cobaya.py
====================
Cobaya likelihood classes for the compressed Gaussian low-ell likelihoods.

Two classes are provided:
  - LowellTTLikelihood: compressed Gaussian low-ell TT
  - LowellEELikelihood: compressed Gaussian low-ell EE

To use TT + EE combined, simply include both in the Cobaya info dict:

    info = {
        'likelihood': {
            'lowell_TT': LowellTTLikelihood,
            'lowell_EE': LowellEELikelihood,
            # ... other likelihoods ...
        },
        ...
    }

Requirements
------------
    - cobaya
    - planck_gaussian_lowl.py and lowl_params.py (in the same directory)
"""
import numpy as np
from cobaya.likelihood import Likelihood
from planck_gaussian_lowl import chi2_TT, chi2_EE


class LowellTTLikelihood(Likelihood):
    """
    Cobaya likelihood class for the compressed Gaussian low-ell TT likelihood.
    Drop-in replacement for the Planck low-ell TT likelihood.
    """

    def get_requirements(self):
        return {'Cl': {'tt': 29}}

    def get_can_support_params(self):
        return ['A_planck']

    def logp(self, **params_values):
        Cl_tt    = self.provider.get_Cl(ell_factor=False)['tt']
        ells     = np.arange(len(Cl_tt))
        Dl_tt    = ells * (ells + 1) * Cl_tt / (2.0 * np.pi)
        A_planck = params_values.get('A_planck', 1.0)
        c = chi2_TT(Dl_tt, A_planck=A_planck)
        return -np.inf if not np.isfinite(c) else -0.5 * c


class LowellEELikelihood(Likelihood):
    """
    Cobaya likelihood class for the compressed Gaussian low-ell EE likelihood.
    Drop-in replacement for the Sroll2 low-ell EE likelihood.
    """

    def get_requirements(self):
        return {'Cl': {'ee': 29}}

    def get_can_support_params(self):
        return ['A_planck']

    def logp(self, **params_values):
        Cl_ee    = self.provider.get_Cl(ell_factor=False)['ee']
        ells     = np.arange(len(Cl_ee))
        Dl_ee    = ells * (ells + 1) * Cl_ee / (2.0 * np.pi)
        A_planck = params_values.get('A_planck', 1.0)
        c = chi2_EE(Dl_ee, A_planck=A_planck)
        return -np.inf if not np.isfinite(c) else -0.5 * c
