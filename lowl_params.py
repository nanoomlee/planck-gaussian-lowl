"""
lowl_params.py
=============
Internal parameters and helpers for planck_gaussian_lowl.py.
Not intended for direct use.
"""
import numpy as np

# ── Low-ell TT: 2-bin single log-normal (Prince & Dunkley 2021) ──────────────
# D_ell^TT in uK^2 (not 1e-4 uK^2)
# mu_LN and sigma from Prince & Dunkley (2021), arXiv:2104.05715
# mu_tilde = mu_LN - sigma^2

TT_BINS = {
    'bin1': {'lmin': 2,  'lmax': 15},
    'bin2': {'lmin': 16, 'lmax': 29},
}
TT_BIN_NAMES = list(TT_BINS.keys())

_mu_LN_TT  = np.array([6.717116274813354,   6.733861137941956 ])
_sig_TT    = np.array([0.09246982093348896, 0.06038337798709543])

TT_D0       = np.zeros(2)
TT_MU_TILDE = _mu_LN_TT - _sig_TT**2
TT_SIG      = _sig_TT

# ── Low-ell EE: 6-bin 4-piece piecewise log-normal (Lee 2026) ────────────────
# D_ell^EE in units of 1e-4 uK^2

EE_BINS = {
    'bin1': [0, 1],               # ell=2-3
    'bin2': [2, 3],               # ell=4-5
    'bin3': [4, 5],               # ell=6-7
    'bin4': [6, 7, 8, 9],         # ell=8-11
    'bin5': [10, 11, 12, 13],     # ell=12-15
    'bin6': list(range(14, 28)),  # ell=16-29
}
EE_BIN_NAMES = list(EE_BINS.keys())

# Parameters: (D0, mu_tilde, sigma) where mu_tilde = mu - sigma^2
EE_PARAMS_PW = {
    'bin1': {
        'type':     '4piece',
        'p1':       (    7.304434,   6.245878, 0.665696),
        'p2':       ( -132.846758,   6.440928, 0.436376),  # central
        'p3':       (  414.516628,   5.047461, 0.999075),
        'p4':       ( -760.344837,   6.771918, 0.489258),
        'x_1sig_l': 274.0, 'x_1sig_r': 839.0, 'x_2sig_r': 1542.0,
    },
    'bin2': {
        'type':     '4piece',
        'p1':       ( -526.882348,   6.672123, 0.086571),
        'p2':       (  107.656377,   5.201390, 0.701419),  # central
        'p3':       (   47.510495,   5.451968, 0.602963),
        'p4':       (  151.365354,   5.122672, 0.696060),
        'x_1sig_l': 197.0, 'x_1sig_r': 476.0, 'x_2sig_r': 824.0,
    },
    'bin3': {
        'type':     '4piece',
        'p1':       ( -406.680818,   6.268827, 0.121536),
        'p2':       ( -108.511051,   5.466869, 0.335317),  # central
        'p3':       (   66.333463,   4.341457, 0.709540),
        'p4':       (  133.970014,   3.721083, 0.899958),
        'x_1sig_l': 61.0, 'x_1sig_r': 223.0, 'x_2sig_r': 386.0,
    },
    'bin4': {
        'type':   '2piece',
        'inner':  (-136.446179, 4.525505, 0.352023),  # central
        'outer':  ( -28.159257, 3.358685, 0.567194),
        'x_junc': 149.0,
    },
    'bin5': {
        'type':   '2piece',
        'inner':  (-228.793814, 4.967347, 0.332739),  # central
        'outer':  ( -43.846209, 3.586878, 0.581035),
        'x_junc': 204.0,
    },
    'bin6': {
        'type':   '2piece',
        'inner':  (-208.849059, 5.822243, 0.136361),  # central
        'outer':  (  41.635805, 4.750121, 0.267548),
        'x_junc': 302.0,
    },
}
EE_PARAMS_PW = {
	'bin1': {
    'type': '4piece',
    'p1': (      7.304434,   6.245878, 0.665696),
    'p2': (   -132.846759,   6.440928, 0.436376),  # central
    'p3': (    414.516630,   5.047461, 0.999075),
    'p4': (   -764.308068,   6.775304, 0.488417),
    'x_3sig_l': 72.0,
    'x_1sig_l': 274.0,
    'x_1sig_r': 839.0,
    'x_2sig_r': 1542.0,
    'x_5sig_r': 2998.0,
},
'bin2': {
    'type': '4piece',
    'p1': (   -526.882406,   6.672123, 0.086571),
    'p2': (    107.656378,   5.201390, 0.701419),  # central
    'p3': (     47.510488,   5.451968, 0.602963),
    'p4': (    151.310929,   5.122865, 0.696004),
    'x_3sig_l': 86.0,
    'x_1sig_l': 197.0,
    'x_1sig_r': 476.0,
    'x_2sig_r': 824.0,
    'x_5sig_r': 2998.0,
},
'bin3': {
    'type': '4piece',
    'p1': (   -406.680829,   6.268827, 0.121536),
    'p2': (   -108.511051,   5.466869, 0.335317),  # central
    'p3': (     66.333463,   4.341457, 0.709540),
    'p4': (    133.967773,   3.721108, 0.899950),
    'x_3sig_l': 0.0,
    'x_1sig_l': 61.0,
    'x_1sig_r': 223.0,
    'x_2sig_r': 386.0,
    'x_5sig_r': 2998.0,
},
'bin4': {
    'type': '2piece',
    'inner': (   -136.446183,   4.525505, 0.352023),  # central
    'outer': (    -28.143554,   3.358435, 0.567244),
    'x_3sig_l': 0.0,
    'x_junc':   149.0,
},
'bin5': {
    'type': '2piece',
    'inner': (   -228.793817,   4.967347, 0.332739),  # central
    'outer': (    -43.811912,   3.586473, 0.581116),
    'x_3sig_l': 0.0,
    'x_junc':   204.0,
},
'bin6': {
    'type': '2piece',
    'inner': (   -208.849059,   5.822243, 0.136361),  # central
    'outer': (     41.547414,   4.750736, 0.267457),
    'x_3sig_l': 15.0,
    'x_junc':   302.0,
},

}

# central piece parameters
_EE_CENTRAL = {b: (EE_PARAMS_PW[b]['p2']   if EE_PARAMS_PW[b]['type'] == '4piece'
                    else EE_PARAMS_PW[b]['inner'])
               for b in EE_BIN_NAMES}
EE_D0       = np.array([_EE_CENTRAL[b][0] for b in EE_BIN_NAMES])
EE_MU_TILDE = np.array([_EE_CENTRAL[b][1] for b in EE_BIN_NAMES])
EE_SIG      = np.array([_EE_CENTRAL[b][2] for b in EE_BIN_NAMES])

# Delta offsets for chi2 continuity at junctions
def _compute_EE_deltas():
    deltas = {}
    for bname, p in EE_PARAMS_PW.items():
        if p['type'] == '2piece':
            D0_in, mu_tilde_in, sig_in   = p['inner']
            D0_out, mu_tilde_out, sig_out = p['outer']
            xj = p['x_junc']
            chi2_in  = ((np.log(xj-D0_in) -mu_tilde_in) **2)/sig_in**2
            chi2_out = ((np.log(xj-D0_out)-mu_tilde_out)**2)/sig_out**2
            deltas[bname] = {'d_outer': chi2_in - chi2_out}
        else:
            D0_p1, mu_tilde_p1, sig_p1 = p['p1']
            D0_p2, mu_tilde_p2, sig_p2 = p['p2']
            D0_p3, mu_tilde_p3, sig_p3 = p['p3']
            D0_p4, mu_tilde_p4, sig_p4 = p['p4']
            x_1sl=p['x_1sig_l']; x_1sr=p['x_1sig_r']; x_2sr=p['x_2sig_r']
            chi2_p2_l = ((np.log(x_1sl-D0_p2)-mu_tilde_p2)**2)/sig_p2**2
            chi2_p1_l = ((np.log(x_1sl-D0_p1)-mu_tilde_p1)**2)/sig_p1**2
            d_p1 = chi2_p2_l - chi2_p1_l
            chi2_p2_r = ((np.log(x_1sr-D0_p2)-mu_tilde_p2)**2)/sig_p2**2
            chi2_p3_r = ((np.log(x_1sr-D0_p3)-mu_tilde_p3)**2)/sig_p3**2
            d_p3 = chi2_p2_r - chi2_p3_r
            chi2_p3_2 = ((np.log(x_2sr-D0_p3)-mu_tilde_p3)**2)/sig_p3**2
            chi2_p4_2 = ((np.log(x_2sr-D0_p4)-mu_tilde_p4)**2)/sig_p4**2
            d_p4 = chi2_p3_2 + d_p3 - chi2_p4_2
            deltas[bname] = {'d_p1': d_p1, 'd_p3': d_p3, 'd_p4': d_p4}
    return deltas

EE_DELTAS = _compute_EE_deltas()


# ── Internal helpers ──────────────────────────────────────────────────────────
def get_Dl_TT(Dl_TT, A_planck=1.0):
    Dl = np.asarray(Dl_TT, dtype=float)
    Dl = Dl[2:30]
    return Dl / A_planck**2

def get_Dl_EE(Dl_EE, A_planck=1.0):
    Dl = np.asarray(Dl_EE, dtype=float)
    Dl = Dl[2:30]
    return Dl / 1e-4 / A_planck**2

def chi2_EE_bin_piecewise(D, bname):
    p = EE_PARAMS_PW[bname]
    d = EE_DELTAS[bname]
    if p['type'] == '2piece':
        if D <= p['x_junc']: D0, mu_tilde, sig = p['inner']; delta = 0.0
        else:                 D0, mu_tilde, sig = p['outer']; delta = d['d_outer']
    else:
        x_1sl=p['x_1sig_l']; x_1sr=p['x_1sig_r']; x_2sr=p['x_2sig_r']
        if   D < x_1sl:  D0, mu_tilde, sig = p['p1']; delta = d['d_p1']
        elif D <= x_1sr: D0, mu_tilde, sig = p['p2']; delta = 0.0
        elif D <= x_2sr: D0, mu_tilde, sig = p['p3']; delta = d['d_p3']
        else:             D0, mu_tilde, sig = p['p4']; delta = d['d_p4']
    arg = D - D0
    if arg <= 0: return np.inf
    return ((np.log(arg) - mu_tilde)**2) / sig**2 + delta
