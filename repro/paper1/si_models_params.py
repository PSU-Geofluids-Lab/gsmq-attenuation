"""
Paper 1 SI, Section S5 (model library): the parameter sets of the worked numerical examples.

Single source for repro/paper1/si_models_checks.py (numbers, residuals, macros) and
repro/paper1/si_models_figs.py (Figs S1, S2). Nothing here is fitted: every value is either a published
parameter (source given) or an illustrative choice stated as such in the SI text.
Units: SI (Pa, Pa s, s, K, m) unless the key says otherwise.
"""
from __future__ import annotations
import math
import pathlib
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"

# ---------------------------------------------------------------- forcing periods used in the text
P_M2 = 12.42 * 3600.0                 # lunar semi-diurnal tide M2 [s]
P_EUROPA = 3.55 * 86400.0             # Europa orbital (tidal) period [s] (Tobie et al. 2025, Fig. 4)
F_SEIS = 1.0                          # seismic reference frequency [Hz]

# ---------------------------------------------------------------- (A) classical finite models
# Tobie et al. (2025, Fig. 3 caption, p. 11): ice G = 3.3 GPa, eta = 1e14 Pa s; silicates G = 70 GPa,
# eta = 1e20 Pa s; Burgers/Sundberg-Cooper Kelvin element for silicates mu_B = 70 GPa, eta_B = 7e16 Pa s.
ICE = dict(G=3.3e9, eta=1e14)
SIL = dict(G=70e9, eta=1e20, G_K=70e9, eta_K=7e16)
MAXWELL = dict(k=SIL["G"], eta=SIL["eta"])                     # silicate Maxwell body
KV = dict(G=SIL["G_K"], eta=SIL["eta_K"])                      # the Kelvin element of T25's Burgers body
KV_RATIOS = (1e2, 1e4, 1e6)                                    # k1/G of the SLS approximants in Fig. S1b
SLS = dict(k1=70e9, k2=70e9, eta=1.4e11)                       # illustrative: tau = 1 s, C_r/C_u = 1/2
SLS_RATIOS = (0.05, 1.0, 20.0)                                 # k2/k1 in Fig. S1c
BURGERS = dict(k_M=SIL["G"], k_K=SIL["G_K"], eta_M=SIL["eta"], eta_K=SIL["eta_K"])

# ---------------------------------------------------------------- (B) band models
ANDRADE = dict(G=SIL["G"], eta=SIL["eta"], alpha=0.3, beta_norm=1.0)   # T25 Figs 3-4: alpha 0.2-0.3, beta G tau_M^a = 1
ANDRADE_GRID = dict(tau_min=1e-12, tau_max=1e16, per_decade=10)     # the AndradeCreepModel defaults
SUNDBERG = dict(G=SIL["G"], eta=SIL["eta"], G_SC=SIL["G_K"], eta_SC=SIL["eta_K"], alpha=0.3, beta_norm=1.0)
COLE = dict(G=ICE["G"], eta=ICE["eta"], dD=1.4e-9, alpha_g=0.53, tau_d=3300.0)   # T25 eq. 14 and Fig. 3 caption
PREMELT = dict(Gu=60e9, tau_m=1e9, p_ref=1e-9)       # illustrative G_U, tau_M; p_ref = 1/(w tau_M) of the example
PREMELT_STATES = ((0.95, 0.0), (0.99, 0.0), (1.01, 0.01))   # (T/T_s, phi): subsolidus, near solidus, 1 % melt
MXW = dict(Gu=60e9, tau_m=1e9, p_ref=1e-9)

# the olivine reference state of the main text (config/params.toml [jf10], read-only)
CFG = tomllib.loads((ROOT / "config" / "params.toml").read_text())
JF10_STATE = dict(T=CFG["jf10"]["T_sens"], P=CFG["jf10"]["P"], d=CFG["jf10"]["d"], fit=CFG["jf10"]["fit"],
                  ntau=CFG["jf10"]["ntau"])
JF10_FIG_T = (1400.0, 1500.0, 1600.0)                # temperatures drawn in Fig. S1h [K]

# ---------------------------------------------------------------- (C) bulk
BULK = dict(K=100e9, zeta=1e16, K_R=60e9)            # illustrative partially molten silicate (as demo 19)
BULK_SHEAR = dict(G=40e9, eta=1e18, alpha=0.3)       # shear channel for the eq. 20 check (Maxwell-Andrade)

# ---------------------------------------------------------------- (D) nonlinear
POWERLAW = dict(G=ICE["G"], A=2.4e-24, n=3.0, sigma0=1e5)     # illustrative ice (Glen law near 0 C), 100 kPa bias
COMPOSITE = dict(eta_diff=1e14)                                # diffusion-creep viscosity for the composite example
DISL = dict(T=1473.0, d=1e-3, biases=(5e6, 20e6))              # main-text Fig. 5 state (large-grain branch)
DISL_F = (1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)            # frequencies of the nonlinear points in Fig. S2c [Hz]
DISL_REDUCTIONS_PCT = (5, 40, 69, 79)                          # SI Fig. S2(b) stress reductions [% of sigma_0]
DISL_AMP = 0.25e6                                              # small stress amplitude for the tangent test [Pa]
SCAM = dict(pc=(50e6, 100e6, 150e6), rate=1e-5, holds=(0.80, 0.85, 0.90))   # Petit et al. (2024) Westerly set-up
AF = dict(E=70e3, a=20e3, gamma=80.0, sigma_y=200.0, eps_max=0.02)          # MPa units (demo 24)
DP = dict(k=10.0, a_f=0.5, a_g=0.2, n_rand=4000, n_graph=400)               # demo 24


def omega(period):
    """Angular frequency [rad/s] of a period [s]."""
    return 2.0 * math.pi / period
