"""
gsmq.examples -- synthetic data sets with a known truth, for the fitting tools (gsmq.fit), the GUI and the demos.

Each generator returns a dict with the data arrays, the generating GSM (`truth`), a short description and the
column names used by `write_csv`. Noise is seeded, so every call returns the same data. The laboratory examples
use broadband olivine (Jackson & Faul 2010 extended Burgers, gsmq.OlivineJF10) at conditions inside its
calibration (0.2 GPa, 1173-1473 K, grain sizes of a few to ~20 micrometres, periods 1-1000 s).

    olivine_creep_recovery()   stress step, hold, unload, recovery (stress control)         -> fit_stress_controlled
    sls_relaxation()           strain ramp and hold on a standard linear solid (strain control) -> fit_strain_controlled
    olivine_forced_oscillation() sinusoidal stress at three periods in sequence (stress control) -> fit_stress_controlled
    olivine_Q_lab()            Q^-1 and G' at laboratory periods (forced-oscillation style)   -> fit_frequency
    mantle_Q_seismic()         Q^-1 and V_S in a surface-wave band at LVZ conditions           -> fit_frequency
"""
from __future__ import annotations

import numpy as np

from .materials import OlivineJF10
from .models import StandardLinearSolid
from .readouts import boltzmann_stress_spectral

__all__ = ["olivine_creep_recovery", "sls_relaxation", "olivine_forced_oscillation", "olivine_Q_lab",
           "mantle_Q_seismic", "write_csv", "EXAMPLES"]


def _strain_from_stress(model, t, sig):
    """Exact strain for a stress history linear between samples (step allowed at t_0): Boltzmann superposition
    with the creep compliance, eps = int J(t - s) dsigma(s), via the retardation spectrum."""
    from .fit import exp_convolution, _cumtrapz0
    tr, dJ, eta = model.retardation_spectrum()
    P = exp_convolution(t, sig, tr)
    eps = sig / model.C_u + (sig[:, None] - P) @ dJ
    if np.isfinite(eta):
        eps = eps + _cumtrapz0(t, sig) / eta
    return eps


def olivine_creep_recovery(T=1473.0, P=0.2e9, d=10e-6, sigma0=1.0e6, t_hold=2000.0, t_end=4000.0,
                           noise_frac=0.003, seed=0):
    """Creep and recovery of fine-grained olivine (stress control). A stress step sigma0 [Pa] at t = 0, held to
    t_hold, removed over 0.1 s, recovery to t_end. Strain noise: noise_frac x the elastic strain sigma0/G_U."""
    m = OlivineJF10(T=T, P=P, d=d)
    a = np.concatenate([[0.0], np.logspace(-1, np.log10(t_hold), 300)])
    b = t_hold + 0.1 + np.logspace(-1, np.log10(t_end - t_hold - 0.1), 300)
    t = np.concatenate([a, [t_hold + 0.1 - 1e-9], b])
    t = np.unique(t)
    sig = np.where(t <= t_hold, sigma0, np.where(t >= t_hold + 0.1, 0.0, sigma0 * (t_hold + 0.1 - t) / 0.1))
    eps = _strain_from_stress(m, t, sig)
    noise = noise_frac * sigma0 / m.C_u
    eps_obs = eps + noise * np.random.default_rng(seed).standard_normal(t.size)
    return dict(t=t, stress=sig, strain=eps_obs, strain_true=eps, noise=noise, control="stress", truth=m,
                name="Olivine creep and recovery (stress control)",
                description=(f"Broadband olivine (JF10) at {T:.0f} K, {P/1e9:.1f} GPa, d = {d*1e6:.0f} um: "
                             f"{sigma0/1e6:.1f} MPa held for {t_hold:.0f} s, then removed; strain noise "
                             f"{noise:.2e}."),
                columns=("time_s", "strain", "stress_Pa"))


def sls_relaxation(k1=60e9, k2=30e9, tau=10.0, eps0=1e-5, t_ramp=0.5, t_end=200.0, noise_frac=0.002, seed=1):
    """Stress relaxation of a standard linear solid (strain control): strain ramped to eps0 over t_ramp and held.
    tau is the relaxation time (eta = tau (k1 + k2)). Stress noise: noise_frac x k1 eps0."""
    m = StandardLinearSolid(k1, k2, tau * (k1 + k2))
    t = np.unique(np.concatenate([np.linspace(0, t_ramp, 6), t_ramp + np.logspace(-2, np.log10(t_end), 300)]))
    eps = eps0 * np.minimum(t / t_ramp, 1.0)
    sig = boltzmann_stress_spectral(m, t, eps)
    noise = noise_frac * k1 * eps0
    sig_obs = sig + noise * np.random.default_rng(seed).standard_normal(t.size)
    return dict(t=t, strain=eps, stress=sig_obs, stress_true=sig, noise=noise, control="strain", truth=m,
                name="Standard linear solid, stress relaxation (strain control)",
                description=(f"SLS with k1 = {k1/1e9:.0f} GPa, k2 = {k2/1e9:.0f} GPa, relaxation time {tau:g} s; "
                             f"strain {eps0:.0e} ramped over {t_ramp} s and held; stress noise {noise:.2e} Pa."),
                columns=("time_s", "strain", "stress_Pa"))


def olivine_forced_oscillation(T=1373.0, P=0.2e9, d=10e-6, sigma0=1.0e6, periods=(1.0, 10.0, 100.0),
                               cycles=6, noise_frac=0.003, seed=2):
    """Forced oscillation of olivine (stress control): `cycles` cycles of sigma0 sin(2 pi t/T_p) at each period in
    turn, one segment after the other (the stress is continuous; each segment starts and ends at zero stress, but
    the material keeps the memory of the earlier ones). Sampled 40 times per cycle."""
    m = OlivineJF10(T=T, P=P, d=d)
    t, sig = [0.0], [0.0]
    for Tp in periods:
        tt = np.linspace(0, cycles * Tp, cycles * 40 + 1)[1:]
        t.extend(t[-1] + tt)
        sig.extend(sigma0 * np.sin(2 * np.pi * tt / Tp))
    t, sig = np.asarray(t), np.asarray(sig)
    eps = _strain_from_stress(m, t, sig)
    noise = noise_frac * sigma0 / m.C_u
    eps_obs = eps + noise * np.random.default_rng(seed).standard_normal(t.size)
    return dict(t=t, stress=sig, strain=eps_obs, strain_true=eps, noise=noise, control="stress", truth=m,
                name="Olivine forced oscillation at 1, 10, 100 s (stress control)",
                description=(f"Broadband olivine at {T:.0f} K, {P/1e9:.1f} GPa, d = {d*1e6:.0f} um; {cycles} cycles "
                             f"of {sigma0/1e6:.1f} MPa at periods {', '.join(f'{p:g}' for p in periods)} s."),
                columns=("time_s", "strain", "stress_Pa"))


def olivine_Q_lab(T=1373.0, P=0.2e9, d=10e-6, periods=None, sig_lnQ=0.05, sig_lnG=0.01, seed=3):
    """Q^-1 and storage modulus G' of olivine at laboratory periods (default 1-1000 s, 13 points), with
    log-normal noise sig_lnQ and sig_lnG."""
    m = OlivineJF10(T=T, P=P, d=d)
    periods = np.logspace(0, 3, 13) if periods is None else np.asarray(periods, float)
    f = np.sort(1.0 / periods)
    w = 2 * np.pi * f
    rng = np.random.default_rng(seed)
    q = m.Qinv(w) * np.exp(sig_lnQ * rng.standard_normal(f.size))
    G = m.M_prime(w) * np.exp(sig_lnG * rng.standard_normal(f.size))
    return dict(f=f, Qinv=q, M_prime=G, sigma_lnQ=np.full(f.size, sig_lnQ), truth=m,
                name="Olivine Q^-1 and G' at laboratory periods",
                description=(f"Broadband olivine at {T:.0f} K, {P/1e9:.1f} GPa, d = {d*1e6:.0f} um; periods "
                             f"{periods.min():g}-{periods.max():g} s; noise {100*sig_lnQ:.0f}% in Q^-1, "
                             f"{100*sig_lnG:.0f}% in G'."),
                columns=("freq_Hz", "Qinv", "sigma_lnQ", "M_prime_Pa"))


def mantle_Q_seismic(T=1650.0, P=4.7e9, d=5e-3, f_lo=0.005, f_hi=0.05, n=9, sig_lnQ=0.1, seed=4):
    """Q^-1 and V_S in a surface-wave band at low-velocity-zone conditions (broadband olivine), with density from
    gsmq.thermometry.density. Only Q^-1 is used by a Q-only fit; V_S and rho make the moduli absolute."""
    from .thermometry import density, phase_velocity
    m = OlivineJF10(T=T, P=P, d=d)
    f = np.logspace(np.log10(f_lo), np.log10(f_hi), n)
    rho = density(T, P)
    rng = np.random.default_rng(seed)
    q = m.Qinv(2 * np.pi * f) * np.exp(sig_lnQ * rng.standard_normal(f.size))
    V = phase_velocity(m, f, rho)
    return dict(f=f, Qinv=q, V=V, rho=rho, sigma_lnQ=np.full(f.size, sig_lnQ), truth=m,
                name="Upper-mantle Q^-1 and V_S, surface-wave band",
                description=(f"Broadband olivine at {T:.0f} K, {P/1e9:.1f} GPa, d = {d*1e3:.0f} mm; "
                             f"{f_lo:g}-{f_hi:g} Hz; {100*sig_lnQ:.0f}% noise in Q^-1; rho = {rho:.0f} kg/m^3."),
                columns=("freq_Hz", "Qinv", "sigma_lnQ", "V_m_s"))


EXAMPLES = {
    "olivine_creep_recovery": olivine_creep_recovery,
    "sls_relaxation": sls_relaxation,
    "olivine_forced_oscillation": olivine_forced_oscillation,
    "olivine_Q_lab": olivine_Q_lab,
    "mantle_Q_seismic": mantle_Q_seismic,
}


_CSV_KEYS = {"time_s": "t", "strain": "strain", "stress_Pa": "stress", "freq_Hz": "f", "Qinv": "Qinv",
             "sigma_lnQ": "sigma_lnQ", "M_prime_Pa": "M_prime", "V_m_s": "V"}


def write_csv(example: dict, path) -> None:
    """Write an example to CSV in the format the GUI reads: first line the column names, then '#' comment lines
    (name, description and, for velocity data, 'rho_kg_m3 = ...'), then the data. Read it back with
    numpy.genfromtxt(path, delimiter=',', names=True, comments='#') or pandas.read_csv(path, comment='#')."""
    cols = example["columns"]
    data = np.column_stack([np.asarray(example[_CSV_KEYS[c]], float) for c in cols])
    lines = [",".join(cols), f"# {example['name']}", f"# {example['description']}"]
    if "rho" in example:
        lines.append(f"# rho_kg_m3 = {example['rho']:.6g}")
    lines += [",".join(f"{v:.10g}" for v in row) for row in data]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
