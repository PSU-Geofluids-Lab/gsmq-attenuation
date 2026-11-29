"""
gsmq.observation: from the bulk and shear moduli (K*(w), mu*(w)) to seismic observables, EXACTLY.

    P-wave modulus   M_P* = K* + (4/3) mu*
    phase velocity   V = 1 / Re sqrt(rho / M*)                (no low-loss expansion)
    attenuation      Q_P^-1 = Im M_P*/Re M_P*,  Q_S^-1 = Im mu*/Re mu*,  Q_K^-1 = Im K*/Re K*
    partition        Q_P^-1 = L_K Q_K^-1 + L_S Q_S^-1  EXACTLY with the real-part weights
                     L_K = Re K*/Re M_P*,  L_S = (4/3) Re mu*/Re M_P*  (L_K + L_S = 1).
                     Writing L_S with phase velocities, (4/3)(V_S/V_P)^2, changes L_S by a relative O(Q^-2)
                     (~(3/4)(Q_S^-2 - Q_P^-2)); the error in Q_P^-1 is third order,
                     (3/4) L_S (Q_P^-2 - Q_S^-2)(Q_K^-1 - Q_S^-1). `partition_velocity_form_error` quantifies it.
    ratio form       dividing the partition by Q_S^-1 gives the bulk-to-shear loss ratio from the observed
                     Q_S/Q_P alone:  r = Q_K^-1/Q_S^-1 = (Q_S/Q_P - L_S)/L_K  (`bulk_shear_ratio`), and back
                     Q_S/Q_P = L_K r + L_S (`qs_over_qp_from_ratio`). With L_S = (4/3)(V_S/V_P)^2 from a velocity
                     model (field data) the same O(Q^-2) caveat applies. r > 1: bulk loss exceeds shear loss;
                     Q_S/Q_P < L_S (r < 0) is impossible for intrinsic loss (flags scattering, anisotropy or
                     inconsistent Q_P and Q_S models); Q_S = Q_P gives r = 1 for any V_P/V_S.
                     Used by Paper 2 (repro/paper2/geothermal_partition.py, gsmq.fielddata).
"""
from __future__ import annotations
import numpy as np

__all__ = ["observables", "partition_weights", "partition_velocity_form_error", "shear_weight_from_vpvs",
           "bulk_shear_ratio", "qs_over_qp_from_ratio"]


def _q(M):
    return np.imag(M) / np.real(M)


def observables(K, mu, rho):
    """K, mu: complex moduli (arrays over frequency); rho density. Returns dict of V_P, V_S, Vp/Vs,
    Q_P^-1, Q_S^-1, Q_K^-1, L_K, L_S."""
    K = np.asarray(K, complex); mu = np.asarray(mu, complex)
    MP = K + 4.0 / 3.0 * mu
    VP = 1.0 / np.real(np.sqrt(rho / MP)); VS = 1.0 / np.real(np.sqrt(rho / mu))
    LK, LS = partition_weights(K, mu)
    return dict(V_P=VP, V_S=VS, VpVs=VP / VS, Qinv_P=_q(MP), Qinv_S=_q(mu), Qinv_K=_q(K), L_K=LK, L_S=LS)


def partition_weights(K, mu):
    """Exact Q_P partition weights from REAL parts: L_K = K'/M_P', L_S = (4/3)G'/M_P' (L_K + L_S = 1)."""
    K = np.asarray(K, complex); mu = np.asarray(mu, complex)
    MPr = np.real(K) + 4.0 / 3.0 * np.real(mu)
    return np.real(K) / MPr, 4.0 / 3.0 * np.real(mu) / MPr


def partition_velocity_form_error(K, mu, rho):
    """Absolute error in Q_P^-1 when L_S is written as (4/3)(V_S/V_P)^2 with phase velocities."""
    o = observables(K, mu, rho)
    LSv = 4.0 / 3.0 * (o["V_S"] / o["V_P"]) ** 2
    approx = (1 - LSv) * o["Qinv_K"] + LSv * o["Qinv_S"]
    return approx - o["Qinv_P"]


def shear_weight_from_vpvs(vpvs):
    """Shear weight of the Q_P partition from a velocity ratio, L_S = (4/3)/(V_P/V_S)^2 (L_K = 1 - L_S)."""
    return 4.0 / 3.0 / np.asarray(vpvs, float) ** 2


def bulk_shear_ratio(qs_over_qp, vpvs):
    """Bulk-to-shear loss ratio r = Q_K^-1/Q_S^-1 = (Q_S/Q_P - L_S)/L_K from the observed Q_S/Q_P and V_P/V_S
    (ratio form of the exact partition, module docstring). Broadcasts over arrays."""
    ls = shear_weight_from_vpvs(vpvs)
    return (np.asarray(qs_over_qp, float) - ls) / (1.0 - ls)


def qs_over_qp_from_ratio(r, vpvs):
    """Inverse of `bulk_shear_ratio`: the Q_S/Q_P = L_K r + L_S implied by a bulk-to-shear loss ratio r."""
    ls = shear_weight_from_vpvs(vpvs)
    return (1 - ls) * np.asarray(r, float) + ls
