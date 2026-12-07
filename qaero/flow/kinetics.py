"""
Park (1993) 5-species, 5-reaction air kinetics with two-temperature coupling.

Forward dissociation rates use Park's controlling temperature Ta = sqrt(T*Tv) and, by
default, Park's own activation temperatures. Backward rates come from the equilibrium
constant computed with the thermodynamic model (thermo.py), so a change in D0 enters
through the thermochemistry. AirModel.rate_theta_from_D0 also moves the forward-rate
exponent with D0, for comparison with the earlier behaviour.

Reference: C. Park, "Review of chemical-kinetic problems of future NASA missions,
I: Earth entries", J. Thermophys. Heat Transfer 7(3), 1993.
"""
from __future__ import annotations

import numpy as np

from . import thermo as th

CM3 = 1e-6  # cm^3/mol/s -> m^3/mol/s

# Dissociation: (molecule index, products, C per collision partner [N2,O2,NO,N,O] in cm3/mol/s, n)
DISSOCIATION = [
    (0, (3, 3), np.array([7.0e21, 7.0e21, 7.0e21, 3.0e22, 3.0e22]), -1.6),
    (1, (4, 4), np.array([2.0e21, 2.0e21, 2.0e21, 1.0e22, 1.0e22]), -1.5),
    (2, (3, 4), np.array([5.0e15, 5.0e15, 1.1e17, 1.1e17, 1.1e17]), 0.0),
]

# Exchange (Zeldovich): reactants, products, C cm3/mol/s, n, theta K
EXCHANGE = [
    ((0, 4), (2, 3), 6.4e17, -1.0, 38400.0),   # N2 + O -> NO + N
    ((2, 4), (1, 3), 8.4e12, 0.0, 19450.0),    # NO + O -> O2 + N
]


def _kc(model: th.AirModel, T, reac, prod) -> float:
    """Equilibrium constant in concentration units (mol/m3)^dnu."""
    g0 = th.g0_molar(model, T)
    dG = sum(g0[i] for i in prod) - sum(g0[i] for i in reac)
    dnu = len(prod) - len(reac)
    return np.exp(-dG / (th.R_U * T)) * (th.P_REF / (th.R_U * T)) ** dnu


def production_rates(model: th.AirModel, rho, Y, T, Tv, ta_exponent=0.5, return_diss=False):
    """
    Net mass production rates omega_s (kg/m3/s), shape (5,).

    ta_exponent: Ta = T^(1-a) * Tv^a for dissociation (Park: a = 0.5).
    """
    c = rho * np.clip(Y, 0.0, None) / th.M          # mol/m3
    Ta = T ** (1.0 - ta_exponent) * Tv ** ta_exponent
    theta_d = model.theta_d_rate
    wdot = np.zeros(5)                                 # mol/m3/s
    diss = np.zeros(3)                                 # net dissociation rate per molecule, mol/m3/s

    for k, (mol, prods, C, n) in enumerate(DISSOCIATION):
        f = model.kd_N2_factor if k == 0 else 1.0   # scales forward and backward alike
        kf_a = f * C * CM3 * Ta ** n * np.exp(-theta_d[k] / Ta)
        kf_T = f * C * CM3 * T ** n * np.exp(-theta_d[k] / T)
        Kc = _kc(model, T, (mol,), prods)
        kb = kf_T / Kc
        rate = np.sum((kf_a * c[mol] - kb * c[prods[0]] * c[prods[1]]) * c)
        wdot[mol] -= rate
        diss[mol] += rate
        for p in prods:
            wdot[p] += rate

    for reac, prods, C, n, theta in EXCHANGE:
        kf = model.kex_factor * C * CM3 * T ** n * np.exp(-theta / T)
        kb = kf / _kc(model, T, reac, prods)
        rate = kf * c[reac[0]] * c[reac[1]] - kb * c[prods[0]] * c[prods[1]]
        for r in reac:
            wdot[r] -= rate
        for p in prods:
            wdot[p] += rate

    if return_diss:
        return wdot * th.M, diss
    return wdot * th.M


# ---------------------------------------------------------------------------
# Vibrational relaxation: Millikan-White with Park high-temperature correction
# ---------------------------------------------------------------------------
def relaxation_times(model: th.AirModel, rho, Y, T, p):
    """Vibrational relaxation time per molecule (s), shape (3,)."""
    X = (Y / th.M) / np.sum(Y / th.M)
    p_atm = p / 101325.0
    Mg = th.M * 1e3                                   # g/mol
    theta_v = np.asarray(model.theta_v)
    n_tot = p / (th.K_B * T)
    tau = np.zeros(3)
    for s in th.MOLECULES:
        inv = 0.0
        for r in range(5):
            mu = Mg[s] * Mg[r] / (Mg[s] + Mg[r])
            A = 1.16e-3 * np.sqrt(mu) * theta_v[s] ** (4.0 / 3.0)
            B = 0.015 * mu ** 0.25
            tau_sr = np.exp(A * (T ** (-1.0 / 3.0) - B) - 18.42) / p_atm
            inv += X[r] / tau_sr
        tau_mw = 1.0 / inv
        sigma = 1e-21 * (50000.0 / T) ** 2            # m^2
        cbar = np.sqrt(8.0 * th.K_B * T / (np.pi * th.M[s] / th.N_A))
        tau_p = 1.0 / (n_tot * sigma * cbar)
        tau[s] = model.tau_factor * tau_mw + tau_p
    return tau


def q_tv(model: th.AirModel, rho, Y, T, Tv, p):
    """Landau-Teller translational-vibrational energy exchange, W/m3."""
    tau = relaxation_times(model, rho, Y, T, p)
    ev_T = th.ev_molar(model, T)
    ev_Tv = th.ev_molar(model, Tv)
    q = 0.0
    for s in th.MOLECULES:
        q += rho * Y[s] / th.M[s] * (ev_T[s] - ev_Tv[s]) / tau[s]
    if model.electronic:   # atomic electronic energy relaxes with the N2 time (approximation)
        for s in th.ATOMS:
            q += rho * Y[s] / th.M[s] * (ev_T[s] - ev_Tv[s]) / tau[0]
    return q
