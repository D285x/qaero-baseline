"""
Chemical equilibrium of 5-species air with the same thermodynamic model as the
kinetics (thermo.py). Used for the Fay-Riddell edge state and as an internal
consistency check on the relaxation solver.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, fsolve

from . import thermo as th


def equilibrium_TP(model: th.AirModel, T, p, Y_elem_source=th.AIR_Y):
    """Equilibrium mass fractions at (T, p) for the element ratio of Y_elem_source."""
    n_el = (Y_elem_source / th.M) @ th.ELEM          # mol element per kg
    b = n_el / n_el.sum()                             # element mole ratio
    g0 = th.g0_molar(model, T) / (th.R_U * T)
    lnp = np.log(p / th.P_REF)

    def lnX(lam):
        return th.ELEM @ lam - g0 - lnp

    def resid(lam):
        X = np.exp(np.clip(lnX(lam), -700, 50))
        el = X @ th.ELEM
        return [X.sum() - 1.0, el[0] / el.sum() - b[0]]

    # Initial guess: undissociated molecules set the element potentials
    lam0 = np.array([0.5 * (g0[0] + lnp + np.log(0.79)), 0.5 * (g0[1] + lnp + np.log(0.21))])
    best = None
    for guess in (lam0, np.array([g0[3] + lnp - 1, g0[4] + lnp - 1])):
        sol, info, ier, _ = fsolve(resid, guess, full_output=True, xtol=1e-13)
        if ier == 1:
            best = sol
            break
        best = sol
    X = np.exp(lnX(best))
    X /= X.sum()
    Y = X * th.M / np.sum(X * th.M)
    return Y


def equilibrium_HP(model: th.AirModel, h, p, Y_elem_source=th.AIR_Y, T_bounds=(200.0, 30000.0)):
    """Equilibrium state (T, Y) at fixed mass-specific enthalpy h and pressure p."""
    def f(T):
        Y = equilibrium_TP(model, T, p, Y_elem_source)
        return th.h_mix(model, Y, T, T) - h

    T = brentq(f, *T_bounds, xtol=1e-6)
    return T, equilibrium_TP(model, T, p, Y_elem_source)
