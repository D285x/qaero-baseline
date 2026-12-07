"""
Stagnation-point convective heat flux.

* Fay-Riddell (1958), equilibrium boundary layer, with the edge composition from
  equilibrium.py. The dissociation enthalpy h_D carries the D0 dependence.
* Sutton-Graves correlation as an order-of-magnitude sanity check.

Assumptions (state these in the paper): Pr = 0.71, Le = 1.4, Sutherland viscosity
for the mixture, cold non-catalytic-irrelevant wall at T_w in an equilibrium
boundary layer (fully recombined at the wall), Newtonian velocity gradient.
"""
from __future__ import annotations

import numpy as np

from . import thermo as th
from .equilibrium import equilibrium_HP


def mu_sutherland(T):
    return 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)


def fay_riddell(model: th.AirModel, H, p_e, p_inf, Rn, T_w=300.0, Pr=0.71, Le=1.4,
                wall="catalytic"):
    """
    wall = "catalytic":    equilibrium (or frozen) BL, fully catalytic wall, Fay-Riddell
                           Lewis-number correction.
    wall = "noncatalytic": frozen BL, non-catalytic wall (Goulard limit): the
                           dissociation enthalpy h_D is not returned to the wall.
    """
    T_e, Y_e = equilibrium_HP(model, H, p_e)
    rho_e = p_e / (th.r_mix(Y_e) * T_e)
    mu_e = mu_sutherland(T_e)
    Y_w = th.AIR_Y
    rho_w = p_e / (th.r_mix(Y_w) * T_w)
    mu_w = mu_sutherland(T_w)
    h_w = th.h_mix(model, Y_w, T_w, T_w)
    hD = float(np.sum(Y_e * model.hf_molar / th.M))
    due_dx = np.sqrt(2.0 * (p_e - p_inf) / rho_e) / Rn
    pref = 0.763 * Pr ** -0.6 * (rho_w * mu_w) ** 0.1 * (rho_e * mu_e) ** 0.4 * np.sqrt(due_dx)
    if wall == "catalytic":
        q = pref * (H - h_w) * (1.0 + (Le ** 0.52 - 1.0) * hD / H)
    elif wall == "noncatalytic":
        q = pref * (H - h_w - hD)
    else:
        raise ValueError(wall)
    return dict(q=q, T_e=T_e, Y_e=Y_e, rho_e=rho_e, hD=hD, h0=H, due_dx=due_dx)


def sutton_graves(rho_inf, V, Rn, k=1.7415e-4):
    return k * np.sqrt(rho_inf / Rn) * V**3
