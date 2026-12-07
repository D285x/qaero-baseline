"""
Baseline validation. Run:  python tests/validate.py

1. Conservation of mass, momentum, energy along the relaxation zone.
2. Relaxed end state equals the model's own equilibrium (kinetics/thermo consistency).
3. Equilibrium shock state vs Cantera with NASA-9 thermodynamics (independent thermo).
4. Fay-Riddell (catalytic) vs Sutton-Graves correlation.
5. Stored PES summaries vs experimental spectroscopic constants.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cantera as ct
import numpy as np
from scipy.optimize import brentq

from qaero.flow import AirModel, Freestream, ShockRelaxation, equilibrium_HP, fay_riddell, sutton_graves
from qaero.flow import thermo as th

CASES = [  # (u m/s, T K, p Pa)  roughly 60 km altitude and a slower 50 km case
    (7000.0, 247.0, 21.96),
    (5000.0, 270.65, 79.78),
]


def cantera_eq_shock(fs):
    full = ct.Solution("airNASA9.yaml")
    g = ct.Solution(thermo="ideal-gas", species=[full.species(n) for n in th.SPECIES])
    g.TPY = fs.T, fs.p, dict(zip(th.SPECIES, fs.Y))
    rho1, h1 = g.density, g.enthalpy_mass
    m, P, H = rho1 * fs.u, fs.p + rho1 * fs.u**2, h1 + 0.5 * fs.u**2

    def res(u2):
        g.HP = H - 0.5 * u2**2, P - m * u2
        g.equilibrate("HP")
        return g.density - m / u2

    u2 = brentq(res, 0.02 * fs.u, 0.5 * fs.u)
    res(u2)
    return g.T, g.P, g["N2", "O2", "NO", "N", "O"].Y


def main():
    ok = True
    model = AirModel()
    print("=" * 72)
    for u, T, p in CASES:
        fs = Freestream(u=u, T=T, p=p)
        s = ShockRelaxation(model, fs)
        r = s.solve(x_end=1.0)
        mass = np.ptp(r.rho * r.u) / s.m
        mom = np.ptp(r.p + r.rho * r.u**2) / s.P
        H = np.array([th.h_mix(model, r.Y[:, i], r.T[i], r.Tv[i]) for i in range(r.x.size)]) + 0.5 * r.u**2
        en = np.ptp(H) / s.H
        print(f"Case u={u:.0f} m/s, T={T} K, p={p} Pa")
        print(f"  conservation residuals: mass {mass:.1e}, momentum {mom:.1e}, energy {en:.1e}")
        ok &= max(mass, mom, en) < 1e-8

        T_own, Y_own = equilibrium_HP(model, s.H - 0.5 * r.u[-1] ** 2, r.p[-1])
        dT_own = abs(T_own - r.T[-1])
        print(f"  relaxed T = {r.T[-1]:.1f} K, own equilibrium T = {T_own:.1f} K  (diff {dT_own:.2e} K)")
        ok &= dT_own < 1.0

        T_ct, p_ct, Y_ct = cantera_eq_shock(fs)
        print(f"  Cantera NASA-9 eq shock: T = {T_ct:.1f} K ({(r.T[-1]/T_ct-1)*100:+.2f} %), "
              f"p = {p_ct:.0f} Pa ({(r.p[-1]/p_ct-1)*100:+.2f} %)")
        print("  Y (this code) ", np.round(r.Y[:, -1], 4))
        print("  Y (Cantera)   ", np.round(Y_ct, 4))
        ok &= abs(r.T[-1] / T_ct - 1) < 0.02

        p_e = r.p[-1] + 0.5 * r.rho[-1] * r.u[-1] ** 2
        q = fay_riddell(model, s.H, p_e, fs.p, 1.0)["q"]
        q_sg = sutton_graves(fs.rho, fs.u, 1.0)
        print(f"  q Fay-Riddell = {q/1e4:.1f} W/cm2, Sutton-Graves = {q_sg/1e4:.1f} W/cm2 "
              f"({(q/q_sg-1)*100:+.1f} %)")
        ok &= abs(q / q_sg - 1) < 0.25
        print("-" * 72)

    print("PES summaries vs experiment")
    for f in sorted((ROOT / "results").glob("pes_*_summary.json")):
        d = json.loads(f.read_text())
        e = d["experiment"]
        for meth in ("CASSCF", "NEVPT2", "CCSD(T)"):
            if meth in d:
                v = d[meth]
                print(f"  {d['system']} {d['basis']:8s} {meth:8s} "
                      f"dre={v['re']-e['re']:+.4f} A  dwe={v['we']-e['we']:+7.1f} cm-1  "
                      f"dD0={v['D0']-e['D0']:+.3f} eV")
    print("=" * 72)
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
