"""
Checks added after the pre-submission review of paper 1 (docs/paper_jsr/main.tex).

1. Thermochemistry versus rate exponent: relaxation-length change at D0(N2)=10.59 eV with
   (a) thermochemistry only, (b) N2 rate exponent only, (c) both, (d) N2 and NO exponents.
2. Equilibrium post-shock temperature against Cantera (five species, and with ions) at 5-9 km/s,
   and the D0 tolerance for 1 % with and without electronic excitation.
3. Flow-model shifts for each D0 referred to the experimental and to the exact same-basis D0.

    python scripts/review_checks.py          (needs: cantera)
Output: results/review_checks.json
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import cantera as ct
from scipy.optimize import brentq
import qaero.flow.thermo as th
from qaero.flow import AirModel, Freestream
from run_shock import run_case

FS = dict(T=247.0, p=21.96)
K = ("T_eq", "Tv_peak", "L_relax_m", "q_FR_catalytic_Wm2", "q_FR_noncatalytic_Wm2")
H = 0.0434

def run(m, u=7000.0):
    return run_case(m, Freestream(u=u, **FS), 1.0, 0.5)[1]

def pct(s, b):
    return {k: 100.0 * (s[k] / b[k] - 1.0) for k in K}

def ct_shock(u1, species):
    g = ct.Solution('airNASA9.yaml')
    sp = [s for s in g.species() if s.name in species]
    g = ct.Solution(thermo='ideal-gas', species=sp)
    g.TPY = FS['T'], FS['p'], {'N2': 0.767, 'O2': 0.233}
    rho1, h1, p1 = g.density, g.enthalpy_mass, FS['p']
    def res(rho2):
        P2 = p1 + rho1 * u1**2 - rho1**2 * u1**2 / rho2
        g.HP = h1 + 0.5 * u1**2 - 0.5 * (rho1 * u1 / rho2)**2, P2
        g.equilibrate('HP')
        return g.density - rho2
    res(brentq(res, rho1 * 5, rho1 * 30, xtol=1e-12))
    return g.T

out = {}
# 1
b = run(AirModel()); D = 10.59; m = AirModel().with_D0(D0_N2_eV=D)
dN = (D - AirModel().D0_N2_eV) * th.EV_TO_J_PER_MOL / th.R_U
dNO = (m.D0_NO_eV - AirModel().D0_NO_eV) * th.EV_TO_J_PER_MOL / th.R_U
orig = th.THETA_D_PARK.copy()
c = {"thermo_only": pct(run(m), b)}
th.THETA_D_PARK[:] = orig + [dN, 0, 0]
c["rate_N2_only"] = pct(run(AirModel()), b); c["both_N2"] = pct(run(m), b)
th.THETA_D_PARK[:] = orig + [dN, 0, dNO]; c["both_N2_NO"] = pct(run(m), b)
th.THETA_D_PARK[:] = orig
c["flag_rate_theta_from_D0"] = pct(run(AirModel(rate_theta_from_D0=True).with_D0(D0_N2_eV=D)), b)
out["coupling_D0_10.59"] = c
# 2
five = ['N2', 'O2', 'NO', 'N', 'O']; ions = five + ['N+', 'O+', 'NO+', 'e-', 'N2+', 'O2+']
sp = {}
for u in (5000., 7000., 8000., 9000.):
    t5, ti = ct_shock(u, five), ct_shock(u, ions); r = {"CT5": t5, "CT_ions": ti}
    for el in (False, True):
        mm = AirModel(electronic=el); s0 = run(mm, u)
        sp_, sm_ = run(mm.with_D0(D0_N2_eV=mm.D0_N2_eV + H), u), run(mm.with_D0(D0_N2_eV=mm.D0_N2_eV - H), u)
        tol = lambda k: 1.0 / abs((sp_[k] - sm_[k]) / (2 * H) / s0[k] * 100)
        r[f"electronic_{el}"] = {"T_eq": s0["T_eq"], "dT_vs_CT5_pct": 100 * (s0["T_eq"] / t5 - 1),
                                 "tol_Teq_eV": tol("T_eq"), "tol_qnc_eV": tol("q_FR_noncatalytic_Wm2")}
    sp[str(int(u))] = r
out["speed_check"] = sp
# 3
base, ex = run(AirModel().with_D0(D0_N2_eV=9.7537)), run(AirModel().with_D0(D0_N2_eV=8.64))
rows = {"SCI": 8.63, "SCI_singlet": 9.05, "NEVPT2_DZ": 8.72, "NEVPT2_TZ": 9.39, "SQD_kingston": 10.59, "SQD_kingston_2nd": 10.45,
        "SQD_fez": 10.12, "SQD_marrakesh": 10.07, "SQD_kingston_corr": 11.26, "SQD_fez_corr": 10.79, "SQD_marrakesh_corr": 10.74}
out["shifts"] = {n: {"D0": d, "vs_experiment": pct(run(AirModel().with_D0(D0_N2_eV=d)), base),
                     "vs_exact_same_basis": pct(run(AirModel().with_D0(D0_N2_eV=d)), ex)} for n, d in rows.items()}
Path("results").mkdir(exist_ok=True)
Path("results/review_checks.json").write_text(json.dumps(out, indent=1))
print("done")
