"""
Robustness of the D0(N2) tolerance to the flow-model assumptions listed as limitations
in paper 1.

For each variant the local sensitivity of the flow quantities to D0(N2) is computed by a
central difference of +/- 0.0434 eV (1 kcal/mol), and the D0 error that moves each quantity
by 1 % (the tolerance) is reported next to the baseline value. Variants:

  thermo     anharmonic vibration, electronic excitation, both together
  coupling   preferential vibration-dissociation coupling (alpha * D0 removed per dissociation)
  rates      N2 dissociation, Zeldovich exchange and Millikan-White relaxation times x0.5 and x2
  transport  Prandtl number and Lewis number +/- 20 % in Fay-Riddell
  condition  50 and 70 km at 7 km/s; 4 km/s at 60 km (incomplete N2 dissociation)
  radiation  Tauber-Sutton radiative heating estimate next to the convective heating

    python scripts/robustness_study.py
Output: results/robustness_study.json, results/robustness_study.csv
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from qaero.flow import AirModel, Freestream, ShockRelaxation, fay_riddell, sutton_graves

KEYS = ("T_eq", "Tv_peak", "L_relax_m", "q_FR_catalytic_Wm2", "q_FR_noncatalytic_Wm2")
H = 0.0434                                    # eV, central-difference step
RN = 1.0                                      # m
# US Standard Atmosphere 1976
ATM = {50: (270.65, 79.779), 60: (247.02, 21.96), 70: (219.585, 5.2209)}


def run(model, u, alt=60, Pr=0.71, Le=1.4):
    T, p = ATM[alt]
    fs = Freestream(u=u, T=T, p=p)
    s = ShockRelaxation(model, fs)
    r = s.solve(x_end=0.5)
    p_e = r.p[-1] + 0.5 * r.rho[-1] * r.u[-1] ** 2
    qc = fay_riddell(model, s.H, p_e, fs.p, RN, Pr=Pr, Le=Le, wall="catalytic")
    qn = fay_riddell(model, s.H, p_e, fs.p, RN, Pr=Pr, Le=Le, wall="noncatalytic")
    return np.array([r.T[-1], r.Tv.max(), r.relaxation_length(), qc["q"], qn["q"]]), fs, r


def sensitivity(model, **kw):
    s0, fs, r = run(model, **kw)
    sp, *_ = run(model.with_D0(D0_N2_eV=model.D0_N2_eV + H), **kw)
    sm, *_ = run(model.with_D0(D0_N2_eV=model.D0_N2_eV - H), **kw)
    pct = (sp - sm) / (2 * H) / s0 * 100
    tol = np.where(np.abs(pct) > 1e-9, 1.0 / np.abs(pct), np.inf)
    YN = float(r.Y[3, -1])
    return dict(values=dict(zip(KEYS, s0.tolist())), pct_per_eV=dict(zip(KEYS, pct.tolist())),
                tol_eV_1pct=dict(zip(KEYS, tol.tolist())), Y_N_eq=YN,
                rho_inf=fs.rho, u=fs.u)


# Tauber and Sutton (1991), Earth: q_r [W/cm2] = C Rn^a rho^b f(V)
TS_F = {9.0: 1.5, 9.25: 4.3, 9.5: 9.7, 9.75: 19.5, 10.0: 35.0}


def tauber_sutton(rho, V, Rn=RN):
    Vk = V / 1e3
    if Vk < min(TS_F):
        return 0.0, "below correlation range (f(V)=0 for V < 9 km/s)"
    f = np.interp(Vk, sorted(TS_F), [TS_F[k] for k in sorted(TS_F)])
    a = min(1.072e6 * V ** -1.88 * rho ** -0.325, 1.0)
    return 4.736e4 * Rn ** a * rho ** 1.22 * f * 1e4, "in range"   # W/m2


def main():
    base = AirModel()
    variants = {
        "baseline": (base, {}),
        "anharmonic vibration": (replace(base, vib_model="anharmonic"), {}),
        "electronic excitation": (replace(base, electronic=True), {}),
        "anharmonic + electronic": (replace(base, vib_model="anharmonic", electronic=True), {}),
        "preferential V-D coupling (alpha=0.3)": (replace(base, vd_coupling="preferential"), {}),
        "k_d(N2) x0.5": (replace(base, kd_N2_factor=0.5), {}),
        "k_d(N2) x2": (replace(base, kd_N2_factor=2.0), {}),
        "Zeldovich exchange x0.5": (replace(base, kex_factor=0.5), {}),
        "Zeldovich exchange x2": (replace(base, kex_factor=2.0), {}),
        "Millikan-White tau x0.5": (replace(base, tau_factor=0.5), {}),
        "Millikan-White tau x2": (replace(base, tau_factor=2.0), {}),
        "Pr -20 %": (base, {"Pr": 0.71 * 0.8}),
        "Pr +20 %": (base, {"Pr": 0.71 * 1.2}),
        "Le -20 %": (base, {"Le": 1.4 * 0.8}),
        "Le +20 %": (base, {"Le": 1.4 * 1.2}),
        "50 km, 7 km/s": (base, {"alt": 50}),
        "70 km, 7 km/s": (base, {"alt": 70}),
        "60 km, 4 km/s": (base, {"u": 4000.0}),
    }
    out = {"step_eV": H, "Rn_m": RN, "keys": list(KEYS), "variants": {}}
    rows = []
    for name, (m, kw) in variants.items():
        kw = {"u": 7000.0, **kw}
        rec = sensitivity(m, **kw)
        out["variants"][name] = rec
        t = rec["tol_eV_1pct"]
        rows.append([name, *[rec["values"][k] for k in KEYS], *[rec["pct_per_eV"][k] for k in KEYS],
                     *[t[k] for k in KEYS], rec["Y_N_eq"]])
        print(f"{name:40s} tol(eV, 1%): T_eq={t['T_eq']:.3f} q_nc={t['q_FR_noncatalytic_Wm2']:.3f} "
              f"L={t['L_relax_m']:.3f} q_cat={t['q_FR_catalytic_Wm2']:.2f}  Y_N={rec['Y_N_eq']:.3f}", flush=True)

    rad = {}
    for alt in (50, 60, 70):
        T, p = ATM[alt]
        for u in (5000.0, 7000.0, 9000.0):
            fs = Freestream(u=u, T=T, p=p)
            qr, note = tauber_sutton(fs.rho, u)
            qconv = sutton_graves(fs.rho, u, RN)
            rad[f"{alt} km, {u/1e3:.0f} km/s"] = dict(q_rad_Wm2=qr, q_conv_SG_Wm2=float(qconv),
                                                     ratio=qr / float(qconv), note=note)
            print(f"radiation {alt} km {u/1e3:.0f} km/s: q_rad/q_conv = {qr/qconv:.4f} ({note})")
    out["radiation_tauber_sutton"] = rad

    res = Path(__file__).resolve().parents[1] / "results"; res.mkdir(exist_ok=True)
    (res / "robustness_study.json").write_text(json.dumps(out, indent=2))
    hdr = ["variant"] + [f"val_{k}" for k in KEYS] + [f"pct_per_eV_{k}" for k in KEYS] + \
          [f"tol_eV_{k}" for k in KEYS] + ["Y_N_eq"]
    with open(res / "robustness_study.csv", "w") as f:
        f.write(",".join(hdr) + "\n")
        for r in rows:
            f.write(",".join([f'"{r[0]}"'] + [f"{x:.6g}" for x in r[1:]]) + "\n")


if __name__ == "__main__":
    main()
