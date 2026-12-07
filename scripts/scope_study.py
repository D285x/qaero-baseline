"""
Scope checks for the D0 tolerance of the paper.

1. Flight speed: the local sensitivity of the flow quantities to D0(N2), and the D0 error
   that moves each by 1 %, at several entry speeds for the same 60 km freestream.
2. Rate uncertainty: the change in the same quantities when the Park N2 dissociation rate
   is multiplied by 0.5 and 2 (a typical uncertainty band), expressed as the D0 error
   that would cause the same change.

    python scripts/scope_study.py
Output: results/scope_study.json and results/scope_study_speed.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from qaero.flow import AirModel, Freestream
from run_shock import run_case

KEYS = ("T_eq", "Tv_peak", "L_relax_m", "q_FR_catalytic_Wm2", "q_FR_noncatalytic_Wm2")
FREESTREAM = dict(T=247.0, p=21.96)   # 60 km, as in the paper
RN = 1.0
H = 0.0434                            # eV step for the central difference (1 kcal/mol)


def summary(model, u):
    _, s = run_case(model, Freestream(u=u, **FREESTREAM), RN, x_end=0.5)
    return np.array([s[k] for k in KEYS])


def main():
    base = AirModel()
    out = {"freestream": FREESTREAM, "Rn_m": RN, "keys": list(KEYS), "speed": [], "rates": {}}

    rows = []
    for u in (5000.0, 6000.0, 7000.0, 8000.0, 9000.0):
        s0 = summary(base, u)
        sp = summary(base.with_D0(D0_N2_eV=base.D0_N2_eV + H), u)
        sm = summary(base.with_D0(D0_N2_eV=base.D0_N2_eV - H), u)
        pct_per_eV = (sp - sm) / (2 * H) / s0 * 100
        tol = np.where(np.abs(pct_per_eV) > 1e-9, 1.0 / np.abs(pct_per_eV), np.inf)  # eV for 1 %
        rec = {"u": u, "values": dict(zip(KEYS, s0.tolist())),
               "pct_per_eV": dict(zip(KEYS, pct_per_eV.tolist())),
               "D0_tol_eV_for_1pct": dict(zip(KEYS, tol.tolist()))}
        out["speed"].append(rec)
        rows.append([u, *pct_per_eV, *tol])
        print(f"u={u/1e3:.0f} km/s  tolerance for 1% (eV): " +
              "  ".join(f"{k}={t:.3f}" for k, t in zip(KEYS, tol)), flush=True)

    u = 7000.0
    s0 = summary(base, u)
    sens = next(r for r in out["speed"] if r["u"] == u)["pct_per_eV"]
    for f in (0.5, 2.0):
        s = summary(AirModel(kd_N2_factor=f), u)
        pct = (s - s0) / s0 * 100
        equiv = {k: float(pct[j] / sens[k]) if abs(sens[k]) > 1e-9 else None for j, k in enumerate(KEYS)}
        out["rates"][f"kd_N2_x{f:g}"] = {"pct_change": dict(zip(KEYS, pct.tolist())),
                                         "equivalent_D0_error_eV": equiv}
        print(f"k_d(N2) x{f:g}: " + "  ".join(f"{k}={p:+.2f}% (~{equiv[k]:+.3f} eV)"
                                             for p, k in zip(pct, KEYS) if equiv[k] is not None), flush=True)

    res = Path("results"); res.mkdir(exist_ok=True)
    (res / "scope_study.json").write_text(json.dumps(out, indent=2))
    hdr = "u_mps," + ",".join(f"pct_per_eV_{k}" for k in KEYS) + "," + ",".join(f"tol_eV_{k}" for k in KEYS)
    np.savetxt(res / "scope_study_speed.csv", np.array(rows), delimiter=",", header=hdr, comments="")


if __name__ == "__main__":
    main()
