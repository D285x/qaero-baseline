"""
Run one post-shock relaxation case and the stagnation heat flux.

Example:
    python scripts/run_shock.py --u 7000 --T 247 --p 21.96 --Rn 1.0
    python scripts/run_shock.py --pes-summary results/pes_N2_cc-pvtz_summary.json --method NEVPT2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from qaero.flow import AirModel, Freestream, ShockRelaxation, fay_riddell, sutton_graves
from qaero.flow.thermo import SPECIES


def model_from_args(a) -> AirModel:
    m = AirModel()
    for path in a.pes_summary or []:
        d = json.loads(Path(path).read_text())
        v = d[a.method]
        if d["system"] == "N2":
            m = m.with_D0(D0_N2_eV=v["D0"])
            if a.use_omega:
                m = m.with_omega(omega_N2_cm1=v["we"])
        elif d["system"] == "O2":
            m = m.with_D0(D0_O2_eV=v["D0"])
            if a.use_omega:
                m = m.with_omega(omega_O2_cm1=v["we"])
    if a.D0_N2 is not None:
        m = m.with_D0(D0_N2_eV=a.D0_N2)
    if a.D0_O2 is not None:
        m = m.with_D0(D0_O2_eV=a.D0_O2)
    return m


def run_case(model, fs, Rn, x_end):
    s = ShockRelaxation(model, fs)
    r = s.solve(x_end=x_end)
    p_e = r.p[-1] + 0.5 * r.rho[-1] * r.u[-1] ** 2
    fr_c = fay_riddell(model, s.H, p_e, fs.p, Rn, wall="catalytic")
    fr_n = fay_riddell(model, s.H, p_e, fs.p, Rn, wall="noncatalytic")
    summary = dict(
        D0_N2_eV=model.D0_N2_eV, D0_O2_eV=model.D0_O2_eV,
        T_frozen=float(r.T[0]), T_eq=float(r.T[-1]), Tv_peak=float(r.Tv.max()),
        L_relax_m=r.relaxation_length(), p_eq=float(r.p[-1]),
        Y_eq={k: float(v) for k, v in zip(SPECIES, r.Y[:, -1])},
        T_edge=float(fr_c["T_e"]), hD_over_h0=float(fr_c["hD"] / fr_c["h0"]),
        q_FR_catalytic_Wm2=float(fr_c["q"]), q_FR_noncatalytic_Wm2=float(fr_n["q"]),
        q_SuttonGraves_Wm2=float(sutton_graves(fs.rho, fs.u, Rn)),
    )
    return r, summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--u", type=float, default=7000.0)
    ap.add_argument("--T", type=float, default=247.0)
    ap.add_argument("--p", type=float, default=21.96)
    ap.add_argument("--Rn", type=float, default=1.0, help="nose radius, m")
    ap.add_argument("--x-end", type=float, default=0.5)
    ap.add_argument("--D0-N2", type=float, default=None, help="override, eV")
    ap.add_argument("--D0-O2", type=float, default=None, help="override, eV")
    ap.add_argument("--pes-summary", nargs="*", help="summary JSON(s) from pes_reference")
    ap.add_argument("--method", default="NEVPT2")
    ap.add_argument("--use-omega", action="store_true", help="also take theta_v from the PES")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="baseline")
    a = ap.parse_args(argv)

    model = model_from_args(a)
    fs = Freestream(u=a.u, T=a.T, p=a.p)
    r, summ = run_case(model, fs, a.Rn, a.x_end)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / f"shock_{a.tag}.csv")
    (out / f"shock_{a.tag}_summary.json").write_text(json.dumps(summ, indent=2))
    for k, v in summ.items():
        print(f"{k:24s} {v}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
    x = np.maximum(r.x, 1e-9)
    a1.semilogx(x, r.T, label="T"); a1.semilogx(x, r.Tv, label="T$_v$")
    a1.set_ylabel("Temperature (K)"); a1.legend()
    for i, s in enumerate(SPECIES):
        a2.semilogx(x, r.Y[i], label=s)
    a2.set_ylabel("Mass fraction"); a2.set_xlabel("Distance behind shock (m)"); a2.legend(ncol=5, fontsize=8)
    fig.suptitle(f"u={a.u:.0f} m/s, T={a.T:.0f} K, p={a.p:.2f} Pa")
    fig.tight_layout(); fig.savefig(out / f"shock_{a.tag}.png", dpi=150)


if __name__ == "__main__":
    main()
