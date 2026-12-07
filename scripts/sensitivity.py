"""
Sensitivity of post-shock and stagnation-point quantities to an error in D0.

This is the core experiment of the paper: sweep delta-D0 (the error a quantum
chemistry method would make) and record how the flow predictions move.
Optionally marks the actual D0 errors of computed PES summaries on the plot.

Example:
    python scripts/sensitivity.py --species N2 \
        --mark results/pes_N2_cc-pvdz_summary.json results/pes_N2_cc-pvtz_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from qaero.flow import AirModel, Freestream
from run_shock import run_case

CHEM_ACC_EV = 0.0434   # 1 kcal/mol
KEYS = ("T_eq", "Tv_peak", "L_relax_m", "q_FR_catalytic_Wm2", "q_FR_noncatalytic_Wm2")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", choices=["N2", "O2"], default="N2")
    ap.add_argument("--u", type=float, default=7000.0)
    ap.add_argument("--T", type=float, default=247.0)
    ap.add_argument("--p", type=float, default=21.96)
    ap.add_argument("--Rn", type=float, default=1.0)
    ap.add_argument("--dmax", type=float, default=1.2, help="max |delta D0|, eV")
    ap.add_argument("--n", type=int, default=13)
    ap.add_argument("--mark", nargs="*", default=[], help="PES summary JSONs to mark")
    ap.add_argument("--method", default="NEVPT2")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)

    base = AirModel()
    D0_ref = base.D0_N2_eV if a.species == "N2" else base.D0_O2_eV
    deltas = np.unique(np.concatenate([np.linspace(-a.dmax, a.dmax, a.n), [-CHEM_ACC_EV, 0.0, CHEM_ACC_EV]]))
    fs = Freestream(u=a.u, T=a.T, p=a.p)

    rows = []
    for d in deltas:
        m = base.with_D0(**{f"D0_{a.species}_eV": D0_ref + d})
        _, s = run_case(m, fs, a.Rn, x_end=0.5)
        rows.append([d] + [s[k] for k in KEYS])
        print(f"dD0={d:+.3f} eV  " + "  ".join(f"{k}={s[k]:.4g}" for k in KEYS))
    rows = np.array(rows)
    i0 = int(np.argmin(np.abs(rows[:, 0])))
    ref = rows[i0, 1:]

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stem = f"sensitivity_{a.species}_u{a.u:.0f}"
    np.savetxt(out / f"{stem}.csv", rows, delimiter=",", comments="",
               header="dD0_eV," + ",".join(KEYS))

    # local sensitivities at dD0 = 0 (central difference over chemical accuracy)
    ip = int(np.argmin(np.abs(rows[:, 0] - CHEM_ACC_EV)))
    im = int(np.argmin(np.abs(rows[:, 0] + CHEM_ACC_EV)))
    sens = {k: float((rows[ip, j + 1] - rows[im, j + 1]) / (rows[ip, 0] - rows[im, 0]) / ref[j] * 100)
            for j, k in enumerate(KEYS)}
    (out / f"{stem}_local_percent_per_eV.json").write_text(json.dumps(sens, indent=2))
    print("local sensitivity (% per eV):", json.dumps(sens, indent=2))

    marks = []
    for path in a.mark:
        d = json.loads(Path(path).read_text())
        if d["system"] == a.species:
            marks.append((f"{a.method}/{d['basis']}", d[a.method]["D0"] - D0_ref))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["T$_{eq}$", "T$_v$ peak", "relaxation length", "q (catalytic)", "q (non-catalytic)"]
    fig, axs = plt.subplots(1, len(KEYS), figsize=(16, 3.4), sharex=True)
    for j, ax in enumerate(axs):
        ax.plot(rows[:, 0], (rows[:, j + 1] / ref[j] - 1) * 100, "o-", ms=3)
        ax.axvspan(-CHEM_ACC_EV, CHEM_ACC_EV, color="tab:green", alpha=0.2, label="chem. accuracy")
        for lab, dx in marks:
            ax.axvline(dx, ls="--", c="tab:red", lw=1)
            ax.text(dx, ax.get_ylim()[1], lab, rotation=90, va="top", ha="right", fontsize=7)
        ax.set_title(labels[j]); ax.set_xlabel(f"ΔD$_0$({a.species}) (eV)")
        ax.axhline(0, c="k", lw=0.5)
    axs[0].set_ylabel("change (%)"); axs[0].legend(fontsize=7)
    fig.suptitle(f"Sensitivity to D0({a.species}), u = {a.u:.0f} m/s, p = {a.p:g} Pa, Rn = {a.Rn:g} m")
    fig.tight_layout(); fig.savefig(out / f"{stem}.png", dpi=150)


if __name__ == "__main__":
    main()
