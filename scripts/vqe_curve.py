"""
LUCJ-VQE potential curve for N2 in CAS(10e,8o) on an exact (noise-free) simulator.

Writes a summary JSON in the same format as pes_reference, with methods
"CASCI" (exact in the active space; equals CASSCF with --orbitals casscf) and
"VQE-LUCJ", so the result can go straight into run_shock.py / sensitivity.py.
Each point is appended to the CSV as soon as it finishes, and --resume skips
points already done, so a long run can be stopped and continued.

Typical runtime on a laptop CPU: 2 to 6 minutes per geometry at n_reps=2.

    python scripts/vqe_curve.py                 # full curve
    python scripts/vqe_curve.py --fast          # 4 points, n_reps=1, pipeline check
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from qaero.chem.pes_reference import SYSTEMS, spectroscopic
from qaero.quantum.active_space import build
from qaero.quantum.vqe import run_vqe

R_DEFAULT = [0.95, 1.0, 1.05, 1.08, 1.1, 1.12, 1.15, 1.2, 1.25, 1.3, 1.5, 1.8, 2.2, 2.6, 3.0]
R_INF = 6.0
COLS = ["r_A", "E_HF", "E_CCSD", "E_CASCI", "E_VQE", "E_VQE_init", "n_params", "n_iter", "seconds"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--basis", default="cc-pvdz")
    ap.add_argument("--n-reps", type=int, default=2)
    ap.add_argument("--orbitals", choices=["casscf", "rhf"], default="casscf")
    ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--r", type=float, nargs="*", default=None)
    ap.add_argument("--rinf", type=float, default=R_INF)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)

    rs = a.r or ([1.0, 1.1, 1.2, 3.0] if a.fast else R_DEFAULT)
    if a.fast:
        a.n_reps, a.maxiter = 1, 15
    rs = sorted(rs) + [a.rinf]

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stem = f"vqe_N2_cas10-8_{a.basis}_nreps{a.n_reps}" + ("_fast" if a.fast else "")
    csv = out / f"{stem}.csv"
    done = {}
    if a.resume and csv.exists():
        for row in np.atleast_2d(np.genfromtxt(csv, delimiter=",", skip_header=1)):
            done[round(row[0], 6)] = row
    elif csv.exists():
        csv.unlink()
    if not csv.exists():
        csv.write_text(",".join(COLS) + "\n")

    mo, x_prev = None, None
    for r in rs:
        if round(r, 6) in done:
            print(f"r={r:.3f} A  already done")
            continue
        t = time.time()
        asp, mo = build(r, basis=a.basis, orbitals=a.orbitals, mo_guess=mo)
        v = run_vqe(asp, n_reps=a.n_reps, maxiter=a.maxiter, x0=x_prev)
        x_prev = v["x"]
        row = [r, asp.e_hf, asp.e_ccsd, asp.e_exact, v["e_vqe"], v["e_init"], v["n_params"], v["n_iter"], time.time() - t]
        with csv.open("a") as f:
            f.write(",".join(f"{x:.10f}" if isinstance(x, float) else str(x) for x in row) + "\n")
        print(f"r={r:.3f} A  CASCI={asp.e_exact:.6f}  VQE={v['e_vqe']:.6f}  "
              f"err={1e3*(v['e_vqe']-asp.e_exact):+.2f} mHa  ({row[-1]:.0f} s)", flush=True)

    d = np.atleast_2d(np.genfromtxt(csv, delimiter=",", skip_header=1))
    d = d[np.argsort(d[:, 0])]
    inf = d[np.isclose(d[:, 0], a.rinf)][0]
    curve = d[~np.isclose(d[:, 0], a.rinf)]
    mass = SYSTEMS["N2"]["mass"]
    res = {"system": "N2", "basis": a.basis, "active_space": "CAS(10,8)", "orbitals": a.orbitals,
           "n_reps": a.n_reps,
           "CASCI": spectroscopic(curve[:, 0], curve[:, 3], inf[3], mass),
           "VQE-LUCJ": spectroscopic(curve[:, 0], curve[:, 4], inf[4], mass),
           "max_abs_vqe_error_mHa": float(1e3 * np.max(np.abs(d[:, 4] - d[:, 3]))),
           "experiment": SYSTEMS["N2"]["exp"]}
    (out / f"{stem}_summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("CASCI", "VQE-LUCJ", "max_abs_vqe_error_mHa")}, indent=2))


if __name__ == "__main__":
    main()
