"""
Near-exact reference energies in the frozen-core cc-pVDZ (10e,26o) space with DMRG (block2).

Reads the saved active-space Hamiltonians (results/sqd_N2_fc_cc-pvdz/hams/r_*.npz), so the
reference uses exactly the integrals the SQD runs used. For each geometry the energy is
computed at several bond dimensions M and extrapolated linearly in the discarded weight to
zero, which is the standard DMRG error estimate.

Also computes the separated-atom limit 2 x E_FCI(N, 4S) in the same basis with the 1s
orbital frozen, as an independent dissociation reference.

    python scripts/dmrg_reference.py                 # all geometries
    python scripts/dmrg_reference.py --r 1.12 4.0    # selected geometries
    python scripts/dmrg_reference.py --atom-only
Output: results/dmrg_N2_fc_cc-pvdz.json (merged with any existing entries).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

HAMS = Path("results/sqd_N2_fc_cc-pvdz/hams")
OUT = Path("results/dmrg_N2_fc_cc-pvdz.json")
SCHEDULE = [150, 250, 350, 450]   # bond dimensions; the MPS is reused, so each step starts warm
N_SWEEPS = 6


def dmrg_energy(z, bond_dims, threads, scratch):
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes
    norb = int(z["norb"])
    na, nb = (int(x) for x in z["nelec"])
    drv = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SU2, n_threads=threads,
                     stack_mem=int(2.5e9))
    drv.initialize_system(n_sites=norb, n_elec=na + nb, spin=na - nb)
    h1, h2, ecore = z["h1"], z["h2"], float(z["ecore"])
    idx = drv.orbital_reordering(h1, h2)
    h1 = h1[idx][:, idx]
    h2 = h2[idx][:, idx][:, :, idx][:, :, :, idx]
    mpo = drv.get_qc_mpo(h1e=h1, g2e=h2, ecore=ecore, iprint=0)
    ket = drv.get_random_mps(tag="KET", bond_dim=bond_dims[0], nroots=1)
    rows = []
    for m in bond_dims:
        e = drv.dmrg(mpo, ket, n_sweeps=N_SWEEPS, bond_dims=[m] * N_SWEEPS,
                     noises=[1e-5] * 2 + [1e-6] * 2 + [0] * (N_SWEEPS - 4),
                     thrds=[1e-7] * N_SWEEPS, iprint=0)
        _, dws, _ = drv.get_dmrg_results()
        dw = float(np.ravel(dws)[-1])
        rows.append({"M": m, "E": float(e), "discarded_weight": dw})
        print(f"    M={m:5d}  E={e:.8f}  dw={dw:.2e}", flush=True)
    return rows


def extrapolate(rows):
    """Linear fit E(dw) over the largest bond dimensions; returns E(dw=0) and an error bar."""
    dw = np.array([x["discarded_weight"] for x in rows])
    e = np.array([x["E"] for x in rows])
    ok = np.isfinite(dw) & (dw > 0)
    dw, e = dw[ok], e[ok]
    # use the last three bond dimensions if they converge smoothly (energy and discarded weight
    # both falling); a sweep stuck in a poor state at small M shows up as a break in either
    n = 3 if len(e) >= 3 and np.all(np.diff(e[-3:]) < 0) and np.all(np.diff(dw[-3:]) < 0) else 2
    if len(e) >= n >= 2:
        p = np.polyfit(dw[-n:], e[-n:], 1)
        e0 = float(p[1])
        err = float(abs(e0 - e[-1]))   # conservative: the full extrapolation distance
        return e0, err
    return float(e[-1]), float("nan")


def atom_limit(basis="cc-pvdz"):
    """2 x E_FCI of the N atom (4S) with the 1s orbital frozen, in the same basis."""
    from pyscf import gto, scf, mcscf
    mol = gto.M(atom="N 0 0 0", basis=basis, spin=3, verbose=0)
    mf = scf.ROHF(mol).run()
    ncas = mf.mo_coeff.shape[1] - 1
    mc = mcscf.CASCI(mf, ncas, (4, 1))
    mc.fcisolver.spin = 3
    e = float(mc.kernel()[0])
    return {"E_atom_FCI": e, "E_2atoms": 2 * e, "E_ROHF_atom": float(mf.e_tot), "ncas": ncas}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--r", type=float, nargs="*", default=None)
    ap.add_argument("--bond-dims", type=int, nargs="*", default=SCHEDULE)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--scratch", default="/tmp/dmrg_scratch")
    ap.add_argument("--atom-only", action="store_true")
    a = ap.parse_args(argv)

    res = json.loads(OUT.read_text()) if OUT.exists() else {"geometries": {}}
    res["atom_limit"] = atom_limit()
    print("separated atoms, frozen-core FCI:", res["atom_limit"], flush=True)
    if not a.atom_only:
        files = sorted(HAMS.glob("r_*.npz"))
        if a.r:
            files = [f for f in files if any(abs(float(f.stem[2:]) - r) < 1e-6 for r in a.r)]
        for f in files:
            z = np.load(f)
            r = float(z["r"])
            print(f"r={r:.3f} A", flush=True)
            t = time.time()
            rows = dmrg_energy(z, a.bond_dims, a.threads, a.scratch)
            e0, err = extrapolate(rows)
            res["geometries"][f"{r:.4f}"] = {"r": r, "sweeps": rows, "E_extrap": e0, "E_err": err,
                                            "E_CCSD": float(z["e_ccsd"]), "seconds": time.time() - t}
            print(f"  E(M->inf)={e0:.8f} +/- {err:.1e}   CCSD={float(z['e_ccsd']):.8f}  ({time.time()-t:.0f} s)",
                  flush=True)
            OUT.write_text(json.dumps(res, indent=2))
    OUT.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
