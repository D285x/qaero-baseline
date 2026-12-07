"""
Classical reference potential energy curves for N2 and O2.

Methods
-------
* CASSCF, full valence active space: N2 CAS(10,8), O2 CAS(12,8) triplet.
* SC-NEVPT2 on top of CASSCF (size-consistent, multireference): the reference
  that VQE curves are compared against.
* CCSD(T) near equilibrium only (single-reference), as a second opinion around r_e;
  its dissociation endpoint is a spin-broken UHF-UCCSD(T) at the same separation used
  for the other methods.

Every method's De is measured to the same endpoint, E(rinf), with rinf = 4.00 A by
default, the separation used for the SQD and DMRG curves.

For each method: r_e, omega_e (from a quartic fit around the minimum), De, and
D0 = De - ZPE (Morse ZPE: omega_e/2 - omega_e x_e/4).

The same active space can be written to FCIDUMP for the VQE stage (--fcidump).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import cc, gto, mcscf, mrpt, scf

HARTREE_EV = 27.211386245988
HARTREE_CM1 = 219474.6313705
AMU_ME = 1822.888486209
BOHR_A = 0.529177210903

SYSTEMS = {
    "N2": dict(atom="N", wfnsym="Ag", spin_mol=0, spin_atom=3, ncas=8, nelecas=10, mass=14.0030740048,
               exp=dict(re=1.09768, we=2358.57, De=9.905, D0=9.759)),
    "O2": dict(atom="O", wfnsym="B1g", spin_mol=2, spin_atom=2, ncas=8, nelecas=12, mass=15.9949146196,
               exp=dict(re=1.20752, we=1580.19, De=5.214, D0=5.116)),
}


def build_mol(sys, r, basis):
    s = SYSTEMS[sys]
    return gto.M(atom=f"{s['atom']} 0 0 0; {s['atom']} 0 0 {r}", basis=basis,
                 spin=s["spin_mol"], symmetry="D2h", verbose=0)


def cas_scan(sys, rs, basis, fcidump_dir=None):
    """CASSCF + NEVPT2 along rs, each geometry seeded with the previous orbitals."""
    s = SYSTEMS[sys]
    e_cas, e_nev = [], []
    mo_prev = None
    for r in rs:
        mol = build_mol(sys, r, basis)
        mf = scf.RHF(mol) if s["spin_mol"] == 0 else scf.ROHF(mol)
        if s["spin_mol"] == 2:
            mf.irrep_nelec = {"B2g": (1, 0), "B3g": (1, 0)}   # pi_g^1 pi_g^1 triplet
        mf.run()
        mc = mcscf.CASSCF(mf, s["ncas"], s["nelecas"])
        mc.fcisolver.wfnsym = s["wfnsym"]          # X 1Sg+ -> Ag, X 3Sg- -> B1g (D2h)
        mc.fix_spin_(ss=s["spin_mol"] / 2 * (s["spin_mol"] / 2 + 1))
        mc.max_cycle_macro = 200
        mo = mf.mo_coeff if mo_prev is None else mcscf.project_init_guess(mc, mo_prev)
        mc.kernel(mo)
        if not mc.converged:
            mc.kernel(mf.mo_coeff)
        mo_prev = mc.mo_coeff
        e_cas.append(mc.e_tot)
        e_nev.append(mc.e_tot + mrpt.NEVPT(mc).kernel())
        if fcidump_dir is not None:
            from pyscf.tools import fcidump
            Path(fcidump_dir).mkdir(parents=True, exist_ok=True)
            fcidump.from_mcscf(mc, str(Path(fcidump_dir) / f"{sys}_{basis}_r{r:.4f}.FCIDUMP"))
    return np.array(e_cas), np.array(e_nev)


def ccsdt_scan(sys, rs, basis):
    s = SYSTEMS[sys]
    out = []
    for r in rs:
        mol = build_mol(sys, r, basis)
        mf = (scf.RHF(mol) if s["spin_mol"] == 0 else scf.ROHF(mol)).run()
        mycc = cc.CCSD(mf).run()
        out.append(mycc.e_tot + mycc.ccsd_t())
    return np.array(out)


def ccsdt_atom(sys, basis):
    s = SYSTEMS[sys]
    mol = gto.M(atom=f"{s['atom']} 0 0 0", basis=basis, spin=s["spin_atom"], verbose=0)
    mf = scf.ROHF(mol).run()
    mycc = cc.CCSD(mf).run()
    return mycc.e_tot + mycc.ccsd_t()


def uccsdt_stretched(sys, r, basis):
    """Spin-broken UHF-UCCSD(T) at separation r, seeded with opposite-spin atomic densities."""
    s = SYSTEMS[sys]
    mol = gto.M(atom=f"{s['atom']} 0 0 0; {s['atom']} 0 0 {r}", basis=basis, spin=s["spin_mol"], verbose=0)
    at = gto.M(atom=f"{s['atom']} 0 0 0", basis=basis, spin=s["spin_atom"], verbose=0)
    da, db = scf.UHF(at).run().make_rdm1()
    n = at.nao
    dmA = np.zeros((mol.nao, mol.nao)); dmB = np.zeros_like(dmA)
    dmA[:n, :n], dmA[n:, n:] = da, db
    dmB[:n, :n], dmB[n:, n:] = db, da
    mf = scf.UHF(mol); mf.max_cycle = 200
    mf.kernel(dm0=(dmA, dmB))
    mycc = cc.UCCSD(mf).run()
    return mycc.e_tot + mycc.ccsd_t()


def spectroscopic(rs, E, E_inf, mass_amu):
    """r_e, omega_e, De, D0 from a curve. rs in Angstrom, E in Hartree."""
    i = int(np.argmin(E))
    lo, hi = max(i - 3, 0), min(i + 4, len(rs))
    x = rs[lo:hi] / BOHR_A
    c = np.polyfit(x, E[lo:hi], 4)
    roots = np.roots(np.polyder(c))
    roots = roots[np.isreal(roots)].real
    re_b = roots[np.argmin(np.abs(roots - rs[i] / BOHR_A))]
    k = np.polyval(np.polyder(c, 2), re_b)            # Hartree/bohr^2
    mu = 0.5 * mass_amu * AMU_ME
    we = np.sqrt(k / mu) * HARTREE_CM1                 # cm^-1
    Emin = np.polyval(c, re_b)
    De = (E_inf - Emin) * HARTREE_EV
    wexe = we**2 / (4.0 * De * 8065.54429)             # Morse anharmonicity, cm^-1
    zpe = (0.5 * we - 0.25 * wexe) / 8065.54429        # eV
    return dict(re=float(re_b * BOHR_A), we=float(we), De=float(De), D0=float(De - zpe))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=list(SYSTEMS), default="N2")
    ap.add_argument("--basis", default="cc-pvdz")
    ap.add_argument("--rmin", type=float, default=0.85)
    ap.add_argument("--rmax", type=float, default=3.0)
    ap.add_argument("--npts", type=int, default=40)
    ap.add_argument("--rinf", type=float, default=4.0,
                    help="separation used as dissociation endpoint for every method (A); 4.00 matches SQD and DMRG")
    ap.add_argument("--no-ccsdt", action="store_true")
    ap.add_argument("--fcidump", default=None, help="directory to write active-space FCIDUMPs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)

    s = SYSTEMS[a.system]
    re_exp = s["exp"]["re"]
    # dense near r_e, coarser outward
    rs = np.unique(np.concatenate([
        np.linspace(a.rmin, re_exp + 0.25, a.npts // 2),
        np.linspace(re_exp + 0.25, a.rmax, a.npts - a.npts // 2),
    ]))
    rs_all = np.append(rs, a.rinf)

    e_cas, e_nev = cas_scan(a.system, rs_all, a.basis, a.fcidump)
    res = {
        "system": a.system, "basis": a.basis,
        "CASSCF": spectroscopic(rs, e_cas[:-1], e_cas[-1], s["mass"]),
        "NEVPT2": spectroscopic(rs, e_nev[:-1], e_nev[-1], s["mass"]),
        "experiment": s["exp"],
    }
    cols = [rs, e_cas[:-1], e_nev[:-1]]
    header = "r_A,E_CASSCF_Ha,E_NEVPT2_Ha"
    if not a.no_ccsdt:
        near = rs[(rs > re_exp - 0.2) & (rs < re_exp + 0.3)]
        e_cc = ccsdt_scan(a.system, near, a.basis)
        res["CCSD(T)"] = spectroscopic(near, e_cc, uccsdt_stretched(a.system, a.rinf, a.basis), s["mass"])
        e_cc_full = np.full_like(rs, np.nan)
        e_cc_full[np.isin(rs, near)] = e_cc
        cols.append(e_cc_full)
        header += ",E_CCSDT_Ha"

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"pes_{a.system}_{a.basis}"
    np.savetxt(out / f"{stem}.csv", np.column_stack(cols), delimiter=",", header=header, comments="")
    (out / f"{stem}_summary.json").write_text(json.dumps(res, indent=2))

    print(f"{a.system} / {a.basis}")
    print(f"{'method':10s} {'re (A)':>8s} {'we (cm-1)':>10s} {'De (eV)':>8s} {'D0 (eV)':>8s}")
    for k in ("CASSCF", "NEVPT2", "CCSD(T)", "experiment"):
        if k in res:
            v = res[k]
            print(f"{k:10s} {v['re']:8.4f} {v['we']:10.1f} {v['De']:8.3f} {v['D0']:8.3f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        ref = e_nev[-1]
        ax.plot(rs, (e_cas[:-1] - e_cas[-1]) * HARTREE_EV, label="CASSCF")
        ax.plot(rs, (e_nev[:-1] - ref) * HARTREE_EV, label="NEVPT2")
        ax.axhline(-s["exp"]["De"], ls=":", c="k", label="exp. $-D_e$")
        ax.set_xlabel("r (Å)"); ax.set_ylabel("E - E(∞) (eV)")
        ax.set_title(f"{a.system}, {a.basis}"); ax.legend(); fig.tight_layout()
        fig.savefig(out / f"{stem}.png", dpi=150)
    except Exception as exc:  # plotting is optional
        print("plot skipped:", exc)


if __name__ == "__main__":
    main()
