"""
Active-space molecular Hamiltonians for the quantum stage.

For a bond length r this builds (h1, h2, E_core) in an active space, the exact
(CASCI) energy in that space when it is small enough, and CCSD amplitudes in the
same space to initialise the LUCJ ansatz.

Two active spaces are used in the project:
* "small":  CAS(10e, 8o), full valence, 16 qubits. VQE on a simulator, exact reference available.
* "fc":     frozen-core cc-pVDZ, (10e, 26o), 52 qubits. SQD on IBM hardware (as in Robledo-Moreno et al.).

Currently closed-shell N2 only (spin-balanced LUCJ). O2 (triplet) needs the
spin-unbalanced ansatz and is a planned extension.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyscf import ao2mo, cc, gto, mcscf, scf


@dataclass
class ActiveSpace:
    r: float
    norb: int
    nelec: tuple
    h1: np.ndarray
    h2: np.ndarray
    ecore: float
    e_hf: float
    t1: np.ndarray
    t2: np.ndarray
    ccsd_converged: bool
    e_ccsd: float
    e_exact: float | None      # CASCI in this orbital space (None if too large)


def build(r, basis="cc-pvdz", ncas=8, nelecas=10, n_frozen=None, orbitals="rhf",
          exact_max_dim=2_000_000, mo_guess=None):
    """
    r         : N-N distance, Angstrom
    ncas      : active orbitals (None -> all orbitals above the frozen core)
    nelecas   : active electrons
    n_frozen  : frozen core orbitals (default 2 for N2, i.e. the 1s pair)
    orbitals  : "rhf" or "casscf" (CAS(10,8) CASSCF orbitals, better when stretched)
    """
    mol = gto.M(atom=f"N 0 0 0; N 0 0 {r}", basis=basis, symmetry="D2h", verbose=0)
    mf = scf.RHF(mol)
    mf.max_cycle = 200
    mf.kernel()
    n_frozen = 2 if n_frozen is None else n_frozen
    nmo = mf.mo_coeff.shape[1]
    if ncas is None:
        ncas = nmo - n_frozen
    ncore = (mol.nelectron - nelecas) // 2

    mo = mf.mo_coeff
    if orbitals == "casscf":
        mc0 = mcscf.CASSCF(mf, 8, 10)
        mc0.fcisolver.wfnsym = "Ag"
        mc0.fix_spin_(ss=0)
        guess = mf.mo_coeff if mo_guess is None else mcscf.project_init_guess(mc0, mo_guess)
        mc0.kernel(guess)
        if not mc0.converged:
            mc0.kernel(mf.mo_coeff)
        mo = mc0.mo_coeff

    mc = mcscf.CASCI(mf, ncas, nelecas)
    mc.mo_coeff = mo
    h1, ecore = mc.get_h1eff(mo)
    h2 = ao2mo.restore(1, mc.get_h2eff(mo), ncas)
    na = nb = nelecas // 2

    from math import comb
    e_exact = None
    if comb(ncas, na) * comb(ncas, nb) <= exact_max_dim:
        mc.fcisolver.wfnsym = "Ag"
        e_exact = float(mc.kernel(mo)[0])

    frozen = list(range(ncore)) + list(range(ncore + ncas, nmo))
    mycc = cc.CCSD(mf, frozen=frozen or None, mo_coeff=mo)
    mycc.max_cycle = 200
    try:
        mycc.kernel()
        conv = bool(mycc.converged)
        t1, t2, e_cc = mycc.t1, mycc.t2, float(mycc.e_tot)
    except Exception:
        conv, e_cc = False, float("nan")
        nocc, nvir = na, ncas - na
        t1, t2 = np.zeros((nocc, nvir)), np.zeros((nocc, nocc, nvir, nvir))
    if not np.all(np.isfinite(t2)) or np.max(np.abs(t2)) > 10:
        # diverged amplitudes are useless as an initial guess: fall back to MP2-size scale
        t2 = np.clip(np.nan_to_num(t2), -1.0, 1.0)
        t1 = np.clip(np.nan_to_num(t1), -1.0, 1.0)

    return ActiveSpace(r=r, norb=ncas, nelec=(na, nb), h1=np.asarray(h1), h2=np.asarray(h2),
                       ecore=float(ecore), e_hf=float(mf.e_tot), t1=t1, t2=t2,
                       ccsd_converged=conv, e_ccsd=e_cc, e_exact=e_exact), mo
