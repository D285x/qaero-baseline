"""
VQE with the LUCJ ansatz, simulated exactly with ffsim (fermionic statevector).

This is the noise-free "ideal quantum computer" reference for the small active
space. It costs no IBM time. The ansatz is initialised from CCSD amplitudes and
optimised with the linear method (ffsim.optimize.minimize_linear_method), which
converges in far fewer iterations than gradient-free optimisers.
"""
from __future__ import annotations

import numpy as np
import ffsim

from .active_space import ActiveSpace


def interaction_pairs(norb, layout="all"):
    pairs_aa = [(p, p + 1) for p in range(norb - 1)]
    if layout == "heavy-hex":
        pairs_ab = [(p, p) for p in range(norb) if p % 4 == 0]
    else:
        pairs_ab = [(p, p) for p in range(norb)]
    return pairs_aa, pairs_ab


def run_vqe(asp: ActiveSpace, n_reps=2, layout="all", maxiter=200, x0=None):
    """x0: optional warm start (e.g. optimised parameters from the neighbouring geometry)."""
    norb, nelec = asp.norb, asp.nelec
    ham = ffsim.MolecularHamiltonian(asp.h1, asp.h2, constant=asp.ecore)
    H = ffsim.linear_operator(ham, norb=norb, nelec=nelec)
    ref = ffsim.hartree_fock_state(norb, nelec)
    pairs = interaction_pairs(norb, layout)

    op0 = ffsim.UCJOpSpinBalanced.from_t_amplitudes(
        asp.t2, t1=asp.t1, n_reps=n_reps, interaction_pairs=pairs)
    with_final = op0.final_orbital_rotation is not None
    x_cc = op0.to_parameters(interaction_pairs=pairs)

    def params_to_vec(x):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        op = ffsim.UCJOpSpinBalanced.from_parameters(
            x, norb=norb, n_reps=n_reps, interaction_pairs=pairs,
            with_final_orbital_rotation=with_final)
        return ffsim.apply_unitary(ref, op, norb=norb, nelec=nelec)

    def energy(x):
        v = params_to_vec(x)
        return float(np.real(np.vdot(v, H @ v)))

    # start from whichever of CCSD-init and warm start is lower in energy
    candidates = [x_cc] + ([np.asarray(x0)] if x0 is not None and len(x0) == len(x_cc) else [])
    energies = [energy(c) for c in candidates]
    x0 = candidates[int(np.argmin(energies))]
    e_init = min(energies)
    res = ffsim.optimize.minimize_linear_method(params_to_vec, H, x0=x0, maxiter=maxiter)
    return dict(e_vqe=float(res.fun), e_init=e_init, n_params=int(x0.size),
                n_iter=int(res.nit), success=bool(res.success), x=res.x)
