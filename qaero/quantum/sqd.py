"""
Sample-based quantum diagonalization (SQD) with the LUCJ ansatz.

Workflow (Robledo-Moreno et al., Sci. Adv. 2025; IBM SQD tutorial):
  1. LUCJ circuit from CCSD amplitudes, Hartree-Fock reference, Jordan-Wigner.
  2. Sample bitstrings (exact fermionic simulator, noisy fake backend, or IBM QPU).
  3. Configuration recovery + subspace diagonalization (qiskit-addon-sqd).

No optimisation loop runs on the quantum computer, so each geometry is a single
Sampler job. This fits the Open Plan (no sessions, 10 QPU minutes per 28 days).
"""
from __future__ import annotations

import numpy as np
import ffsim
from qiskit import QuantumCircuit, QuantumRegister

from .active_space import ActiveSpace
from .vqe import interaction_pairs


def pass_manager(backend, norb, layout="heavy-hex", optimization_level=3):
    """Hardware pass manager plus the alpha-beta pairs the layout can support."""
    aa, ab = interaction_pairs(norb, layout)
    pm, ab_used = ffsim.qiskit.generate_lucj_pass_manager(
        backend, norb, layout, interaction_pairs=(aa, ab), optimization_level=optimization_level)
    if getattr(pm, "pre_init", None) is None:
        pm.pre_init = ffsim.qiskit.PRE_INIT
    return pm, (aa, list(ab_used))


def lucj_circuit(asp: ActiveSpace, pairs, n_reps=1):
    op = ffsim.UCJOpSpinBalanced.from_t_amplitudes(
        asp.t2, t1=asp.t1, n_reps=n_reps, interaction_pairs=pairs)
    q = QuantumRegister(2 * asp.norb, name="q")
    qc = QuantumCircuit(q)
    qc.append(ffsim.qiskit.PrepareHartreeFockJW(asp.norb, asp.nelec), q)
    qc.append(ffsim.qiskit.UCJOpSpinBalancedJW(op), q)
    qc.measure_all()
    return qc


def circuit_stats(isa):
    ops = isa.count_ops()
    n2q = sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx", "rzz"))
    return dict(n_qubits=isa.num_qubits, depth=isa.depth(),
                two_qubit_gates=int(n2q),
                two_qubit_depth=isa.depth(lambda inst: inst.operation.num_qubits == 2))


def sample_exact(qc, asp: ActiveSpace, shots, seed=0):
    """Noise-free sampling with ffsim's fermionic simulator (small active spaces only)."""
    sampler = ffsim.qiskit.FfsimSampler(default_shots=shots, norb=asp.norb, nelec=asp.nelec, seed=seed)
    return sampler.run([qc]).result()[0].data.meas


class TimeBudgetReached(Exception):
    """Raised after a checkpoint is written when the wall-clock budget is used up."""


CARRYOVER_THRESHOLD = 1e-4  # qiskit-addon-sqd default


def _carryover_strings(result, threshold=CARRYOVER_THRESHOLD):
    """Spin-merged CI strings that the default policy carries into the next iteration."""
    try:
        from qiskit_addon_sqd.fermion import StandardPolicy
        a, b = StandardPolicy(carryover_threshold=threshold).select_carryover(
            result, symmetrize_spin=True)
    except ImportError:  # qiskit-addon-sqd < 0.14: no policy API
        amps = np.abs(np.asarray(result.sci_state.amplitudes))
        a = np.asarray(result.sci_state.ci_strs_a)[amps.max(axis=1) > threshold]
        b = np.asarray(result.sci_state.ci_strs_b)[amps.max(axis=0) > threshold]
    return np.unique(np.concatenate([np.asarray(a, dtype=np.int64),
                                     np.asarray(b, dtype=np.int64)]))


def _seeded_policy(seed_strings):
    """Default policy whose first iteration starts from saved carryover strings."""
    import dataclasses
    from qiskit_addon_sqd.fermion import StandardPolicy

    class _Seeded(StandardPolicy):
        def prepare_subspaces(self, request):
            if request.iteration == 0:
                request = dataclasses.replace(request, carryover_strings_a=seed_strings,
                                              carryover_strings_b=seed_strings)
            return super().prepare_subspaces(request)

    return _Seeded(carryover_threshold=CARRYOVER_THRESHOLD)


def sqd_energy(asp: ActiveSpace, bit_array, samples_per_batch=300, num_batches=3,
               max_iterations=5, seed=0, verbose=False, energy_tol=1e-8,
               checkpoint=None, deadline=None):
    """
    SQD energy with per-iteration records, optional checkpoint/resume and a time budget.

    checkpoint : path to a JSON file. After every iteration the orbital occupancies, the
                 carryover CI strings (those with amplitude above CARRYOVER_THRESHOLD in
                 the best batch) and the iteration records are written there. If the file
                 exists when the call starts, the run resumes from that state: the saved
                 occupancies drive configuration recovery and the saved carryover strings
                 seed the first resumed subspace, as they would in an uninterrupted run.
                 Checkpoints written before this change have no carryover strings; such a
                 run resumes from the occupancies alone and its subspace starts small.
    deadline   : time.time() value; once passed, the current iteration is checkpointed
                 and TimeBudgetReached is raised.
    Returns (energy, history, details) for all iterations, resumed ones included.
    """
    import json as _json
    import time as _time
    from pathlib import Path as _Path
    from qiskit_addon_sqd.fermion import diagonalize_fermionic_hamiltonian

    prior, init_occ, seed_strings = [], None, None
    if checkpoint is not None and _Path(checkpoint).exists():
        ck = _json.loads(_Path(checkpoint).read_text())
        prior = ck["iterations"]
        init_occ = (np.array(ck["occ_a"]), np.array(ck["occ_b"]))
        if ck.get("carryover") is not None:
            seed_strings = np.asarray(ck["carryover"], dtype=np.int64)
        if verbose:
            what = (f"{len(seed_strings)} carryover strings" if seed_strings is not None
                    else "occupancies only (old checkpoint, no carryover strings)")
            print(f"    resuming after iteration {len(prior)} from checkpoint: {what}",
                  flush=True)
    offset = len(prior)
    remaining = max_iterations - offset
    details = list(prior)
    history = [x["E"] for x in prior]
    if remaining <= 0:
        return float(min(history)), history, details

    # One generator drives subsampling and configuration recovery for the whole run; its
    # state is checkpointed too, so a resumed run draws exactly what an uninterrupted
    # run would have drawn.
    rng = np.random.default_rng(seed)
    if checkpoint is not None and _Path(checkpoint).exists() and ck.get("rng_state"):
        rng.bit_generator.state = ck["rng_state"]
    elif offset:
        rng = np.random.default_rng(seed + offset)

    t0 = [_time.time()]

    def _cb(results):
        e = min(r.energy for r in results) + asp.ecore
        best = min(results, key=lambda r: r.energy)
        history.append(e)
        dims = [int(r.sci_state.amplitudes.size) if r.sci_state is not None else 0 for r in results]
        now = _time.time()
        details.append({"iteration": len(history), "E": float(e),
                        "E_batches": [float(r.energy + asp.ecore) for r in results],
                        "subspace_dims": dims, "seconds": now - t0[0]})
        if checkpoint is not None:
            occ_a, occ_b = best.orbital_occupancies
            _Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
            tmp = _Path(str(checkpoint) + ".tmp")
            tmp.write_text(_json.dumps({
                "iterations": details, "occ_a": np.asarray(occ_a).tolist(),
                "occ_b": np.asarray(occ_b).tolist(),
                "carryover": _carryover_strings(best).tolist(),
                "carryover_threshold": CARRYOVER_THRESHOLD,
                "rng_state": rng.bit_generator.state}))
            tmp.replace(checkpoint)  # atomic, so a kill mid-write keeps the old file
        if verbose:
            k = len(history)
            bar = "#" * k + "." * (max_iterations - k)
            print(f"    [{bar}] iteration {k}/{max_iterations}  E={e:.6f}  "
                  f"subspace dim={max(dims):,}  ({now-t0[0]:.0f} s)", flush=True)
        t0[0] = now
        if deadline is not None and now > deadline and len(history) < max_iterations:
            raise TimeBudgetReached

    kw = {} if init_occ is None else {"initial_occupancies": init_occ}
    if seed_strings is not None:
        try:
            kw["policy"] = _seeded_policy(seed_strings)
        except ImportError:  # older qiskit-addon-sqd: keep the strings in every subspace
            kw["include_configurations"] = seed_strings
    diagonalize_fermionic_hamiltonian(
        asp.h1, asp.h2, bit_array, samples_per_batch=samples_per_batch,
        norb=asp.norb, nelec=asp.nelec, num_batches=num_batches,
        max_iterations=remaining, symmetrize_spin=True, seed=rng,
        energy_tol=energy_tol, callback=_cb, **kw)
    # every iteration is a variational upper bound, so the lowest one is reported
    return float(min(history)), history, details


def add_bitflip_noise(bit_array, p_flip, seed=0):
    """
    Synthetic readout-type noise (independent bit flips) on sampled bitstrings.
    A fast stand-in for hardware noise when testing the pipeline locally;
    full noisy simulation of a 156-qubit transpiled circuit is not practical.
    """
    from qiskit.primitives import BitArray
    rng = np.random.default_rng(seed)
    bools = bit_array.to_bool_array()
    flips = rng.random(bools.shape) < p_flip
    return BitArray.from_bool_array(bools ^ flips)


def hf_bitstrings(norb, nelec, shots):
    """Hartree-Fock bitstring repeated `shots` times, in [beta | alpha] order."""
    from qiskit.primitives import BitArray
    na, nb = nelec
    alpha = np.zeros(norb, bool); alpha[:na] = True
    beta = np.zeros(norb, bool); beta[:nb] = True
    row = np.concatenate([beta[::-1], alpha[::-1]])
    return BitArray.from_bool_array(np.tile(row, (shots, 1)))
