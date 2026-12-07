"""
SQD potential curve for N2 on IBM Quantum hardware (Open Plan friendly).

Steps (each is a subcommand; results are kept on disk between steps):

  prepare      Build Hamiltonians + LUCJ circuits, transpile for the backend, print
               circuit size. Uses a fake backend snapshot by default, so it needs
               no account and spends nothing.
  simulate     Run the whole pipeline locally with exact sampling + synthetic
               bit-flip noise (small CAS(10,8) space only). Spends nothing.
  submit       Send one Sampler job per geometry to the real QPU inside a Batch.
               Refuses to run without --confirm. Job IDs are saved immediately.
  status       Show job states and the account's remaining usage.
  retrieve     Download finished results, save bitstrings, record QPU seconds used.
  postprocess  Configuration recovery + diagonalization on the saved bitstrings,
               then spectroscopic constants and a summary JSON for run_shock.py.

Recommended first hardware use (one pilot geometry, check the real cost):
    python scripts/sqd_hardware.py prepare  --space fc
    python scripts/sqd_hardware.py submit   --space fc --r 1.12 --confirm
    python scripts/sqd_hardware.py status
    python scripts/sqd_hardware.py retrieve
then submit the remaining geometries if the pilot used well under 1 minute.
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
from qaero.quantum.active_space import ActiveSpace, build
from qaero.quantum import sqd

R_HW = [0.98, 1.04, 1.08, 1.12, 1.16, 1.24, 1.70]
R_INF = 4.0
SPACES = {"small": dict(ncas=8, nelecas=10), "fc": dict(ncas=None, nelecas=10)}


# ---------------------------------------------------------------- storage ----
def run_dir(a):
    d = Path(a.out) / (f"sqd_N2_{a.space}_{a.basis}" + (f"_{a.tag}" if a.tag else ""))
    (d / "hams").mkdir(parents=True, exist_ok=True)
    (d / "bits").mkdir(parents=True, exist_ok=True)
    return d


def rkey(r):
    return f"r_{r:.4f}"


def save_asp(path, asp: ActiveSpace):
    np.savez(path, r=asp.r, norb=asp.norb, nelec=np.array(asp.nelec), h1=asp.h1, h2=asp.h2,
             ecore=asp.ecore, e_hf=asp.e_hf, t1=asp.t1, t2=asp.t2, ccsd_converged=asp.ccsd_converged,
             e_ccsd=asp.e_ccsd, e_exact=np.nan if asp.e_exact is None else asp.e_exact)


def load_asp(path) -> ActiveSpace:
    z = np.load(path)
    ee = float(z["e_exact"])
    return ActiveSpace(r=float(z["r"]), norb=int(z["norb"]), nelec=tuple(int(x) for x in z["nelec"]),
                       h1=z["h1"], h2=z["h2"], ecore=float(z["ecore"]), e_hf=float(z["e_hf"]),
                       t1=z["t1"], t2=z["t2"], ccsd_converged=bool(z["ccsd_converged"]),
                       e_ccsd=float(z["e_ccsd"]), e_exact=None if np.isnan(ee) else ee)


def geometries(a):
    rs = a.r if a.r else R_HW + [R_INF]
    return sorted(rs)


def get_asp(a, d, r):
    p = d / "hams" / f"{rkey(r)}.npz"
    if p.exists():
        return load_asp(p)
    asp, _ = build(r, basis=a.basis, orbitals="rhf", **SPACES[a.space])
    save_asp(p, asp)
    return asp


def fake_backend(name):
    from qiskit_ibm_runtime import fake_provider as fp
    cls = {"ibm_kingston": "FakeKingston", "ibm_fez": "FakeFez", "ibm_marrakesh": "FakeMarrakesh"}[name]
    return getattr(fp, cls)()


def service(a=None):
    """
    IBM Quantum service for the saved account named by --account, or the default saved
    account when --account is not given. Accounts are saved with save_ibm_account.py.
    """
    from qiskit_ibm_runtime import QiskitRuntimeService
    name = getattr(a, "account", None)
    svc = QiskitRuntimeService(name=name) if name else QiskitRuntimeService()
    print(f"IBM account: {name or 'default saved account'}", flush=True)
    return svc


# ------------------------------------------------------------ subcommands ----
def cmd_prepare(a):
    d = run_dir(a)
    be = fake_backend(a.backend)
    for r in geometries(a):
        t = time.time()
        asp = get_asp(a, d, r)
        pm, pairs = sqd.pass_manager(be, asp.norb)
        isa = pm.run(sqd.lucj_circuit(asp, pairs, n_reps=a.n_reps))
        st = sqd.circuit_stats(isa)
        print(f"r={r:.3f} A  norb={asp.norb}  CCSD conv={asp.ccsd_converged}  "
              f"2q gates={st['two_qubit_gates']}  2q depth={st['two_qubit_depth']}  ({time.time()-t:.0f} s)")
    print(f"\n{len(geometries(a))} jobs x {a.shots} shots. Submit a single pilot geometry first.")


def cmd_simulate(a):
    if a.space != "small":
        sys.exit("simulate supports --space small only (52-qubit states cannot be simulated exactly).")
    d = run_dir(a)
    rows = []
    for r in geometries(a):
        asp = get_asp(a, d, r)
        from qaero.quantum.vqe import interaction_pairs
        qc = sqd.lucj_circuit(asp, interaction_pairs(asp.norb, "heavy-hex"), n_reps=a.n_reps)
        bits = sqd.add_bitflip_noise(sqd.sample_exact(qc, asp, a.shots), a.p_flip)
        e, _, _ = sqd.sqd_energy(asp, bits, a.samples_per_batch, a.num_batches, a.max_iterations)
        rows.append([r, asp.e_hf, asp.e_ccsd, asp.e_exact, e])
        print(f"r={r:.3f} A  CASCI={asp.e_exact:.6f}  SQD={e:.6f}  err={1e3*(e-asp.e_exact):+.3f} mHa")
    finish(a, d, np.array(rows), tag=f"sim_p{a.p_flip}")


def cmd_submit(a):
    d = run_dir(a)
    rs = geometries(a)
    jobs_file = d / "jobs.json"
    jobs = json.loads(jobs_file.read_text()) if jobs_file.exists() else {}
    todo = [r for r in rs if rkey(r) not in jobs]
    if not todo:
        print("All requested geometries already submitted. Use status / retrieve.")
        return
    print(f"Backend {a.backend}: {len(todo)} job(s), {a.shots} shots each: {', '.join(f'{r:.2f}' for r in todo)} A")
    if not a.confirm:
        print("Dry run. Add --confirm to submit (this spends QPU time).")
        return
    from qiskit_ibm_runtime import Batch, SamplerV2
    svc = service(a)
    be = svc.backend(a.backend)
    with Batch(backend=be) as batch:
        sampler = SamplerV2(mode=batch)
        for r in todo:
            asp = get_asp(a, d, r)
            pm, pairs = sqd.pass_manager(be, asp.norb)
            isa = pm.run(sqd.lucj_circuit(asp, pairs, n_reps=a.n_reps))
            job = sampler.run([isa], shots=a.shots)
            jobs[rkey(r)] = dict(r=r, job_id=job.job_id(), backend=a.backend, shots=a.shots, n_reps=a.n_reps,
                                 submitted=time.strftime("%Y-%m-%d %H:%M:%S"),
                                 **sqd.circuit_stats(isa))
            jobs_file.write_text(json.dumps(jobs, indent=2))
            print(f"  r={r:.3f} A -> job {job.job_id()}")
    print(f"Saved job IDs to {jobs_file}")


def cmd_status(a):
    d = run_dir(a)
    svc = service(a)
    try:
        print("Account usage:", svc.usage())
    except Exception as exc:
        print("usage query failed:", exc)
    jf = d / "jobs.json"
    if not jf.exists():
        print("No jobs submitted yet.")
        return
    for k, j in json.loads(jf.read_text()).items():
        print(f"  {k}  {j['job_id']}  {svc.job(j['job_id']).status()}")


def cmd_retrieve(a):
    d = run_dir(a)
    jf = d / "jobs.json"
    jobs = json.loads(jf.read_text())
    svc = service(a)
    total = 0.0
    for k, j in jobs.items():
        out = d / "bits" / f"{k}.npy"
        if out.exists():
            total += j.get("quantum_seconds", 0.0)
            continue
        job = svc.job(j["job_id"])
        st = str(job.status())
        if "DONE" not in st.upper():
            print(f"  {k}: {st}, not ready")
            continue
        bits = job.result()[0].data.meas
        np.save(out, bits.to_bool_array())
        try:
            j["quantum_seconds"] = float(job.usage())
        except Exception:
            j["quantum_seconds"] = float(job.metrics().get("usage", {}).get("quantum_seconds", 0.0))
        total += j["quantum_seconds"]
        print(f"  {k}: saved {bits.num_shots} shots, QPU {j['quantum_seconds']:.1f} s")
    jf.write_text(json.dumps(jobs, indent=2))
    print(f"QPU time used by retrieved jobs: {total:.1f} s ({total/60:.2f} RU)")


def control_bits(bools, a, r):
    """
    Bitstrings fed to SQD. --source hw (default) uses the stored hardware samples.
    Controls keep the shape of the hardware array and every other setting:

    random   : every bit 0 or 1 with probability 1/2. Almost every string has the wrong
               particle number and is rewritten by configuration recovery, as 99 % of the
               hardware shots are, so this tests whether recovery alone builds the subspace.
    marginal : bits drawn independently with the per-qubit frequencies of the hardware
               samples. Keeps the one-body information of the data, drops all correlation.
    sector   : uniform over the correct particle sector. Recovery never touches these
               strings, so the subspace stays uninformative; a weak lower-bound control.

    --resample K draws the hardware samples with replacement (bootstrap replicate K).
    """
    rng = np.random.default_rng([a.control_seed, int(round(1e4 * r))])
    n, nq = bools.shape
    if a.source == "random":
        return rng.random((n, nq)) < 0.5
    if a.source == "marginal":
        return rng.random((n, nq)) < bools.mean(axis=0)
    if a.source == "sector":
        z = np.load(run_dir_hams(a) / f"{rkey(r)}.npz")
        norb = int(z["norb"]); na, nb = (int(x) for x in z["nelec"])
        out = np.zeros((n, 2 * norb), dtype=bool)
        for lo, k in ((0, nb), (norb, na)):
            idx = np.argsort(rng.random((n, norb)), axis=1)[:, :k] + lo
            np.put_along_axis(out, idx, True, axis=1)
        return out
    if a.resample is not None:
        rng = np.random.default_rng([a.control_seed, int(round(1e4 * r)), a.resample])
        return bools[rng.integers(0, len(bools), len(bools))]
    return bools


def run_dir_hams(a):
    return Path(a.out) / (f"sqd_N2_{a.space}_{a.basis}" + (f"_{a.tag}" if a.tag else "")) / "hams"


def control_tag(a):
    """Keep control and bootstrap runs in their own folders so caches never mix."""
    parts = [a.tag] if a.tag else []
    if a.source != "hw":
        parts.append(a.source)
        if a.control_seed != 2026:          # extra control realisations get their own folder
            parts.append(f"seed{a.control_seed}")
    if a.resample is not None:
        parts.append(f"boot{a.resample}")
    return "_".join(parts)


def cmd_postprocess(a):
    from qiskit.primitives import BitArray
    hw_dir = run_dir(a)
    a.tag = control_tag(a)
    d = run_dir(a)
    if d != hw_dir:   # controls reuse the hardware run's Hamiltonians and bitstrings
        import shutil as _sh
        for sub in ("hams", "bits"):
            for f in (hw_dir / sub).glob("*"):
                if not (d / sub / f.name).exists():
                    _sh.copy(f, d / sub / f.name)
    rows = []
    rs_all = geometries(a)
    t_start = time.time()
    deadline = t_start + 3600 * a.time_budget_hours if a.time_budget_hours else None
    n_new = 0
    for i, r in enumerate(rs_all, 1):
        print(f"[{i}/{len(rs_all)}] r={r:.3f} A", flush=True)
        f = d / "bits" / f"{rkey(r)}.npy"
        if not f.exists():
            print(f"  r={r:.3f}: no bitstrings yet, skipped")
            continue
        asp = get_asp(a, d, r)
        cache = d / "sqd_cache" / f"{rkey(r)}_spb{a.samples_per_batch}_nb{a.num_batches}_it{a.max_iterations}.json"
        cache.parent.mkdir(exist_ok=True)
        t = time.time()
        if cache.exists():
            e = json.loads(cache.read_text())["E_SQD"]
            print(f"  r={r:.3f}: cached result reused")
        else:
            bits = BitArray.from_bool_array(control_bits(np.load(f), a, r))
            ck = d / "sqd_checkpoints" / cache.name
            if not ck.exists():
                # continue from a run with fewer iterations (same r, batch settings), if one was saved
                import re as _re, shutil as _sh
                prev = []
                for c in ck.parent.glob(f"{rkey(r)}_spb{a.samples_per_batch}_nb{a.num_batches}_it*.json"):
                    m = _re.search(r"_it(\d+)\.json$", c.name)
                    if m and int(m.group(1)) < a.max_iterations:
                        prev.append((int(m.group(1)), c))
                if prev:
                    src = max(prev)[1]
                    ck.parent.mkdir(parents=True, exist_ok=True)
                    _sh.copy(src, ck)
                    print(f"    continuing from {src.name}", flush=True)
            try:
                e, hist, det = sqd.sqd_energy(asp, bits, a.samples_per_batch, a.num_batches,
                                              a.max_iterations, verbose=True, energy_tol=a.energy_tol,
                                              checkpoint=ck, deadline=deadline)
            except sqd.TimeBudgetReached:
                print(f"\nTime budget of {a.time_budget_hours} h reached during r={r:.3f}. "
                      f"Progress is checkpointed in {ck}; run the same command again to resume.")
                write_statistics(Path(a.out))
                return
            n_new += 1
            left = sum(1 for rr in rs_all[i:] if not (d / "sqd_cache" /
                       f"{rkey(rr)}_spb{a.samples_per_batch}_nb{a.num_batches}_it{a.max_iterations}.json").exists())
            per = (time.time() - t_start) / n_new
            print(f"    ETA for remaining {left} geometries: about {left*per/60:.0f} min", flush=True)
            cache.write_text(json.dumps({"r": r, "E_SQD": e, "seconds": sum(x.get("seconds", 0) for x in det),
                                         "history": [float(x) for x in hist], "iterations": det}, indent=2))
            write_statistics(Path(a.out))
        ref = asp.e_exact if asp.e_exact is not None else asp.e_ccsd
        rows.append([r, asp.e_hf, asp.e_ccsd, np.nan if asp.e_exact is None else asp.e_exact, e])
        print(f"r={r:.3f} A  SQD={e:.6f}  CCSD={asp.e_ccsd:.6f}  SQD-ref={1e3*(e-ref):+.2f} mHa  ({time.time()-t:.0f} s)")
    write_statistics(Path(a.out))
    finish(a, d, np.array(rows), tag="hw")


def finish(a, d, rows, tag):
    hdr = "r_A,E_HF,E_CCSD,E_exact,E_SQD"
    np.savetxt(d / f"energies_{tag}.csv", rows, delimiter=",", header=hdr, comments="")
    rs = rows[:, 0]
    if len(rs) < 5 or not np.any(np.isclose(rs, max(rs))):
        print("Not enough geometries for spectroscopic constants yet.")
        return
    inf = rows[np.argmax(rs)]
    curve = rows[rs < max(rs)]
    mass = SYSTEMS["N2"]["mass"]
    res = {"system": "N2", "basis": a.basis, "active_space": a.space, "source": tag,
           "SQD": spectroscopic(curve[:, 0], curve[:, 4], inf[4], mass),
           "experiment": SYSTEMS["N2"]["exp"]}
    if np.all(np.isfinite(rows[:, 3])):
        res["CASCI"] = spectroscopic(curve[:, 0], curve[:, 3], inf[3], mass)
    out = d / f"summary_{tag}.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"\nFeed into the flow solver:\n  python scripts/run_shock.py --pes-summary {out} --method SQD --tag sqd_{tag}")


# --------------------------------------------------------------- statistics ----
STAT_COLS = ["run", "backend", "n_reps", "shots", "job_id", "qpu_seconds", "two_qubit_gates",
             "two_qubit_depth", "r_A", "samples_per_batch", "num_batches", "max_iterations",
             "iteration", "E_iter_Ha", "dE_iter_vs_CCSD_mHa", "E_batches_Ha", "subspace_dim_max",
             "subspace_dims", "iter_seconds", "E_final_Ha", "E_HF_Ha", "E_CCSD_Ha", "E_exact_Ha",
             "dE_final_vs_CCSD_mHa", "total_seconds", "note"]


def write_statistics(out_root):
    """Rebuild results/statistics.csv from every cached SQD result (one row per iteration)."""
    import csv
    import re
    rows = []
    for run in sorted(p for p in Path(out_root).glob("sqd_N2_*") if p.is_dir()):
        jobs = json.loads((run / "jobs.json").read_text()) if (run / "jobs.json").exists() else {}
        for c in sorted((run / "sqd_cache").glob("*.json")) if (run / "sqd_cache").exists() else []:
            m = re.match(r"(r_[0-9.]+)_spb(\d+)_nb(\d+)_it(\d+)\.json", c.name)
            if not m:
                continue
            key, spb, nb, it = m.group(1), *map(int, m.groups()[1:])
            d = json.loads(c.read_text())
            j = jobs.get(key, {})
            ham = run / "hams" / f"{key}.npz"
            e_hf = e_cc = e_ex = float("nan")
            if ham.exists():
                z = np.load(ham)
                e_hf, e_cc, e_ex = float(z["e_hf"]), float(z["e_ccsd"]), float(z["e_exact"])
            base = dict(run=run.name, backend=j.get("backend", ""), n_reps=j.get("n_reps", ""),
                        shots=j.get("shots", ""), job_id=j.get("job_id", ""),
                        qpu_seconds=j.get("quantum_seconds", ""),
                        two_qubit_gates=j.get("two_qubit_gates", ""), two_qubit_depth=j.get("two_qubit_depth", ""),
                        r_A=d["r"], samples_per_batch=spb, num_batches=nb, max_iterations=it,
                        E_final_Ha=d["E_SQD"], E_HF_Ha=e_hf, E_CCSD_Ha=e_cc, E_exact_Ha=e_ex,
                        dE_final_vs_CCSD_mHa=1e3 * (d["E_SQD"] - e_cc), total_seconds=d.get("seconds", ""),
                        note=d.get("note", ""))
            its = d.get("iterations")
            if not its:   # older cache entries: energies per iteration only
                its = [{"iteration": k + 1, "E": e} for k, e in enumerate(d.get("history", []))] \
                    or [{"iteration": "", "E": d["E_SQD"]}]
            for x in its:
                dims = x.get("subspace_dims", [])
                rows.append({**base, "iteration": x["iteration"], "E_iter_Ha": x["E"],
                             "dE_iter_vs_CCSD_mHa": 1e3 * (x["E"] - e_cc),
                             "E_batches_Ha": ";".join(f"{v:.8f}" for v in x.get("E_batches", [])),
                             "subspace_dim_max": max(dims) if dims else "",
                             "subspace_dims": ";".join(map(str, dims)),
                             "iter_seconds": x.get("seconds", "")})
    out = Path(out_root) / "statistics.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=STAT_COLS)
        w.writeheader()
        w.writerows(rows)
    return out, len(rows)


def cmd_stats(a):
    out, n = write_statistics(Path(a.out))
    print(f"Wrote {n} rows to {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "simulate", "submit", "status", "retrieve", "postprocess", "stats"])
    ap.add_argument("--space", choices=list(SPACES), default="fc")
    ap.add_argument("--basis", default="cc-pvdz")
    ap.add_argument("--backend", default="ibm_kingston", choices=["ibm_kingston", "ibm_fez", "ibm_marrakesh"])
    ap.add_argument("--r", type=float, nargs="*", default=None, help="bond lengths (A); default 7 + dissociation point")
    ap.add_argument("--shots", type=int, default=100_000)
    ap.add_argument("--n-reps", type=int, default=1)
    ap.add_argument("--samples-per-batch", type=int, default=300)
    ap.add_argument("--num-batches", type=int, default=3)
    ap.add_argument("--max-iterations", type=int, default=5)
    ap.add_argument("--energy-tol", type=float, default=1e-8,
                    help="stop iterating once the energy changes by less than this (Ha)")
    ap.add_argument("--time-budget-hours", type=float, default=None,
                    help="checkpoint and stop cleanly after this many hours (Kaggle: 9, since one late iteration can exceed 1.5 h)")
    ap.add_argument("--p-flip", type=float, default=0.03, help="synthetic noise for simulate")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--account", default=None,
                    help="name of the saved IBM account (see save_ibm_account.py); default: the default saved account")
    ap.add_argument("--tag", default="", help="separate run folder, e.g. fez or nreps2")
    ap.add_argument("--source", choices=["hw", "random", "marginal", "sector"], default="hw",
                    help="postprocess: hardware bitstrings, or a control (see control_bits)")
    ap.add_argument("--resample", type=int, default=None,
                    help="postprocess: bootstrap replicate index (hardware samples drawn with replacement)")
    ap.add_argument("--control-seed", type=int, default=2026,
                    help="postprocess: seed of the random control (default 2026; other values go to a _seed<N> folder)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    if a.command == "simulate" and a.shots == 100_000:
        a.shots = 50_000
    globals()[f"cmd_{a.command}"](a)


if __name__ == "__main__":
    main()
