"""
P-09: classical selected-CI baseline at the subspace size reached by SQD.

SQD diagonalizes the Hamiltonian in a product space S_a x S_b of alpha and beta strings
(symmetrize_spin=True, so S_a = S_b and dim = n^2). This script builds a subspace of the
same form and size with no quantum input and diagonalizes it with the same PySCF
routine that qiskit-addon-sqd calls (selected_ci.kernel_fixed_space).

  grow    Heat-bath style selected CI (pyscf.fci.selected_ci) started from RHF. The
          selection threshold is lowered stage by stage until the product space is
          larger than the largest target. Every stage is a variational energy at its own
          dimension and is recorded (E against dim curve).
  match   For every target dimension: rank strings by their weight in the last grown
          vector, w(s) = (sum_b |c_sb|^2 + sum_a |c_as|^2) / 2, keep the n = round(sqrt(dim))
          heaviest strings for both spins and diagonalize in that fixed space.

The comparison at equal dim is the fair one: same Hamiltonian, same orbitals (RHF,
frozen core, cc-pVDZ, 26 orbitals, 5a + 5b electrons), same subspace form, same
eigensolver. No spin penalty is applied by default, as in the SQD runs; <S^2> is
reported. At 4.0 A the singlet to septet states of 4S + 4S are nearly degenerate, so the
unconstrained solution is a spin mixture (<S^2> about 3); --singlet adds a penalty.

Usage
    python scripts/sci_baseline.py --hams results/sqd_N2_fc_cc-pvdz/hams --r 1.12 4.0
    python scripts/sci_baseline.py ... --targets 1.12:2262016,2544025,2608225

Results: results/sci_baseline/sci_<r>.json (rewritten after every stage, so a run that
stops at a time budget keeps what it finished and resumes from the last stage).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from pyscf import fci
from pyscf.fci import selected_ci

# SQD subspace dimensions at the reported iteration (iteration 12), per run folder.
DEFAULT_TARGETS = {
    1.12: [2262016,    # kingston
           2544025,    # marrakesh
           2608225,    # fez
           2965284],   # control R1 (marginal, seed 2026)
    4.0: [1658944,     # fez
          1784896,     # kingston, second job
          1841449,     # kingston
          2383936,     # control R2 (marginal, seed 2026)
          2405601,     # marrakesh
          2424249],    # control R2b (marginal, seed 2027)
}
CUTOFFS = [3e-3, 2e-3, 1.5e-3, 1e-3, 7e-4, 5e-4, 3.5e-4, 2.5e-4, 1.8e-4, 1.3e-4, 1e-4,
           7e-5, 5e-5, 3.5e-5, 2.5e-5]


def rkey(r):
    return f"r_{r:.4f}"


def load(hams, r):
    z = np.load(Path(hams) / f"{rkey(r)}.npz")
    return dict(norb=int(z["norb"]), nelec=tuple(int(x) for x in z["nelec"]), h1=z["h1"],
                h2=z["h2"], ecore=float(z["ecore"]), e_hf=float(z["e_hf"]), e_ccsd=float(z["e_ccsd"]))


def solver(args):
    s = selected_ci.SCI()
    s.conv_tol = args.conv_tol
    s.max_cycle = 200
    s.max_space = 16
    s.lindep = 1e-14
    s.verbose = 0
    if args.singlet:
        fci.addons.fix_spin_(s, shift=args.spin_shift, ss=0)
    return s


def ss(ci, norb, nelec):
    try:
        return float(selected_ci.spin_square(ci, norb, nelec)[0])
    except Exception:
        return float("nan")


def penalty(args, s2):
    """fix_spin_ adds shift * (<S^2> - 0) to the energy; remove it so E is the plain variational energy."""
    return args.spin_shift * s2 if args.singlet else 0.0


def save(out, rec):
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=2))
    tmp.replace(out)


def string_weights(ci):
    c = np.asarray(ci)
    sa, sb = ci._strs
    w = {}
    for s, x in zip(sa, (c ** 2).sum(axis=1)):
        w[int(s)] = w.get(int(s), 0.0) + 0.5 * x
    for s, x in zip(sb, (c ** 2).sum(axis=0)):
        w[int(s)] = w.get(int(s), 0.0) + 0.5 * x
    return w


def project(ci, strs):
    """Old vector restricted to the new (strs, strs) space, as a start guess."""
    sa, sb = ci._strs
    ia = {int(s): k for k, s in enumerate(sa)}
    ib = {int(s): k for k, s in enumerate(sb)}
    n = len(strs)
    v = np.zeros((n, n))
    ra = [(i, ia[int(s)]) for i, s in enumerate(strs) if int(s) in ia]
    rb = [(j, ib[int(s)]) for j, s in enumerate(strs) if int(s) in ib]
    if ra and rb:
        ni, oi = map(np.array, zip(*ra))
        nj, oj = map(np.array, zip(*rb))
        v[np.ix_(ni, nj)] = np.asarray(ci)[np.ix_(oi, oj)]
    v /= np.linalg.norm(v) or 1.0
    return selected_ci._as_SCIvector(v, (strs, strs))


def run(r, args, deadline):
    sfx = "_singlet" if args.singlet else ""
    out = Path(args.out) / f"sci_{r:.4f}{sfx}.json"
    vec = Path(args.out) / f"sci_{r:.4f}{sfx}_last.npz"
    m = load(args.hams, r)
    norb, nelec = m["norb"], m["nelec"]
    rec = json.loads(out.read_text()) if out.exists() else {
        "r": r, "norb": norb, "nelec": list(nelec), "E_HF": m["e_hf"], "E_CCSD": m["e_ccsd"],
        "method": "PySCF selected_ci (heat-bath style) from RHF; fixed-space match by string weight",
        "grow": [], "match": []}
    targets = sorted(args.targets.get(r, DEFAULT_TARGETS.get(r, [])))
    need = int(args.overshoot * max(targets)) if targets else 0
    s = solver(args)

    ci = None
    if vec.exists():
        z = np.load(vec)
        ci = selected_ci._as_SCIvector(z["c"], (z["sa"], z["sb"]))
    done = {g["select_cutoff"] for g in rec["grow"]}
    print(f"r={r:.3f} A: targets {targets}, grow until dim >= {need:,}", flush=True)

    for cut in CUTOFFS:
        if ci is not None and ci.size >= need:
            break
        if cut in done:
            continue
        if time.time() > deadline:
            print("  time budget reached; rerun to resume", flush=True)
            return rec
        t = time.time()
        s.select_cutoff = cut
        s.ci_coeff_cutoff = cut
        e, ci = s.kernel(m["h1"], m["h2"], norb, nelec, ci0=ci, ecore=m["ecore"])
        sa, sb = ci._strs
        s2 = ss(ci, norb, nelec)
        g = {"select_cutoff": cut, "n_alpha": len(sa), "n_beta": len(sb), "dim": int(ci.size),
             "E": float(e) - penalty(args, s2), "E_with_penalty": float(e), "S2": s2,
             "seconds": time.time() - t}
        rec["grow"].append(g)
        np.savez(vec, c=np.asarray(ci), sa=sa, sb=sb)
        save(out, rec)
        print(f"  grow cut={cut:.1e}  {len(sa)}x{len(sb)} = {ci.size:,}  E={g['E']:.6f}  "
              f"S2={g['S2']:.3f}  ({g['seconds']:.0f} s)", flush=True)

    if ci is None:
        return rec
    w = string_weights(ci)
    ranked = np.array(sorted(w, key=w.get, reverse=True), dtype=np.int64)
    have = {mm["target_dim"] for mm in rec["match"]}
    for tgt in targets:
        if tgt in have:
            continue
        n = int(round(np.sqrt(tgt)))
        if n > len(ranked):
            print(f"  target {tgt:,}: only {len(ranked)} strings available, skipped")
            continue
        if time.time() > deadline:
            print("  time budget reached; rerun to resume", flush=True)
            return rec
        t = time.time()
        strs = np.sort(ranked[:n])
        e, c = selected_ci.kernel_fixed_space(s, m["h1"], m["h2"], norb, nelec, (strs, strs),
                                              ci0=project(ci, strs), ecore=m["ecore"],
                                              tol=args.conv_tol, max_cycle=200)
        s2 = ss(c, norb, nelec)
        e = float(e) - penalty(args, s2)
        mm = {"target_dim": tgt, "n_strings": n, "dim": n * n, "E": e,
              "S2": s2, "weight_kept": float(sum(w[int(x)] for x in strs)),
              "seconds": time.time() - t}
        rec["match"].append(mm)
        save(out, rec)
        print(f"  match {n}^2 = {n*n:,}  E={e:.6f}  S2={mm['S2']:.3f}  ({mm['seconds']:.0f} s)",
              flush=True)
    return rec


def parse_targets(items):
    d = {}
    for it in items or []:
        r, dims = it.split(":")
        d[float(r)] = [int(x) for x in dims.split(",")]
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hams", default="results/sqd_N2_fc_cc-pvdz/hams")
    ap.add_argument("--r", type=float, nargs="+", default=[1.12, 4.0])
    ap.add_argument("--targets", nargs="*", help="r:dim1,dim2 (overrides the defaults for that r)")
    ap.add_argument("--overshoot", type=float, default=1.3,
                    help="grow until the SCI space is this many times the largest target")
    ap.add_argument("--singlet", action="store_true",
                    help="add a <S^2> penalty (singlet). Off by default, as in the SQD runs; results go to a _singlet file")
    ap.add_argument("--spin-shift", type=float, default=0.5)
    ap.add_argument("--conv-tol", type=float, default=1e-8)
    ap.add_argument("--time-budget-hours", type=float, default=None)
    ap.add_argument("--out", default="results/sci_baseline")
    a = ap.parse_args(argv)
    a.targets = parse_targets(a.targets)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    deadline = time.time() + 3600 * a.time_budget_hours if a.time_budget_hours else float("inf")
    for r in a.r:
        rec = run(r, a, deadline)
        for mm in rec["match"]:
            print(f"r={r:.3f}  dim={mm['dim']:,}  E_SCI={mm['E']:.6f}")


if __name__ == "__main__":
    main()
