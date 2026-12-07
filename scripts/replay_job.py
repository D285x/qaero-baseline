"""
Resubmit the exact transpiled circuit of an earlier IBM job, so the new job is a true
replicate (same gates, same physical qubits, same shots). Re-transpiling cannot guarantee
this: optimization level 3 is stochastic and uses the current calibration.

Check only (spends nothing):
    python scripts/replay_job.py --job dc0ictdhdvas73bjiafg --src-account default-ibm-quantum-platform --account qaero_3 --tag kingston5
Submit (spends about 30 s of QPU time):
    add --confirm
Then retrieve and post-process with the usual commands and the same --tag.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2


def stats(c):
    ops = c.count_ops()
    return dict(n_qubits=c.num_qubits, depth=c.depth(),
                two_qubit_gates=int(sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx", "rzz"))),
                two_qubit_depth=c.depth(lambda i: i.operation.num_qubits == 2))


def cz_errors(props, pairs):
    out = []
    for q in pairs:
        try:
            out.append(props.gate_error("cz", list(q)))
        except Exception:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, help="original job ID")
    ap.add_argument("--src-account", required=True, help="account that owns the original job")
    ap.add_argument("--account", required=True, help="account to submit the replicate on")
    ap.add_argument("--tag", required=True, help="run folder suffix, e.g. kingston5")
    ap.add_argument("--src-dir", default="results/sqd_N2_fc_cc-pvdz", help="folder holding the original hams/")
    ap.add_argument("--confirm", action="store_true")
    a = ap.parse_args()

    src_job = QiskitRuntimeService(name=a.src_account).job(a.job)
    prog = src_job.inputs["quantum_program"]
    orig = prog.items[0].circuit
    shots = int(prog.shots)
    bname = src_job.backend().name
    be = QiskitRuntimeService(name=a.account).backend(bname)
    st = stats(orig)
    print(f"Original {a.job} on {bname}: {st}, shots {shots}")

    # 1. every instruction must still be supported on the same physical qubits today
    tgt, bad = be.target, []
    for inst in orig.data:
        name = inst.operation.name
        if name == "barrier":
            continue
        qs = tuple(orig.find_bit(q).index for q in inst.qubits)
        if not tgt.instruction_supported(operation_name=name, qargs=qs):
            bad.append((name, qs))
    print(f"Instructions not supported on {bname} today: {len(set(bad))} {sorted(set(bad))[:10]}")

    # 2. calibration then and now on the couplers the circuit uses (informational)
    pairs = sorted({tuple(orig.find_bit(q).index for q in i.qubits)
                    for i in orig.data if i.operation.num_qubits == 2})
    try:
        now = cz_errors(be.properties(), pairs)
        then = cz_errors(be.properties(datetime=src_job.creation_date), pairs)
        if now and then:
            print(f"Median CZ error on the {len(pairs)} couplers: then {np.median(then):.2e}, now {np.median(now):.2e}")
    except Exception as exc:
        print("Calibration comparison unavailable:", exc)

    if bad:
        raise SystemExit("Not a replicate: some instructions are no longer supported. Nothing submitted.")
    print("Replicate check passed: identical circuit, all instructions supported on the same qubits.")
    if not a.confirm:
        print("Dry run. Add --confirm to submit.")
        return

    rkey = "r_4.0000"
    d = Path(f"{a.src_dir}_{a.tag}")
    (d / "hams").mkdir(parents=True, exist_ok=True)
    (d / "bits").mkdir(exist_ok=True)
    src_ham = Path(a.src_dir) / "hams" / f"{rkey}.npz"
    if src_ham.exists() and not (d / "hams" / src_ham.name).exists():
        shutil.copy2(src_ham, d / "hams" / src_ham.name)   # identical Hamiltonian for post-processing
    job = SamplerV2(mode=be).run([orig], shots=shots)
    rec = {rkey: dict(r=4.0, job_id=job.job_id(), backend=bname, shots=shots, n_reps=1,
                      submitted=time.strftime("%Y-%m-%d %H:%M:%S"), replay_of=a.job, **st)}
    (d / "jobs.json").write_text(json.dumps(rec, indent=2))
    print(f"Submitted replicate {job.job_id()}; saved {d / 'jobs.json'}")


if __name__ == "__main__":
    main()
