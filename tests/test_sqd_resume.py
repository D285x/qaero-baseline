"""
Checkpoint/resume test for qaero.quantum.sqd.sqd_energy.

An SQD run interrupted after 3 iterations and resumed to 6 must give the same
energies and subspace dimensions as an uninterrupted 6-iteration run. Uses a small
N2 active space (10e, 12o) so it finishes in about a minute.

    python tests/test_sqd_resume.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qaero.quantum import active_space, sqd  # noqa: E402
from qaero.quantum.vqe import interaction_pairs  # noqa: E402

asp, _ = active_space.build(2.2, "cc-pvdz", ncas=12, nelecas=10)
qc = sqd.lucj_circuit(asp, interaction_pairs(asp.norb, "heavy-hex"), n_reps=1)
bits = sqd.add_bitflip_noise(sqd.sample_exact(qc, asp, 20000, seed=1), 0.02, seed=2)
kw = dict(samples_per_batch=60, num_batches=3, seed=7, energy_tol=1e-12)

with tempfile.TemporaryDirectory() as tmp:
    full, split = Path(tmp, "full.json"), Path(tmp, "split.json")
    _, h_full, d_full = sqd.sqd_energy(asp, bits, max_iterations=6, checkpoint=full, **kw)
    sqd.sqd_energy(asp, bits, max_iterations=3, checkpoint=split, **kw)
    assert json.loads(split.read_text())["carryover"], "checkpoint has no carryover strings"
    _, h_split, d_split = sqd.sqd_energy(asp, bits, max_iterations=6, checkpoint=split, **kw)

for a, b in zip(d_full, d_split):
    print(a["iteration"], f"{a['E']:.9f}  {b['E']:.9f}", a["subspace_dims"], b["subspace_dims"])
    assert a["subspace_dims"] == b["subspace_dims"], "subspace dimensions differ after resume"
diff = max(abs(x - y) for x, y in zip(h_full, h_split))
assert diff < 1e-9, f"energies differ after resume: {diff:.2e} Ha"
print(f"PASS: resumed run matches uninterrupted run (max |dE| = {diff:.1e} Ha)")
