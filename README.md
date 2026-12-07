# qaero-baseline

Classical baseline for the study *How accurate must quantum chemistry be for hypersonic heating prediction?*

The pipeline links a potential energy curve (PES) to post-shock flow predictions:

```
PES (PySCF / later VQE)  ->  r_e, omega_e, D0  ->  5-species air thermo + Park kinetics
                         ->  1D post-shock 2T relaxation  ->  Fay-Riddell stagnation heat flux
```

## Layout

| Path | Purpose |
|---|---|
| `qaero/chem/pes_reference.py` | CASSCF and SC-NEVPT2 (full valence) and CCSD(T) curves for N2 and O2; spectroscopic constants; optional FCIDUMP export of the active space for VQE |
| `qaero/flow/thermo.py` | Two-temperature thermodynamics; atomic formation enthalpies set from D0 |
| `qaero/flow/kinetics.py` | Park (1993) 5-reaction air, controlling temperature sqrt(T Tv), Millikan-White + Park vibrational relaxation |
| `qaero/flow/shock.py` | Steady 1D post-normal-shock relaxation (exact algebraic closure, Radau integrator) |
| `qaero/flow/equilibrium.py` | Gibbs equilibrium with the same thermo |
| `qaero/flow/heatflux.py` | Fay-Riddell (catalytic and non-catalytic wall) and Sutton-Graves |
| `scripts/run_shock.py` | Single case, profiles, summary JSON |
| `scripts/sensitivity.py` | Sweep of D0 error and its effect on T, Tv, relaxation length, heat flux |
| `qaero/quantum/active_space.py` | Active-space Hamiltonians (CAS(10,8) small space; frozen-core cc-pVDZ (10e,26o) for hardware) and CCSD amplitudes |
| `qaero/quantum/vqe.py` | LUCJ-VQE, exact fermionic simulation with ffsim, linear-method optimiser |
| `qaero/quantum/sqd.py` | LUCJ circuits, hardware transpilation, sample-based quantum diagonalization |
| `scripts/vqe_curve.py` | VQE potential curve, resumable, summary JSON for the flow solver |
| `scripts/sqd_hardware.py` | prepare / simulate / submit / status / retrieve / postprocess for IBM hardware |
| `scripts/save_ibm_account.py` | Stores the IBM API key locally through a hidden prompt |
| `tests/validate.py` | Conservation, equilibrium consistency, Cantera NASA-9 comparison, PES vs experiment |

## Setup

```
pip install -r requirements.txt
```

## Usage

```
python -m qaero.chem.pes_reference --system N2 --basis cc-pvdz
python -m qaero.chem.pes_reference --system N2 --basis cc-pvtz --no-ccsdt
python -m qaero.chem.pes_reference --system O2 --basis cc-pvdz
python -m qaero.chem.pes_reference --system N2 --fcidump fcidump/      # active-space Hamiltonians for VQE

python scripts/run_shock.py --u 7000 --T 247 --p 21.96 --Rn 1.0
python scripts/run_shock.py --pes-summary results/pes_N2_cc-pvtz_summary.json --method NEVPT2 --tag nevpt2_tz
python scripts/sensitivity.py --species N2 --mark results/pes_N2_cc-pvdz_summary.json results/pes_N2_cc-pvtz_summary.json
python tests/validate.py
```

## Quantum stage

### 1. Save the IBM account (once)
```
python scripts/save_ibm_account.py
```
Paste the API key only into this hidden prompt. Never put it in code, a notebook or git.

### 2. VQE on the simulator (no QPU time)
```
python scripts/vqe_curve.py --fast        # pipeline check, about 2 minutes
python scripts/vqe_curve.py --resume      # full curve, roughly 1 to 1.5 hours on a laptop CPU
```

### 3. SQD on IBM hardware (Open Plan: 10 QPU minutes per 28 days, no sessions)
```
python scripts/sqd_hardware.py prepare  --space fc               # transpile only, free
python scripts/sqd_hardware.py submit   --space fc --r 1.12      # dry run
python scripts/sqd_hardware.py submit   --space fc --r 1.12 --confirm   # pilot job
python scripts/sqd_hardware.py status   --space fc
python scripts/sqd_hardware.py retrieve --space fc               # prints QPU seconds used
python scripts/sqd_hardware.py submit   --space fc --confirm     # remaining 7 geometries
python scripts/sqd_hardware.py postprocess --space fc            # about 5 to 10 min per geometry on CPU
python scripts/run_shock.py --pes-summary results/sqd_N2_fc_cc-pvdz/summary_hw.json --method SQD --tag sqd_hw
```
Hardware circuits (frozen-core cc-pVDZ, 52 system qubits on ibm_kingston): about 1,640 two-qubit gates, two-qubit depth 104.

Local check without hardware: `python scripts/sqd_hardware.py simulate --space small` (exact sampling plus synthetic bit-flip noise).

### Quantum-stage findings so far
* LUCJ initialised from CCSD (not optimised) is about 99.8 % Hartree-Fock when sampled noise-free, so noiseless SQD in the small space stalls 17 to 83 mHa above exact. Noise plus configuration recovery widens the sampled support: with 3 % synthetic bit flips SQD is within 0.2 to 4 mHa of CASCI. In a 3,136-determinant space this approaches exact diagonalization, which is why the hardware runs use the 52-qubit space.
* LUCJ-VQE (n_reps = 2, RHF orbitals) sits 5.7 mHa above CASCI at equilibrium and 12.9 mHa at 2.0 Å: the error grows as the bond stretches, which feeds directly into D0.

## Validation status

* Conservation residuals at machine precision (below 2e-15).
* Relaxed end state equals the model's own equilibrium to below 1e-8 K, so kinetics and thermodynamics are consistent.
* Equilibrium shock temperature within 0.4 % of Cantera with NASA-9 thermodynamics (7 and 5 km/s cases).
* Fay-Riddell catalytic heat flux within 7 to 9 % of the Sutton-Graves correlation.
* NEVPT2 D0 error for N2: -1.02 eV (cc-pVDZ), -0.36 eV (cc-pVTZ). Basis-set incompleteness dominates.

## First results (u = 7 km/s, 60 km, Rn = 1 m)

Local sensitivity to D0(N2), percent change per eV:

| Quantity | % per eV |
|---|---|
| Equilibrium post-shock T | 7.7 |
| Peak Tv | 3.3 |
| Relaxation length | 10.9 |
| Heat flux, catalytic wall | 0.5 |
| Heat flux, non-catalytic wall | 8.1 |

Catalytic-wall convective heating is nearly blind to D0 because the dissociation energy is returned at the wall. The non-catalytic wall case, the shock-layer temperature and the relaxation length carry the sensitivity. The paper's error threshold should be stated for those quantities, and radiative heating (strongly temperature dependent) is the natural extension.

## Known limitations

* Harmonic vibration, no electronic excitation (source of the 0.4 % offset from NASA-9).
* Non-preferential vibration-dissociation coupling; Tv overshoots T behind the peak. A preferential model (e.g. Treanor-Marrone) is a planned upgrade.
* Sutherland viscosity at the boundary-layer edge; constant Pr and Le.
* Formation enthalpy of NO held fixed when D0(N2) or D0(O2) is changed.

## References

* C. Park, J. Thermophys. Heat Transfer 7(3), 1993 (kinetics, relaxation correction).
* R. C. Millikan and D. R. White, J. Chem. Phys. 39, 1963.
* J. A. Fay and F. R. Riddell, J. Aeronaut. Sci. 25(2), 1958.
* K. Sutton and R. A. Graves, NASA TR R-376, 1971.
* C. Angeli et al., J. Chem. Phys. 114, 2001 (NEVPT2).
