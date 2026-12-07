"""
Two-temperature thermodynamics for 5-species air (N2, O2, NO, N, O).

Model
-----
* Translation + rotation fully excited at T (cp = 7/2 R for molecules, 5/2 R for atoms).
* Vibration at Tv: harmonic oscillator (default) or anharmonic (Morse-type levels
  G(v) = we(v+1/2) - wexe(v+1/2)^2, truncated at D0), selected by AirModel.vib_model.
* Electronic excitation: neglected by default; AirModel.electronic=True adds the low
  electronic levels of all five species, carried at Tv (Park's two-temperature convention).
* Enthalpies referenced to 0 K. Atomic formation enthalpies are set from the
  molecular dissociation energies D0, so a D0 computed by VQE / NEVPT2 enters the
  thermochemistry and the equilibrium constants consistently.

All quantities SI unless stated. Species order: N2, O2, NO, N, O.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

R_U = 8.314462618          # J/(mol K)
K_B = 1.380649e-23         # J/K
N_A = 6.02214076e23        # 1/mol
EV_TO_J_PER_MOL = 96485.33212
CM1_TO_K = 1.438776877     # hc/k in cm K

SPECIES = ("N2", "O2", "NO", "N", "O")
IDX = {s: i for i, s in enumerate(SPECIES)}
MOLECULES = (0, 1, 2)
ATOMS = (3, 4)

# Molar masses, kg/mol
M = np.array([28.0134, 31.9988, 30.0061, 14.0067, 15.9994]) * 1e-3

# Elemental composition: rows species, cols (N, O)
ELEM = np.array([[2, 0], [0, 2], [1, 1], [1, 0], [0, 1]], dtype=float)

# Standard entropy at 298.15 K, 1 bar (JANAF), J/(mol K)
S298 = np.array([191.609, 205.147, 210.758, 153.300, 161.059])
T_REF = 298.15
THETA_D_PARK = np.array([113200.0, 59500.0, 75500.0])   # K, Park (1993) N2, O2, NO dissociation
P_REF = 1.0e5


@dataclass(frozen=True)
class AirModel:
    """Parameters that a quantum-chemistry calculation can override."""

    D0_N2_eV: float = 9.7537     # 941.1 kJ/mol, experimental
    D0_O2_eV: float = 5.1156     # 493.6 kJ/mol, experimental
    hf_NO_kJmol: float = 89.775  # 0 K formation enthalpy of NO, kept fixed
    theta_v: tuple = (3393.5, 2273.5, 2739.7)  # K, from omega_e of N2, O2, NO
    kd_N2_factor: float = 1.0    # multiplier on the Park N2 dissociation rate (rate-uncertainty studies)
    # Activation temperatures of the Park dissociation rates. Park's Arrhenius fits come with
    # their own theta_d (113 200, 59 500, 75 500 K), fitted to rate data. By default they are kept
    # fixed, so a D0 from quantum chemistry changes only the thermochemistry (formation enthalpies,
    # equilibrium constants, hence backward rates). Set rate_theta_from_D0=True to also move the
    # forward-rate exponent with D0 (the earlier behaviour, which mixes a rate error into a
    # thermochemistry error).
    rate_theta_from_D0: bool = False
    # Robustness options (defaults reproduce the paper's baseline model).
    vib_model: str = "harmonic"          # "harmonic" | "anharmonic"
    electronic: bool = False             # include electronic levels at Tv
    vd_coupling: str = "nonpreferential" # "nonpreferential" | "preferential"
    vd_alpha: float = 0.3                # preferential: vibrational energy removed per dissociation = alpha * D0
    kex_factor: float = 1.0              # multiplier on both Zeldovich exchange rates
    tau_factor: float = 1.0              # multiplier on Millikan-White relaxation times

    # ----- derived -----
    @property
    def hf_molar(self) -> np.ndarray:
        """0 K formation enthalpy per species, J/mol."""
        hN = 0.5 * self.D0_N2_eV * EV_TO_J_PER_MOL
        hO = 0.5 * self.D0_O2_eV * EV_TO_J_PER_MOL
        return np.array([0.0, 0.0, self.hf_NO_kJmol * 1e3, hN, hO])

    @property
    def D0_NO_eV(self) -> float:
        hf = self.hf_molar
        return (hf[3] + hf[4] - hf[2]) / EV_TO_J_PER_MOL

    @property
    def theta_d(self) -> np.ndarray:
        """Dissociation temperatures D0/k for N2, O2, NO (K)."""
        return np.array([self.D0_N2_eV, self.D0_O2_eV, self.D0_NO_eV]) * EV_TO_J_PER_MOL / R_U

    @property
    def theta_d_rate(self) -> np.ndarray:
        """Activation temperatures used in the forward dissociation rates (K)."""
        return self.theta_d if self.rate_theta_from_D0 else THETA_D_PARK

    def with_D0(self, D0_N2_eV=None, D0_O2_eV=None) -> "AirModel":
        return replace(
            self,
            D0_N2_eV=self.D0_N2_eV if D0_N2_eV is None else D0_N2_eV,
            D0_O2_eV=self.D0_O2_eV if D0_O2_eV is None else D0_O2_eV,
        )

    def with_omega(self, omega_N2_cm1=None, omega_O2_cm1=None) -> "AirModel":
        tv = list(self.theta_v)
        if omega_N2_cm1 is not None:
            tv[0] = omega_N2_cm1 * CM1_TO_K
        if omega_O2_cm1 is not None:
            tv[1] = omega_O2_cm1 * CM1_TO_K
        return replace(self, theta_v=tuple(tv))


# ---------------------------------------------------------------------------
# Per-species molar properties
# ---------------------------------------------------------------------------
CP_TR = np.array([3.5, 3.5, 3.5, 2.5, 2.5]) * R_U   # J/(mol K)
EV_TO_CM1 = 8065.54394

# Spectroscopic constants (cm^-1), Huber and Herzberg: we, wexe for N2, O2, NO
ANHARM = ((2358.57, 14.324), (1580.19, 11.98), (1904.20, 14.075))

# Low electronic levels (energy K, degeneracy), JANAF / NIST ASD / Huber-Herzberg
ELEC_LEVELS = (
    ((0.0, 1), (72231.5, 3), (85778.0, 6), (86050.0, 6), (95351.0, 3)),           # N2
    ((0.0, 3), (11392.0, 2), (18985.0, 1), (47560.0, 1), (49912.0, 6)),           # O2
    ((0.0, 2), (174.2, 2), (55308.0, 8), (63257.0, 2)),                            # NO
    ((0.0, 4), (27658.0, 10), (41495.0, 6)),                                       # N
    ((0.0, 5), (227.7, 3), (326.6, 1), (22830.0, 5), (48620.0, 1)),                # O
)


def _levels_stats(E, g, T):
    """Energy (J/mol), cv (J/mol/K) and entropy (J/mol/K) of a level set at T."""
    E = np.asarray(E, float); g = np.asarray(g, float)
    T = max(T, 1.0)
    w = g * np.exp(-np.minimum(E / T, 700.0))
    Q = w.sum(); e1 = (w * E).sum() / Q; e2 = (w * E * E).sum() / Q
    e = R_U * e1
    cv = R_U * (e2 - e1 * e1) / T**2
    s = R_U * (np.log(Q) + e1 / T)
    return e, cv, s


def _vib_levels(model: AirModel, k: int):
    we, wexe = ANHARM[k]
    D0 = (model.D0_N2_eV, model.D0_O2_eV, model.D0_NO_eV)[k] * EV_TO_CM1
    v = np.arange(0, 200)
    G = we * (v + 0.5) - wexe * (v + 0.5) ** 2
    G = G - G[0]
    keep = (G < D0) & (np.diff(np.concatenate([[-1.0], G])) > 0)
    return G[keep] * CM1_TO_K


def internal_molar(model: AirModel, T):
    """Internal (vibrational + electronic) energy, cv and entropy per species at T."""
    e = np.zeros(5); cv = np.zeros(5); s = np.zeros(5)
    T = max(T, 1.0)
    th = np.asarray(model.theta_v)
    for k in range(3):
        if model.vib_model == "harmonic":
            x = min(th[k] / T, 700.0)
            e[k] = R_U * th[k] / np.expm1(x)
            cv[k] = R_U * x**2 * np.exp(x) / np.expm1(x) ** 2
            s[k] = R_U * (x / np.expm1(x) - np.log1p(-np.exp(-x)))
        elif model.vib_model == "anharmonic":
            Ev = _vib_levels(model, k)
            e[k], cv[k], s[k] = _levels_stats(Ev, np.ones_like(Ev), T)
        else:
            raise ValueError(model.vib_model)
    if model.electronic:
        for k in range(5):
            E, g = zip(*ELEC_LEVELS[k])
            ee, cc, ss = _levels_stats(E, g, T)
            e[k] += ee; cv[k] += cc; s[k] += ss
    return e, cv, s


def ev_molar(model: AirModel, Tv) -> np.ndarray:
    """Internal energy carried at Tv per mole, J/mol, shape (5,)."""
    return internal_molar(model, Tv)[0]


def cv_vib_molar(model: AirModel, Tv) -> np.ndarray:
    return internal_molar(model, Tv)[1]


def h_molar(model: AirModel, T, Tv) -> np.ndarray:
    """Species enthalpy per mole (0 K reference incl. formation), J/mol."""
    return CP_TR * T + ev_molar(model, Tv) + model.hf_molar


def s_molar(model: AirModel, T, p=P_REF) -> np.ndarray:
    """Species entropy at thermal equilibrium (Tv = T), J/(mol K), at pressure p."""
    s_int = internal_molar(model, T)[2] - internal_molar(model, T_REF)[2]
    return S298 + CP_TR * np.log(T / T_REF) + s_int - R_U * np.log(p / P_REF)


def g0_molar(model: AirModel, T) -> np.ndarray:
    """Standard-state Gibbs energy per mole at 1 bar, J/mol."""
    return h_molar(model, T, T) - T * s_molar(model, T)


# ---------------------------------------------------------------------------
# Mixture properties (mass basis)
# ---------------------------------------------------------------------------
def r_mix(Y) -> float:
    return R_U * np.sum(Y / M)


def h_mix(model: AirModel, Y, T, Tv) -> float:
    return float(np.sum(Y * h_molar(model, T, Tv) / M))


def ev_mix(model: AirModel, Y, Tv) -> float:
    return float(np.sum(Y * ev_molar(model, Tv) / M))


def cp_tr_mix(Y) -> float:
    return float(np.sum(Y * CP_TR / M))


def tv_from_ev(model: AirModel, Y, ev_target, Tv_guess=1000.0) -> float:
    """Invert mixture vibrational energy for Tv (Newton with safeguards)."""
    if ev_target <= 0.0:
        return 1.0
    Tv = max(Tv_guess, 50.0)
    for _ in range(60):
        f = ev_mix(model, Y, Tv) - ev_target
        df = float(np.sum(Y * cv_vib_molar(model, Tv) / M))
        if df <= 0:
            Tv *= 1.5
            continue
        step = f / df
        Tv_new = Tv - step
        if Tv_new <= 0.2 * Tv:
            Tv_new = 0.2 * Tv
        if abs(Tv_new - Tv) < 1e-9 * Tv:
            return Tv_new
        Tv = Tv_new
    return Tv


AIR_Y = np.array([0.767, 0.233, 0.0, 0.0, 0.0])
