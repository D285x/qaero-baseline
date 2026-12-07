"""
Separate the two ways a D0(N2) error can enter the flow model.

thermo : D0 sets the formation enthalpy of N, hence equilibrium constants and backward
         rates; Park's forward-rate activation temperature stays at its fitted value.
rate   : D0 moves only the activation temperature of Park's forward N2 dissociation rate;
         the thermochemistry stays at the experimental D0.
both   : the earlier model, where D0 moved both at once.

    python scripts/d0_channels.py
Output: results/d0_channels.json
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from qaero.flow import AirModel, Freestream
from qaero.flow import thermo as th
from run_shock import run_case

KEYS = ("T_eq", "Tv_peak", "L_relax_m", "q_FR_catalytic_Wm2", "q_FR_noncatalytic_Wm2")
FS = Freestream(u=7000.0, T=247.0, p=21.96)
EXP = AirModel().D0_N2_eV


@dataclass(frozen=True)
class RateOnly(AirModel):
    """Experimental thermochemistry; forward N2 rate exponent from D0_rate_N2_eV."""
    D0_rate_N2_eV: float = EXP

    @property
    def theta_d_rate(self):
        t = th.THETA_D_PARK.copy()
        t[0] = th.THETA_D_PARK[0] * self.D0_rate_N2_eV / EXP
        return t


def summary(model):
    _, s = run_case(model, FS, 1.0, x_end=0.5)
    return np.array([s[k] for k in KEYS])


def main():
    base = summary(AirModel())
    out = {"freestream_u": FS.u, "keys": list(KEYS), "reference": dict(zip(KEYS, base.tolist())), "cases": {}}
    for label, d0 in (("SQD_hw", 10.59), ("NEVPT2_DZ", 8.74), ("plus_0p1eV", EXP + 0.1)):
        rows = {
            "thermo": summary(AirModel(D0_N2_eV=d0)),
            "rate": summary(RateOnly(D0_rate_N2_eV=d0)),
            "both": summary(AirModel(D0_N2_eV=d0, rate_theta_from_D0=True)),
        }
        out["cases"][label] = {"D0_eV": d0, **{k: dict(zip(KEYS, ((v - base) / base * 100).tolist()))
                                                for k, v in rows.items()}}
        print(f"\n{label} (D0 = {d0:.3f} eV), percent change against experimental D0")
        for k, v in rows.items():
            print(f"  {k:<7}" + "  ".join(f"{n}={p:+7.2f}%" for n, p in zip(KEYS, (v - base) / base * 100)))
    Path("results/d0_channels.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
