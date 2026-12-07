"""
Steady 1D post-normal-shock relaxation in two-temperature, 5-species air.

Conservation (x measured from the shock):
    rho*u            = m          (const)
    p + rho*u^2      = P          (const)
    h + u^2/2        = H          (const)
    m dY_s/dx        = omega_s
    m de_v/dx        = Q_TV + sum_s omega_s e_v,s(Tv)     (non-preferential coupling)

Given (Y, e_v) the algebraic closure for u is a quadratic, solved exactly
(subsonic root). The shock itself is a frozen jump: Y and e_v unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from . import kinetics as kin
from . import thermo as th


@dataclass
class Freestream:
    u: float                 # m/s
    T: float                 # K
    p: float                 # Pa
    Y: np.ndarray = None

    def __post_init__(self):
        if self.Y is None:
            self.Y = th.AIR_Y.copy()

    @property
    def rho(self):
        return self.p / (th.r_mix(self.Y) * self.T)


@dataclass
class ShockResult:
    x: np.ndarray
    T: np.ndarray
    Tv: np.ndarray
    p: np.ndarray
    rho: np.ndarray
    u: np.ndarray
    Y: np.ndarray            # shape (5, n)
    invariants: dict
    frozen: dict

    def relaxation_length(self, frac=0.05):
        """Distance where T - T_end drops below frac*(T_frozen - T_end)."""
        g = np.abs(self.T - self.T[-1]) - abs(frac * (self.T[0] - self.T[-1]))
        i = int(np.argmax(g < 0))            # first point inside the band
        if i == 0:
            return 0.0
        # linear interpolation in log(x) between points i-1 and i
        x0, x1 = max(self.x[i - 1], 1e-12), self.x[i]
        w = g[i - 1] / (g[i - 1] - g[i])
        return float(np.exp(np.log(x0) + w * (np.log(x1) - np.log(x0))))

    def to_csv(self, path):
        hdr = "x_m,T_K,Tv_K,p_Pa,rho_kgm3,u_ms," + ",".join(f"Y_{s}" for s in th.SPECIES)
        data = np.column_stack([self.x, self.T, self.Tv, self.p, self.rho, self.u, self.Y.T])
        np.savetxt(path, data, delimiter=",", header=hdr, comments="")


class ShockRelaxation:
    def __init__(self, model: th.AirModel, fs: Freestream, ta_exponent=0.5):
        self.model = model
        self.fs = fs
        self.a = ta_exponent
        rho1 = fs.rho
        self.m = rho1 * fs.u
        self.P = fs.p + rho1 * fs.u**2
        self.H = th.h_mix(model, fs.Y, fs.T, fs.T) + 0.5 * fs.u**2

    # --- algebraic closure ---------------------------------------------------
    def state(self, Y, ev, Tv_guess=1000.0):
        Y = np.clip(Y, 0.0, None)
        Y = Y / Y.sum()
        R = th.r_mix(Y)
        cp = th.cp_tr_mix(Y)
        hchem = float(np.sum(Y * self.model.hf_molar / th.M))
        A = 0.5 - cp / R
        B = cp * self.P / (self.m * R)
        C = ev + hchem - self.H
        disc = B * B - 4 * A * C
        if disc < 0:
            raise RuntimeError("No real solution for u (thermal choking)")
        r1 = (-B + np.sqrt(disc)) / (2 * A)
        r2 = (-B - np.sqrt(disc)) / (2 * A)
        roots = [r for r in (r1, r2) if r > 0]
        u = min(roots)                                   # subsonic branch
        rho = self.m / u
        p = self.P - self.m * u
        T = p / (rho * R)
        Tv = th.tv_from_ev(self.model, Y, ev, Tv_guess)
        return Y, u, rho, p, T, Tv

    def frozen_jump(self):
        ev1 = th.ev_mix(self.model, self.fs.Y, self.fs.T)
        Y, u, rho, p, T, Tv = self.state(self.fs.Y, ev1, self.fs.T)
        return dict(u=u, rho=rho, p=p, T=T, Tv=Tv, ev=ev1)

    # --- ODE right-hand side --------------------------------------------------
    def _rhs(self, x, z):
        Y, ev = z[:5], z[5]
        Y, u, rho, p, T, Tv = self.state(Y, ev, self._tv_last)
        self._tv_last = Tv
        w, diss = kin.production_rates(self.model, rho, Y, T, Tv, self.a, return_diss=True)
        q = kin.q_tv(self.model, rho, Y, T, Tv, p)
        evs_molar = th.ev_molar(self.model, Tv)
        evs = evs_molar / th.M
        dY = w / self.m
        dev_chem = np.sum(w * evs)
        if self.model.vd_coupling == "preferential":
            # replace the average energy removed by dissociation with alpha * D0 per molecule
            D0J = np.array([self.model.D0_N2_eV, self.model.D0_O2_eV, self.model.D0_NO_eV]) * th.EV_TO_J_PER_MOL
            dev_chem += np.sum(diss * (evs_molar[:3] - self.model.vd_alpha * D0J))
        elif self.model.vd_coupling != "nonpreferential":
            raise ValueError(self.model.vd_coupling)
        dev = (q + dev_chem) / self.m
        return np.concatenate([dY, [dev]])

    def solve(self, x_end=0.1, n_out=600, x_first=1e-9, rtol=1e-7, atol=1e-12):
        fr = self.frozen_jump()
        self._tv_last = fr["Tv"]
        z0 = np.concatenate([self.fs.Y, [fr["ev"]]])
        x_eval = np.concatenate([[0.0], np.geomspace(x_first, x_end, n_out)])
        sol = solve_ivp(self._rhs, (0.0, x_end), z0, method="Radau",
                        t_eval=x_eval, rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        n = sol.t.size
        out = {k: np.zeros(n) for k in ("T", "Tv", "p", "rho", "u")}
        Ys = np.zeros((5, n))
        tv = fr["Tv"]
        for i in range(n):
            Y, u, rho, p, T, tv = self.state(sol.y[:5, i], sol.y[5, i], tv)
            out["T"][i], out["Tv"][i], out["p"][i] = T, tv, p
            out["rho"][i], out["u"][i] = rho, u
            Ys[:, i] = Y
        return ShockResult(x=sol.t, Y=Ys, invariants=dict(m=self.m, P=self.P, H=self.H),
                           frozen=fr, **out)
