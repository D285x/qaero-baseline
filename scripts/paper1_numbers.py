"""Collect every number quoted in the Paper 1 rewrite from results/ (SQD caches, SCI baseline,
DMRG reference) into results/paper1_numbers.json, and print a summary."""
import glob, json, statistics as st
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1] / "results"
HA = 27.211386245988
dm = {float(k): v["E_extrap"] for k, v in json.loads((R / "dmrg_N2_fc_cc-pvdz.json").read_text())["geometries"].items()}
def sqd(folder, r):
    f = R / folder / "sqd_cache" / f"r_{r:.4f}_spb300_nb3_it12.json"
    if not f.exists(): return None
    d = json.loads(f.read_text())
    its = d.get("iterations") or []
    h = [x["E"] for x in its] or d.get("history", [])
    dims = [max(x.get("subspace_dims", [0]) or [0]) for x in its]
    return dict(E=d["E_SQD"], err=1e3*(d["E_SQD"]-dm[r]), hist=h, n=len(h), dim=dims[-1] if dims else None,
                hist_err=[1e3*(e-dm[r]) for e in h])
runs = {"kingston": "sqd_N2_fc_cc-pvdz", "kingston2": "sqd_N2_fc_cc-pvdz_kingston2", "fez": "sqd_N2_fc_cc-pvdz_fez",
        "fez2": "sqd_N2_fc_cc-pvdz_fez2", "marrakesh": "sqd_N2_fc_cc-pvdz_marrakesh",
        "ctl2026": "sqd_N2_fc_cc-pvdz_marginal", "ctl2027": "sqd_N2_fc_cc-pvdz_marginal_seed2027",
        "ctl2028": "sqd_N2_fc_cc-pvdz_marginal_seed2028",
        "ctl2029": "sqd_N2_fc_cc-pvdz_marginal_seed2029", "ctl2030": "sqd_N2_fc_cc-pvdz_marginal_seed2030",
        "ctl2031": "sqd_N2_fc_cc-pvdz_marginal_seed2031",
        "boot0": "sqd_N2_fc_cc-pvdz_boot0", "boot1": "sqd_N2_fc_cc-pvdz_boot1", "boot2": "sqd_N2_fc_cc-pvdz_boot2"}
out = {"sqd": {}}
for name, folder in runs.items():
    for r in (0.98, 1.04, 1.08, 1.12, 1.16, 1.24, 1.7, 4.0):
        v = sqd(folder, r)
        if v: out["sqd"][f"{name}@{r}"] = v
for k, v in out["sqd"].items():
    h = v["hist_err"]
    print(f"{k:16s} err={v['err']:7.2f}  n={v['n']:2d} dim={v['dim']}  it1={h[0] if h else None}  it4={h[3] if len(h)>3 else None}")
def stats(keys):
    xs = [out["sqd"][k]["err"] for k in keys if k in out["sqd"]]
    return dict(values=xs, mean=st.mean(xs), sd=st.stdev(xs) if len(xs) > 1 else None)
out["controls_4.0"] = stats(["ctl2026@4.0", "ctl2027@4.0", "ctl2028@4.0", "ctl2029@4.0", "ctl2030@4.0", "ctl2031@4.0"])
out["controls_1.7"] = stats(["ctl2026@1.7", "ctl2027@1.7"])
from scipy import stats as sps
c4 = out["controls_4.0"]; n4 = len(c4["values"])
hw4 = sps.t.ppf(0.975, n4 - 1) * c4["sd"] * (1 + 1 / n4) ** 0.5
c4["PI95"] = [c4["mean"] - hw4, c4["mean"] + hw4]
c4["z"] = {k: (out["sqd"][f"{k}@4.0"]["err"] - c4["mean"]) / c4["sd"] for k in ("kingston", "kingston2", "fez", "fez2", "marrakesh")}
low = [out["sqd"][f"{k}@4.0"]["err"] for k in ("fez", "fez2", "marrakesh")]
c4["welch_p_fez_marrakesh"] = float(sps.ttest_ind(low, c4["values"], equal_var=False).pvalue)
c4["mwu_p_fez_marrakesh_less"] = float(sps.mannwhitneyu(low, c4["values"], alternative="less").pvalue)
c4["dims"] = [out["sqd"][k]["dim"] for k in ["ctl2026@4.0", "ctl2027@4.0", "ctl2028@4.0", "ctl2029@4.0", "ctl2030@4.0", "ctl2031@4.0"]]
out["controls_1.12"] = stats(["ctl2026@1.12", "ctl2027@1.12"])
out["boot_1.12"] = stats(["boot0@1.12", "boot1@1.12", "boot2@1.12"])
print({k: out[k] for k in ("controls_4.0", "controls_1.12", "controls_1.7", "boot_1.12")})
# D0 helpers (same conventions as the paper: quartic over the 7 bound points, E(4.0) limit, ZPE 0.146 eV for SQD)
r7 = np.array([0.98, 1.04, 1.08, 1.12, 1.16, 1.24, 1.7])
def emin(E):
    p = np.polyfit(r7, E, 4); rr = np.roots(np.polyder(p)); rr = rr[np.isreal(rr)].real; rr = rr[(rr > 1.0) & (rr < 1.25)]
    return float(np.polyval(p, rr[0])), float(rr[0]), p
Ek = np.array([out["sqd"][f"kingston@{r}"]["E"] for r in r7])
Emk, rek, _ = emin(Ek)
off = Emk - out["sqd"]["kingston@1.12"]["E"]          # kingston offset Emin - E(1.12)
ZPE = 0.146
def D0_two(E112, E4): return (E4 - (E112 + off)) * HA - ZPE
out["D0"] = {"kingston": (out["sqd"]["kingston@4.0"]["E"] - Emk) * HA - ZPE, "offset_mHa": 1e3*off}
for nm, a, b in (("kingston2", "kingston@1.12", "kingston2@4.0"), ("fez", "fez@1.12", "fez@4.0"), ("fez2", "fez@1.12", "fez2@4.0"),
                 ("marrakesh", "marrakesh@1.12", "marrakesh@4.0")):
    out["D0"][nm] = D0_two(out["sqd"][a]["E"], out["sqd"][b]["E"])
cm112 = st.mean([out["sqd"][k]["E"] for k in ("ctl2026@1.12", "ctl2027@1.12")])
cE4 = [out["sqd"][k]["E"] for k in ["ctl2026@4.0", "ctl2027@4.0", "ctl2028@4.0", "ctl2029@4.0", "ctl2030@4.0", "ctl2031@4.0"]]
out["D0"]["controls_each"] = [D0_two(cm112, e) for e in cE4]
out["D0"]["controls_mean"] = D0_two(cm112, st.mean(cE4))
# SCI
sci = {}
for f in sorted(glob.glob(str(R / "sci_baseline" / "sci_*.json"))):
    d = json.loads(Path(f).read_text()); sci[Path(f).stem] = d
def sci_E(r, dim=None, singlet=False):
    d = sci[f"sci_{r:.4f}" + ("_singlet" if singlet else "")]
    ms = d["match"]
    m = [x for x in ms if dim is None or x["target_dim"] == dim]
    return m[0]
kdims = {r: out["sqd"][f"kingston@{r}"]["dim"] for r in r7.tolist() + [4.0]}
out["sci"] = {}
for r in r7.tolist() + [4.0]:
    m = sci_E(r, kdims[r]) if kdims[r] else sci_E(r)
    out["sci"][r] = dict(E=m["E"], err=1e3*(m["E"]-dm[r]), dim=m["dim"], S2=m["S2"])
    print(f"SCI r={r}: dim={m['dim']} err={1e3*(m['E']-dm[r]):.2f} S2={m['S2']:.3f}")
s4 = sci_E(4.0, singlet=True); out["sci_singlet_4.0"] = dict(E=s4["E"], err=1e3*(s4["E"]-dm[4.0]), S2=s4["S2"], dim=s4["dim"])
Es = np.array([out["sci"][r]["E"] for r in r7]); Ems, res, p = emin(Es)
bohr = 0.529177210903; mu = 14.0030740048/2*1822.888486
def we(p, re): k = np.polyval(np.polyder(p, 2), re) * bohr**2; return float(np.sqrt(k/mu) * 219474.6313632)
Ed = np.array([dm[r] for r in r7]); Emd, red, pd = emin(Ed)
out["sci_const"] = dict(re=res, we=we(p, res), De=(out["sci"][4.0]["E"]-Ems)*HA)
out["sci_const"]["D0"] = out["sci_const"]["De"] - out["sci_const"]["we"]/2/8065.544
out["sci_const"]["D0_singlet_limit"] = (s4["E"]-Ems)*HA - out["sci_const"]["we"]/2/8065.544
out["dmrg_const"] = dict(re=red, we=we(pd, red), De=(dm[4.0]-Emd)*HA); out["dmrg_const"]["D0"] = out["dmrg_const"]["De"] - out["dmrg_const"]["we"]/2/8065.544
out["sci_time_s"] = {k: sum(g["seconds"] for g in d["grow"]) + sum(m["seconds"] for m in d["match"]) for k, d in sci.items()}
print(json.dumps({k: out[k] for k in ("D0", "sci_const", "dmrg_const", "sci_singlet_4.0", "sci_time_s")}, indent=1))
(R / "paper1_numbers.json").write_text(json.dumps(out, indent=1, default=float))
