"""
Build the four figures of the AIAA manuscript (docs/paper_aiaa/figures) from the
saved results, following the AIAA journal figure guidelines:

  * sized for the 3.25 in column (single panel) or 6.5 in page width (two panels),
  * all lettering 8.5 pt at final size, one font family matching the Times text,
  * line weights well above 0.28 pt, distinct markers so curves survive grayscale,
  * no titles inside the figure; panels labelled a) and b) only,
  * SI units throughout.

Inputs (all under results/):
  sensitivity_N2_u7000.csv, shock_baseline.csv, shock_sqd_hw.csv,
  pes_N2_cc-pvdz_summary.json, pes_N2_cc-pvtz_summary.json, shock_baseline_summary.json,
  sqd_N2_fc_cc-pvdz/energies_hw.csv (RHF and CCSD columns),
  sqd_N2_fc_cc-pvdz*/sqd_cache/r_*_it12.json (12-iteration SQD histories),
  dmrg_N2_fc_cc-pvdz.json (near-exact reference from scripts/dmrg_reference.py).

shock_sqd_hw.csv is produced by
  python scripts/run_shock.py --D0-N2 10.5862 --tag sqd_hw
where 10.5862 eV is D0 from the 12-iteration ibm_kingston curve (quartic fit to the
seven points nearest the minimum, De = E(4.00 A) - Emin, experimental ZPE 0.146 eV).

Usage:
  python scripts/make_paper_figures.py [--out docs/paper_aiaa/figures]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
HA_TO_MHA = 1e3
HA_TO_EV = 27.211386245988
CHEM_ACC_MHA = 1.6
CHEM_ACC_EV = 0.043

COL_W = 3.25   # in, AIAA column width
PAGE_W = 6.5   # in, manuscript text width
FS = 8.5       # pt, every piece of lettering

BLUE, ORANGE, GREEN, PINK, GOLD, GRAY = "#1f5fbf", "#e8590c", "#2b8a3e", "#c2255c", "#e0a100", "#495057"


def setup_style() -> None:
    """Times-compatible font (TeX Gyre Termes, as used by newtx) for text and math."""
    for f in glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-*.otf") + \
             glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre/texgyretermes-*.otf"):
        font_manager.fontManager.addfont(f)
    have_termes = any("TeX Gyre Termes" in f.name for f in font_manager.fontManager.ttflist)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": (["TeX Gyre Termes"] if have_termes else []) + ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
        "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "lines.linewidth": 1.1, "lines.markersize": 3.6,
        "legend.frameon": False, "legend.handlelength": 2.0, "legend.borderaxespad": 0.3,
        "axes.spines.top": True, "axes.spines.right": True,
        "pdf.fonttype": 42, "savefig.dpi": 600,
    })


def panel_label(ax, s: str) -> None:
    ax.text(0.0, 1.03, s, transform=ax.transAxes, ha="left", va="bottom")


def load_sqd(folder: str) -> dict[float, dict]:
    out = {}
    for f in sorted(glob.glob(str(RES / folder / "sqd_cache" / "r_*_it12.json"))):
        d = json.loads(Path(f).read_text())
        out[round(float(d["r"]), 4)] = d
    return out


def load_sci_matched(r: float, dim: int | None = None) -> float | None:
    """SCI energy at the subspace size of the SQD run (results/sci_baseline, scripts/sci_baseline.py)."""
    f = RES / "sci_baseline" / f"sci_{r:.4f}.json"
    if not f.exists():
        return None
    ms = json.loads(f.read_text())["match"]
    m = [x for x in ms if dim is None or x["target_dim"] == dim] or ms
    return m[0]["E"]


def final_dim(d: dict) -> int | None:
    its = d.get("iterations") or []
    return max(its[-1].get("subspace_dims", [0])) if its else None


def fig_sens(out: Path) -> None:
    d = np.genfromtxt(RES / "sensitivity_N2_u7000.csv", delimiter=",", names=True)
    ref = json.loads((RES / "shock_baseline_summary.json").read_text())
    dz = json.loads((RES / "pes_N2_cc-pvdz_summary.json").read_text())
    tz = json.loads((RES / "pes_N2_cc-pvtz_summary.json").read_text())
    D0_ref = ref["D0_N2_eV"]
    i0 = int(np.argmin(np.abs(d["dD0_eV"])))
    series = [
        ("T_eq", r"$T_{\mathrm{eq}}$", BLUE, "o"),
        ("Tv_peak", r"Peak $T_v$", ORANGE, "^"),
        ("L_relax_m", r"$L_{\mathrm{relax}}$", GREEN, "s"),
        ("q_FR_catalytic_Wm2", r"$q_w$, catalytic", GOLD, "D"),
        ("q_FR_noncatalytic_Wm2", r"$q_w$, noncatalytic", PINK, "v"),
    ]
    fig, ax = plt.subplots(figsize=(COL_W, 2.7))
    ax.axvspan(-CHEM_ACC_EV, CHEM_ACC_EV, color="#a5c8ec", alpha=0.6, lw=0)
    ax.axhline(0, color=GRAY, lw=0.5)
    for key, lab, c, m in series:
        y = 100 * (d[key] / d[key][i0] - 1)
        ax.plot(d["dD0_eV"], y, color=c, marker=m, label=lab)
    nums = json.loads((RES / "paper1_numbers.json").read_text())["D0"]
    hw = [nums[k] for k in ("kingston", "fez", "fez2", "marrakesh")]
    lo, hi = min(hw) - D0_ref, max(hw) - D0_ref
    ax.axvspan(lo, hi, color=GRAY, alpha=0.18, lw=0)
    ax.text(hi + 0.03, 0.97, "SQD, hardware", transform=ax.get_xaxis_transform(), rotation=90,
            ha="left", va="top")
    marks = [(dz["NEVPT2"]["D0"] - D0_ref, "NEVPT2/DZ", 0.06, "bottom", 0),
             (tz["NEVPT2"]["D0"] - D0_ref, "NEVPT2/TZ", 0.97, "top", 90)]
    for x, lab, y, va, rot in marks:
        ax.axvline(x, color="k", ls="--", lw=0.7)
        ax.text(x + 0.03, y, lab, transform=ax.get_xaxis_transform(), rotation=rot, ha="left", va=va)
    ax.set_xlabel(r"Error in $D_0(\mathrm{N_2})$, eV")
    ax.set_ylabel("Change from reference, %")
    ax.set_xlim(-1.3, 1.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.62, 1.0), handlelength=1.6, labelspacing=0.25)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_sens.pdf")
    plt.close(fig)


def fig_shock(out: Path) -> None:
    ref = np.genfromtxt(RES / "shock_baseline.csv", delimiter=",", names=True)
    hw = np.genfromtxt(RES / "shock_sqd_hw.csv", delimiter=",", names=True)
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    for d, c, lab in [(ref, BLUE, r"$D_0$ = 9.75 eV"), (hw, ORANGE, r"$D_0$ = 10.59 eV")]:
        x = np.maximum(d["x_m"] * 1e3, 1e-4)
        ax.semilogx(x, d["T_K"] / 1e3, color=c, ls="-", label=lab + r", $T$")
        ax.semilogx(x, d["Tv_K"] / 1e3, color=c, ls="--", label=lab + r", $T_v$")
    ax.set_xlim(1e-3, 50)
    ax.set_ylim(0, 25)
    ax.set_xlabel("Distance behind shock, mm")
    ax.set_ylabel(r"Temperature, $10^3$ K")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.52), labelspacing=0.25, handlelength=2.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_shock.pdf")
    plt.close(fig)


def fig_pes(out: Path) -> None:
    cl = np.genfromtxt(RES / "sqd_N2_fc_cc-pvdz" / "energies_hw.csv", delimiter=",", names=True)
    kin = load_sqd("sqd_N2_fc_cc-pvdz")
    dm = json.loads((RES / "dmrg_N2_fc_cc-pvdz.json").read_text())["geometries"]
    r = cl["r_A"]
    e_sqd = np.array([kin[round(float(x), 4)]["E_SQD"] for x in r])
    e_dm = np.array([dm[f"{float(x):.4f}"]["E_extrap"] for x in r])
    e_sci = np.array([load_sci_matched(float(x), final_dim(kin[round(float(x), 4)])) for x in r])
    fig, (a, b) = plt.subplots(1, 2, figsize=(PAGE_W, 2.45))
    a.plot(r, cl["E_HF"], color=GOLD, marker="s", label="RHF")
    a.plot(r, cl["E_CCSD"], color=ORANGE, marker="^", label="CCSD")
    a.plot(r, e_sqd, color=BLUE, marker="o", label="SQD, ibm_kingston")
    a.plot(r, e_sci, color=GREEN, marker="D", ls="-", label="SCI, same subspace size")
    a.plot(r, e_dm, color="k", marker="x", ls="--", label="DMRG (near-exact)")
    a.set_xlabel(r"Internuclear distance $r$, Å")
    a.set_ylabel("Energy, Ha")
    a.set_ylim(top=-106.9)                 # headroom so the legend clears the RHF line
    a.legend(loc="upper left")
    panel_label(a, "a)")

    m = r <= 1.7 + 1e-9
    d_sqd = (e_sqd - e_dm) * HA_TO_MHA
    d_cc = (cl["E_CCSD"] - e_dm) * HA_TO_MHA
    d_sci = (e_sci - e_dm) * HA_TO_MHA
    b.axhline(0, color=GRAY, lw=0.5)
    b.plot(r[m], d_sqd[m], color=BLUE, marker="o", label=r"SQD $-$ DMRG")
    b.plot(r[m], d_cc[m], color=ORANGE, marker="^", label=r"CCSD $-$ DMRG")
    b.plot(r[m], d_sci[m], color=GREEN, marker="D", label=r"SCI $-$ DMRG")
    txt = (rf"At $r$ = 4.00 Å (off scale):" + "\n"
           + rf"SQD +{d_sqd[~m][0]:.0f}, CCSD +{d_cc[~m][0]:.0f}, SCI +{d_sci[~m][0]:.0f} mHa")
    b.text(0.97, 0.04, txt, transform=b.transAxes, ha="right", va="bottom")
    b.set_ylim(-30, max(d_sqd[m].max(), d_cc[m].max()) * 1.3)
    b.set_xlabel(r"Internuclear distance $r$, Å")
    b.set_ylabel("Error against DMRG, mHa")
    b.legend(loc="upper left")
    panel_label(b, "b)")
    fig.tight_layout(pad=0.3, w_pad=1.5)
    fig.savefig(out / "fig_pes.pdf")
    plt.close(fig)


def fig_conv(out: Path) -> None:
    """Error against DMRG per configuration-recovery iteration, hardware samples on three
    processors and the marginal-matched random-bitstring control, at 1.12 and 4.00 A."""
    dm = json.loads((RES / "dmrg_N2_fc_cc-pvdz.json").read_text())["geometries"]

    def hist(folder, r, it="12"):
        f = RES / folder / "sqd_cache" / f"r_{r:.4f}_spb300_nb3_it{it}.json"
        if not f.exists():
            return None
        d = json.loads(f.read_text())
        h = d.get("history") or [x["E"] for x in d.get("iterations", [])]
        return np.array(h)

    runs = [("ibm_kingston", "sqd_N2_fc_cc-pvdz", BLUE, "o", "-"),
            ("ibm_fez", "sqd_N2_fc_cc-pvdz_fez", ORANGE, "^", "-"),
            ("ibm_fez, repeat", "sqd_N2_fc_cc-pvdz_fez2", ORANGE, "v", "--"),
            ("ibm_marrakesh", "sqd_N2_fc_cc-pvdz_marrakesh", GREEN, "s", "-"),
            ("random control", "sqd_N2_fc_cc-pvdz_marginal", "k", "x", ":"),
            (None, "sqd_N2_fc_cc-pvdz_marginal_seed2027", "k", "+", ":"),
            (None, "sqd_N2_fc_cc-pvdz_marginal_seed2028", "k", "+", ":"),
            (None, "sqd_N2_fc_cc-pvdz_marginal_seed2029", "k", "+", ":"),
            (None, "sqd_N2_fc_cc-pvdz_marginal_seed2030", "k", "+", ":"),
            (None, "sqd_N2_fc_cc-pvdz_marginal_seed2031", "k", "+", ":")]
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, 2.45), sharey=True)
    for ax, r, lab in ((axes[0], 1.12, "a)"), (axes[1], 4.0, "b)")):
        e_ref = dm[f"{r:.4f}"]["E_extrap"]
        for name, folder, c, mk, ls in runs:
            h = hist(folder, r)
            if h is None and folder.endswith("marginal"):
                h = hist(folder, r, "9")            # control still running at 4.00 A
            if h is None or len(h) < 12:      # resumed runs whose cache keeps only the last iterations
                continue
            ax.semilogy(np.arange(1, len(h) + 1), (h - e_ref) * HA_TO_MHA, color=c, marker=mk, ls=ls,
                        label=name)
        f = RES / "sqd_N2_fc_cc-pvdz" / "sqd_cache" / f"r_{r:.4f}_spb300_nb3_it12.json"
        e_sci = load_sci_matched(r, final_dim(json.loads(f.read_text())))
        ax.axhline((e_sci - e_ref) * HA_TO_MHA, color=PINK, ls="-.", lw=1.0,
                   label="SCI, same subspace size" if r == 1.12 else None)
        ax.set_xlim(0.5, 12.5)
        ax.set_xticks(range(2, 13, 2))
        ax.set_xlabel("Configuration-recovery iteration")
        ax.text(0.97, 0.95, rf"$r$ = {r:.2f} Å", transform=ax.transAxes, ha="right", va="top")
        panel_label(ax, lab)
    axes[0].set_ylabel(r"$E-E_{\mathrm{DMRG}}$, mHa")
    axes[0].set_ylim(3, 1500)
    h0, l0 = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    seen = dict(zip(l0, h0)); seen.update({k: v for k, v in zip(l1, h1) if k not in seen})
    order = ["ibm_kingston", "ibm_fez", "ibm_fez, repeat", "ibm_marrakesh", "random control", "SCI, same subspace size"]
    axes[0].legend([seen[k] for k in order if k in seen], [k for k in order if k in seen],
                   loc="upper right", bbox_to_anchor=(1.0, 0.89), labelspacing=0.15, fontsize=FS - 0.5,
                   handlelength=2.4)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(out / "fig_conv.pdf")
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "paper_aiaa" / "figures"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    setup_style()
    fig_sens(out)
    fig_shock(out)
    fig_pes(out)
    fig_conv(out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
