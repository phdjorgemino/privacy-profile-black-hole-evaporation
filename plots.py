#!/usr/bin/env python3
"""Publication figures (vector PDF, all text >= 9 pt, readable in black and white).

fig_privacy_profile : delta_t(0) vs r_t - b_t (Haar; m = 1, 2, 3) with the analytic bounds of Sec. IV.
fig_privacy_eps     : delta_t(eps) for several eps (n = 12, m = 1) and the eps-growth bound.
fig_depth           : delta_t(0) vs brickwork depth at a pre-Page and a post-Page cut; Haar and Clifford levels.
fig_decoders        : Yoshida--Yao and Yoshida--Kitaev decoders after the Page time.
fig_species         : inclusive number spectra and the classical privacy profile of the species label.
fig_greybody        : lowest-multipole transmissions and convergence diagnostics.
Medians with 5-95 percentile bands over instances; no bootstrap is used.
"""
from __future__ import annotations
import argparse, csv, json, platform
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 9.5, "legend.fontsize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "font.family": "serif", "mathtext.fontset": "cm",
    "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
    "legend.frameon": False,
})
GREYS = ("0.0", "0.35", "0.6", "0.8")
LS = ("-", "--", "-.", ":")
MK = ("o", "s", "^", "D", "v")
ONE_COL, TWO_COL = 3.4, 7.0

def save(fig, d: Path, stem):
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{stem}.pdf"); plt.close(fig)

def load_csv(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows

def band(vals):
    v = np.asarray(vals, float)
    return np.median(v), np.percentile(v, 5), np.percentile(v, 95)

def fig_privacy_profile(rows, out):
    fig, axes = plt.subplots(1, 3, figsize=(TWO_COL, 2.6), sharey=True)
    for ax, m in zip(axes, (1, 2, 3)):
        ns = sorted({int(r["n"]) for r in rows if r["dynamics"] == "haar" and r["m"] == m})
        for k, n in enumerate(ns):
            sel = [r for r in rows if r["dynamics"] == "haar" and r["m"] == m and r["n"] == n]
            xs = sorted({int(r["r"] - r["b"]) for r in sel})
            st = [band([r["delta_eps0"] for r in sel if r["r"] - r["b"] == x]) for x in xs]
            med = [s[0] for s in st]
            ax.errorbar(xs, med, yerr=[[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]], fmt=MK[k],
                        ls="none", ms=3.5, color=GREYS[min(k, 2)], mfc="white" if k % 2 else GREYS[min(k, 2)],
                        capsize=1.5, elinewidth=0.8, label=f"$n={n}$")
        x = np.linspace(-13, 13, 400)
        ax.plot(x, np.minimum(1, 2.0 ** (x / 2)), "k-", lw=1.0, label=r"$2^{-(b_t-r_t)/2}$")
        ax.plot(x, np.minimum(1, 2.0 ** (1 + (3 * m + x) / 2)), "k:", lw=1.2, label="2-design average bound")
        lb = 1 - 4 * 2.0 ** (1 + (m - x) / 2)
        ax.plot(x[lb > 0], lb[lb > 0], "k--", lw=1.0, label="post-Page lower bound")
        ax.axvline(0, color="0.5", lw=0.6)
        ax.set_xlim(-13, 13); ax.set_yscale("log"); ax.set_ylim(8e-3, 1.5)
        ax.set_xlabel(r"$r_t-b_t$"); ax.set_title(f"$m={m}$")
    axes[0].set_ylabel(r"$\delta_t$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.17), columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout()
    save(fig, out, "fig_privacy_profile")

def fig_privacy_eps(rows, out, n=12):
    sel = [r for r in rows if r["dynamics"] == "haar" and r["m"] == 1 and r["n"] == n]
    if not sel:
        sel = [r for r in rows if r["dynamics"] == "haar" and r["m"] == 1 and r["n"] == 10]; n = 10
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.5))
    xs = sorted({int(r["r"] - r["b"]) for r in sel})
    for k, e in enumerate(("0", "0.5", "1", "2")):
        med = [np.median([r[f"delta_eps{e}"] for r in sel if r["r"] - r["b"] == x]) for x in xs]
        ax.plot(xs, med, LS[k], marker=MK[k], ms=3.5, color="k", mfc="white" if k % 2 else "k", label=rf"$\varepsilon={e}$")
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_xlabel(r"$r_t-b_t$"); ax.set_ylabel(r"$\delta_t(\varepsilon)$"); ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left", fontsize=9); ax.set_title(f"Haar, $n={n}$, $m=1$")
    fig.tight_layout(); save(fig, out, "fig_privacy_eps")

def fig_depth(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.6))
    for ax, m in zip(axes, (1, 2)):
        sel = [r for r in rows if r["dynamics"] == "brickwork" and r["m"] == m]
        if not sel:
            continue
        n = int(sel[0]["n"])
        for k, rcut in enumerate(sorted({int(r["r"]) for r in sel})):
            Ls = sorted({int(r["depth"]) for r in sel})
            st = [band([r["delta_eps0"] for r in sel if r["r"] == rcut and r["depth"] == L]) for L in Ls]
            ax.plot(Ls, [s[0] for s in st], LS[k], marker=MK[k], ms=3.5, color="k", mfc="white" if k else "k",
                    label=f"brickwork, $r_t-b_t={2*rcut-n}$")
            ax.fill_between(Ls, [s[1] for s in st], [s[2] for s in st], color="0.85", lw=0)
            ref = [r["delta_eps0"] for r in rows if r["dynamics"] == "haar" and r["m"] == m and r["n"] == n and r["r"] == rcut]
            if ref:
                ax.axhline(np.median(ref), color="0.45", ls=(0, (1, 1)), lw=1.0, label="Haar median" if k == 0 else None)
        ax.set_xscale("log"); ax.set_xticks([1, 2, 4, 8, 16, 32]); ax.set_xticklabels(["1", "2", "4", "8", "16", "32"]); ax.minorticks_off(); ax.set_xlabel("circuit depth $L$"); ax.set_title(f"$n={n}$, $m={m}$"); ax.set_ylim(0, 1.05)
    axes[0].set_ylabel(r"$\delta_t$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.1), columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout(); save(fig, out, "fig_depth")

def fig_decoders(rows, out):
    ds = sorted({int(r["d"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.5))
    for k, (key, lab) in enumerate((("yy", "Yoshida--Yao"), ("yk", "Yoshida--Kitaev, one round"))):
        p = [band([r[f"{key}_p"] for r in rows if r["d"] == d]) for d in ds]
        a = [band([r[f"{key}_adv"] for r in rows if r["d"] == d]) for d in ds]
        axes[0].plot(ds, [s[0] for s in p], LS[k], marker=MK[k], color="k", mfc="white" if k else "k", label=lab)
        axes[1].plot(ds, [s[0] for s in a], LS[k], marker=MK[k], color="k", mfc="white" if k else "k", label=lab)
        axes[1].fill_between(ds, [s[1] for s in a], [s[2] for s in a], color="0.85", lw=0)
    x = np.linspace(1, 7, 100)
    lb = 1 - 2 * 2.0 ** (2 - (x - 1))
    axes[1].plot(x[lb > 0], lb[lb > 0], ":", color="0.4", label=r"bound (old hole), $\varepsilon=0$")
    axes[0].set_ylabel("success probability"); axes[1].set_ylabel("distinguishing advantage")
    for ax in axes:
        ax.set_xlabel("collected qubits $d$"); ax.set_ylim(0, 1.05)
    h0, l0 = axes[0].get_legend_handles_labels(); h1, l1 = axes[1].get_legend_handles_labels()
    fig.legend(h0 + h1[2:], l0 + l1[2:], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout(); save(fig, out, "fig_decoders")

def fig_species(data_dir, out):
    h3 = np.load(data_dir / "h3_inclusive.npz", allow_pickle=False)
    prof = np.load(data_dir / "carrier_profiles.npz", allow_pickle=False)
    labels = {"scalar": "scalar", "weyl": "Weyl", "photon": "photon", "graviton": "graviton"}
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.6))
    for k, s in enumerate(labels):
        axes[0].plot(h3[f"omega__{s}"], h3[f"p_number__{s}"], LS[k], color="k", label=labels[s])
    axes[0].set_xlim(0, 1.15); axes[0].set_xlabel(r"$2M\omega$"); axes[0].set_ylabel(r"$p_s(\omega)$"); axes[0].legend()
    eps = prof["eps"]
    pairs = [k for k in prof.files if "-" in k]
    for k, pname in enumerate(pairs):
        a, b = pname.split("-")
        axes[1].plot(eps, prof[pname], LS[k % 4], marker=MK[k % 5], markevery=6, ms=3.5, color=GREYS[k // 4 * 2] if k < 8 else "k",
                     mfc="white" if k % 2 else "k", label=f"{labels[a]}/{labels[b]}")
    axes[1].plot(eps, prof["control"], color="0.6", lw=2.2, label="control: Bose/Fermi")
    axes[1].set_xlabel(r"$\varepsilon$"); axes[1].set_ylabel(r"$\delta(\varepsilon)$, one quantum"); axes[1].set_ylim(0, 0.95)
    axes[1].legend(ncol=1, fontsize=8.6 if False else 9, loc="upper right", bbox_to_anchor=(1.62, 1.02))
    fig.tight_layout(); save(fig, out, "fig_species")

def fig_greybody(data_dir, out):
    gb = np.load(data_dir / "greybody.npz", allow_pickle=False)
    omega, gamma = gb["omega"], gb["gamma"]
    labels = (r"$s=0,\ \ell=0$", r"$s=1/2,\ j=1/2$", r"$s=1,\ \ell=1$", r"$s=2,\ \ell=2$")
    rows = load_csv(data_dir / "greybody_modes.csv")
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.6))
    for k in range(4):
        axes[0].semilogy(omega, gamma[k], LS[k], color="k", label=labels[k])
    low = omega <= 0.05
    axes[0].semilogy(omega[low], 4 * omega[low] ** 2, color="0.6", lw=2.4, label=r"$4\omega^2$")
    axes[0].set_xlabel(r"$2M\omega$"); axes[0].set_ylabel(r"$\Gamma_{s\ell}(\omega)$"); axes[0].set_ylim(1e-14, 1.5)
    axes[0].legend(loc="lower right", fontsize=9)
    species = ("scalar", "dirac", "gauge", "graviton")
    for k, s in enumerate(species):
        sel = [r for r in rows if r["species"] == s]
        w = np.array([r["omega"] for r in sel])
        axes[1].loglog(w, [r["delta_boundary_rel"] for r in sel], LS[k], color="k")
        axes[1].loglog(w, np.maximum([r["delta_max_step_rel"] for r in sel], 1e-16), LS[k], color="0.6")
    axes[1].plot([], [], "k-", label="boundary extension"); axes[1].plot([], [], color="0.6", label="step halving")
    axes[1].set_xlabel(r"$2M\omega$"); axes[1].set_ylabel(r"relative change of $\Gamma$"); axes[1].legend(loc="lower left")
    fig.tight_layout(); save(fig, out, "fig_greybody")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    ap.add_argument("--data-dir", type=Path, default=root / "data")
    ap.add_argument("--figure-dir", type=Path, default=root / "figures")
    a = ap.parse_args(); dd, fd = a.data_dir.resolve(), a.figure_dir.resolve()
    fig_greybody(dd, fd); fig_species(dd, fd)
    if (dd / "privacy_profile.csv").exists():
        pr = load_csv(dd / "privacy_profile.csv")
        fig_privacy_profile(pr, fd); fig_privacy_eps(pr, fd); fig_depth(pr, fd)
    if (dd / "decoders.csv").exists():
        fig_decoders(load_csv(dd / "decoders.csv"), fd)
    meta = dict(python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__)
    (dd / "figures_metadata.json").write_text(json.dumps(meta, indent=2))
    print("[plots] vector PDF figures written", flush=True)
