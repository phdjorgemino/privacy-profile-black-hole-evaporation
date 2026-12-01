#!/usr/bin/env python3
"""Independent checks of the formulas used in the manuscript (limits, normalizations, factors of 2).

Run from the archive root:  python tests/test_formulas.py [--data-dir data]
Every check prints its value and the script exits with status 1 if any check fails.
Seed 20261202.  Uses only numpy/scipy and the stored data files.
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
from scipy.linalg import expm

RNG = np.random.default_rng(20261202)
FAIL = []

def check(name, ok, value):
    print(f"[{'ok' if ok else 'FAIL'}] {name}: {value}")
    if not ok:
        FAIL.append(name)

def haar_unitary(d):
    z = (RNG.standard_normal((d, d)) + 1j * RNG.standard_normal((d, d))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))

def ptrace_purity(psi, dX, dY, keep_first=True):
    m = psi.reshape(dX, dY)
    rho = m @ m.conj().T if keep_first else m.T @ m.conj()
    return float(np.real(np.trace(rho @ rho)))

# 1. Beam splitter of Eq. (beamsplitter): one-photon sector, limits Gamma -> 0, 1 and unitarity
def beam_splitter_checks():
    a = np.array([[0, 1], [0, 0]], complex)            # annihilation, truncated to {0,1}
    I = np.eye(2)
    c, r = np.kron(a, I), np.kron(I, a)
    for G in (0.0, 0.3, 1.0):
        th = np.arcsin(np.sqrt(G))
        B = expm(th * (r.conj().T @ c - c.conj().T @ r))
        v = B @ np.kron([0, 1], [1, 0])                # |1>_c |0>_r
        amp_stay, amp_go = v[2], v[1]                  # |1,0> and |0,1>
        check(f"beam splitter Gamma={G}: |amp(1_c0_r)|^2 = 1-Gamma", abs(abs(amp_stay) ** 2 - (1 - G)) < 1e-12, abs(amp_stay) ** 2)
        check(f"beam splitter Gamma={G}: |amp(0_c1_r)|^2 = Gamma", abs(abs(amp_go) ** 2 - G) < 1e-12, abs(amp_go) ** 2)
        check(f"beam splitter Gamma={G}: unitary on the one-excitation sector",
              np.allclose(B[1:3, 1:3].conj().T @ B[1:3, 1:3], np.eye(2)), "")

# 2. Hawking mixing parameter, Eq. (hawking-mixing-parameter)
def mixing_checks():
    for x in (0.1, 1.0, 5.0):
        zb = np.arctanh(np.sqrt(np.exp(-x))); zf = np.arctan(np.sqrt(np.exp(-x)))
        check(f"boson sinh^2 zeta = 1/(e^x-1), x={x}", abs(np.sinh(zb) ** 2 - 1 / np.expm1(x)) < 1e-12, np.sinh(zb) ** 2)
        check(f"fermion sin^2 zeta = 1/(e^x+1), x={x}", abs(np.sin(zf) ** 2 - 1 / (np.exp(x) + 1)) < 1e-12, np.sin(zf) ** 2)

# 3. Purity lemma (Lemma purity) by Monte Carlo, Q maximally entangled with a 1-qubit part of A
def purity_lemma_check(n_samples=400):
    dQ, dA = 2, 16                                     # A = M (2) x B0 (8); X = 4, Y = 4
    dX, dY = 4, 4
    D = dA
    vals = []
    for _ in range(n_samples):
        U = haar_unitary(D)
        # |psi>_{QA} = |Phi>_{QM} |0>_{B0}
        psi = np.zeros((dQ, dA), complex)
        for i in range(2):
            psi[i, i * 8] = 1 / np.sqrt(2)
        out = psi @ U.T                                # (Q, A) -> (Q, XY)
        m = out.reshape(dQ * dX, dY)
        rho = m @ m.conj().T
        vals.append(np.real(np.trace(rho @ rho)))
    cX = dX * (dY ** 2 - 1) / (D ** 2 - 1); cY = dY * (dX ** 2 - 1) / (D ** 2 - 1)
    pred = cX * (1 / dQ) + cY * 1.0
    mean, err = np.mean(vals), np.std(vals) / np.sqrt(n_samples)
    check("Haar purity lemma E Tr rho_QX^2 = c_X Tr psi_Q^2 + c_Y Tr psi_QA^2", abs(mean - pred) < 4 * err + 1e-3, f"MC {mean:.5f} +- {err:.5f}, formula {pred:.5f}")

# 4. Mean of f_psi in Theorem (privacy-whp): E||rho_R - tau||_1 <= sqrt(dR/dB)
def mean_f_check(n_samples=300):
    for dR, dB in ((4, 64), (8, 32), (16, 16)):
        vals = []
        for _ in range(n_samples):
            v = RNG.standard_normal(dR * dB) + 1j * RNG.standard_normal(dR * dB); v /= np.linalg.norm(v)
            m = v.reshape(dR, dB); rho = m @ m.conj().T
            vals.append(np.abs(np.linalg.eigvalsh(rho - np.eye(dR) / dR)).sum())
        check(f"E||rho_R - tau||_1 <= sqrt(dR/dB) for dR={dR}, dB={dB}", np.mean(vals) <= np.sqrt(dR / dB), f"{np.mean(vals):.4f} <= {np.sqrt(dR/dB):.4f}")

# 5. Corollary arithmetic: second term at b0 = 20
def corollary_check():
    dB0 = 2.0 ** 20
    term = 2 * np.sqrt(36 * np.pi ** 3 * np.log(2) * np.log(5 * dB0) / dB0)
    check("Corollary second term at b0=20 is about 0.2", 0.19 < term < 0.23, f"{term:.4f}")
    check("36 pi^3 ln 2 ~ 774", abs(36 * np.pi ** 3 * np.log(2) - 774) < 1, f"{36*np.pi**3*np.log(2):.1f}")

# 6. Post-Page epsilon growth, Eq. (eps-growth): ln2 per radiated qubit (r -> r+1, b -> b-1)
def eps_growth_check():
    m = 1
    eps = lambda x: np.log(2.0 ** ((x - m) / 2 - 3) - 1)
    slope = (eps(102) - eps(100))                       # one radiated qubit: x -> x + 2
    check("required eps grows by ln 2 per radiated qubit", abs(slope - np.log(2)) < 1e-6, f"{slope:.6f} vs {np.log(2):.6f}")

# 7. Greybody data: low-frequency scalar law, high-frequency limit, flux balance, Page powers
def greybody_checks(data, page_tol=0.0021):
    rows = list(csv.DictReader((data / "greybody_modes.csv").open()))
    sc = sorted((float(r["omega"]), float(r["gamma"])) for r in rows if r.get("species", "scalar") in ("scalar",))
    if not sc:
        sc = sorted((float(r["omega"]), float(r["gamma"])) for r in rows[:49])
    w0, g0 = sc[0]
    check("scalar low-frequency law pi Gamma/(A_H w^2) -> 1 (A_H = 4 pi, 2M = 1)", abs(np.pi * g0 / (4 * np.pi * w0 ** 2) - 1) < 0.05, f"{np.pi*g0/(4*np.pi*w0**2):.4f} at 2Mw={w0}")
    check("all Gamma in [0,1]", all(0 <= float(r["gamma"]) <= 1 for r in rows), "")
    check("flux balance |1-Gamma-R| <= 2e-10", max(float(r["final_flux_balance_residual"]) for r in rows) <= 2e-10,
          f"{max(float(r['final_flux_balance_residual']) for r in rows):.2e}")
    meta = json.loads((data / "h3_inclusive_metadata.json").read_text())["page_1976_power_validation"]
    worst = max(abs(v["relative_error"]) for v in meta.values())
    check(f"Page (1976) powers reproduced within {page_tol:.2%}", worst <= page_tol, f"{worst:.4%}")
    TH = 1 / (4 * np.pi)
    check("T_H = 1/(8 pi M) = 1/(4 pi) for 2M = 1", abs(TH - 1 / (8 * np.pi * 0.5)) < 1e-15, TH)

# 8. Carrier metrics: Bayes error and N_1%
def carrier_checks(data):
    for r in csv.DictReader((data / "carrier_metrics.csv").open()):
        tv, pe = float(r["TV"]), float(r["P_err"])
        C, N = float(r["chernoff"]), int(float(r["N_1pct"]))
        ok = abs(pe - 0.5 * (1 - tv)) < 1e-12 and N == int(np.ceil(np.log(50) / C))
        check(f"carrier {r['pair']}: P_err = (1-TV)/2 and N_1% = ceil(ln50/C)", ok, f"TV={tv:.3f} Perr={pe:.3f} C={C:.3f} N={N}")

# 9. Privacy-profile data: 2-design average bound and Haar mean below Theorem value for large n
def profile_checks(data):
    rows = list(csv.DictReader((data / "privacy_profile.csv").open()))
    viol = 0
    groups = {}
    for r in rows:
        if r["dynamics"] in ("haar", "clifford"):
            key = (r["dynamics"], int(r["n"]), int(r["m"]), int(r["r"]))
            groups.setdefault(key, []).append(float(r["delta_eps0"]))
    for (dyn, n, m, rr), v in groups.items():
        b = n - rr
        bound = min(1.0, 2.0 ** (1 + (3 * m + rr - b) / 2))
        viol += np.mean(v) > bound + 1e-9
    check("sample mean of delta_t below the 2-design bound of Prop. (average privacy) in every group", viol == 0, f"{viol} violations in {len(groups)} groups")
    cl = [float(r["delta_eps0"]) for r in rows if r["dynamics"] == "clifford"]
    check("Clifford delta_t in {0,1}", all(min(abs(x), abs(1 - x)) < 1e-6 for x in cl), f"{len(cl)} values")
    br = [r for r in rows if r["dynamics"] == "brickwork"]
    lc = all(float(r["delta_eps0"]) < 1e-9 for r in br if int(r["depth"]) < int(r["b"]))
    check("brickwork: delta_t = 0 before the light cone reaches the radiation (L < b_t)", lc, "")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    ap.add_argument("--quick", action="store_true", help="coarse grids of run_all.py --quick: Page tolerance 2%%")
    a = ap.parse_args()
    beam_splitter_checks(); mixing_checks(); purity_lemma_check(); mean_f_check()
    corollary_check(); eps_growth_check()
    greybody_checks(a.data_dir, 0.02 if a.quick else 0.0021); carrier_checks(a.data_dir); profile_checks(a.data_dir)
    print(f"\n{len(FAIL)} failed checks" + (": " + ", ".join(FAIL) if FAIL else ""))
    sys.exit(1 if FAIL else 0)
