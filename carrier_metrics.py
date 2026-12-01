#!/usr/bin/env python3
"""Operational distinguishability of the radiated species ("the carrier").

Input: data/h3_inclusive.npz (normalized at-infinity number spectra p_s(omega), 2M=1).
For every pair of species (s, s') the script reports
  TV      = (1/2) int |p_s - p_s'| d omega          (total variation distance)
  P_err   = (1/2)(1 - TV)                            (Bayes error, one detected quantum, equal priors)
  delta(eps) = max over orderings of int (p - e^eps q)_+ d omega   (classical privacy profile, eps in EPS_GRID)
  C       = -min_{0<=a<=1} ln int p^a q^(1-a) d omega   (Chernoff exponent; P_err(N) <= (1/2) e^{-N C})
  N_1pct  = smallest N with (1/2) e^{-N C} <= 0.01
  JSD     (nats), recomputed and compared with the stored values.
Sensitivity: all quantities are recomputed from the solver-level perturbations already stored in
data/h3_inclusive_modes.csv: (i) Gamma from the non-extended integration boundaries ("gamma_base"),
(ii) the solved frequency grid thinned by a factor two, exactly as in inclusive_h3.py.
Control: geometric-optics spectra p ~ omega^2/(e^{omega/T_H} -+ 1) (Bose vs Fermi) isolate the effect of
statistics from that of the greybody factors.
"""
from __future__ import annotations
import argparse, csv, json, platform
from pathlib import Path
import numpy as np, scipy
from scipy.optimize import minimize_scalar

EPS_GRID = np.round(np.linspace(0.0, 3.0, 31), 3)
TH = 1.0 / (4.0 * np.pi)
SPECIES = ("scalar", "weyl", "photon", "graviton")

def trap(y, x): return float(np.trapezoid(y, x))

def metrics(p, q, w):
    p = p / trap(p, w); q = q / trap(q, w)
    tv = 0.5 * trap(np.abs(p - q), w)
    prof = [max(trap(np.clip(p - np.exp(e) * q, 0, None), w), trap(np.clip(q - np.exp(e) * p, 0, None), w)) for e in EPS_GRID]
    def logbc(a):
        with np.errstate(divide='ignore', invalid='ignore'):
            integrand = np.where((p > 0) & (q > 0), p ** a * q ** (1 - a), 0.0)
        return np.log(trap(integrand, w))
    res = minimize_scalar(logbc, bounds=(1e-6, 1 - 1e-6), method='bounded', options={'xatol': 1e-8})
    C = float(-res.fun)
    m = 0.5 * (p + q)
    with np.errstate(divide='ignore', invalid='ignore'):
        kl = lambda a: trap(np.where(a > 0, a * np.log(a / m), 0.0), w)
    jsd = 0.5 * kl(p) + 0.5 * kl(q)
    n1 = int(np.ceil(np.log(50.0) / C)) if C > 0 else -1
    return dict(TV=tv, P_err=0.5 * (1 - tv), chernoff=C, chernoff_alpha=float(res.x), N_1pct=n1, JSD=jsd, profile=prof)

def perturbed_spectra(data_dir: Path):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import inclusive_h3
    with (data_dir / "h3_inclusive_modes.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    omega = np.asarray(sorted({float(r["omega"]) for r in rows if r["mode_slug"] in ("l0",)}))
    base = inclusive_h3.build_field_spectra(rows, omega, "gamma_base")
    thinned = inclusive_h3.build_field_spectra(rows, omega, "gamma", thin=True)
    return base, thinned

def run(data_dir: Path):
    d = np.load(data_dir / "h3_inclusive.npz", allow_pickle=False)
    base, thinned = perturbed_spectra(data_dir)
    w = d["omega__scalar"]
    for s in SPECIES:
        assert np.array_equal(d[f"omega__{s}"], w), "species spectra must share the frequency grid"
    rows, profiles = [], {}
    for i, s in enumerate(SPECIES):
        for j, t in enumerate(SPECIES):
            if j <= i: continue
            full = metrics(d[f"p_number__{s}"], d[f"p_number__{t}"], w)
            thin = metrics(thinned[s]["p_number"], thinned[t]["p_number"], thinned[s]["omega"])
            bnd = metrics(base[s]["p_number"], base[t]["p_number"], base[s]["omega"])
            assert abs(full["JSD"] - d["jsd_number"][i, j]) < 1e-6, "JSD does not reproduce stored value"
            profiles[f"{s}-{t}"] = full["profile"]
            rows.append(dict(pair=f"{s}-{t}", TV=full["TV"], P_err=full["P_err"], chernoff=full["chernoff"],
                             chernoff_alpha=full["chernoff_alpha"], N_1pct=full["N_1pct"], JSD=full["JSD"],
                             delta_eps1=full["profile"][10],
                             dTV_thin=abs(full["TV"] - thin["TV"]), dC_thin=abs(full["chernoff"] - thin["chernoff"]),
                             ddelta1_thin=abs(full["profile"][10] - thin["profile"][10]),
                             dTV_boundary=abs(full["TV"] - bnd["TV"]), dC_boundary=abs(full["chernoff"] - bnd["chernoff"]),
                             ddelta1_boundary=abs(full["profile"][10] - bnd["profile"][10])))
    # geometric-optics control: Bose vs Fermi, same omega^2 phase-space factor, Gamma -> const
    with np.errstate(over='ignore'):
        pb = w ** 2 / np.expm1(w / TH); pf = w ** 2 / (np.exp(w / TH) + 1)
    ctrl = metrics(pb, pf, w)
    rows.append(dict(pair="control:Bose-Fermi(geom.optics)", TV=ctrl["TV"], P_err=ctrl["P_err"], chernoff=ctrl["chernoff"],
                     chernoff_alpha=ctrl["chernoff_alpha"], N_1pct=ctrl["N_1pct"], JSD=ctrl["JSD"],
                     delta_eps1=ctrl["profile"][10], dTV_thin=np.nan, dC_thin=np.nan, ddelta1_thin=np.nan,
                     dTV_boundary=np.nan, dC_boundary=np.nan, ddelta1_boundary=np.nan))
    profiles["control"] = ctrl["profile"]
    with (data_dir / "carrier_metrics.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    np.savez_compressed(data_dir / "carrier_profiles.npz", eps=EPS_GRID, **{k: np.asarray(v) for k, v in profiles.items()})
    meta = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                eps_grid=EPS_GRID.tolist(), input="h3_inclusive.npz (normalized number spectra)",
                checks="JSD reproduces stored values to 1e-6; boundary and solved-grid-thinning sensitivities recorded")
    (data_dir / "carrier_metrics_metadata.json").write_text(json.dumps(meta, indent=2))
    for r in rows:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    run(ap.parse_args().data_dir.resolve())
