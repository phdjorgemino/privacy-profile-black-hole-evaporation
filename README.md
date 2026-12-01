# Privacy Profile of Black-Hole Evaporation — reproduction archive (REV11)

Code and data for the manuscript *Privacy Profile of Black-Hole Evaporation: Quantum
Differential Privacy, Decoupling, and Species-Resolved Hawking Transport*
(J. F. Miño Ayala, Facultad de Ingeniería de Sistemas, Escuela Politécnica Nacional).

Archived version (DOI): https://doi.org/10.5281/zenodo.24724189  
Repository: https://github.com/phdjorgemino/privacy-profile-black-hole-evaporation

Every number and figure in the paper is produced by the scripts below. All results are
conditional on an assumed global isometry; no script simulates microscopic evaporation,
proves cryptographic hardness or derives unitarity.

## Contents

| script | output (in `data/`) | paper |
|---|---|---|
| `greybody.py` | `greybody.npz`, `greybody_modes.csv`, metadata | App. greybody protocol, Fig. greybody |
| `inclusive_h3.py` | `h3_inclusive.npz`, `h3_inclusive_modes.csv`, `h3_species_summary.csv` | Sec. transport (inclusive spectra) |
| `carrier_metrics.py` | `carrier_metrics.csv`, `carrier_profiles.npz` | Sec. transport (privacy profile of the carrier), Table carrier |
| `privacy_profile.py` | `privacy_profile.csv`, `privacy_profile_parts/` | Sec. privacy (numerical profile), Figs. profile/eps/depth |
| `decoders.py` | `decoders.csv` | Sec. computational (efficient decoders), Fig. decoders |
| `plots.py` | `figures/*.pdf` | all figures |
| `tests/test_formulas.py` | console report | independent checks of formulas, limits (Gamma -> 0, 1; omega -> 0), factors of 2 and the main numbers quoted in the paper |

Conventions: natural logarithms (nats); trace distance (1/2)||.||_1;
hockey-stick divergence E_g(rho||sigma) = Tr(rho - g sigma)_+ with g = e^eps;
Schwarzschild units G = c = hbar = k_B = 1, 2M = 1.

Built-in checks (each script aborts if one fails):

* `privacy_profile.py`: per instance, the see-saw lower bound on delta(eps) satisfies the post-Page
  collapse bound delta(eps) >= 1 - 2(1+e^eps) eps_d, stays below the Choi certificate
  min(1, d_M ||rho_QR - tau x rho_R||_1), and (m = 1, n = 8) agrees with the exact Bloch-sphere maximum.
* `decoders.py`: Yoshida–Yao identity p_succ * F_cond = 1/4 for every instance and every d.
* `greybody.py`: flux balance |1 - Gamma - R| <= 2e-10, boundary/tolerance/step-halving changes,
  Dirac partner-potential agreement, low-frequency scalar limit.
* `carrier_metrics.py`: JSD recomputed and compared with the stored values; sensitivities from
  boundary and grid-thinning perturbations.

## Running

```bash
python -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements-lock.txt
python run_all.py              # full run (privacy_profile.py dominates the time; --workers N)
python run_all.py --quick      # smoke test (about 3 min), writes data_quick/ and figures_quick/
python tests/test_formulas.py  # checks formulas and stored numbers only (about 1 min)
```

`privacy_profile.py` writes one file per task in `data/privacy_profile_parts/` and resumes from them
if interrupted. Seeds: 20261130 (privacy profile), 20261201 (decoders); the greybody seeds and grids
are recorded in the corresponding metadata files. BLAS is pinned to one thread by `run_all.py`.

## Manuscript

`manuscript/` contains `main.tex` (REVTeX 4.2, PRD style), `references.bib`, the compiled `main.bbl`
and the figures used by the paper. Compile with `pdflatex main; bibtex main; pdflatex main; pdflatex main`.

## Legacy material

`legacy/` keeps the REV10 scripts `pagesim.py` (event-conditioned 17-qubit transfer proxy) and
`yysim.py` (Yoshida–Yao with mismatched and dephasing controls), their data and figures, and the REV10
SciPost manuscript. They are not used in the present paper and are not run by `run_all.py`.

`MANIFEST.sha256` lists SHA-256 digests of every file; refresh with `python run_all.py --manifest-only`.

## Continuous integration

`.github/workflows/tests.yml` runs `tests/test_formulas.py` on the stored data and the quick end-to-end run
on Python 3.12 and 3.13 at every push.

## License and citation

Code: MIT (`LICENSE`). Data, figures and manuscript: CC BY 4.0 (`LICENSE-DATA.md`).
Please cite the article and the Zenodo archive; see `CITATION.cff`.
