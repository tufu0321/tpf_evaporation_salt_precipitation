# Data and code: ternary phase-field model for evaporation-induced salt precipitation

This dataset contains the code, the simulation results and the figures of

> T. Ghosh, R. Helmig, C. Rohde,
> *A ternary phase-field model for evaporation-induced salt precipitation:
> Sharp-interface asymptotics and numerical verification*, in preparation for the International Journal of Multiphase Flow.

All results were computed with the code in `code/` (release given in `code/CHANGELOG.md` and `code/CITATION.cff`) by `code/run_manuscript.sh`. The same code is developed in a public repository (see the dataset metadata).

## Folder structure

| Folder | Content |
|---|---|
| `code/` | Solver, post-processing and run scripts with their documentation (`README.md`, `CODE_REFERENCE.md`). |
| `results/` | One folder per simulation, in the layout written by `run_manuscript.sh` (see below). |
| `results/logs/` | The console log of every step of `run_manuscript.sh`. |
| `figures/main/`, `figures/appendix/` | The computed figures of Section 6 and Appendix B of the paper, as PNG and PDF, under the file names used in the paper. |
| `figures/comparison/`, `figures/validation/` | Summary tables of the post-processing scripts (evaporation only versus with precipitation; evaporation law, zero-evaporation salt fraction, contact angle). |
| `MANIFEST.sha256` | SHA-256 checksums of all files. |

## Simulations in `results/`

| Folder | Simulation (step key of `run_manuscript.sh`) |
|---|---|
| `sessile_contact_angle/`, `ca_60/` | Capillary relaxation from 120° and from 60° (`ca`, `ca60`). |
| `droplet_radius_study/` | Contact angle for several droplet radii, λ/R → 0 (`radius`). |
| `evap_only/` | Sessile droplet, evaporation only (`evap`). |
| `sessile_precipitation/` | Sessile droplet, evaporation with precipitation (`ep`). |
| `rh_sweep/`, `dv_sweep/` | Humidity and vapour-diffusivity sweeps (`rh`, `dv`). |
| `sessile_pore_clogging/` | Pore between two grains up to t = 4 (`pc`). |
| `interface_thickness_study/` | Several λ on the production grid (`lambda`). |
| `interface_thickness_limit_study/` | λ → 0 at fixed λ/Δx (`lambda_limit`). |
| `mesh_convergence_study/`, `time_step_convergence_study/` | Mesh and time-step refinement (`mesh`, `dt`). |

Each simulation folder contains:
- `parameters.txt`: all parameters of the run;
- `diagnostics.csv`: the time series of all diagnostics, one row per output time;
- `manuscript_figures/`: summary tables (`*.csv`) and caption texts (`*.txt`);
- `snapshots/snapshot_<step>.npz` (only for the runs whose figures show fields): the phase fields `phi_l`, `phi_g`, `phi_m`, the salt and vapour fractions `chi_c`, `chi_v`, the new mineral `precip`, and `time`, `step` (NumPy compressed archives).

The columns of `diagnostics.csv`, the summary tables and the parameters are explained in `code/CODE_REFERENCE.md`; `code/README.md` lists which file gives each number quoted in the paper. All quantities are nondimensional.

Not included, because they can be regenerated or are only needed to continue a run: `checkpoint.npz`, the PNG images of the snapshots and the quick-look plots of single runs.

## Reproducing the figures and the simulations

Redraw all figures of the paper from the data in this dataset (minutes, no simulation):

```bash
cp -r code/* .
cp -r results manuscript_final_run
pip install -r requirements.txt
POSTONLY=1 bash run_manuscript.sh        # figures appear in figures/main and figures/appendix
```

Recompute everything (many hours on one core): `bash run_manuscript.sh`. A coarse check of the pipeline: `SMOKE=1 bash run_manuscript.sh`. Repeating a run with the same package versions reproduces `diagnostics.csv` bit for bit.

## Formats

CSV (comma separated, header row), plain text, NumPy `.npz`, PNG, PDF, Python 3 and Bash scripts. Software: Python 3.9 or newer with NumPy, SciPy and Matplotlib.

## Licences

Code (`code/`): MIT licence (`code/LICENSE`). Data and figures: as stated in the dataset metadata.
