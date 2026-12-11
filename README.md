# Ternary phase-field model for evaporation-induced salt precipitation

This repository contains the solver and the scripts that produce every computed figure and number in

> T. Ghosh, R. Helmig, C. Rohde,
> *A ternary phase-field model for evaporation-induced salt precipitation:
> Sharp-interface asymptotics and numerical verification*, in preparation for the International Journal of Multiphase Flow.

The solver computes the reduced, diffusion-dominated model of the paper. Three phases are tracked: liquid brine, gas and mineral salt. Evaporation and precipitation are Onsager exchanges between them, driven by differences of chemical potentials of a single free energy. Salt is transported in the brine, and vapour in the gas, which is connected to an ambient-humidity reservoir. The discretization is a cell-centred finite-volume scheme with a linearly stabilized, semi-implicit time step. It conserves the phase-fraction constraint and the salt inventory to round-off. In every step it also records the discrete energy balance.

## Contents

| File | Purpose |
|---|---|
| `ternary_pf_solver.py` | The solver: model, discretization, diagnostics, parameter studies and figures (single file, command-line interface). |
| `validation_plots.py` | Post-processing of the humidity and vapour-diffusivity sweeps and of the two contact-angle runs (evaporation rate, zero-evaporation salt fraction, salt at the interface, two-sided contact angle). |
| `compare_evaporation_precipitation.py` | Comparison of the evaporation-only run with the full run (figure and summary table). |
| `figure_style.py` | Common plot style and one printed text size for all figures of the paper (used by the three scripts). |
| `run_manuscript.sh` | Runs every simulation of the paper and collects the figures under the file names used in the paper. |
| `make_darus_folder.sh`, `DATA_README.md` | Assemble the data publication (DaRUS) from a finished run, with its dataset description. |
| `CODE_REFERENCE.md` | What each part of the code does: function reference, time step, diagnostics columns, output files, parameters and their symbols in the paper. |
| `CHANGELOG.md` | Changes of the public releases and the development history of the solver. |
| `requirements.txt` | Python packages. |
| `CITATION.cff` | Citation metadata (GitHub shows it as "Cite this repository"). |
| `SHA256SUMS` | Checksums of the code files of this release; `run_manuscript.sh` checks them at start-up. |
| `LICENSE` | Licence. |
| `.github/workflows/smoke-test.yml` | Continuous-integration check: a short pipeline run on every push. |

## Installation

The code needs Python 3.9 or newer with NumPy, SciPy and Matplotlib, and Bash for the run script. It runs on a single core and needs no compilation or GPU.

```bash
git clone https://github.com/tufu0321/tpf_evaporation_salt_precipitation.git
cd tpf_evaporation_salt_precipitation
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The pipeline was checked with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11.

## Quick start

A single short simulation of the sessile droplet on a coarse grid (under a minute):

```bash
python3 ternary_pf_solver.py --test sessile_precipitation --nx 96 --ny 56 \
        --steps 300 --tc-a-c 30 --Dc 3e-2 --tc-preequilibrate-time 0.005 \
        --make-manuscript-figures --outdir quick_run
```

The results are written to `quick_run/sessile_precipitation/` (see "Output of a run" below).

A check of the whole pipeline (about 6 minutes):

```bash
SMOKE=1 bash run_manuscript.sh
```

The smoke run executes every step of the full pipeline on a coarse grid with only a few time steps. It writes to `smoke_run/` and `smoke_figures/`. It checks that every study runs and that every expected figure file is produced. Its figures are **not** meaningful: the interface is resolved by fewer than two cells.

## Reproducing the paper

```bash
bash run_manuscript.sh
```

This deletes and recreates `manuscript_final_run/` (all simulations) and `figures/` (the figures). When it finishes, `figures/main/` holds the 11 computed figures of Section 6 of the paper and `figures/appendix/` the 7 computed figures of Appendix B, each as PNG (300 dpi) and as vector PDF, under the file names used in the paper. The schematic figures of Sections 2 and 3 are not produced by the code. Section and figure numbers in this README refer to the current version of the manuscript.

The full run takes many hours on one core. The most expensive steps are:
- the λ → 0 study, whose finest run uses 640 × 372 cells with Δt = 2.5×10⁻⁵;
- the pore-clogging run, 40 000 steps to t = 4;
- the droplet-radius study, which extends each radius until its contact angle has settled.

All steps are independent except the final post-processing. They can be run separately, or in parallel in separate shells, with `ONLY`:

```bash
ONLY="ep" bash run_manuscript.sh                 # one step
ONLY="rh dv" bash run_manuscript.sh              # several steps
ONLY="lambda_limit" bash run_manuscript.sh       # redraws the lambda -> 0 figure;
                                                 # finished runs are reused
POSTONLY=1 bash run_manuscript.sh                # redraw all figures from the
                                                 # existing runs (no simulation)
```

With `ONLY` or `POSTONLY`, existing results are kept. The step keys are listed in the header of `run_manuscript.sh` and in the table below. An interrupted single run can be continued by calling the solver with the same arguments plus `--resume`.

The results are deterministic. Repeating a run on the same machine with the same package versions reproduces `diagnostics.csv` bit for bit. Other versions of NumPy, SciPy or BLAS can change the last digits.

`run_manuscript.sh` compares the code files with `SHA256SUMS` at start-up and prints a warning if they differ from the released version. The warning does not stop the run; it marks results that were not produced with the released code.

### Which step produces what

| Manuscript item | Step key | Produced file (in `figures/`) |
|---|---|---|
| Sec. 6.1, droplet-radius convergence (`fig:droplet_radius_convergence`) | `radius` | `main/fig_droplet_radius_convergence.png` |
| Sec. 6.1, two-sided relaxation (`fig:contact_angle_two_sided`) | `ca`, `ca60` | `main/fig_contact_angle_two_sided.png` |
| Sec. 6.2, evaporation only versus with precipitation (`fig:evap_vs_precip`) | `evap`, `ep` | `main/fig_evaporation_vs_precipitation.png` |
| Sec. 6.3, interfaces (`fig:precip_interfaces`) | `ep` | `main/fig_interfaces_sessile_precipitation.png` |
| Sec. 6.3, diagnostics (`fig:precip_diagnostics`) | `ep` | `main/fig_diagnostics_sessile_precipitation.png` |
| Sec. 6.3, energy law, contact-angle test (`fig:ca_energy_law`) | `ca` | `main/fig_energy_law_contact_angle.png` |
| Sec. 6.3, energy law, precipitation test (`fig:energy_law`) | `ep` | `main/fig_energy_law_sessile_precipitation.png` |
| Sec. 6.4, where evaporation stops (`fig:raoult_kelvin_arrest`) | `rh` | `main/fig_raoult_kelvin_arrest.png` |
| Sec. 6.4, evaporation rate (`fig:evaporation_rate`) | `rh`, `dv` | `main/fig_evaporation_rate.png` |
| Sec. 6.5, pore interfaces (`fig:pore_interfaces`) | `pc` | `main/fig_interfaces_sessile_pore_clogging.png` |
| Sec. 6.5, pore closure (`fig:pore_closure`) | `pc` | `main/fig_pore_closure_sessile_pore_clogging.png` |
| App. B, mesh convergence (`fig:mesh_convergence`) | `mesh` | `appendix/fig_mesh_convergence_raw_manuscript_sessile_precipitation.png` |
| App. B, time-step convergence (`fig:time_step_convergence`) | `dt` | `appendix/fig_time_step_convergence_raw_manuscript_sessile_precipitation.png` |
| App. B, interface profile (`fig:profile_collapse`) | `lambda` | `appendix/fig_diffuse_interface_profile_collapse.png` |
| App. B, salt at the interface (`fig:salt_skin`) | `rh` (or `ep`) | `appendix/fig_salt_skin_sessile_precipitation.png` |
| App. B, interface velocity (`fig:interface_velocity`) | `ep` | `appendix/fig_interface_velocity_verification_sessile_precipitation.png` |
| App. B, interface thickness at fixed grid (`fig:robustness`) | `lambda` | `appendix/fig_interface_thickness_study_sessile_precipitation.png` |
| App. B, limit λ → 0 (`fig:lambda_limit`) | `lambda_limit` | `appendix/fig_interface_thickness_limit_sessile_precipitation.png` |

### Where the numbers in the text come from

Every number quoted in Section 6, Appendix B and Table 1 can be read from the run outputs. The listed summary files are written to the `manuscript_figures/` folder of the respective run or study, `validation_summary.csv` to `figures/validation/`, and `evaporation_vs_precipitation_summary.csv` to `figures/comparison/`.

| Quantity | Source |
|---|---|
| Energy balance, conservation errors, dissipation split | `diagnostics.csv` of `ca`, `ep`, `pc` (columns `budget_*`, `salt_budget_rel_error`, `water_budget_rel_error`, `tc_*`), and the `step=` lines of the logs |
| Liquid area, precipitated area, mean salt fraction | `diagnostics.csv` (`liquid_area`, `precipitated_mineral_area`, `mean_chi_c_liquid`) |
| Zero-evaporation salt fraction χ\* and the distance from it | `diagnostics.csv` (`lg_chi_c_arrest`, `lg_arrest_gap`); `raoult_kelvin_arrest.csv`, `validation_summary.csv` |
| Evaporation-rate fits | `validation_summary.csv` |
| Evaporation only versus with precipitation (liquid loss split into evaporated and converted liquid, arrest, salt partition, W_con) | `evaporation_vs_precipitation_summary.csv` |
| Pore closure time, throat width | `sessile_pore_clogging/diagnostics.csv` (`pore_grain_substrate_gap`, `pore_throat_width`) |
| Contact angles, λ/R extrapolation | `droplet_radius_study_summary.csv`, `validation_summary.csv` |
| Interface width, profile collapse | `diffuse_interface_profile_collapse_summary.csv` |
| Interface velocity | `interface_velocity_summary_*.csv` |
| Mesh and time-step convergence | `mesh_convergence_raw_manuscript_summary_*.csv`, `time_step_convergence_raw_manuscript_summary_*.csv` |
| λ → 0 extrapolation | `interface_thickness_limit_fits_*.csv`, `interface_thickness_limit_runs_*.csv` |

## Running the solver directly

```bash
python3 ternary_pf_solver.py --help
python3 ternary_pf_solver.py --test sessile_precipitation --tc-a-c 30 --Dc 3e-2 \
        --tc-preequilibrate-time 0.05 --steps 5000 --make-manuscript-figures --outdir my_run
```

The model parameters of the paper are the defaults of the `Params` class in `ternary_pf_solver.py`. The exceptions are `--tc-a-c 30 --Dc 3e-2 --tc-preequilibrate-time 0.05`, which the run script passes explicitly. `CODE_REFERENCE.md` maps every parameter to its symbol in the paper.

### Output of a run

A run writes to `<outdir>/<test>/`:

| Output | Content |
|---|---|
| `parameters.txt` | All parameters of the run. |
| `diagnostics.csv` | One row per diagnostics step: areas, compositions, energy terms, conservation errors, interface measurements (columns explained in `CODE_REFERENCE.md`). |
| `snapshots/snapshot_<step>.npz`, `.png` | Phase fields, salt and vapour fractions at the save steps. |
| `checkpoint.npz` | Latest state, for `--resume`. |
| `figures/` | Quick-look plots of the diagnostics. |
| `manuscript_figures/` | Figures and summary tables, with `--make-manuscript-figures`. |
| `FAILED.txt` | Only written if the run was stopped by the blow-up guard (min φ < −0.25 or a non-finite energy). |

Each log line `step=…` reports:
- the free energy `E`, liquid area `Al` and precipitated area `Am_new`;
- the relative salt and water errors `salt_err` and `water_err`, which stay at round-off;
- `E_res`, the energy-balance residual relative to the total dissipated and supplied energy;
- `maxdE`, the largest single-step increase of E_h − W_con − W_bdry (0 means monotone);
- `minDcap` and `minDrx`, the smallest single-step capillary and reaction dissipation.

## Data publication

`bash make_darus_folder.sh`, run after `run_manuscript.sh`, assembles `darus_upload/` and `darus_upload.zip` for the research-data repository: the code, the results of every simulation (parameters, diagnostics, summary tables, logs, and the snapshots needed to redraw the figures), the figures of the paper and checksums. `DATA_README.md` becomes the dataset description. Checkpoints and images that can be regenerated are left out. `POSTONLY=1 bash run_manuscript.sh` redraws every figure of the paper from the published data.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{GhoshHelmigRohde_ternaryPF,
  author  = {Ghosh, Tufan and Helmig, Rainer and Rohde, Christian},
  title   = {A ternary phase-field model for evaporation-induced salt precipitation:
             Sharp-interface asymptotics and numerical verification},
  journal = {International Journal of Multiphase Flow},
  note    = {In preparation},
}
```

The same information is in `CITATION.cff`.

## Licence

The code is released under the MIT licence (see `LICENSE`).

## Questions and issues

Please open an issue in this repository.
