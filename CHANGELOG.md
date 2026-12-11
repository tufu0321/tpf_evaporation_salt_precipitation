# Changelog

All notable changes are listed here, newest first. Releases 1.x are the public code of the paper; their simulations are identical to the internal development version v11, and every 1.x release reproduces its `diagnostics.csv` files bit for bit. The internal versions v1–v11 (development solver `tri_phase_sessile_manuscript_final_v<N>.py`, not published) are listed below them because they explain the modelling and numerical choices that appear in the paper.

## 1.4.0 (2026-12-11): public release
- Repository prepared for publication: README with installation, quick start and citation; licence; GitHub Actions smoke test (`.github/workflows/smoke-test.yml`); extended `.gitignore`.
- Comments and docstrings no longer cite manuscript section, equation or proposition numbers, which change between versions of the paper; they name the result instead (for example "energy-law theorem", "sharp-interface velocity law").
- `CODE_REFERENCE.md` now lists every function, including internal helpers. This changelog now also covers the development versions v1–v4.
- New `make_darus_folder.sh` and `DATA_README.md`: assemble the data publication (code, results, figures, checksums) from a finished run; the figures of the paper can be redrawn from it with `POSTONLY=1`.
- Comments, help texts and documentation only: the diagnostics files are reproduced bit for bit.

## 1.3.1 (2026-12-10): terminology in figure labels
- Figure labels follow the manuscript's term *zero-evaporation salt fraction* χ\* instead of "arrest": Raoult–Kelvin figure titles "(a) where evaporation stops", "(b) approach to χ\*"; λ → 0 figure panel "Distance from χ\*"; start-up messages. Function, file and column names are unchanged (`tc_arrest_chi_c`, `lg_arrest_gap`, `fig_raoult_kelvin_arrest`), so existing results and the LaTeX source still match. Plotting and messages only.

## 1.3.0 (2026-12-10): one printed text size for all figures
- New module `figure_style.py`, used by all three scripts: one plot style (font DejaVu Sans, also for mathematics) and one printed text size per role. Printed sizes: titles 9 pt, axis labels 8.5 pt, tick labels and legends 7.5 pt, panel labels 8.5 pt. The figures are drawn 5 to 16 inches wide but included at (a fraction of) the text width, so fixed font sizes printed up to a factor of two apart. Before a manuscript figure is saved, its text is now scaled to the printed size, using the width at which the LaTeX source includes it (`DISPLAY_FRACTION`).
- `validation_plots.py` now uses the same style as the solver (grid lines, no legend frames).
- Shorter panel titles where four or three panels share the text width (λ → 0 figure, comparison figure). The velocity-verification title is set on two lines.
- `--postprocess-only` together with `--mesh-convergence-study`, `--time-step-convergence-study` or `--interface-thickness-study` now redraws from the existing runs instead of deleting and rerunning them. `POSTONLY=1 bash run_manuscript.sh` therefore redraws every figure of the paper without simulating.
- Plotting only: the diagnostics files are reproduced bit for bit.

## 1.2.0 (2026-11-30): energy figure, panel (b)
- `_make_tc_energy_budget_figure`: panel (b) now plots only positive rates on a plain log axis: the dissipation split, the reservoir power dW_bdry/dt (open system) and the measured rate -dE_h/dt + dW_con/dt + dW_bdry/dt, which equals D_h by the energy law. Previously panel (b) compared D_h with -dE_h/dt alone on a symmetric-log axis. In the open system that quantity changes sign while the reservoir supplies energy about as fast as it is dissipated, which looked like a failure of the balance. Channels that are zero throughout are no longer listed. Plotting only; the simulations and diagnostics are unchanged.
- The figure collection copies the PDF version of every figure next to the PNG in `figures/main/`, `figures/appendix/` and `figures/extra/`.
- `POSTONLY=1 bash run_manuscript.sh` now also redraws the figures of the single runs (`ca`, `ca60`, `evap`, `ep`, `pc`) with `--postprocess-only`, so the new energy figures need no new simulation.

## 1.1.0 (2026-11-26): evaporation-only reference case
- New step `evap` in `run_manuscript.sh`: the baseline sessile-droplet run with the precipitation channel off (`--R-prec 0`), written to `manuscript_final_run/evap_only/`.
- New script `compare_evaporation_precipitation.py`: comparison figure `fig_evaporation_vs_precipitation` (copied to `figures/main/`) and `evaporation_vs_precipitation_summary.csv`.
- The solver is unchanged (same checksum as 1.0.0), so all earlier results remain valid.

## 1.0.0 (2026-10-14): manuscript release
- Solver renamed `ternary_pf_solver.py`, post-processing renamed `validation_plots.py`, run script renamed `run_manuscript.sh`. The run script gains `ONLY=…` for single steps and checks `SHA256SUMS`.
- Revision notes moved from the source into this file. No numerical changes relative to v11.

## v11: λ → 0 fits restricted to the asymptotic regime
- `--limit-fit-max-lambda` (default 0.02): the linear λ → 0 fits use only λ ≤ 0.02. Larger λ are plotted as crosses and are not fitted. At λ = 0.0255 the diffuse layer at the droplet apex begins to overlap the substrate layer. Plotting only; the runs are unchanged.

## v10: robustness of the salt projection
- `set_mineral_field`: the fluids that refill a cell after the salt projection now take shares from the *positive* parts of φ₁ and φ₂, and fill exactly 1 − φ₃. Previously a cell with a slightly negative fluid fraction could receive a share outside [0, 1]. In the λ = 0.009 run this made the constraint work W_con grow exponentially, and the run diverged. For nonnegative fractions the result is unchanged. The change also removed the occasional negative capillary dissipation in the production runs.
- Blow-up guard: a run stops and writes `FAILED.txt` when min φ < `--blowup-min-phi` (−0.25) or the energy is not finite.
- λ → 0 study: validity checks for every run (finite energy, liquid area ≥ 0, mean salt fraction in [0, 1], min φ ≥ −0.05). The arrest distance and the liquid loss after the transient were added as diagnostics, along with `--limit-dt-override`. The final W_con is reported per run.

## v9: pore-clogging diagnostics
- New diagnostics on the mineral contour φ₃ = 0.5: `pore_grain_substrate_gap` and `pore_throat_width`. New figure `fig_pore_closure_*`. The pore run extends to t = 4.

## v8: λ-scaled time step in the λ → 0 study
- The exchange coefficients scale as K/λ², so the stable time step shrinks with λ. `--limit-dt-scaling` (default quadratic) sets Δt ∝ λ² below λ = 0.018, with the number of steps and the output intervals scaled so that all runs reach the same times.

## v7: interface-thickness dependence
- Default a_c = 30 (was 10). This keeps the Raoult–Kelvin arrest composition below χ^c = 1 (a physical brine).
- Default D_c = 3×10⁻² (was 8×10⁻⁵). This keeps the interface Péclet number λV/D_c below one. At the smaller value, salt was left behind on the gas side of the receding diffuse layer, and the evaporation rate depended strongly on λ.
- The energy-law figure shows the boundary work W_bdry of the humidity reservoir, so the open-system balance visibly closes.

## v6: diagnostics for the evaporation law
- `--diag-every`: diagnostics rows independent of the snapshot interval. Least-squares evaporation rates.
- `--tc-preequilibrate-time`: capillary relaxation before t = 0 with the chemistry off and the liquid volume fixed.
- Closed-form arrest composition (`tc_arrest_chi_c`) and arrest diagnostics; brine-bound diagnostics; `--tc-chi-c-initial`.

## v5: thermodynamically consistent exchange formulation
- `--formulation tc` (default): the reduced model of the paper, with reactions as Onsager exchanges driven by potential differences, the density metric ρ(Φ), energy E_h = E_GL + E_ch, conservative salt and vapour, and the discrete energy balance recorded per step.
- The earlier formulations remain available as `--formulation reaction_only` and `--legacy`. They are not used in the paper.
- Changed defaults: equal well depths c_l = c_g = c_m = 1 (c_m was 1.2), so that all pairwise interfaces have the same tension and the Young angle is 90°; interface weight 1 (was 4, which made the effective rates four times the stated ones); the initial diffuse profiles use the equilibrium steepness k = √δ (previously k = 1, so initial interfaces were about √2 too wide and first relaxed).

## v4: discrete energy budget for the source-term models
- New `EnergyBudget`: per step it records the relaxation dissipation D, the work W_r of the evaporation and precipitation sources and the energy change W_dep of the dry-out deposition, and checks E_h(t) − E_h(0) = −∫D + ∫W_r + ∫W_dep. The residual is printed as `E_res`, and the budget terms are written to `diagnostics.csv`.
- The steppers record their relaxation and reaction increments for the budget. The discrete gradient energy and its potential now use the same difference operator (`energy_gradient_operator`, `energy_potential`, `_centered_diff_1d`).
- New figure `fig_energy_budget_<test>`.

## v3: pore-clogging set-up
- New parameter `pore_bridge_center_y` (default 0.22): the initial liquid bridge of the pore test is centred at the height of the grain centres, so that the salt and the last liquid sit in the throat between the grains. The earlier value 0.16 placed the bridge below the grains.

## v2: salt conservation and reaction-only interface motion
- New default stepper (`one_step_reaction_only`): the inert substrate is held exactly; new mineral forms only through the precipitation source (no Allen–Cahn drift of the mineral, ν_gm = 0); a nonlocal liquid-area constraint removes curvature-driven area loss, so the liquid area changes only by evaporation and precipitation.
- Exact salt conservation: the salt sink ρ_m dm/dt is tied to the mineral actually formed and capped by the available salt; salt is transported conservatively and follows the receding liquid; salt left at dry-out is deposited as mineral. The log reports `salt_err`.
- New helpers: `build_harmonic_flux_matrix` (no flux into cells without the phase), `conservative_salt_update`, `salt_rejection_transfer`, `set_mineral_field`, `vapour_update_legacy`.
- Default evaporation rate R_evap = 0.15 (was 0.01).
- `--legacy` reproduces the v1 behaviour (`one_step_legacy`).

## v1: initial finite-volume solver
- Cell-centred finite-volume discretization of a reduced ternary Allen–Cahn model on a uniform grid (two-point flux approximation). Semi-implicit phase step with implicit diffusion and linear stabilization; double-well and reaction terms explicit.
- Evaporation and precipitation as interfacial source terms q_g ∝ γ_lg R_evap (1 − χ^v/χ^v_sat) and q_m ∝ γ_lm R_prec (χ^c/χ^c_eq − 1), limited by a source limiter; conservative phase-weighted transport of salt and vapour with optional smoothing; a ratchet lock that keeps precipitated mineral in place.
- Benchmarks `sessile_evaporation`, `sessile_precipitation`, `sessile_contact_angle` (diffuse triple junction with calibrated well depths, or a rigid-wall reference via `--rigid-wall-benchmark`) and `sessile_pore_clogging`.
- Studies: interface thickness at fixed grid with the profile-collapse figure, mesh and time-step convergence, droplet radius (λ/R → 0, optionally extended until the angle has settled), and comparison of finished runs (`--compare-dirs`); checkpoints and `--resume`; manuscript figures and summary tables.
