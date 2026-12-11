# Code reference

This document explains how `ternary_pf_solver.py` and `validation_plots.py` are organised, what each function does, and how the code relates to the equations of the paper. Equation and section names refer to the manuscript. To run the code, see `README.md`.

Terminology: the manuscript calls χ\* the *zero-evaporation salt fraction*; in the code and in the column names it is still called the arrest composition (`tc_arrest_chi_c`, `lg_chi_c_arrest`, `lg_arrest_gap`).

## 1. Overview

`ternary_pf_solver.py` is one self-contained module. It is organised in the following blocks, in file order:

| Block | Content |
|---|---|
| Parameters | `Params` dataclass with all model, numerical and plotting parameters. |
| FVM grid and operators | Cell-centred grid, finite-volume diffusion matrices, gradient and Laplacian. |
| Model utilities | Double-well potential, initial geometries, surface tensions and Young angle, contact-angle settling tests. |
| Diagnostics and plotting | Energy, contact angle, pore and interface measurements, the `diagnostics()` row, snapshot and history I/O, manuscript figures. |
| Verification figures and studies | Energy-law, interface-velocity and profile-collapse figures, and the convergence, interface-thickness, λ → 0 and droplet-radius studies. |
| Time stepping | The thermodynamically consistent (TC) exchange step of the paper and older steppers kept for comparison. |
| Driver | `run_single()` (one simulation) and `main()` (command-line interface). |

Only the TC formulation (`--formulation tc`, the default) is used in the paper. The steppers `one_step_reaction_only`, `one_step_legacy` and `one_step_rigid_wall_contact_angle` are earlier development models. They are selected only by `--formulation reaction_only`, `--legacy` or `--rigid-wall-benchmark`. The same holds for the functions marked *(non-TC)* below.

## 2. State variables and discrete model

The state on an `nx × ny` cell-centred grid consists of three arrays:

- `phi` (shape `3 × ny × nx`): phase fractions φ₁ (liquid brine), φ₂ (gas) and φ₃ (mineral), with Σφᵢ = 1;
- `chi_c`: salt mass fraction of the brine, χ^c;
- `chi_v`: vapour mass fraction of the gas, χ^v.

Internally, the TC step works with conserved inventories (`tc_inventories`, `tc_fractions`):

- S = ρ_ℓ φ̃₁ χ^c + ρ_m φ₃ is the total salt, dissolved plus mineral;
- V = ρ_g φ̃₂ χ^v is the vapour in the gas;
- the liquid water ρ_ℓ φ̃₁ − (S − ρ_m φ₃) is implied.

Here φ̃ is the regularised fraction φ + `tc_eps_liquid`.

The free energy is E_h = E_GL + E_ch:

- E_GL = Σ [W(φ)/λ + λ/2 |∇_h φ|²] Δx Δy uses face differences (`tc_gl_energy`);
- f_ch = ρ_ℓ φ̃₁ ψ_c(χ^c) + ρ_g φ̃₂ ψ_v(χ^v) + Σ ρᵢ eᵢ φᵢ, with quadratic ψ_c and ψ_v (`tc_chem_energy_density`).

Phase evolution is a pairwise exchange law with an immobile crystal (`one_step_tc`):

```
rho(Phi) d_t phi_i = - sum_j H_ij d_ij
d_12 = mu_1 - mu_2 - rho_l mu_V          (evaporation; salt stays in the brine)
d_13 = mu_1 - mu_3                       (precipitation)
H_12 = mobility/(2 lambda) + K_12/lambda^2,  H_13 = K_13/lambda^2,  H_23 = 0
```

Species follow conservative transport equations (`tc_species_update`):

```
d_t S = div(D_c rho_l phi_1 grad chi_c)
d_t V = div(D_v rho_g phi_2 grad chi_v) + rho_l y_12/dt     (+ Dirichlet reservoir on top)
```

### One time step (`one_step_tc`)

1. **Potentials.** Compute the phase potentials μᵢ and the vapour potential μ_V at (φⁿ, Sⁿ, Vⁿ) (`tc_potentials`).
2. **Pair differences and coefficients.** Form the pair differences d₁₂ and d₁₃ (`tc_pair_differences`) and the exchange coefficients (`tc_exchange_coefficients`, `tc_onsager`). Apply the nonnegative admissibility factors (`tc_admissibility`): the substrate cannot dissolve, and growth and condensation are limited by the available salt and vapour.
3. **Increments.** Solve for the pair increments y₁₂ and y₁₃ with the stabilised semi-implicit operator (`TCOperators`). Then Δφ₁ = −y₁₂ − y₁₃, Δφ₂ = y₁₂ and Δφ₃ = y₁₃, so Σᵢ Δφᵢ = 0 holds exactly.
4. **Salt projection.** Where the step left S − ρ_m φ₃ < 0, the excess mineral is returned to the fluids (`tc_salt_projection`, `set_mineral_field`). Its energy change is the constraint work W_con.
5. **Species.** Take a backward-Euler species step with the vapour source ρ_ℓ y₁₂ and the humidity reservoir (`tc_species_update`).
6. **Energy record.** Record the energy terms: the capillary, reaction and diffusion dissipation, W_con and the boundary work W_bdry (`TCEnergyBudget`).

`run_single()` calls this step in a loop. At every diagnostics step it writes one row of `diagnostics.csv`. At every save step it also writes a snapshot and a checkpoint, and stops the run (`FAILED.txt`) if min φ < `blowup_min_phi` or the energy is not finite.

## 3. Function reference: `ternary_pf_solver.py`

### Parameters
| Name | Purpose |
|---|---|
| `Params` | Dataclass with all parameters and their defaults; see Section 6 for the paper's symbols. |

### FVM grid and operators
| Name | Purpose |
|---|---|
| `make_grid` | Cell-centre coordinates and spacings Δx, Δy. |
| `idx` | Linear index of cell (j, i). |
| `build_harmonic_flux_matrix` | Sparse matrix of div(a ∇u) with harmonic face means and no-flux boundaries; a face next to a cell with a = 0 carries no flux (salt cannot enter the gas). |
| `build_fvm_diffusion_matrix` | Sparse FVM matrix of div(a ∇u) with homogeneous Neumann boundaries. |
| `fvm_laplacian` | Explicit five-point Laplacian L_h; −λ L_h φ is the exact derivative of the face-difference gradient energy. |
| `fvm_gradient` | Cell-centred gradient, used in diagnostics. |
| `Operators` | Factorised operators shared by the steppers (phase matrix, scalar solvers). |
| `RigidWallContactAngleOperators` | *(non-TC)* Binary operator with a variational wall energy for `--rigid-wall-benchmark`. |

### Model utilities
| Name | Purpose |
|---|---|
| `set_profile_steepness`, `H` | Equilibrium profile 1/(1 + e^{k d/λ}) with k = √δ; used to build the initial diffuse geometries. |
| `project_simplex`, `W_dW`, `constrained_force` | Simplex projection, double-well potential and its derivative, and the constrained (mean-free) force. |
| `substrate_mask`, `sessile_droplet_indicator` | Initial substrate and spherical-cap droplet. |
| `pairwise_surface_tension`, `theoretical_young_angle_deg` | σᵢⱼ = √δᵢⱼ/3 in the solver scaling and the Young angle cos θ_Y = (σ_gm − σ_lm)/σ_lg. |
| `contact_angle_settling_time`, `contact_angle_flatness_time`, `contact_angle_settled_check` | When an angle history has settled: close to the target, or no longer moving (flatness, used for the radius study). |
| `configure_contact_angle_relaxation` | Sets up the source-free contact-angle benchmark (diffuse triple junction by default). |
| `apply_substrate_lock`, `enforce_liquid_volume`, `enforce_phase_area`, `smooth_phi`, `smooth_scalar`, `reactions` | *(non-TC)* Constraints, smoothing and source terms of the older steppers. |
| `initialise` | Initial phase, salt and vapour fields for each `--test` (droplet, pore with two grains, substrate). |

### Energy and diagnostics
| Name | Purpose |
|---|---|
| `phase_energy`, `total_phase_energy` | Ginzburg–Landau energy density and its integral (plus the wall energy in rigid-wall mode). |
| `energy_gradient_operator`, `energy_potential`, `EnergyBudget` | *(non-TC)* Discrete energy budget of the older steppers. |
| `measure_contact_angle` | Apparent contact angle: circle fit to the liquid–gas level set, extrapolated to the substrate. |
| `pore_opening_width` | Open width along one horizontal line (not used in the paper). |
| `pore_grain_substrate_gap` | Smallest open vertical gap between the substrate and a grain on the contour φ₃ = 0.5 (0 means the pore opening beside the grain is closed). |
| `pore_throat_width` | Smallest open width between the two grains on φ₃ = 0.5. |
| `measure_lg_interface_height`, `local_lg_interface_diagnostics` | Height, curvature and interfacial compositions of the liquid–gas interface on the droplet centreline. |
| `tc_affinity_e_outer` | Evaporation affinity A_e from outer values. |
| `tc_arrest_chi_c` | Zero-evaporation salt fraction χ\* (where evaporation stops), the root of A_e(χ\*, χ^v) = −σ H (velocity law with V = 0). |
| `tc_min_a_c_for_physical_brine` | Smallest a_c that keeps χ\* < 1. |
| `tc_lg_velocity_prediction` | Parameter-free prediction of the normal velocity of the liquid–gas interface (velocity law, Section 5), with its capillary part. |
| `diagnostics` | One row of `diagnostics.csv` (Section 4). |
| `save_snapshot`, `save_history`, `load_history_csv`, `save_checkpoint`, `load_checkpoint` | Output and restart files. |

### Figures
| Name | Purpose |
|---|---|
| `plot_diagnostic_curves` | Quick-look plots in `<run>/figures/`. |
| `make_manuscript_figures` | Figures of one run: diagnostics, snapshot grid, energy law, pore closure, contact angle. |
| `make_snapshot_grid_figure`, `choose_snapshot_files_by_time` | Interface snapshot grids (`fig_interfaces_*`); `--snapshot-focus-end` concentrates the panels in a time window. |
| `make_contact_angle_relaxation_figure`, `make_young_neumann_angle_figure` | Contact-angle history and contours. |
| `_make_tc_energy_budget_figure` | Energy law: E_h − E_h(0) against −∫D + W_con + W_bdry, and the dissipation split (`fig_energy_budget_*`). |
| `make_energy_budget_figure` | Energy-law figure; for TC runs it calls `_make_tc_energy_budget_figure`. |
| `make_energy_dissipation_figure` | Energy and dissipation-rate figure (not used in the paper). |
| `make_interface_velocity_figure`, `_make_tc_interface_velocity_figure` | Measured centreline velocity against the velocity law (`fig_interface_velocity_verification_*`). |
| `make_interface_profile_collapse_figure` | Computed apex profiles against 1/(1 + e^{kξ}) for several λ (`fig_diffuse_interface_profile_collapse`). |
| `make_additional_verification_figures` | Calls the energy and velocity figures for an existing run. |
| `compare_diagnostic_histories` | Overlay of several runs (`--compare-dirs`). |
| `write_run_summary` | `manuscript_summary.csv` of a run. |

### Parameter studies
| Name | CLI flag | Purpose |
|---|---|---|
| `run_mesh_convergence_study`, `make_mesh_convergence_figure` | `--mesh-convergence-study` | Same physical problem on several grids (`--grid-scales`), evaluated at a common time (`--convergence-t-eval`). |
| `run_time_step_convergence_study`, `make_time_step_convergence_figure` | `--time-step-convergence-study` | Same problem with several Δt (`--dt-values`). |
| `_value_at_time`, `_final_value`, `_common_eval_time`, `_observed_order`, `_loglog_error_fit`, `_plot_loglog_convergence`, `_render_convergence_grid`, `_render_raw_value_grid` | | Interpolation to a common time, observed orders, convergence plots (log-log and raw values). |
| `_convergence_study_fields`, `_manuscript_convergence_fields` | | Quantities shown in the convergence figures (all, and the subset used in the paper). |
| `REDRAW_STUDIES`, `_study_root`, `_study_run` | `--postprocess-only` with a study flag | Redraw mode: reuse the existing runs of the mesh, time-step and interface-thickness studies instead of deleting and rerunning them. |
| `run_interface_thickness_study` | `--interface-thickness-study` | Several λ on the fixed production grid; also builds the profile-collapse figure. |
| `run_interface_thickness_limit_study` | `--interface-thickness-limit-study` | λ → 0 at fixed λ/Δx: grid scaled with 1/λ, Δt ∝ λ² below λ = 0.018, linear fits through λ ≤ `--limit-fit-max-lambda`, validity checks, reuse of finished runs. |
| `run_droplet_radius_study`, `run_droplet_radius_study_until_settled`, `postprocess_droplet_radius_study` | `--droplet-radius-study` | Several droplet radii at fixed λ and Δx; runs are extended until the angle has settled. |
| `_droplet_radius_study_geometry` | | Geometry and grid of one radius scale (shared by run and post-processing, so that both find the same folders). |
| `make_droplet_radius_convergence_figure`, `_lambda_over_R_fits` | | Angle against λ/R with a linear extrapolation to λ/R → 0. |
| `evaporation_rate` | | Least-squares liquid-loss rate over a time window. |

### TC formulation (the model of the paper)
| Name | Purpose |
|---|---|
| `tc_chemistry_active` | Chemistry off for the source-free contact-angle tests. |
| `tc_psi_c`, `tc_dpsi_c`, `tc_psi_v`, `tc_dpsi_v`, `tc_omega_c`, `tc_omega_v` | Quadratic bulk energies, their derivatives and the grand potentials ω = ψ − χψ′. |
| `tc_set_reference_energies` | Reference energies eᵢ such that A_e = 0 at (χ_sat, χ_ref) and A_c = 0 at χ_eq. |
| `tc_fractions`, `tc_inventories`, `tc_total_water_density` | Conversion between (φ, χ^c, χ^v) and the inventories (S, V); water density. |
| `tc_chem_energy_density`, `tc_chem_derivatives`, `tc_total_energy`, `tc_gl_energy` | Chemical energy, its derivatives, total energy (E_GL, E_ch). |
| `tc_potentials`, `tc_pair_differences` | Phase potentials μᵢ, vapour potential μ_V, and d₁₂, d₁₃. |
| `tc_Q`, `tc_onsager`, `tc_exchange_coefficients` | Affinity prefactors, Onsager coefficients (calibrated to linear Hertz–Knudsen evaporation and quadratic mass-action precipitation) and the exchange coefficients H₁₂, H₁₃. |
| `tc_admissibility` | Nonnegative, state-dependent scaling of the coefficients: the substrate cannot dissolve, growth is limited by the dissolved salt, condensation by the available vapour. |
| `tc_E_beta`, `tc_beta_from_E` | Kinetic factor 𝓔(β) of the velocity law and its inverse. |
| `tc_density` | Mixture density ρ(Φ). |
| `TCOperators` | Stabilised semi-implicit phase operator [diag ρⁿ − Δt c L_h + Δt c (S/λ²)(I − 11ᵀ/N)], factorised and refactorised when ρ changes by more than `tc_refactor_tol`. |
| `tc_salt_projection`, `set_mineral_field` | Salt projection and refill of the fluids with positive-part shares (keeps the simplex exact). |
| `tc_species_update`, `_spd_solve`, `harmonic_dirichlet_form` | Backward-Euler salt and vapour step (Jacobi-preconditioned CG) and its diffusion dissipation. |
| `one_step_tc` | One TC time step (Section 2). |
| `TCEnergyBudget` | Cumulative energy balance E_h(t) − E_h(0) = −∫D + W_con + W_bdry + residual, with D = D_cap + D_rx + D_diff; also the largest single-step energy increase. |
| `tc_prepare`, `tc_parameter_report` | Start-up: reference energies; printed table of β, 𝓔(β), interface Péclet number λV/D_c and zero-evaporation salt fraction. |
| `tc_preequilibrate` | Capillary relaxation before t = 0 with the chemistry off and fixed liquid volume (`--tc-preequilibrate-time`). |

### Other steppers *(non-TC)*
| Name | Purpose |
|---|---|
| `one_step` | Dispatch to the stepper of `p.formulation`. |
| `one_step_reaction_only`, `one_step_legacy`, `salt_rejection_transfer`, `conservative_salt_update`, `vapour_update_legacy` | Earlier models (not used in the paper). |
| `one_step_rigid_wall_contact_angle` | Rigid-wall Young-angle benchmark. |

### Internal helpers
| Name | Purpose |
|---|---|
| `_history_arrays` | Diagnostics history (list of rows) to NumPy arrays. |
| `_centered_diff_1d` | Sparse matrix of the centred difference used by `fvm_gradient` (for the energy operator). |
| `_contact_angle_from_points`, `_measure_contact_angle_loop` | Circle fit used by `measure_contact_angle`, and a loop reference implementation kept for testing the vectorised one. |
| `_interp_column_at_crossing`, `_interp_level`, `_linear_crossing_position` | Interpolation of fields and level crossings along a grid column or profile. |
| `_centreline_lg_profile`, `_profile_collapse_snapshot` | Computed apex profile across the liquid–gas interface, and the snapshot used for it (profile-collapse figure). |
| `choose_snapshot_files`, `_contact_angle_contour_snapshots` | Snapshot selection (evenly spaced; first and last). |
| `_plot_interfaces`, `_panel_label`, `_panel_labels` | Contour panel of one snapshot and the "(a)", "(b)", … panel labels. |
| `_tc_weights` | Regularised fractions φ̃₁, φ̃₂ used by the TC formulation. |

### Driver
| Name | Purpose |
|---|---|
| `write_parameters` | `parameters.txt` of a run. |
| `run_single` | One simulation: set-up, time loop, diagnostics, snapshots, checkpoints, blow-up guard, figures. |
| `main` | Command-line interface; `python3 ternary_pf_solver.py --help` lists every option. |

## 4. Columns of `diagnostics.csv`

All areas are integrals over the domain (2D). The time `time` is nondimensional.

| Column(s) | Meaning |
|---|---|
| `step`, `time` | Time step and time. |
| `E_phase`, `E_GL`, `E_ch` | Discrete free energy E_h = E_GL + E_ch and its parts. |
| `liquid_area`, `gas_area`, `mineral_area`, `substrate_area`, `fluid_area` | ∫φᵢ. |
| `precipitated_mineral_area` | ∫(φ₃ − substrate): mineral formed since t = 0. |
| `mean_chi_c_liquid`, `mean_chi_v_gas` | Phase-weighted mean salt fraction of the brine and vapour fraction of the gas. |
| `total_dissolved_salt`, `total_precipitated_salt_like`, `total_salt_like` | Salt inventories; `salt_budget_rel_error` is the relative change of the total. |
| `total_water`, `total_vapour`, `water_budget_rel_error`, `water_balance_error` | Water inventory and its balance (change minus reservoir inflow minus liquid–mineral displacement). |
| `budget_D_cum`, `budget_D_cap_cum`, `budget_D_rx_cum`, `budget_D_diff_cum` | Cumulative dissipation and its capillary, reaction and diffusion parts. |
| `budget_Wr_cum` | Cumulative constraint work W_con of the salt projection. |
| `budget_W_bdry_cum` | Cumulative boundary work W_bdry of the humidity reservoir. |
| `budget_residual_cum`, `budget_residual_rel` | Energy-balance residual; relative to Σ\|D\| + \|W_con\| + \|W_bdry\|. |
| `budget_water_*_cum` | Cumulative water change, reservoir inflow, liquid–mineral term and clipping (the last stays 0). |
| `budget_E0` | E_h(0). |
| `tc_max_energy_increase` | Largest single-step increase of E_h − W_con − W_bdry (0 means monotone). |
| `tc_min_D_cap_step`, `tc_min_D_rx_step` | Smallest single-step capillary and reaction dissipation. |
| `budget_*_rate` | Interval-averaged rates. |
| `total_evaporation_source`, `total_precipitation_source` | Integrated conversion rates of the reaction channel. |
| `lg_interface_height_center`, `lg_interface_curvature_center`, `lg_mean_curvature_H` | Apex height and curvature of the liquid–gas interface. |
| `lg_chi_c_interface`, `lg_chi_v_interface` | Salt and vapour fraction at the apex interface. |
| `lg_chi_c_arrest`, `lg_chi_c_arrest_ambient`, `lg_arrest_gap` | Zero-evaporation salt fraction χ\* (local and ambient vapour) and χ^c_int − χ\*. |
| `lg_velocity_tc_prediction_center`, `lg_velocity_tc_capillary_part` | Velocity-law prediction at the apex and its capillary part. |
| `lg_evaporation_law_center`, `lg_evaporation_source_center`, `lg_velocity_rhs_proxy_center` | Older apex diagnostics (not used in the paper). |
| `max_chi_c_brine`, `brine_area_chi_c_above_1`, `min_liquid_water_density` | Brine bound: the brine stays physical while χ^c < 1. |
| `apparent_contact_angle_deg` | Apparent contact angle. |
| `pore_grain_substrate_gap`, `pore_throat_width`, `pore_opening_width` | Pore measures (pore test only). |
| `max_phi_sum_error`, `min_phi`, `max_phi` | Simplex error and bounds of φ. |
| `chi_c_total_variation`, `chi_v_total_variation` | Total variation of χ^c and χ^v. |

## 5. Output of the studies

Each study writes its runs under `<outdir>/<study>/` and its figures and summary tables under `<outdir>/<study>/manuscript_figures/`:

| Study | Folder | Summary files |
|---|---|---|
| Interface thickness, fixed grid | `interface_thickness_study/` | `interface_thickness_study_summary_*.csv`, `diffuse_interface_profile_collapse_summary.csv` |
| λ → 0 | `interface_thickness_limit_study/` | `interface_thickness_limit_runs_*.csv` (value per run and time), `interface_thickness_limit_fits_*.csv` (f₀, slope, R², two-finest estimate), caption text |
| Mesh | `mesh_convergence_study/` | `mesh_convergence_*summary_*.csv` |
| Time step | `time_step_convergence_study/` | `time_step_convergence_*summary_*.csv` |
| Droplet radius | `droplet_radius_study/` | `droplet_radius_study_summary.csv` |
| Humidity and D_v sweeps | `rh_sweep/chi_<value>/`, `dv_sweep/dv_<value>/` | read by `validation_plots.py` → `validation_summary.csv`, `raoult_kelvin_arrest.csv` |

## 6. Parameters and the symbols of the paper

Defaults are those of `Params`. Values passed by `run_manuscript.sh` are marked with †.

| `Params` field | CLI option | Symbol | Default |
|---|---|---|---|
| `lx`, `ly` | — | domain size | 1.0, 0.58 |
| `nx`, `ny` | `--nx`, `--ny` | grid (λ/Δx = 5.76) | 320, 186 |
| `dt`, `steps` | `--dt`, `--steps` | Δt, number of steps | 1e-4, 5000 |
| `eps_if` | `--eps-if` | interface thickness λ | 0.018 |
| `mobility` | `--mobility` | capillary mobility 1/τ | 0.08 |
| `c_l`, `c_g`, `c_m` | — | well depths δ (equal: neutral wetting) | 1, 1, 1 |
| `droplet_radius` | `--radius` | initial radius R₀ | 0.205 |
| `substrate_height` | — | substrate height | 0.075 |
| `R_evap`, `R_prec` | `--R-evap`, `--R-prec` | kinetic rates R_lg, R_lm | 0.15, 0.014 |
| `chi_v_sat`, `chi_c_eq` | — | χ^v_sat, χ^c_eq | 0.35, 0.65 |
| `rho_l`, `rho_g`, `rho_m` | `--rho-l`, `--rho-g` | densities ρ_ℓ, ρ_g, ρ_m | 1.0, 0.5, 1.8 |
| `tc_a_c`, `tc_a_v` | `--tc-a-c`, `--tc-a-v` | thermodynamic factors a_c, a_v | 30†, 10 |
| `Dc` | `--Dc` | salt diffusivity D_c = D_ℓ^c | 3e-2† |
| `tc_Dv` | `--tc-dv` | vapour diffusivity D_v = D_g^v | 0.6 |
| `tc_chi_v_ambient` | `--tc-chi-v-ambient` | ambient vapour fraction χ^v_amb (RH = χ^v_amb/χ^v_sat) | initial gas value |
| `tc_preequilibrate_time` | `--tc-preequilibrate-time` | capillary pre-equilibration time | 0.05† |
| `tc_eps_liquid` | `--tc-eps-liquid` | regularisation of φ₁ | 1e-2 |
| `tc_refactor_tol` | `--tc-refactor-tol` | refactorisation tolerance of `TCOperators` | 0.02 |
| `tc_chi_c_initial` | `--tc-chi-c-initial` | initial brine salt fraction | per test (0.76 precipitation, 0.78 pore) |
| `blowup_min_phi` | `--blowup-min-phi` | blow-up guard | −0.25 |
| `diag_every`, `save_every` | `--diag-every`, `--save-every` | diagnostics and snapshot intervals | save_every, 250 |

The fields `Dw` and `Dv` of `Params` belong to the older steppers. The TC model uses `Dc` and `tc_Dv`.

## 7. `validation_plots.py`

| Function | Purpose |
|---|---|
| `read_params`, `read_diag`, `find_runs` | Read `parameters.txt` and `diagnostics.csv` of the sweep runs. |
| `omega_c`, `Q_e`, `A_e`, `arrest_concentration` | The same closed forms as the solver: evaporation affinity and zero-evaporation salt fraction χ\*. |
| `zero_rate_chi_v` | Ambient vapour fraction at which the initial driving force vanishes (reported in the summary). |
| `window_rate`, `local_slope`, `linfit` | Least-squares rates and fits. |
| `brine_check` | Largest brine salt fraction over all runs. |
| `humidity_figure`, `transport_figure` | Rate against undersaturation and against D_v (`fig_humidity_evaporation`, `fig_transport_kinetics_crossover`). |
| `evaporation_rate_figure` | Main-text rate figure (`fig_evaporation_rate`), with the transient fit 1/r = a′ + b′/√D_v. |
| `arrest_figure` | Interfacial salt fraction against χ\* (`fig_raoult_kelvin_arrest`). |
| `skin_figure`, `pick_skin_run` | Interfacial and mean salt fraction and the interface Péclet number (`fig_salt_skin`). |
| `contact_angle_two_sided_figure` | Angle histories of the 120° and 60° runs (`fig_contact_angle_two_sided`). |
| `run_label`, `_settling_time`, `_final_snapshot_interfaces` | Run labels, settling time of an angle history, first and last interface contours (two-sided contact-angle figure). |
| `save` | Writes a figure as PNG and PDF. |
| `main` | Command-line interface (`--root`, `--out`, rate windows, `--min-samples`). |

## 8. `compare_evaporation_precipitation.py`

This script compares the evaporation-only run (`--R-prec 0`, step `evap`) with the baseline (step `ep`). The two runs differ only in the precipitation channel: with R_prec = 0 the Onsager coefficient of the liquid–mineral pair vanishes, K₁₃ = 0, so the salt stays dissolved and the salt projection is never active (W_con = 0).

| Function | Purpose |
|---|---|
| `read_diag`, `snapshot_at`, `value_at` | Read `diagnostics.csv`, pick the snapshot nearest to a time, interpolate a column in time. |
| `salt_fractions` | Dissolved and precipitated salt relative to the initial salt inventory. |
| `interfaces_panel` | Liquid–gas and mineral contours over the new mineral, with one colour scale for all panels. |
| `main` | Writes `fig_evaporation_vs_precipitation` and `evaporation_vs_precipitation_summary.csv`. |

The figure has six panels:
- (a) the initial state;
- (b) the evaporation-only run and (c) the baseline at the final time;
- (d) the liquid area;
- (e) the brine salt fraction at the apex interface, with the zero-evaporation salt fraction χ\*;
- (f) the precipitated salt.

The summary table splits the liquid loss into two parts. The brine converted into mineral equals the new mineral area, because precipitation exchanges volume 1:1. The evaporated liquid is the rest of the loss.

## 9. `figure_style.py`

All figures share one style and one printed text size. The figures are drawn at different sizes but included at (a fraction of) the text width, 452.97 pt in the manuscript. Before a manuscript figure is saved, its text is therefore scaled so that it prints at the same size in every figure.

| Name | Purpose |
|---|---|
| `STYLE`, `apply_style` | Common rcParams (DejaVu Sans, also for mathematics; grid; no legend frame; 600 dpi). |
| `PRINTED` | Printed size in pt per role: title 9, axis label 8.5, tick label 7.5, legend 7.5, panel label 8.5, other text 7.5. |
| `DISPLAY_FRACTION` | For every manuscript figure (file name stem as written by the code), the fraction of the text width at which the LaTeX source includes it. Update it if an `\includegraphics` width changes. |
| `display_fraction` | Look-up of `DISPLAY_FRACTION` by file name. |
| `normalize_fonts` | Sets every text of a figure to its printed size: size in the figure = printed size × figure width / (fraction × text width). |
| `install`, `_savefig` | Applies the style and hooks `Figure.savefig` (wrapper `_savefig`), so that every figure listed in `DISPLAY_FRACTION` is normalized when it is saved; other figures keep their own sizes. |
