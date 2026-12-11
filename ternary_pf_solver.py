#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
ternary_pf_solver.py -- ternary phase-field solver for evaporation-induced
salt precipitation (liquid brine / gas / mineral).

Companion code of
    T. Ghosh, R. Helmig, C. Rohde, "A ternary phase-field model for
    evaporation-induced salt precipitation: Sharp-interface asymptotics and
    numerical verification" (in preparation for the International Journal of Multiphase Flow).

What is solved
--------------
The reduced, diffusion-dominated model of the manuscript (default
--formulation tc): a constrained ternary Allen-Cahn system on the Gibbs
simplex, in which every change of phase composition is a pairwise Onsager
exchange driven by differences of chemical potentials of the free energy
E = E_GL + E_ch,

    rho(Phi) d_t phi_i = - sum_j H_ij (mu_i - mu_j),   H_ij = Hcap + K_ij/eps^2,

coupled to conservative transport of the dissolved salt in the brine and of
the vapour in the gas. Evaporation (brine water -> vapour) and
precipitation (dissolved salt -> mineral) are exchanges driven by their
affinities; an ambient-humidity reservoir on the top boundary makes the
system open.

Discretization
--------------
Cell-centred finite volumes on a uniform Cartesian grid (two-point flux
approximation) and a linearly stabilized semi-implicit time step in
exchange form. The scheme preserves the phase-fraction constraint and the
salt inventory to round-off, balances water up to the reservoir exchange,
and splits the dissipation of every step into capillary, reactive and
diffusive parts so that the discrete energy balance can be monitored
(diagnostics.csv, columns budget_*).

Benchmarks (--test)
-------------------
sessile_contact_angle    capillary relaxation to the Young angle
sessile_precipitation    evaporation-driven precipitation in a sessile droplet
sessile_pore_clogging    mineral growth and pore clogging between two grains
sessile_evaporation      evaporation without precipitation (not in the paper)

Studies (one flag each; see README.md and CODE_REFERENCE.md)
--------------------------------------------------------------
--droplet-radius-study, --interface-thickness-study,
--interface-thickness-limit-study, --mesh-convergence-study,
--time-step-convergence-study; humidity and vapour-diffusivity sweeps are
plain runs with --tc-chi-v-ambient / --tc-dv (see run_manuscript.sh).

Usage
-----
    python3 ternary_pf_solver.py --test sessile_precipitation --make-manuscript-figures
    python3 ternary_pf_solver.py --help

All results of the manuscript are produced by run_manuscript.sh. The
formulations 'reaction_only' and 'legacy' (and --rigid-wall-benchmark) are
earlier development models kept for comparison; they are not used in the
manuscript.
"""


from __future__ import annotations

import argparse
import csv
import shutil
from dataclasses import dataclass, asdict, replace
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

__version__ = "1.4.0"

# Manuscript-friendly plotting defaults.
# Common plot style and printed text size of all manuscript figures
# (figure_style.py, same folder).
import figure_style
figure_style.install()

try:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
except ImportError as exc:
    raise ImportError("This script requires scipy: pip install scipy") from exc


# ---------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------

@dataclass
class Params:
    # Cell numbers and domain. nx=320 gives lambda/dx = eps_if/dx = 0.018*320
    # = 5.76 at the baseline resolution -- a comfortable margin above the
    # ~4 cells-across-the-interface rule of thumb for being in the
    # asymptotic (smooth truncation-error) regime for phase-field
    # discretizations. The previous baseline (nx=240) gave lambda/dx=4.32,
    # right at that threshold, which is why the two coarsest mesh-
    # convergence grids we used to test below it (scale=0.5, 0.75, i.e.
    # nx=120, 180, lambda/dx=2.16, 3.24) showed non-monotonic, non-power-law
    # convergence for resolution-sensitive diagnostics like liquid area --
    # see the mesh-convergence discussion. Keeping the *coarsest* tested
    # mesh-convergence grid (now scale=1.0 itself, see --grid-scales
    # default) safely above lambda/dx=4 avoids re-introducing that issue.
    nx: int = 320
    ny: int = 186
    lx: float = 1.0
    ly: float = 0.58

    # Time
    dt: float = 1.0e-4
    steps: int = 5000
    save_every: int = 250
    # Diagnostics interval (steps). None -> save_every. Snapshots (npz + png)
    # and checkpoints stay on save_every; diagnostics.csv rows are cheap and
    # can be written much more often. At save_every = 250, dt = 1e-4 the
    # diagnostics are only sampled every 0.025, which is too coarse to
    # resolve the initial fast stage (t < 0.05) of the evaporation runs:
    # an "initial rate" over t <= 0.05 then rests on two samples. Use e.g.
    # --diag-every 10 for the humidity / vapour-diffusivity sweeps.
    diag_every: int | None = None

    # Phase-field parameters
    eps_if: float = 0.018
    mobility: float = 0.08
    stabilization: float = 0.0

    # Equal well depths: the pairwise reduction of the sharp-interface
    # analysis of the paper is exact only for c_l = c_g = c_m; all pairwise
    # surface tensions then coincide (neutral wetting, theta_Y = 90 deg).
    c_l: float = 1.0
    c_g: float = 1.0
    c_m: float = 1.0

    # Geometry
    substrate_height: float = 0.075
    # Pore-clogging benchmark: vertical centre of the initial liquid bridge.
    # 0.22 = level of the grain centres, so the bridge (and hence the salt
    # and the last liquid) sits in the throat between the grains. The
    # earlier value 0.16 placed it below the grains; with salt conserved,
    # the precipitate then fills the space under the grains and the throat
    # stays open.
    pore_bridge_center_y: float = 0.22
    droplet_center_x: float = 0.50
    droplet_radius: float = 0.205
    # Baseline cap angle used by the evaporation/precipitation benchmarks.
    contact_angle_deg: float = 90.0
    # The relaxation benchmark deliberately starts away from Young equilibrium.
    initial_contact_angle_deg: float = 120.0
    equilibrium_contact_angle_deg: float = 90.0

    # Diffusion coefficients
    # Salt diffusivity in the brine. For results that do not depend on the
    # interface thickness, the salt boundary layer D_c/V must be resolved by
    # the diffuse interface: interface Peclet number Pe_lambda = lambda V/D_c
    # < 1 (V = interface speed). At D_c = 8e-5, lambda = 0.018 and the
    # kinetic speed V ~ R_evap (1 - RH)/rho_bar ~ 0.15, Pe_lambda ~ 34: the
    # receding layer leaves salt behind on its gas side (chi_c > 1 there),
    # and evaporation/precipitation rates grow linearly with lambda.
    # tc_parameter_report() prints Pe_lambda; use --Dc to change D_c.
    Dc: float = 3.0e-2
    Dw: float = 5.0e-5
    Dv: float = 4.0e-4

    # Reaction rates
    # R_evap raised from 0.010 to 0.15 together with the reaction-only
    # interface fix: with curvature-driven area loss removed, the droplet now
    # dries by evaporation alone, and 0.15 dries the EP/PC droplets within
    # the existing final time 0.5 (drying at 0.010 would take ~3 time units).
    # --legacy restores 0.010 unless --R-evap is given explicitly.
    R_evap: float = 0.15
    R_prec: float = 0.014
    chi_v_sat: float = 0.35
    chi_c_eq: float = 0.65

    # Source handling
    # C_gamma in gamma_ij = C_gamma*eps*sqrt(delta_ij)*phi_i*phi_j. In this
    # solver's normalisation (energy W/eps + eps/2 |grad phi|^2) the pairwise
    # profile steepness is k_ij = sqrt(delta_ij), and the sharp-interface
    # kinetic coefficient equals C_gamma (verified on a planar front:
    # nu/R = -0.999, -2.826, -3.997 for C_gamma = 1, 2*sqrt(2), 4).
    # C_gamma = 1 gives the unit-coefficient laws nu = -f, nu = -r of the
    # manuscript.
    interface_weight: float = 1.0
    source_limiter: float = 0.045

    # Diagnostic density for mineral salt-like mass
    rho_m: float = 1.8

    # Q1 fix: once precipitated mineral crosses this threshold at a cell,
    # ratchet-lock it there so it cannot subsequently erode via curvature
    # relaxation of the diffuse gas-mineral boundary (nu_gm = 0 in the sharp-interface model).
    lock_precipitate: bool = True
    precipitate_lock_threshold: float = 0.5

    # Reporting tolerance for the contact-angle settling time.
    contact_angle_tolerance_deg: float = 1.0

    # Which criterion make_droplet_radius_convergence_figure() (and the
    # in-loop check in run_droplet_radius_study_until_settled()) uses to
    # decide a run is "settled":
    #   "target":   contact_angle_settling_time() only -- proximity to
    #               equilibrium_contact_angle_deg. Appropriate when the true
    #               equilibrium is expected at (or very near) that target,
    #               e.g. a single-radius relaxation run.
    #   "flatness": contact_angle_flatness_time() only -- has the angle
    #               stopped moving, regardless of where it has stopped.
    #               Appropriate for a droplet-radius sweep, where each
    #               radius's true equilibrium is itself expected to differ
    #               from theta_Y by an O(lambda/R) amount, so "close to
    #               theta_Y" is the wrong question to ask.
    #   "either":   settled if either criterion holds.
    radius_study_settling_criterion: str = "target"
    radius_study_flatness_window_fraction: float = 0.15
    radius_study_flatness_max_drift_deg: float = 0.5

    # Legacy single-field rigid-wall Young-angle benchmark, kept
    # as an OPTIONAL comparison mode via --rigid-wall-benchmark. Default
    # behavior (False) is the full ternary "diffuse triple junction": a
    # genuinely diffuse, non-evolving mineral substrate with (c_l, c_g)
    # calibrated so the theoretical Young angle matches the requested target
    # (see configure_contact_angle_relaxation()). The rigid-wall benchmark
    # instead imposes theta_Y exactly at ANY finite lambda via a variational
    # wall energy on a single binary field -- useful as an independent,
    # non-asymptotic cross-check of the same target angle.
    rigid_wall_wetting: bool = False

    # 8-panel (or N-panel) snapshot figure styling, used by
    # make_manuscript_figures()'s contour/snapshot panel and configurable via
    # --snapshot-count/--snapshot-rows/--*-contour-*.
    snapshot_count: int = 8
    snapshot_rows: int = 2
    liquid_contour_color: str = "tab:blue"
    mineral_contour_color: str = "tab:orange"
    liquid_contour_style: str = "-"
    mineral_contour_style: str = "--"
    contour_linewidth: float = 1.20

    # Time-focus window for the snapshot grid: `snapshot_focus_fraction` of
    # the snapshot_count panels are spent on snapshots with
    # snapshot_focus_start <= t <= snapshot_focus_end (evenly spaced WITHIN
    # that window by actual saved time, not just save index), and the
    # remainder are spent evenly spaced outside it. Defaults to [0, 0.125],
    # since for the EP/PC benchmarks (final_time=0.5) the great majority of
    # the interesting dynamics -- evaporation, supersaturation, and the
    # onset of precipitation -- happens before the liquid-area "cliff"
    # around t~0.15-0.2 (see the mesh-convergence discussion); a uniform-
    # in-index spread over the full duration wastes panels on the already-
    # settled tail. Set snapshot_focus_end=None to disable and fall back to
    # uniform-in-index spacing over the whole run (e.g. more appropriate
    # for the contact-angle benchmark, whose relaxation is spread smoothly
    # over its whole, much longer, duration rather than concentrated early).
    snapshot_focus_start: float = 0.0
    snapshot_focus_end: float | None = 0.125
    snapshot_focus_fraction: float = 0.7

    # Numerical controls
    eps: float = 1.0e-14
    smooth_initial_iterations: int = 40
    freeze_substrate: bool = True
    exact_substrate_lock: bool = False
    conserve_liquid_volume: bool = False
    substrate_lock_strength: float = 0.985
    scalar_cutoff_in_mineral: float = 0.75

    scalar_smoothing: bool = True
    scalar_smoothing_steps: int = 1
    scalar_smoothing_strength: float = 0.04
    max_scalar_change_per_step: float = 0.025
    min_active_phase_for_scalar: float = 0.02

    # If true, scalar diffusion matrices are rebuilt with phase-dependent
    # face coefficients. More physically faithful, but slower.
    variable_scalar_diffusion: bool = False

    # Salt conservation (see one_step, "conservative salt update").
    # True : the dissolved-salt sink is tied to the SAME precipitation source
    #        that grows phi_m, scaled by rho_m (salt mass per unit mineral
    #        volume), so dissolved + rho_m*precipitated salt is conserved.
    #        Salt is transported with a phase-weighted flux form that cannot
    #        leak into the gas, and no clipping/limiting/smoothing/masking is
    #        applied to chi_c.
    # False: legacy update (sink 0.50*q, chi_c clipped at 1.5, masked at
    #        dry-out); reproduces the figures produced before the fix.
    salt_conservative: bool = True
    # Reaction-only interface motion (default). The phase-field model keeps
    # its diffuse interfaces and surface-tension-driven SHAPE relaxation, but
    # interface AREAS change only through the interfacial reactions:
    #  * mineral: the original substrate is held exactly (inert), and mineral
    #    above it grows ONLY through the precipitation source q_m (no
    #    Allen-Cahn relaxation of phi_m, so no substrate drift; nu_gm = 0);
    #  * liquid: a nonlocal volume constraint removes the curvature-driven
    #    (mean-curvature-flow) area loss of the non-conserved Allen-Cahn
    #    equation, so the liquid area decreases only by evaporation and by
    #    conversion to precipitate.
    # False: legacy dynamics (substrate floor-lock + ratchet, unconstrained
    # liquid area).
    reaction_only_interfaces: bool = True
    # Salt follows the liquid: where phi_l decreases (evaporation, conversion
    # to mineral, shape relaxation), the salt that volume held is passed to
    # neighbouring cells with more liquid (zero partition into the gas). This
    # is an anti-trapping step; without it, salt is stranded in the receding
    # diffuse interface whenever v*eps_if/Dc >> 1.
    salt_rejection: bool = True
    # Liquid fraction below which a cell counts as dried out; any salt still
    # dissolved there is deposited in place as precipitate (salt-conserving).
    salt_deposit_liquid: float = 1.0e-2
    salt_storage_floor: float = 1.0e-10

    # -----------------------------------------------------------------
    # Model formulation (see one_step):
    #   "tc"            thermodynamically consistent exchange law of the
    #                   manuscript (diffuse model, energy law): energy E_GL + E_ch,
    #                   reactions as Onsager exchanges driven by potential
    #                   differences, conservative species; dE/dt = -D <= 0.
    #   "reaction_only" previous default (fixed mineral, liquid-area
    #                   multiplier, prescribed one-sided sources).
    #   "legacy"        pre-salt-fix behaviour (also selected by --legacy).
    formulation: str = "tc"
    # Densities entering the conserved water inventory M = (rho_l phi_l +
    # rho_g phi_g) chi_v and the affinities. rho_l != rho_g is required:
    # the vapour part of the evaporation affinity is proportional to
    # rho_l - rho_g. rho_g = 0.5 keeps the closed gas region far from
    # saturation when the benchmark droplets dry completely.
    rho_l: float = 1.0
    rho_g: float = 0.5
    # Thermodynamic factors of the quadratic free energies
    # psi_c = a_c/2 (chi - chi_c_eq)^2, psi_v = a_v/2 (chi - chi_v_sat)^2.
    # They set the chemical energy scale relative to the capillary one and
    # hence the size of the chemical tilt, the osmotic (Raoult) coupling and
    # the Kelvin correction (manuscript, "Role of the thermodynamic
    # factors"); see tc_parameter_report() printed at start-up.
    # Defaults: a_v = 10 keeps the chemical tilt small (bulk offsets < 1%,
    # monotone energy at dt = 1e-4). Larger a_v (>~ 50) violates energy
    # monotonicity at dt = 1e-4.
    # a_c sets the osmotic (Raoult) brake. The arrest composition at the
    # liquid-gas interface has the closed form (tc_arrest_chi_c):
    #     chi*^2 = chi_ref^2 + 2 [Q_e (1 - RH) + sigma H] / (rho_l a_c),
    # so chi* < 1 (a physical brine: liquid water rho_l phi_1 (1 - chi_c) >= 0)
    # requires a_c > 2 [Q_e (1 - RH) + sigma H] / (rho_l (1 - chi_ref^2)).
    # For RH = 0.06, R = 0.205 this is a_c >~ 18.3; with a_c = 10 the brine
    # reaches chi_c ~ 1.2 (negative water). tc_parameter_report() prints the
    # bound for the current parameters; check_brine_bound() warns at run time.
    # (Q_c < 0, i.e. loss of the precipitation drive, only for chi_c > 2.95.)
    tc_a_c: float = 30.0
    tc_a_v: float = 10.0
    # Reference states of the affinities: A_e = 0 at (chi_v_sat, tc_chi_c_ref)
    # and A_c = 0 at (chi_c_eq, tc_chi_v_ref). None -> chi_c_eq, resp. the
    # initial phase-weighted mean of chi_v in the liquid.
    tc_chi_c_ref: float | None = None
    tc_chi_v_ref: float | None = None       # unused since the brine/vapour split
    # Reference energies (set by tc_set_reference_energies; do not edit).
    tc_e1: float = 0.0
    tc_e2: float = 0.0
    tc_e3: float = 0.0
    # Perspective-function regularisation phi_1 -> phi_1 + tc_eps_liquid.
    # It sets the stiffness rho_m^2 a_c/(rho_l tc_eps_liquid) that keeps salt
    # out of liquid-free cells; smaller values need smaller dt.
    tc_eps_liquid: float = 1.0e-2
    tc_Q_floor: float = 1.0e-8
    # Onsager calibration: "pointwise" (reaction term equals the previous
    # source gamma*R*(chi/chi_ref-1), two-way) or "sharp" (as in the sharp-interface limit).
    tc_calibration: str = "pointwise"
    # Capillary exchange pairs: "all" = uniform channel of the manuscript;
    # "fluid" = capillary exchange only between liquid and gas, so the
    # mineral changes ONLY by precipitation/dissolution (nu_gm = 0 exactly).
    tc_capillary_pairs: str = "fluid"
    # Rubinstein-Sternberg multiplier on the capillary channel: capillary
    # exchange conserves every phase volume, so phase volumes change only
    # through the reaction channel. Energy-consistent (metric projection).
    tc_volume_constraint: bool = False
    # The inert substrate cannot dissolve (state-dependent ell_c = 0).
    tc_inert_substrate: bool = True
    # Relative change of rho(Phi) that triggers refactorisation of the phase
    # matrix (0 = every step). Between refactorisations the lagged density is
    # a valid positive metric, so the step remains energy-dissipating.
    tc_refactor_tol: float = 0.02
    # Vapour transport in the gas (TC only). Gas-phase diffusion is ~1e4 times
    # faster than salt diffusion in brine. NOTE: the D_v sweep (series-
    # resistance fit 1/rate = a + b/D_v, a = 11.5, b = 0.49) places the
    # crossover at D_v* = b/a ~ 0.043; D_v = 0.6 is therefore on the KINETIC
    # side (b/D_v ~ 0.8 << a), i.e. evaporation is interface-limited, not
    # vapour-transport limited. Runs at D_v ~ 0.01-0.02 are needed to show the
    # transport-limited branch directly.
    tc_Dv: float = 0.6
    # Ambient-humidity reservoir: Dirichlet chi_v = tc_chi_v_ambient on the top
    # boundary (None -> the initial gas vapour fraction of the test).
    tc_vapour_reservoir: bool = True
    tc_chi_v_ambient: float | None = None
    # Master switch for the chemical energy; it is also off automatically
    # when R_evap = R_prec = 0 (source-free benchmarks).
    tc_chemistry: bool = True
    # Initial brine salt fraction of the TC tests (None -> per-test default:
    # 0.20 evaporation, 0.76 precipitation, 0.78 pore clogging). The defaults
    # for precipitation / pore clogging lie ABOVE chi_c_eq = 0.65, i.e. the
    # brine starts supersaturated; set e.g. 0.60 to start undersaturated.
    tc_chi_c_initial: float | None = None
    # Capillary pre-equilibration: before t = 0, relax the phase fields for
    # this physical time with the chemistry switched off and the liquid
    # volume held fixed (Rubinstein-Sternberg multiplier), so the measured
    # dynamics start from an equilibrated diffuse interface and not from the
    # analytic initial profile. 0 = off (previous behaviour). Recommended
    # ~ 5-10 eps^2/mobility, e.g. 0.05 at the baseline parameters.
    tc_preequilibrate_time: float = 0.0
    blowup_min_phi: float = -0.25
    # Warn once per run when the brine salt fraction exceeds 1 anywhere in
    # the liquid (phi_l > 0.5): then the liquid water rho_l phi_1 (1 - chi_c)
    # is negative and chi_c is no longer a mass fraction.
    warn_brine_bound: bool = True

    outdir: str = "tpf_output"


# ---------------------------------------------------------------------
# FVM grid and operators
# ---------------------------------------------------------------------

def make_grid(p: Params):
    """Cell-centered grid."""
    dx = p.lx/p.nx
    dy = p.ly/p.ny
    x = (np.arange(p.nx) + 0.5)*dx
    y = (np.arange(p.ny) + 0.5)*dy
    X, Y = np.meshgrid(x, y)
    return X, Y, dx, dy


def idx(j: int, i: int, nx: int) -> int:
    return j*nx + i


def build_harmonic_flux_matrix(nx: int, ny: int, dx: float, dy: float, coeff):
    """Vectorised FVM matrix for div(a grad u), no-flux outer boundaries.

    Face coefficients are HARMONIC means of the cell values, so a face
    between a cell with a > 0 and a cell with a = 0 carries no flux. Used for
    the conservative salt update with a = Dc*phi_l: dissolved salt cannot
    diffuse into the gas or into the mineral. Columns sum to zero, so the
    operator is exactly conservative.
    """
    a = np.maximum(np.asarray(coeff, dtype=float), 0.0)
    N = nx*ny
    k = np.arange(N).reshape(ny, nx)

    def hmean(a1, a2):
        s_ = a1 + a2
        return np.where(s_ > 0.0, 2.0*a1*a2/np.where(s_ > 0.0, s_, 1.0), 0.0)

    Tx = hmean(a[:, :-1], a[:, 1:])/(dx*dx)     # east-west faces
    Ty = hmean(a[:-1, :], a[1:, :])/(dy*dy)     # north-south faces
    rows = np.concatenate([k[:, :-1].ravel(), k[:, 1:].ravel(),
                           k[:-1, :].ravel(), k[1:, :].ravel()])
    cols = np.concatenate([k[:, 1:].ravel(), k[:, :-1].ravel(),
                           k[1:, :].ravel(), k[:-1, :].ravel()])
    vals = np.concatenate([Tx.ravel(), Tx.ravel(), Ty.ravel(), Ty.ravel()])
    off = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
    diag = -np.asarray(off.sum(axis=1)).ravel()
    return (off + sp.diags(diag)).tocsr()


def build_fvm_diffusion_matrix(nx: int, ny: int, dx: float, dy: float, coeff=None):
    """
    Build the cell-centered FVM matrix for div(a grad u) with no-flux boundaries.

    For each cell K:
        (div a grad u)_K = 1/|K| sum_faces a_f |f| (u_N-u_K)/d_f.

    No boundary entries are added on outer faces, corresponding to homogeneous
    Neumann/no-flux conditions.

    coeff can be:
      - None or scalar: constant coefficient;
      - 2D array of cell-centered coefficients, with arithmetic face averages.
    """
    if coeff is None:
        coeff_arr = np.ones((ny, nx), dtype=float)
    elif np.isscalar(coeff):
        coeff_arr = float(coeff)*np.ones((ny, nx), dtype=float)
    else:
        coeff_arr = np.asarray(coeff, dtype=float)
        if coeff_arr.shape != (ny, nx):
            raise ValueError("coeff must have shape (ny, nx)")

    rows, cols, data = [], [], []
    vol = dx*dy

    for j in range(ny):
        for i in range(nx):
            k = idx(j, i, nx)
            diag = 0.0

            # east face
            if i < nx-1:
                a = 0.5*(coeff_arr[j, i] + coeff_arr[j, i+1])
                T = a*dy/dx/vol
                rows.append(k); cols.append(idx(j, i+1, nx)); data.append(T)
                diag -= T

            # west face
            if i > 0:
                a = 0.5*(coeff_arr[j, i] + coeff_arr[j, i-1])
                T = a*dy/dx/vol
                rows.append(k); cols.append(idx(j, i-1, nx)); data.append(T)
                diag -= T

            # north face
            if j < ny-1:
                a = 0.5*(coeff_arr[j, i] + coeff_arr[j+1, i])
                T = a*dx/dy/vol
                rows.append(k); cols.append(idx(j+1, i, nx)); data.append(T)
                diag -= T

            # south face
            if j > 0:
                a = 0.5*(coeff_arr[j, i] + coeff_arr[j-1, i])
                T = a*dx/dy/vol
                rows.append(k); cols.append(idx(j-1, i, nx)); data.append(T)
                diag -= T

            rows.append(k); cols.append(k); data.append(diag)

    N = nx*ny
    return sp.csr_matrix((data, (rows, cols)), shape=(N, N))


def fvm_laplacian(u: np.ndarray, dx: float, dy: float):
    """
    Explicit FVM constant-coefficient Laplacian L_h with no-flux boundaries
    (five-point operator). In the TC formulation it is the gradient part
    -eps*L_h(phi) of the phase potentials, i.e. the exact derivative of the
    face-difference energy in tc_gl_energy(); it is also used by the initial
    smoothing smooth_phi().
    """
    ny, nx = u.shape
    out = np.zeros_like(u)

    # east/west fluxes
    out[:, :-1] += (u[:, 1:] - u[:, :-1])/dx**2
    out[:, 1:]  += (u[:, :-1] - u[:, 1:])/dx**2

    # north/south fluxes
    out[:-1, :] += (u[1:, :] - u[:-1, :])/dy**2
    out[1:, :]  += (u[:-1, :] - u[1:, :])/dy**2

    return out


def fvm_gradient(u: np.ndarray, dx: float, dy: float):
    """Cell-centered gradient for diagnostics."""
    up = np.pad(u, ((1, 1), (1, 1)), mode="edge")
    ux = (up[1:-1, 2:] - up[1:-1, :-2])/(2*dx)
    uy = (up[2:, 1:-1] - up[:-2, 1:-1])/(2*dy)
    return ux, uy


class Operators:
    def __init__(self, p: Params, dx: float, dy: float, dt: float):
        self.p, self.dx, self.dy, self.dt = p, dx, dy, dt
        N = p.nx*p.ny
        I = sp.eye(N, format="csr")

        # FVM diffusion operator for div(grad u)
        self.L = build_fvm_diffusion_matrix(p.nx, p.ny, dx, dy, coeff=1.0)

        # Linear stabilization for semi-implicit Allen--Cahn step
        self.S = p.stabilization if p.stabilization > 0 else 4.0*max(p.c_l, p.c_g, p.c_m)

        A_phi = I - dt*p.mobility*self.L + dt*p.mobility*self.S/(p.eps_if*p.eps_if)*I
        self.solve_phi = spla.factorized(A_phi.tocsc())

        # Constant-coefficient scalar FVM matrices for fast default mode.
        A_uc = I - dt*p.Dc*self.L
        A_uv = I - dt*max(p.Dv, p.Dw)*self.L
        self.solve_uc_const = spla.factorized(A_uc.tocsc())
        self.solve_uv_const = spla.factorized(A_uv.tocsc())

    def solve_scalar_uc(self, rhs, coeff=None):
        if coeff is None:
            return self.solve_uc_const(rhs.ravel()).reshape(self.p.ny, self.p.nx)
        N = self.p.nx*self.p.ny
        I = sp.eye(N, format="csr")
        Lc = build_fvm_diffusion_matrix(self.p.nx, self.p.ny, self.dx, self.dy, coeff=coeff)
        A = I - self.dt*Lc
        return spla.spsolve(A.tocsc(), rhs.ravel()).reshape(self.p.ny, self.p.nx)

    def solve_scalar_uv(self, rhs, coeff=None):
        if coeff is None:
            return self.solve_uv_const(rhs.ravel()).reshape(self.p.ny, self.p.nx)
        N = self.p.nx*self.p.ny
        I = sp.eye(N, format="csr")
        Lv = build_fvm_diffusion_matrix(self.p.nx, self.p.ny, self.dx, self.dy, coeff=coeff)
        A = I - self.dt*Lv
        return spla.spsolve(A.tocsc(), rhs.ravel()).reshape(self.p.ny, self.p.nx)


# ---------------------------------------------------------------------
# Model utilities
# ---------------------------------------------------------------------

class RigidWallContactAngleOperators:
    """Binary liquid--gas operator above a rigid mineral wall.

    The internal solid boundary is treated as a true wall: the phase diffusion
    matrix has no flux through it, and the Young angle enters through the
    natural boundary condition generated by a cubic wall energy. Used only by
    the optional --rigid-wall-benchmark comparison mode for
    sessile_contact_angle; the default diffuse-triple-junction mode uses the
    ordinary Operators class above instead.
    """
    def __init__(self, p: Params, dx: float, dy: float):
        _, Y, _, _ = make_grid(p)
        rows = np.flatnonzero(Y[:, 0] > p.substrate_height)
        if rows.size < 3:
            raise ValueError("Too few fluid rows above the mineral wall")
        self.j0 = int(rows[0])
        self.nyf = int(p.ny - self.j0)
        self.nx = p.nx
        self.dx, self.dy, self.dt = dx, dy, p.dt
        N = self.nx*self.nyf
        I = sp.eye(N, format="csr")
        self.L = build_fvm_diffusion_matrix(self.nx, self.nyf, dx, dy, coeff=1.0)
        self.S = p.stabilization if p.stabilization > 0 else 4.0*max(p.c_l, p.c_g)
        A = (
            I - p.dt*p.mobility*self.L
            + p.dt*p.mobility*self.S/(p.eps_if*p.eps_if)*I
        )
        self.solve = spla.factorized(A.tocsc())


# Steepness of the equilibrium pairwise profile, k = sqrt(delta) = sqrt(2c)
# for equal well depths c (equilibrium profile of the paper, solver normalisation). Set from
# Params by set_profile_steepness(); used by H() for all initial profiles.
_PROFILE_K = np.sqrt(2.0)


def set_profile_steepness(p: Params):
    global _PROFILE_K
    _PROFILE_K = float(np.sqrt(p.c_l + p.c_g))


def H(d, eps_if):
    """Equilibrium heteroclinic profile 1/(1 + exp(k d/eps)), k = sqrt(delta)."""
    return 0.5*(1.0 - np.tanh(_PROFILE_K*d/(2.0*eps_if)))


def project_simplex(phi, eps=1e-14):
    phi = np.maximum(phi, eps)
    return phi/np.sum(phi, axis=0, keepdims=True)


def W_dW(phi, p: Params):
    c = np.array([p.c_l, p.c_g, p.c_m])[:, None, None]
    W = np.sum(c*phi**2*(1.0 - phi)**2, axis=0)
    dW = 2*c*phi*(1-phi)*(1-2*phi)
    return W, dW


def constrained_force(phi, p: Params):
    _, dW = W_dW(phi, p)
    return dW - np.mean(dW, axis=0, keepdims=True)


def substrate_mask(Y, p: Params):
    return H(Y - p.substrate_height, p.eps_if)


def sessile_droplet_indicator(X, Y, p: Params, angle_deg=None):
    """Diffuse circular cap with a prescribed *initial geometric* angle.

    Returns H(d_circle, eps_if) alone -- a plain diffuse disk indicator,
    NOT pre-cut by the substrate height. Every caller is responsible for
    applying its own single substrate/mineral cutoff afterward (typically
    ``phi_l = indicator*(1.0 - phi_m)``). This is deliberate: cutting off
    the substrate here AND again in the caller would square the cutoff
    factor right at the triple junction, rounding the corner and shifting
    the effective initial contact angle away from angle_deg by an amount
    that grows with eps_if/R (verified: e.g. angle_deg=120 with the double
    cutoff measures ~122.3 deg at t=0 instead of 120 deg). Returning the
    uncut disk and letting each caller cut it exactly once avoids this.
    """
    if angle_deg is None:
        angle_deg = p.contact_angle_deg
    theta = np.deg2rad(angle_deg)
    R = p.droplet_radius
    xs, ys = p.droplet_center_x, p.substrate_height
    yc = ys - R*np.cos(theta)
    d_circle = np.sqrt((X-xs)**2 + (Y-yc)**2) - R
    return H(d_circle, p.eps_if)


def pairwise_surface_tension(delta_ij, omega=1.0):
    """Pairwise interfacial energy sigma_ij = (omega/3)*sqrt(delta_ij) in the
    solver normalisation (energy W/eps + eps/2 |grad phi|^2, profile steepness
    k = sqrt(delta), sigma = 2 eps int phi'^2 = k/3). Only ratios enter the
    Young relation. The historical notes below refer to the older
    normalisation.

    For the quartic double well P(phi) = phi^2 (1-phi)^2 with pairwise
    coefficient delta_ij = c_i + c_j, the 1D heteroclinic profile
    phi(z) = 1/(1+exp(4 sqrt(delta_ij) z/L)) carries interfacial
    energy density omega*lambda*phi'(z)^2 (equipartition of (4.1)), so that

        sigma_ij = omega*lambda * int phi'(z)^2 dz = (2/3) * omega * sqrt(delta_ij),

    independent of lambda. This is the sharp-interface (lambda -> 0) formula;
    configure_contact_angle_relaxation() uses the equivalent normalized form
    (sqrt(delta_ij)) when calibrating (c_l, c_g) to hit a target angle
    exactly. theoretical_young_angle_deg() is the read-back/diagnostic use of
    the same relation, and is also what the droplet-radius (lambda/R)
    convergence study extrapolates towards.
    """
    return (omega/3.0)*np.sqrt(max(delta_ij, 0.0))


def theoretical_young_angle_deg(p: Params):
    """Equilibrium Young contact angle predicted by c_l, c_g, c_m alone.

    cos(theta_Y) = (sigma_gm - sigma_lm) / sigma_lg   (Young's law)

    with sigma_ij from pairwise_surface_tension(). After
    configure_contact_angle_relaxation() has calibrated (c_l, c_g) for a
    requested target angle, this should read back very close to that target
    (up to the bisection tolerance) -- it is primarily a sanity check and the
    quantity that the droplet-radius (lambda/R -> 0) convergence study probes
    against the ACTUAL finite-lambda simulated angle.
    """
    delta_lg = p.c_l + p.c_g
    delta_lm = p.c_l + p.c_m
    delta_gm = p.c_g + p.c_m
    sigma_lg = pairwise_surface_tension(delta_lg)
    sigma_lm = pairwise_surface_tension(delta_lm)
    sigma_gm = pairwise_surface_tension(delta_gm)
    cos_theta = np.clip((sigma_gm - sigma_lm)/max(sigma_lg, 1.0e-14), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def contact_angle_settling_time(time, theta, theta_target, tolerance_deg=1.0):
    """Return the first sampled time after which the angle stays in tolerance.

    This post-processing definition avoids reporting a transient first crossing.
    ``nan`` is returned when the final recorded part of the run is outside the
    requested band.
    """
    time = np.asarray(time, dtype=float)
    theta = np.asarray(theta, dtype=float)
    valid = np.isfinite(time) & np.isfinite(theta)
    if np.count_nonzero(valid) < 2:
        return np.nan

    tv = time[valid]
    err = np.abs(theta[valid] - float(theta_target))
    outside = np.flatnonzero(err >= float(tolerance_deg))
    if outside.size == 0:
        return float(tv[0])
    first_settled = int(outside[-1]) + 1
    if first_settled >= tv.size:
        return np.nan
    return float(tv[first_settled])


def contact_angle_flatness_time(time, theta, window_fraction=0.15, max_drift_deg=0.5):
    """Return the start time of the trailing window over which the angle has
    stopped changing, or nan if it has not.

    Unlike contact_angle_settling_time(), this asks nothing about *where*
    theta has ended up -- only whether it has stopped moving. That makes it
    the appropriate criterion for a run whose true equilibrium is not
    expected to be at (or near) a fixed target, e.g. a finite-lambda/R
    diffuse triple junction, where the equilibrium apparent angle is itself
    predicted to shift away from theta_Y by an O(lambda/R) amount (see the
    droplet-radius-study discussion): such a run can be fully converged to
    its own correct equilibrium and still fail contact_angle_settling_time()
    forever, since that function tests proximity to theta_Y specifically.

    Concretely: take the trailing window_fraction of the run BY TIME SPAN
    (not sample count, so this is robust to uneven save intervals), and
    check whether theta's peak-to-peak range within that window is at most
    max_drift_deg. If so, return the window's start time; if not (or if
    there are too few samples in the window to judge), return nan.
    """
    time = np.asarray(time, dtype=float)
    theta = np.asarray(theta, dtype=float)
    valid = np.isfinite(time) & np.isfinite(theta)
    if np.count_nonzero(valid) < 3:
        return np.nan

    tv, yv = time[valid], theta[valid]
    order = np.argsort(tv)
    tv, yv = tv[order], yv[order]
    t_final = tv[-1]
    t_span = t_final - tv[0]
    if t_span <= 0:
        return np.nan

    window_start = t_final - window_fraction*t_span
    in_window = tv >= window_start
    if np.count_nonzero(in_window) < 3:
        return np.nan

    drift = float(yv[in_window].max() - yv[in_window].min())
    if drift > float(max_drift_deg):
        return np.nan
    return float(window_start)


def contact_angle_settled_check(time, theta, p: Params):
    """Apply p.radius_study_settling_criterion and return
    (settled: bool, t_settle_target: float, t_settle_flat: float).

    The two individual times are always both computed and returned (even
    when the selected criterion only uses one of them) so callers -- e.g.
    the droplet-radius-study summary CSV -- can report both for
    transparency regardless of which criterion gated the figure.
    """
    t_target = contact_angle_settling_time(
        time, theta, p.equilibrium_contact_angle_deg, p.contact_angle_tolerance_deg,
    )
    t_flat = contact_angle_flatness_time(
        time, theta, p.radius_study_flatness_window_fraction, p.radius_study_flatness_max_drift_deg,
    )
    crit = p.radius_study_settling_criterion
    if crit == "target":
        settled = np.isfinite(t_target)
    elif crit == "flatness":
        settled = np.isfinite(t_flat)
    elif crit == "either":
        settled = np.isfinite(t_target) or np.isfinite(t_flat)
    else:
        raise ValueError(f"unknown radius_study_settling_criterion: {crit!r}")
    return bool(settled), t_target, t_flat


def configure_contact_angle_relaxation(p: Params):
    """Configure a source-free Young-angle relaxation benchmark.

    Two mutually exclusive modes, selected by ``p.rigid_wall_wetting``:

    1. Diffuse triple junction (default, ``rigid_wall_wetting=False``). The
       mineral phase field is genuinely diffuse but frozen (non-evolving) via
       ``exact_substrate_lock=True``; ``phi_l, phi_g, phi_m`` all obey the
       full constrained ternary Allen-Cahn system (3.8), so a real diffuse
       liquid-gas-mineral triple junction relaxes. Along a binary i--j
       interface, the present multi-well energy gives an interfacial tension
       proportional to sqrt(c_i + c_j), so c_l and c_g are calibrated (their
       mean and c_m held fixed) so that

           cos(theta_Y) = (sigma_gm - sigma_lm)/sigma_lg

       matches the requested ``equilibrium_contact_angle_deg`` exactly, in
       the sharp-interface (lambda/R -> 0) asymptotic sense. At
       finite lambda/R this is only an asymptotic target -- see
       run_droplet_radius_study() to quantify the finite-thickness
       correction.
    2. Rigid-wall benchmark (``--rigid-wall-benchmark``,
       ``rigid_wall_wetting=True``). The mineral is a true sharp wall
       boundary and theta_Y is imposed exactly at ANY finite lambda through
       a variational wall energy on a single binary field. Useful
       as an independent, non-asymptotic cross-check of the same target
       angle.
    """
    p.R_evap = 0.0
    p.R_prec = 0.0
    p.conserve_liquid_volume = True

    # The default snapshot_focus_end=0.125 is tuned for the EP/PC benchmarks
    # (final_time=0.5), where dynamics concentrate early. The contact-angle
    # relaxation is smooth and spread over its whole (much longer, typically
    # final_time=2.0) duration, so fall back to uniform-in-index spacing
    # unless the caller explicitly overrode snapshot_focus_end already.
    if p.snapshot_focus_end == 0.125:
        p.snapshot_focus_end = None

    theta = float(p.equilibrium_contact_angle_deg)
    if not 0.0 < theta < 180.0:
        raise ValueError("equilibrium_contact_angle_deg must lie strictly between 0 and 180")

    if p.rigid_wall_wetting:
        p.exact_substrate_lock = False
        return

    p.exact_substrate_lock = True
    p.lock_precipitate = False
    if p.formulation == "tc":
        # TC realisation of the frozen substrate and the liquid-area
        # constraint: no capillary exchange with the mineral (zero mobility,
        # so phi_m is exactly stationary) and a Rubinstein-Sternberg
        # multiplier on the liquid-gas channel. Both keep dE/dt <= 0.
        p.tc_capillary_pairs = "fluid"
        p.tc_volume_constraint = True

    cmean = 0.5*(p.c_l + p.c_g)
    target = np.sqrt(2.0*cmean)*np.cos(np.deg2rad(theta))

    def residual(delta):
        sigma_gm = np.sqrt(cmean + delta + p.c_m)
        sigma_lm = np.sqrt(cmean - delta + p.c_m)
        return sigma_gm - sigma_lm - target

    lo, hi = -0.999*cmean, 0.999*cmean
    if residual(lo)*residual(hi) > 0.0:
        raise ValueError(
            "Requested equilibrium angle is incompatible with the current "
            "positive well coefficients. Choose an angle closer to 90 degrees "
            "or revise c_l, c_g, and c_m."
        )
    for _ in range(80):
        mid = 0.5*(lo + hi)
        if residual(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    delta = 0.5*(lo + hi)
    p.c_l = cmean - delta
    p.c_g = cmean + delta

    if abs(p.c_l - p.c_g) > 1e-12 or abs(p.c_l - p.c_m) > 1e-12:
        print(
            f"[note] unequal well depths (c_l, c_g, c_m) = ({p.c_l:.4f}, {p.c_g:.4f}, {p.c_m:.4f}): "
            f"the pairwise reduction of the sharp-interface analysis is then not exact "
            f"(third-phase forcing on the binary edges, manuscript Remark 5.5). Only "
            f"theta_Y = 90 deg is compatible with equal well depths."
        )

    theta_check = theoretical_young_angle_deg(p)
    if abs(theta_check - theta) > 0.05:
        print(
            f"[warning] (c_l, c_g) calibration for theta_Y={theta:.2f} deg "
            f"only reached {theta_check:.2f} deg after bisection (c_l={p.c_l:.5f}, "
            f"c_g={p.c_g:.5f}, c_m={p.c_m}); check that the target angle is not "
            f"too close to the +-0.999*cmean bisection bracket edge."
        )



def apply_substrate_lock(phi, fixed_mineral, p: Params):
    if not p.freeze_substrate:
        return project_simplex(phi, p.eps)

    new_phi = phi.copy()
    if p.exact_substrate_lock:
        # Source-free relaxation on an inert substrate: mineral geometry is fixed.
        new_phi[2] = np.clip(fixed_mineral, 0.0, 1.0 - p.eps)
    else:
        substrate = np.clip(p.substrate_lock_strength*fixed_mineral, 0.0, 0.999)
        new_phi[2] = np.maximum(new_phi[2], substrate)

    remaining = np.maximum(1.0 - new_phi[2], p.eps)
    fluid_sum = np.maximum(new_phi[0] + new_phi[1], p.eps)
    new_phi[0] = remaining*new_phi[0]/fluid_sum
    new_phi[1] = remaining*new_phi[1]/fluid_sum
    return project_simplex(new_phi, p.eps)


def enforce_liquid_volume(phi, target_liquid_sum, p: Params):
    """Apply a nonlocal conservative Allen--Cahn correction at the l--g interface."""
    out = phi.copy()
    fluid = np.maximum(1.0 - out[2], 0.0)
    liquid = np.clip(out[0], 0.0, fluid)
    target = float(np.clip(target_liquid_sum, 0.0, np.sum(fluid)))
    weight = np.maximum(out[0]*out[1], 0.0)
    if np.max(weight) < p.eps:
        return out

    def corrected(alpha):
        return np.clip(liquid + alpha*weight, 0.0, fluid)

    lo, hi = -1.0, 1.0
    while np.sum(corrected(lo)) > target:
        lo *= 2.0
    while np.sum(corrected(hi)) < target:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5*(lo + hi)
        if np.sum(corrected(mid)) < target:
            lo = mid
        else:
            hi = mid
    out[0] = corrected(0.5*(lo + hi))
    out[1] = fluid - out[0]
    return out


def enforce_phase_area(phi, i_fix, target, p: Params):
    """Nonlocal correction restoring integral(phi_i) = target.

    Analogous to enforce_liquid_volume(), but generalized to any single
    phase index. The correction is concentrated at the phase's own diffuse
    interface via the weight phi_i*(1-phi_i), so bulk regions (phi_i near 0
    or 1) are left untouched. The removed/added mass is redistributed
    proportionally among the other two phases so that Sum phi_i = 1 is
    preserved (up to the final project_simplex renormalization).
    """
    out = phi.copy()
    other = [k for k in range(3) if k != i_fix]
    weight = np.maximum(out[i_fix]*(1.0 - out[i_fix]), 0.0)
    if np.max(weight) < p.eps:
        return out
    target = float(np.clip(target, 0.0, float(phi.shape[1]*phi.shape[2])))

    def corrected(alpha):
        return np.clip(out[i_fix] + alpha*weight, 0.0, 1.0)

    lo, hi = -1.0, 1.0
    while np.sum(corrected(lo)) > target:
        lo *= 2.0
    while np.sum(corrected(hi)) < target:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5*(lo + hi)
        if np.sum(corrected(mid)) < target:
            lo = mid
        else:
            hi = mid
    out[i_fix] = corrected(0.5*(lo + hi))

    rest = np.maximum(1.0 - out[i_fix], p.eps)
    s = np.maximum(out[other[0]] + out[other[1]], p.eps)
    out[other[0]] = rest*out[other[0]]/s
    out[other[1]] = rest*out[other[1]]/s
    return out


def smooth_phi(phi, p: Params, dx, dy, fixed_mineral):
    alpha = 0.08*min(dx, dy)**2
    for _ in range(p.smooth_initial_iterations):
        tmp = phi.copy()
        for i in range(3):
            tmp[i] = phi[i] + alpha*fvm_laplacian(phi[i], dx, dy)
        phi = project_simplex(tmp, p.eps)
        phi = apply_substrate_lock(phi, fixed_mineral, p)
    return phi


def smooth_scalar(u, active, p: Params, dx, dy):
    if not p.scalar_smoothing:
        return u
    out = u.copy()
    alpha = p.scalar_smoothing_strength*min(dx, dy)**2
    for _ in range(p.scalar_smoothing_steps):
        old_mass = float(np.sum(active*out))
        out = out + alpha*fvm_laplacian(out, dx, dy)
        out = np.clip(out, 0.0, 1.5)
        new_mass = float(np.sum(active*out))
        if new_mass > p.eps:
            out *= old_mass/new_mass
        out = np.clip(out, 0.0, 1.5)
    return out


def reactions(phi, chi_c, chi_v, p: Params):
    phi_l, phi_g, phi_m = phi

    # Interface-localization functions gamma_ij (older reaction model):
    #   gamma_ij = 4*lambda*sqrt(delta_ij) * phi_i*phi_j,   delta_ij = c_i + c_j
    # NOTE the sqrt covers delta_ij ONLY -- it is NOT sqrt(phi_i*phi_j). This
    # matches the actual Fredholm-solvability calculation of the inner
    # expansion, which uses the plain product phi_(l,0)*(1-phi_(l,0)) together
    # with a separate prefactor sqrt(delta_lg); that solvability integral is
    # what fixes the normalization such that the sharp-interface velocity law
    # (5.18)-(5.21) reduces cleanly to "-f(chi)"/"-r(chi)" with unit
    # coefficient. delta_ij is the SAME pairwise well-depth sum used by
    # pairwise_surface_tension()/theoretical_young_angle_deg() for sigma_ij,
    # so the interfacial-reaction localization and the interfacial-tension
    # asymmetry are tied to one consistent definition of "how different are
    # phases i and j" throughout the model.
    delta_lg = p.c_l + p.c_g
    delta_lm = p.c_l + p.c_m
    gamma_lg = p.interface_weight*p.eps_if*np.sqrt(max(delta_lg, 0.0))*phi_l*phi_g
    gamma_lm = p.interface_weight*p.eps_if*np.sqrt(max(delta_lm, 0.0))*phi_l*phi_m

    undersat = np.maximum(1.0 - chi_v/p.chi_v_sat, 0.0)
    supersat = np.maximum(chi_c/p.chi_c_eq - 1.0, 0.0)

    q_g = gamma_lg*p.R_evap*undersat
    q_m = gamma_lm*p.R_prec*supersat

    qsum = q_g + q_m
    qmax = p.source_limiter*phi_l
    fac = np.minimum(1.0, qmax/(qsum + p.eps))
    q_g *= fac
    q_m *= fac

    q_l = -q_g - q_m
    return np.stack([q_l, q_g, q_m])


def initialise(test, p: Params):
    set_profile_steepness(p)
    X, Y, dx, dy = make_grid(p)
    fixed_m = substrate_mask(Y, p)

    if test in ("sessile_evaporation", "sessile_precipitation", "sessile_contact_angle"):
        angle = (
            p.initial_contact_angle_deg
            if test == "sessile_contact_angle"
            else p.contact_angle_deg
        )
        if test == "sessile_contact_angle" and p.rigid_wall_wetting:
            theta = np.deg2rad(angle)
            yc = p.substrate_height - p.droplet_radius*np.cos(theta)
            d_circle = (
                np.sqrt((X-p.droplet_center_x)**2 + (Y-yc)**2)
                - p.droplet_radius
            )
            droplet = H(d_circle, p.eps_if)
            fixed_m = (Y <= p.substrate_height).astype(float)
            phi_m = fixed_m.copy()
            phi_l = droplet*(1.0 - phi_m)
            phi_g = (1.0 - droplet)*(1.0 - phi_m)
        else:
            droplet = sessile_droplet_indicator(X, Y, p, angle_deg=angle)
            phi_m = fixed_m
            phi_l = droplet*(1.0 - phi_m)
            phi_g = 1.0 - phi_m - phi_l

        if test == "sessile_evaporation":
            chi_c = 0.20*phi_l
            chi_v = 0.04*phi_l + 0.10*phi_g
        elif test == "sessile_precipitation":
            chi_c = 0.76*phi_l
            chi_v = 0.03*phi_l + 0.08*phi_g
        else:
            # Passive scalars only: both mass-transfer mechanisms are exactly off.
            chi_c = np.zeros_like(phi_l)
            chi_v = np.zeros_like(phi_g)

    elif test == "sessile_pore_clogging":
        grain1 = H(np.sqrt((X-0.38)**2 + (Y-0.22)**2) - 0.065, p.eps_if)
        grain2 = H(np.sqrt((X-0.62)**2 + (Y-0.22)**2) - 0.065, p.eps_if)
        fixed_m = np.maximum.reduce([fixed_m, grain1, grain2])

        droplet = sessile_droplet_indicator(X, Y, p)
        bridge = H(((X-0.50)/0.24)**2 + ((Y-p.pore_bridge_center_y)/0.10)**2 - 1.0, p.eps_if)
        liquid_shape = np.maximum(droplet, bridge)

        phi_m = fixed_m
        phi_l = liquid_shape*(1.0 - phi_m)
        phi_g = 1.0 - phi_m - phi_l
        chi_c = 0.78*phi_l
        chi_v = 0.035*phi_l + 0.08*phi_g
    else:
        raise ValueError(f"Unknown test '{test}'")

    if p.formulation == "tc":
        # Split brine/vapour model: chi_c is the salt fraction OF THE BRINE and
        # chi_v the vapour fraction OF THE GAS, both defined as phase properties
        # (uniform initial values); the inventories S, V weight them by the
        # (regularised) phase fractions.
        tc_ic = {"sessile_evaporation": (0.20, 0.10),
                 "sessile_precipitation": (0.76, 0.08),
                 "sessile_pore_clogging": (0.78, 0.08)}
        if test in tc_ic:
            chi_c0 = tc_ic[test][0] if p.tc_chi_c_initial is None else p.tc_chi_c_initial
            chi_c = np.full_like(phi_l, chi_c0)
            # the gas starts in equilibrium with the reservoir when an ambient
            # humidity is prescribed (relative-humidity study)
            chi_v0 = tc_ic[test][1] if p.tc_chi_v_ambient is None else p.tc_chi_v_ambient
            chi_v = np.full_like(phi_g, chi_v0)

    phi = project_simplex(np.stack([phi_l, phi_g, phi_m]), p.eps)
    # The analytic profiles H(d, eps_if) already have the equilibrium
    # steepness k = sqrt(delta). The fixed-weight smoother smooth_phi()
    # thickens them by a MESH-dependent length (~3.6 dx for 40 passes), so
    # it is skipped in the TC formulation; use tc_preequilibrate_time for a
    # mesh-independent relaxation instead. Other formulations unchanged.
    if not (test == "sessile_contact_angle" and p.rigid_wall_wetting) and p.formulation != "tc":
        phi = smooth_phi(phi, p, dx, dy, fixed_m)

    chi_c = np.clip(chi_c, 0.0, 1.5)
    chi_v = np.clip(chi_v, 0.0, 1.5)
    core = fixed_m > p.scalar_cutoff_in_mineral
    chi_c[core] = 0.0
    chi_v[core] = 0.0
    return phi, chi_c, chi_v, fixed_m


# ---------------------------------------------------------------------
# Diagnostics and plotting
# ---------------------------------------------------------------------

def phase_energy(phi, p: Params, dx, dy):
    W, _ = W_dW(phi, p)
    egrad = np.zeros_like(W)
    for i in range(3):
        gx, gy = fvm_gradient(phi[i], dx, dy)
        egrad += 0.5*p.eps_if*(gx*gx + gy*gy)
    return W/p.eps_if + egrad


def total_phase_energy(phi, p: Params, dx, dy):
    """Bulk phase energy plus the rigid-wall wetting energy when active.

    Equal to plain sum(phase_energy)*dx*dy whenever rigid_wall_wetting is
    False (the default diffuse-triple-junction mode), so this is a safe
    drop-in for the raw sum used elsewhere.
    """
    total = float(np.sum(phase_energy(phi, p, dx, dy))*dx*dy)
    if p.rigid_wall_wetting:
        _, Y, _, _ = make_grid(p)
        rows = np.flatnonzero(Y[:, 0] > p.substrate_height)
        if rows.size:
            u = np.clip(phi[0, int(rows[0]), :], 0.0, 1.0)
            h = u*u*(3.0-2.0*u)
            sigma_lg = np.sqrt(p.c_l+p.c_g)/3.0
            total += float(
                -sigma_lg*np.cos(np.deg2rad(p.equilibrium_contact_angle_deg))
                * np.sum(h)*dx
            )
    return total


# ---------------------------------------------------------------------
# Discrete energy budget:  E_h(t) - E_h(0) = -int D + int W_r + int W_dep + residual
# ---------------------------------------------------------------------
# one_step_* store the phase-field increment of each stage of the step here
# (Allen-Cahn relaxation, reaction sources, dry-out deposition). run_single() turns them into energy contributions with the
# exact discrete chemical potential of E_h.
_ENERGY_STAGES = None

_GRAD_OPERATOR_CACHE = {}


def _centered_diff_1d(n: int, h: float):
    """Sparse matrix of fvm_gradient's 1D centred difference (edge padding)."""
    k = np.arange(n)
    right = np.minimum(k + 1, n - 1)
    left = np.maximum(k - 1, 0)
    rows = np.concatenate([k, k])
    cols = np.concatenate([right, left])
    vals = np.concatenate([np.full(n, 1.0/(2.0*h)), np.full(n, -1.0/(2.0*h))])
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))


def energy_gradient_operator(nx: int, ny: int, dx: float, dy: float):
    """K = Gx^T Gx + Gy^T Gy for the gradients used in phase_energy().

    With E_grad = sum_cells 0.5*eps*(|Gx u|^2 + |Gy u|^2)*dx*dy, the exact
    derivative of E_grad with respect to the cell value u_k is
    eps*(K u)_k*dx*dy.
    """
    key = (nx, ny, float(dx), float(dy))
    K = _GRAD_OPERATOR_CACHE.get(key)
    if K is None:
        Dx = _centered_diff_1d(nx, dx)
        Dy = _centered_diff_1d(ny, dy)
        Gx = sp.kron(sp.eye(ny), Dx, format="csr")     # x varies fastest
        Gy = sp.kron(Dy, sp.eye(nx), format="csr")
        K = (Gx.T @ Gx + Gy.T @ Gy).tocsr()
        _GRAD_OPERATOR_CACHE[key] = K
    return K


def energy_potential(phi, p: Params, dx, dy):
    """Exact discrete chemical potential of E_h, projected onto the simplex.

    eta_i = dW/dphi_i / eps + eps*K phi_i - (mean over i),
    so that  E_h(phi + d) - E_h(phi) = sum_cells sum_i eta_i d_i dx dy + O(d^2)
    for every increment d with sum_i d_i = 0. This is the discrete
    counterpart of eta_i in Eq. (eq:eta_definition) of the manuscript.
    """
    ny, nx = phi.shape[1:]
    K = energy_gradient_operator(nx, ny, dx, dy)
    _, dW = W_dW(phi, p)
    mu = np.empty_like(phi)
    for i in range(3):
        mu[i] = dW[i]/p.eps_if + p.eps_if*(K @ phi[i].ravel()).reshape(ny, nx)
    return mu - np.mean(mu, axis=0, keepdims=True)


class EnergyBudget:
    """Accumulates the discrete energy budget over a run.

    Per step, with the midpoint potential eta^{n+1/2} = (eta^n + eta^{n+1})/2
    and the stage increments recorded by one_step_*:
        D     = -sum eta . d_relax        (Allen-Cahn relaxation, including its
                                           discrete constraints: simplex,
                                           fixed mineral, liquid-area multiplier)
        W_r   =  sum eta . d_reaction     (evaporation + precipitation sources)
        W_dep =  E(after) - E(before)     (salt deposited at dry-out, exact)
    and the residual  dE - (-D + W_r + W_dep), the time-discretisation error
    of the midpoint rule (O(dt^2) per step). D >= 0 is checked, not assumed:
    the interval rate budget_D_rate is reported with its sign.
    """

    KEYS = ("D", "Wr", "Wdep", "residual")

    def __init__(self, phi, p: Params, dx, dy, prior=None):
        self.p, self.dx, self.dy = p, dx, dy
        self.cell = dx*dy
        self.E = total_phase_energy(phi, p, dx, dy)
        self.mu = energy_potential(phi, p, dx, dy)
        self.cum = {k: 0.0 for k in self.KEYS}
        self.E0 = self.E
        if prior:
            for k in self.KEYS:
                self.cum[k] = float(prior.get(f"budget_{k}_cum", 0.0))
            self.E0 = float(prior.get("budget_E0", self.E))
        self._last_save = None

    def update(self, phi_new, stages):
        E_new = total_phase_energy(phi_new, self.p, self.dx, self.dy)
        mu_new = energy_potential(phi_new, self.p, self.dx, self.dy)
        if stages is not None:
            # Dry-out deposition is a single large jump, so its energy is
            # taken exactly as E(after) - E(before deposit); the relaxation
            # and reaction powers use the midpoint potential over the rest.
            phi_bd = stages.get("phi_before_deposit")
            if phi_bd is None or np.array_equal(phi_bd, phi_new):
                E_bd, mu_bd = E_new, mu_new
            else:
                E_bd = total_phase_energy(phi_bd, self.p, self.dx, self.dy)
                mu_bd = energy_potential(phi_bd, self.p, self.dx, self.dy)
            mu = 0.5*(self.mu + mu_bd)
            power = lambda d: float(np.sum(mu*d)*self.cell)
            D = -power(stages["relax"])
            Wr = power(stages["reaction"])
            Wdep = E_new - E_bd
            self.cum["D"] += D
            self.cum["Wr"] += Wr
            self.cum["Wdep"] += Wdep
            self.cum["residual"] += (E_new - self.E) - (-D + Wr + Wdep)
        self.E, self.mu = E_new, mu_new

    def record(self, d, time):
        """Add cumulative terms and interval-averaged rates to a diagnostics row."""
        for k in self.KEYS:
            d[f"budget_{k}_cum"] = self.cum[k]
        d["budget_E0"] = self.E0
        scale = max(abs(self.cum["D"]) + abs(self.cum["Wr"])
                    + abs(self.cum["Wdep"]), self.p.eps)
        d["budget_residual_rel"] = self.cum["residual"]/scale
        if self._last_save is None:
            for k in ("D", "Wr", "Wdep", "dEdt"):
                d[f"budget_{k}_rate"] = float("nan")
        else:
            t0, cum0, E_prev = self._last_save
            dt_int = max(time - t0, self.p.eps)
            for k in ("D", "Wr", "Wdep"):
                d[f"budget_{k}_rate"] = (self.cum[k] - cum0[k])/dt_int
            d["budget_dEdt_rate"] = (self.E - E_prev)/dt_int
        self._last_save = (time, dict(self.cum), self.E)


def _measure_contact_angle_loop(phi, fixed_mineral, p: Params):
    """Reference (loop) implementation, kept for testing the vectorised one."""
    X, Y, _, _ = make_grid(p)
    ys = p.substrate_height
    psi = phi[0] - phi[1]
    fluid = phi[0] + phi[1]
    points = []
    for j in range(p.ny):
        for i in range(p.nx - 1):
            f0, f1 = psi[j, i], psi[j, i + 1]
            if f0*f1 > 0.0 or abs(f1 - f0) < p.eps:
                continue
            a = -f0/(f1 - f0)
            xq = (1.0 - a)*X[j, i] + a*X[j, i + 1]
            yq = Y[j, i]
            fq = (1.0 - a)*fluid[j, i] + a*fluid[j, i + 1]
            if fq > 0.55 and ys + 0.5*p.eps_if < yq < ys + 0.35:
                points.append((xq, yq))
    for j in range(p.ny - 1):
        for i in range(p.nx):
            f0, f1 = psi[j, i], psi[j + 1, i]
            if f0*f1 > 0.0 or abs(f1 - f0) < p.eps:
                continue
            a = -f0/(f1 - f0)
            xq = X[j, i]
            yq = (1.0 - a)*Y[j, i] + a*Y[j + 1, i]
            fq = (1.0 - a)*fluid[j, i] + a*fluid[j + 1, i]
            if fq > 0.55 and ys + 0.5*p.eps_if < yq < ys + 0.35:
                points.append((xq, yq))
    return _contact_angle_from_points(points, ys)


def _contact_angle_from_points(points, ys):
    if len(points) < 20:
        return np.nan
    points = np.asarray(points)
    xs, yy = points[:, 0], points[:, 1]
    A = np.column_stack([xs, yy, np.ones_like(xs)])
    b = -(xs*xs + yy*yy)
    try:
        coeff, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return np.nan
    a, bcoef, c = coeff
    xc, yc = -0.5*a, -0.5*bcoef
    R2 = xc*xc + yc*yc - c
    if R2 <= 0:
        return np.nan
    return float(np.degrees(np.arccos(np.clip((ys-yc)/np.sqrt(R2), -1, 1))))


def measure_contact_angle(phi, fixed_mineral, p: Params):
    """Fit a circle to the liquid--gas level set and extrapolate to the substrate.

    Vectorised; identical point set (same order) as _measure_contact_angle_loop().
    """
    X, Y, _, _ = make_grid(p)
    ys = p.substrate_height
    psi = phi[0] - phi[1]
    fluid = phi[0] + phi[1]
    pts = []
    # horizontal crossings (row-major order, as in the loop version)
    f0, f1 = psi[:, :-1], psi[:, 1:]
    ok = ~(f0*f1 > 0.0) & ~(np.abs(f1 - f0) < p.eps)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(ok, -f0/np.where(ok, f1 - f0, 1.0), 0.0)
    xq = (1.0 - a)*X[:, :-1] + a*X[:, 1:]
    yq = Y[:, :-1]
    fq = (1.0 - a)*fluid[:, :-1] + a*fluid[:, 1:]
    m = ok & (fq > 0.55) & (yq > ys + 0.5*p.eps_if) & (yq < ys + 0.35)
    pts.append(np.column_stack([xq[m], yq[m]]))
    # vertical crossings
    f0, f1 = psi[:-1, :], psi[1:, :]
    ok = ~(f0*f1 > 0.0) & ~(np.abs(f1 - f0) < p.eps)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(ok, -f0/np.where(ok, f1 - f0, 1.0), 0.0)
    xq = X[:-1, :]
    yq = (1.0 - a)*Y[:-1, :] + a*Y[1:, :]
    fq = (1.0 - a)*fluid[:-1, :] + a*fluid[1:, :]
    m = ok & (fq > 0.55) & (yq > ys + 0.5*p.eps_if) & (yq < ys + 0.35)
    pts.append(np.column_stack([xq[m], yq[m]]))
    points = np.vstack(pts)
    return _contact_angle_from_points(points, ys)


def pore_opening_width(phi, p: Params):
    """Fluid-accessible pore-throat aperture.

    As in the manuscript, this is the "fluid-accessible
    cross-sectional area": only the solid mineral phase blocks flow, so a
    cell counts as open whenever it is not (precipitated or substrate)
    mineral, regardless of whether it currently holds liquid or gas.
    """
    X, Y, dx, _ = make_grid(p)
    row = int(np.argmin(np.abs(Y[:, 0] - 0.22)))
    x = X[row, :]
    throat = (x > 0.30) & (x < 0.70)
    occupied = phi[2][row, :] > 0.5
    free = (~occupied) & throat
    return float(np.sum(free)*dx) if np.any(free) else 0.0



# Grain geometry of the pore-clogging benchmark (see initialise()).
_PORE_GRAINS = ((0.38, 0.22), (0.62, 0.22))
_PORE_GRAIN_R = 0.065


def pore_grain_substrate_gap(phi, p: Params):
    """Smallest open vertical distance between the substrate and a grain.

    For every column below either grain (|x - x_g| < 0.9 r), count the cells
    with phi_m <= 0.5 between the substrate surface and the grain centre;
    the result is the minimum over both grains and all such columns. It is 0
    once deposited mineral joins a grain to the substrate."""
    X, Y, dx, dy = make_grid(p)
    x, y = X[0, :], Y[:, 0]
    best = np.inf
    for xg, yg in _PORE_GRAINS:
        rows = (y > p.substrate_height) & (y < yg)
        for i in np.where(np.abs(x - xg) < 0.9*_PORE_GRAIN_R)[0]:
            n_open = int(np.count_nonzero(phi[2][rows, i] <= 0.5))
            best = min(best, n_open*dy)
    return float(best) if np.isfinite(best) else float("nan")


def pore_throat_width(phi, p: Params):
    """Smallest open width of the throat between the two grains.

    For every row within the vertical extent of the grains, take the open
    (phi_m <= 0.5) segment that contains the mid-point between the grains and
    is bounded by mineral on both sides; return the smallest length. 0 means
    the grains are joined across the throat."""
    X, Y, dx, dy = make_grid(p)
    x, y = X[0, :], Y[:, 0]
    (x1, yg), (x2, _) = _PORE_GRAINS
    xm = 0.5*(x1 + x2)
    i0 = int(np.argmin(np.abs(x - xm)))
    best = np.inf
    for j in np.where(np.abs(y - yg) < _PORE_GRAIN_R)[0]:
        solid = phi[2][j, :] > 0.5
        if solid[i0]:
            return 0.0
        left = np.where(solid[:i0])[0]
        right = np.where(solid[i0 + 1:])[0]
        if left.size == 0 or right.size == 0:
            continue
        l, r = left[-1] + 1, i0 + 1 + right[0] - 1
        best = min(best, (r - l + 1)*dx)
    return float(best) if np.isfinite(best) else float("nan")


def measure_lg_interface_height(phi, p: Params):
    """Return the liquid--gas interface height at the droplet centre.

    This is a lightweight one-dimensional contour diagnostic used only for
    optional interface-velocity post-processing. It does not affect the solver
    or the existing manuscript figures.
    """
    X, Y, _, _ = make_grid(p)
    i0 = int(np.argmin(np.abs(X[0, :] - p.droplet_center_x)))
    y = Y[:, i0]
    F = phi[0][:, i0] - phi[1][:, i0]
    mask = y > p.substrate_height + 2.0*p.eps_if
    y = y[mask]
    F = F[mask]
    if y.size < 3:
        return np.nan
    # find upper liquid--gas crossing F=0
    crossings = np.where(F[:-1]*F[1:] <= 0.0)[0]
    if crossings.size == 0:
        return np.nan
    k = crossings[-1]
    f0, f1 = F[k], F[k+1]
    if abs(f1-f0) < 1.0e-14:
        return float(0.5*(y[k]+y[k+1]))
    return float(y[k] - f0*(y[k+1]-y[k])/(f1-f0))



def _interp_column_at_crossing(y, F, field_col, y_cross):
    """Linear interpolation of a column field at y_cross."""
    if not np.isfinite(y_cross):
        return np.nan
    k = np.searchsorted(y, y_cross) - 1
    k = int(np.clip(k, 0, len(y)-2))
    y0, y1 = y[k], y[k+1]
    if abs(y1-y0) < 1.0e-14:
        return float(field_col[k])
    a = (y_cross-y0)/(y1-y0)
    return float((1.0-a)*field_col[k] + a*field_col[k+1])


def local_lg_interface_diagnostics(phi, chi_c, chi_v, p: Params, dx, dy):
    """Centreline liquid--gas interface diagnostics for velocity verification.

    The interface is represented by the level set psi = phi_l - phi_g = 0.
    We measure its height at x = droplet_center_x, estimate the local curvature
    kappa = div(grad psi / |grad psi|), and evaluate the local evaporation
    driving term near the same point. These quantities are written to
    diagnostics.csv and used only by optional verification figures.
    """
    X, Y, _, _ = make_grid(p)
    i0 = int(np.argmin(np.abs(X[0, :] - p.droplet_center_x)))
    y_all = Y[:, i0]
    psi = phi[0] - phi[1]
    F_all = psi[:, i0]
    mask = y_all > p.substrate_height + 2.0*p.eps_if
    y = y_all[mask]
    F = F_all[mask]
    if y.size < 3:
        return np.nan, np.nan, np.nan, np.nan
    crossings = np.where(F[:-1]*F[1:] <= 0.0)[0]
    if crossings.size == 0:
        return np.nan, np.nan, np.nan, np.nan
    k = int(crossings[-1])
    f0, f1 = F[k], F[k+1]
    if abs(f1-f0) < 1.0e-14:
        y_cross = float(0.5*(y[k]+y[k+1]))
    else:
        y_cross = float(y[k] - f0*(y[k+1]-y[k])/(f1-f0))

    # Curvature from level-set normal n = grad(psi)/|grad(psi)|.
    psix, psiy = fvm_gradient(psi, dx, dy)
    gnorm = np.sqrt(psix*psix + psiy*psiy) + 1.0e-14
    nx = psix/gnorm
    ny = psiy/gnorm
    kappa = fvm_gradient(nx, dx, dy)[0] + fvm_gradient(ny, dx, dy)[1]

    # Local evaporation driving term f(chi_v), evaluated the same way as
    # reactions() -- see the gamma_ij normalization note there (
    # radical over delta_lg only, plain product for phi_l*phi_g).
    phi_l, phi_g = phi[0], phi[1]
    delta_lg = p.c_l + p.c_g
    gamma_lg = p.interface_weight*p.eps_if*np.sqrt(max(delta_lg, 0.0))*phi_l*phi_g
    undersat = np.maximum(1.0 - chi_v/p.chi_v_sat, 0.0)
    f_evap = p.R_evap*undersat
    q_evap = gamma_lg*f_evap

    if p.formulation == "tc" and tc_chemistry_active(p):
        # TC law (sharp-interface velocity law, solver normalisation): the full
        # evaporation affinity A_e = d1 f_ch - d2 f_ch replaces the one-sided
        # law; f_evap here is the reaction part (3 M/k) A_e of the velocity law.
        S, Vv = tc_inventories(phi, chi_c, chi_v, p)
        dg, _, mu_V, _, _ = tc_chem_derivatives(phi, S, Vv, p)
        A_e = dg[0] - dg[1] - p.rho_l*mu_V        # includes the vapour released
        k = np.sqrt(max(delta_lg, 0.0))
        f_evap = 3.0*p.mobility*A_e/k
        q_evap = gamma_lg*A_e

    kappa_col = kappa[:, i0][mask]
    f_col = f_evap[:, i0][mask]
    q_col = q_evap[:, i0][mask]
    curvature_at_interface = _interp_column_at_crossing(y, F, kappa_col, y_cross)
    evap_law_at_interface = _interp_column_at_crossing(y, F, f_col, y_cross)
    if p.formulation == "tc" and tc_chemistry_active(p):
        # First-order solvability involves int A_e(z) phi_0'(z) dz / int phi_0' dz:
        # the profile-weighted layer average of the LOCAL affinity (it remains
        # correct when A_e varies across the layer, e.g. with the salt-enriched
        # skin that forms when lambda*V/D_c >~ 1). f_col already holds (3M/k) A_e.
        pl = phi[0][:, i0][mask]
        wgt = np.abs(np.gradient(pl, y))
        near = np.abs(y - y_cross) <= 6.0*p.eps_if
        wgt = np.where(near, wgt, 0.0)
        if np.sum(wgt) > 0.0:
            evap_law_at_interface = float(np.sum(wgt*f_col)/np.sum(wgt))
        # crossing values for the Onsager coefficient in beta
        _TC_OUTER_STATE.update(chi_c=float(np.interp(y_cross, y, chi_c[:, i0][mask])),
                               chi_v=float(np.interp(y_cross, y, chi_v[:, i0][mask])))
    evap_source_at_interface = _interp_column_at_crossing(y, F, q_col, y_cross)
    return y_cross, curvature_at_interface, evap_law_at_interface, evap_source_at_interface


_TC_OUTER_STATE = {}


def _interp_level(y, f, level, below=None, above=None):
    """Position where the column f(y) crosses `level`, nearest to the l-g crossing
    (below it for the liquid side, above it for the gas side)."""
    idx = np.where((f[:-1] - level)*(f[1:] - level) <= 0.0)[0]
    if below is not None:
        idx = [i for i in idx if y[i] <= below]
        if not idx:
            return float("nan")
        i = max(idx)
    else:
        idx = [i for i in idx if y[i+1] >= above]
        if not idx:
            return float("nan")
        i = min(idx)
    t = (level - f[i])/(f[i+1] - f[i]) if f[i+1] != f[i] else 0.0
    return float(y[i] + t*(y[i+1] - y[i]))


def tc_affinity_e_outer(chi_c, chi_v, p: Params):
    """Evaporation affinity of the sharp-interface law from outer values,
    Eq. (tc_affinities): A_e = Q_e (1 - chi_v/chi_sat) + rho_l (omega_c(chi_c) - omega_c(chi_ref))."""
    chi_ref = p.chi_c_eq if p.tc_chi_c_ref is None else p.tc_chi_c_ref
    _, Qe = tc_Q(np.array([chi_c]), np.array([chi_v]), p)
    return (float(Qe[0])*(1.0 - chi_v/p.chi_v_sat)
            + p.rho_l*(float(tc_omega_c(chi_c, p)) - float(tc_omega_c(chi_ref, p))))


def tc_arrest_chi_c(chi_v, H_mean, p: Params):
    """Interfacial brine composition at which the liquid-gas interface stops,
    i.e. the root of the sharp-interface law V = 0 (sharp-interface velocity law):

        A_e(chi*, chi_v) = -sigma H,      sigma = k/3,  k = sqrt(c_l + c_g).

    With the quadratic psi_c, omega_c(x) - omega_c(chi_ref) = -a_c (x^2 - chi_ref^2)/2,
    so the root is explicit:

        chi*^2 = chi_ref^2 + 2 [Q_e(chi_v) (1 - chi_v/chi_sat) + sigma H] / (rho_l a_c).

    The two terms in the bracket are the vapour undersaturation (Raoult side)
    and the capillary (Kelvin) overpressure. At the benchmark parameters the
    Kelvin term sigma H ~ 2.3 is comparable to Q_e (1 - RH) ~ 0.9-3.0, so the
    droplet keeps evaporating even at RH = 1 until chi_c ~ 0.94. H > 0 for a
    convex droplet (H = -lg_interface_curvature_center). Returns nan when the
    right-hand side is negative (condensation regime: no arrest above chi_ref)."""
    chi_ref = p.chi_c_eq if p.tc_chi_c_ref is None else p.tc_chi_c_ref
    if not (np.isfinite(chi_v) and np.isfinite(H_mean)):
        return float("nan")
    _, Qe = tc_Q(np.array([chi_ref]), np.array([chi_v]), p)
    sigma = np.sqrt(p.c_l + p.c_g)/3.0
    drive = float(Qe[0])*(1.0 - chi_v/p.chi_v_sat) + sigma*H_mean
    x2 = chi_ref**2 + 2.0*drive/(p.rho_l*p.tc_a_c)
    return float(np.sqrt(x2)) if x2 >= 0.0 else float("nan")


def tc_min_a_c_for_physical_brine(chi_v, H_mean, p: Params):
    """Smallest a_c for which the arrest composition stays below chi_c = 1
    (non-negative liquid water). See tc_arrest_chi_c()."""
    chi_ref = p.chi_c_eq if p.tc_chi_c_ref is None else p.tc_chi_c_ref
    _, Qe = tc_Q(np.array([chi_ref]), np.array([chi_v]), p)
    sigma = np.sqrt(p.c_l + p.c_g)/3.0
    drive = float(Qe[0])*(1.0 - chi_v/p.chi_v_sat) + sigma*H_mean
    return 2.0*drive/(p.rho_l*max(1.0 - chi_ref**2, 1e-30))


def tc_lg_velocity_prediction(phi, chi_c, chi_v, p: Params, curvature_code, A_term):
    """Parameter-free sharp-interface prediction of the centreline l-g normal
    velocity (sharp-interface velocity law, solver normalisation omega = 1, tau = 1/M,
    k = sqrt(delta_lg), g = C_gamma k):

        rho_bar V = -E(beta) [ M H + (3 M / k) A_e ],   beta = 2 tau g ell_e,

    with H = 1/R > 0 for a convex droplet (H = -kappa_code, since the level
    set psi = phi_l - phi_g has its gradient pointing into the liquid) and
    A_term = (3 M/k) A_e from local_lg_interface_diagnostics. ell_e is taken
    at the droplet centreline (liquid-gas crossing)."""
    if not (np.isfinite(curvature_code) and np.isfinite(A_term)):
        return float("nan")
    X, Y, _, _ = make_grid(p)
    i0 = int(np.argmin(np.abs(X[0, :] - p.droplet_center_x)))
    col = np.abs(phi[0][:, i0] - phi[1][:, i0])
    mask = Y[:, i0] > p.substrate_height + 2.0*p.eps_if
    j = int(np.argmin(np.where(mask, col, np.inf)))
    cc_o = _TC_OUTER_STATE.get("chi_c", float(chi_c[j, i0]))
    cv_o = _TC_OUTER_STATE.get("chi_v", float(chi_v[j, i0]))
    ell_e, _ = tc_onsager(np.array([[cc_o]]), np.array([[cv_o]]), None, None, p)
    tau = 1.0/p.mobility
    k = np.sqrt(p.c_l + p.c_g)
    g = p.interface_weight*k
    beta = 2.0*tau*g*float(np.ravel(ell_e)[0])
    E = float(tc_E_beta(np.array([beta]))[0])
    rho_bar = 0.5*(p.rho_l + p.rho_g)
    H = -float(curvature_code)
    _TC_OUTER_STATE["capillary_part"] = -E*p.mobility*H/rho_bar
    return -E*(p.mobility*H + A_term)/rho_bar

def diagnostics(phi, chi_c, chi_v, p: Params, dx, dy, time, step, fixed_mineral):
    """Return manuscript diagnostics matching Section ``Diagnostics``.

    The liquid concentration average is the phase-weighted integral
    The liquid average uses the phase-weighted integral form from the manuscript.
    """
    cell = dx*dy
    precip = np.maximum(phi[2] - fixed_mineral, 0.0)

    A_l = float(np.sum(phi[0])*cell)
    A_g = float(np.sum(phi[1])*cell)
    A_m = float(np.sum(phi[2])*cell)
    A_sub = float(np.sum(fixed_mineral)*cell)
    A_precip = float(np.sum(precip)*cell)

    liquid_weight = float(np.sum(phi[0])*cell)
    gas_weight = float(np.sum(phi[1])*cell)
    mean_chi_c_l = float(np.sum(phi[0]*chi_c)*cell/(liquid_weight + p.eps))
    mean_chi_v_g = float(np.sum(phi[1]*chi_v)*cell/(gas_weight + p.eps))

    dissolved = float(np.sum(phi[0]*chi_c)*cell)
    precip_salt = float(p.rho_m*np.sum(precip)*cell)

    q = reactions(phi, chi_c, chi_v, p)
    total_evaporation_source = float(np.sum(q[1])*cell)
    total_precipitation_source = float(np.sum(q[2])*cell)
    (lg_height, lg_curvature, lg_evap_law, lg_evap_source) = local_lg_interface_diagnostics(
        phi, chi_c, chi_v, p, dx, dy
    )
    # A reduced-model analogue of the asymptotic interfacial driving term.
    # The dimensional prefactor is model-dependent; the optional plot therefore
    # reports both the raw RHS proxy and a least-squares scaled comparison.
    lg_velocity_rhs_proxy = -p.mobility*lg_curvature - lg_evap_law
    lg_velocity_tc = float("nan")
    if p.formulation == "tc" and tc_chemistry_active(p):
        lg_velocity_tc = tc_lg_velocity_prediction(phi, chi_c, chi_v, p, lg_curvature, lg_evap_law)

    E_phase = total_phase_energy(phi, p, dx, dy)
    extra = {}
    if p.formulation == "tc" and not p.rigid_wall_wetting:
        S, Vv = tc_inventories(phi, chi_c, chi_v, p)
        E_gl, E_ch = tc_total_energy(phi, S, Vv, p, dx, dy)
        E_phase = E_gl + E_ch
        chi_c_s, chi_v_s, phi1t, _ = tc_fractions(phi, S, Vv, p)
        dissolved = float(np.sum(p.rho_l*phi1t*chi_c_s)*cell)
        # total salt relative to the inert substrate: dissolved + rho_m*(phi_m -
        # substrate), signed, i.e. exactly the conserved inventory S.
        total_salt = float(np.sum(S - p.rho_m*fixed_mineral)*cell)
        mu, _, _, _, mu_V, cc, cv = tc_potentials(phi, S, Vv, p, dx, dy)
        d12, d13 = tc_pair_differences(mu, mu_V, p)
        _, K12, K13 = tc_exchange_coefficients(phi, cc, cv, fixed_mineral, p)
        e2 = p.eps_if**2
        # reaction-channel conversion rates (in units of the kinetic sources gamma*R)
        total_evaporation_source = float(np.sum(K12*e2*d12)*cell)
        total_precipitation_source = float(np.sum(K13*e2*d13)*cell)
        extra = {"E_GL": E_gl, "E_ch": E_ch,
                 "total_water": float(np.sum(tc_total_water_density(phi, S, Vv, p))*cell),
                 "total_vapour": float(np.sum(Vv)*cell)}
        if tc_chemistry_active(p):
            # Raoult-Kelvin arrest test: predicted interfacial composition at
            # V = 0 from the CURRENT interfacial vapour and curvature, and its
            # value with chi_v = chi_v_ambient (full arrest). The gap
            # chi_c(interface) - chi* -> 0 is the quantitative arrest criterion.
            H_mean = -float(lg_curvature)
            cc_int = float(_TC_OUTER_STATE.get("chi_c", float("nan")))
            cv_int = float(_TC_OUTER_STATE.get("chi_v", float("nan")))
            chi_star = tc_arrest_chi_c(cv_int, H_mean, p)
            chi_star_amb = tc_arrest_chi_c(p.tc_chi_v_ambient, H_mean, p)
            # brine bound: chi_c <= 1 <=> liquid water rho_l phi_1 (1 - chi_c) >= 0
            brine = phi[0] > 0.5
            water_l = p.rho_l*phi[0] - (S - p.rho_m*phi[2])
            extra.update({
                "lg_mean_curvature_H": H_mean,
                "lg_chi_c_arrest": chi_star,
                "lg_chi_c_arrest_ambient": chi_star_amb,
                "lg_arrest_gap": cc_int - chi_star,
                "max_chi_c_brine": float(np.max(chi_c_s[brine])) if np.any(brine) else float("nan"),
                "brine_area_chi_c_above_1": float(np.sum(brine & (chi_c_s > 1.0))*cell),
                "min_liquid_water_density": float(np.min(water_l[brine])) if np.any(brine) else float("nan"),
            })
    else:
        total_salt = dissolved + precip_salt

    return {
        **extra,
        "step": int(step),
        "time": float(time),
        "E_phase": E_phase,
        "liquid_area": A_l,
        "gas_area": A_g,
        "mineral_area": A_m,
        "substrate_area": A_sub,
        "precipitated_mineral_area": A_precip,
        "fluid_area": A_l + A_g,
        "mean_chi_c_liquid": mean_chi_c_l,
        "mean_chi_v_gas": mean_chi_v_g,
        "total_dissolved_salt": dissolved,
        "total_precipitated_salt_like": precip_salt,
        "total_salt_like": total_salt,
        "total_evaporation_source": total_evaporation_source,
        "total_precipitation_source": total_precipitation_source,
        "lg_interface_height_center": lg_height,
        "lg_interface_curvature_center": float(lg_curvature),
        "lg_evaporation_law_center": float(lg_evap_law),
        "lg_evaporation_source_center": float(lg_evap_source),
        "lg_velocity_rhs_proxy_center": float(lg_velocity_rhs_proxy),
        "lg_velocity_tc_prediction_center": float(lg_velocity_tc),
        "lg_velocity_tc_capillary_part": float(_TC_OUTER_STATE.get("capillary_part", float("nan"))),
        # brine salt fraction and gas vapour fraction at the centreline l-g
        # crossing (salt skin; Raoult-Kelvin equilibrium test)
        "lg_chi_c_interface": float(_TC_OUTER_STATE.get("chi_c", float("nan"))) if p.formulation == "tc" else float("nan"),
        "lg_chi_v_interface": float(_TC_OUTER_STATE.get("chi_v", float("nan"))) if p.formulation == "tc" else float("nan"),
        "apparent_contact_angle_deg": measure_contact_angle(phi, fixed_mineral, p),
        "pore_opening_width": pore_opening_width(phi, p),
        "pore_grain_substrate_gap": (pore_grain_substrate_gap(phi, p)
                                     if "pore" in str(getattr(p, "_test_name", "")) else float("nan")),
        "pore_throat_width": (pore_throat_width(phi, p)
                              if "pore" in str(getattr(p, "_test_name", "")) else float("nan")),
        "max_phi_sum_error": float(np.max(np.abs(np.sum(phi, axis=0)-1.0))),
        "min_phi": float(np.min(phi)),
        "max_phi": float(np.max(phi)),
        "chi_c_total_variation": float(np.sum(np.abs(np.diff(chi_c, axis=0))) + np.sum(np.abs(np.diff(chi_c, axis=1)))),
        "chi_v_total_variation": float(np.sum(np.abs(np.diff(chi_v, axis=0))) + np.sum(np.abs(np.diff(chi_v, axis=1)))),
    }


def save_snapshot(phi, chi_c, chi_v, p: Params, outdir: Path, step, time, fixed_mineral):
    snapdir = outdir/"snapshots"
    snapdir.mkdir(parents=True, exist_ok=True)

    precip = np.maximum(phi[2]-fixed_mineral, 0.0)
    phase_map = 1*phi[0] + 2*phi[1] + 3*phi[2]

    np.savez_compressed(
        snapdir/f"snapshot_{step:06d}.npz",
        phi_l=phi[0], phi_g=phi[1], phi_m=phi[2],
        chi_c=chi_c, chi_v=chi_v, precip=precip,
        time=time, step=step
    )

    fig, axes = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True)
    fields = [
        (phi[0], r"$\phi_l$", 0, 1),
        (phi[1], r"$\phi_g$", 0, 1),
        (phi[2], r"$\phi_m$", 0, 1),
        (precip, "new precipitate", 0, max(0.04, float(np.max(precip)))),
        (chi_c, r"$\chi_c$", 0, max(0.8, float(np.max(chi_c)))),
        (chi_v, r"$\chi_v$", 0, max(0.4, float(np.max(chi_v)))),
        (phase_map, "phase map", 1, 3),
        (phi[0]*chi_c, r"$\phi_l\chi_c$", 0, max(0.5, float(np.max(phi[0]*chi_c)))),
    ]

    for ax, (field, title, vmin, vmax) in zip(axes.ravel(), fields):
        im = ax.imshow(field, origin="lower", extent=[0, p.lx, 0, p.ly],
                       aspect="auto", vmin=vmin, vmax=vmax, interpolation="bilinear")
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, shrink=0.78)

    fig.suptitle(f"step = {step}, time = {time:.6e}")
    fig.savefig(snapdir/f"snapshot_{step:06d}.png", dpi=180)
    plt.close(fig)


def save_history(hist, outdir):
    if not hist:
        return
    keys = []
    for h in hist:                      # union of keys, first-seen order
        for k in h.keys():
            if k not in keys:
                keys.append(k)
    with open(outdir/"diagnostics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, keys, restval="nan")
        writer.writeheader()
        writer.writerows(hist)


def load_history_csv(path: Path):
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) if v not in ("", "nan", "NaN") else np.nan for k, v in row.items()})
    return rows


def compare_diagnostic_histories(run_dirs, outdir: Path, manuscript_name: str = "fig_robustness_sessile_precipitation"):
    """Compare diagnostics from several completed runs.

    Each entry in ``run_dirs`` must point to a completed run directory containing
    ``diagnostics.csv``.  The function writes two figures:

    1. ``fig_robustness_sessile_precipitation.pdf``: the manuscript figure with
       the three diagnostics used in the robustness subsection, namely
       ``A_l(t)``, ``A_precip(t)``, and ``mean_chi_c_liquid(t)``.
    2. ``fig_robustness_comparison.pdf``: an extended four-panel diagnostic
       figure that also includes the normalized discrete energy.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    runs = []
    for rd in run_dirs:
        rd = Path(rd)
        hist_file = rd/"diagnostics.csv"
        if not hist_file.exists():
            raise FileNotFoundError(f"Missing diagnostics.csv in {rd}")
        hist = load_history_csv(hist_file)
        if hist:
            # Prefer a resolution-based label when parameters.txt is available.
            label = rd.name
            par = rd/"parameters.txt"
            if par.exists():
                params = {}
                for line in par.read_text().splitlines():
                    if " = " in line:
                        k, v = line.split(" = ", 1)
                        params[k.strip()] = v.strip()
                if "nx" in params and "ny" in params:
                    label = rf"${params['nx']}\times {params['ny']}$"
            runs.append((label, _history_arrays(hist)))
    if len(runs) < 2:
        raise ValueError("At least two completed runs are needed for comparison.")

    # ------------------------------------------------------------------
    # Manuscript robustness figure: exactly the three diagnostics described
    # in the robustness subsection.
    # ------------------------------------------------------------------
    manuscript_fields = [
        ("liquid_area", r"$A_\ell(t)$", "liquid_area", "Liquid area"),
        ("precipitated_mineral_area", r"$A_{\mathrm{precip}}(t)$", "precipitated_area", "New mineral area"),
        ("mean_chi_c_liquid", r"$\overline{\chi_\ell^c}(t)$", "mean_chi_l", "Liquid salt average"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.85), constrained_layout=True)
    for ax, (key, ylabel, tag, title) in zip(axes, manuscript_fields):
        for run_name, H in runs:
            ax.plot(H["time"], H[key], linewidth=1.35, marker="o", markersize=2.2, label=run_name)
        ax.set_xlabel(r"time $t$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, linewidth=0.35, alpha=0.35)
        ax.legend(frameon=False)
    fig.savefig(outdir/f"{manuscript_name}.pdf")
    fig.savefig(outdir/f"{manuscript_name}.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Extended comparison figure including thermodynamic diagnostic.
    # ------------------------------------------------------------------
    fields = manuscript_fields + [("E_phase", r"$E_h(t)/E_h(0)$", "energy", "Normalized energy")]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.25), constrained_layout=True)
    axes = axes.ravel()
    summary_rows = [["run", "quantity", "final_value"]]
    for ax, (key, label, tag, title) in zip(axes, fields):
        for run_name, H in runs:
            t = H["time"]
            y = H[key]
            if key == "E_phase":
                y0 = y[0] if abs(y[0]) > 0 else 1.0
                y = y/y0
            ax.plot(t, y, linewidth=1.25, marker="o", markersize=2.0, label=run_name)
            summary_rows.append([run_name, tag, float(y[-1])])
        ax.set_xlabel(r"time $t$")
        ax.set_ylabel(label)
        ax.set_title(title)
        ax.grid(True, linewidth=0.35, alpha=0.35)
        ax.legend(frameon=False)
    fig.savefig(outdir/"fig_robustness_comparison.pdf")
    fig.savefig(outdir/"fig_robustness_comparison.png", dpi=300)
    plt.close(fig)

    # Relative final-value differences with respect to the first run.
    ref_name, Href = runs[0]
    rows = [["reference_run", ref_name], []]
    rows.append(["run", "quantity", "relative_difference_final"])
    for run_name, H in runs[1:]:
        for key, _, tag, _ in fields:
            yref = Href[key]
            y = H[key]
            if key == "E_phase":
                yref = yref/(yref[0] if abs(yref[0]) > 0 else 1.0)
                y = y/(y[0] if abs(y[0]) > 0 else 1.0)
            denom = max(abs(float(yref[-1])), 1.0e-14)
            rows.append([run_name, tag, abs(float(y[-1])-float(yref[-1]))/denom])
    with open(outdir/"robustness_summary.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)


def plot_diagnostic_curves(outdir: Path):
    hist = load_history_csv(outdir/"diagnostics.csv")
    figdir = outdir/"figures"
    figdir.mkdir(parents=True, exist_ok=True)

    t = np.array([h["time"] for h in hist])
    groups = {
        "area_evolution": [
            ("liquid_area", "liquid area"),
            ("precipitated_mineral_area", "new mineral area")
        ],
        "salt_diagnostics": [
            ("mean_chi_c_liquid", "mean dissolved salt"),
            ("total_dissolved_salt", "dissolved salt"),
            ("total_precipitated_salt_like", "precipitated salt-like"),
            ("total_salt_like", "total salt-like")
        ],
        "contact_clogging": [
            ("apparent_contact_angle_deg", "contact angle"),
            ("pore_opening_width", "pore opening width")
        ],
        "noise_checks": [
            ("chi_c_total_variation", "TV chi_c"),
            ("chi_v_total_variation", "TV chi_v")
        ],
        "numerical_checks": [
            ("E_phase", "phase energy"),
            ("max_phi_sum_error", "constraint error"),
            ("min_phi", "min phi"),
            ("max_phi", "max phi")
        ],
    }

    for name, fields in groups.items():
        plt.figure(figsize=(7, 4.7))
        for key, label in fields:
            y = np.array([h.get(key, np.nan) for h in hist])
            if not np.all(np.isnan(y)):
                plt.plot(t, y, "-o", markersize=2, label=label)
        plt.xlabel("time")
        plt.legend()
        plt.tight_layout()
        plt.savefig(figdir/f"{name}.png", dpi=220)
        plt.savefig(figdir/f"{name}.pdf")
        plt.close()


def choose_snapshot_files(snapdir: Path, count: int = 4):
    files = sorted(snapdir.glob("snapshot_*.npz"))
    if not files:
        return []
    if len(files) <= count:
        return files
    idxs = np.linspace(0, len(files)-1, count, dtype=int)
    return [files[i] for i in idxs]


def choose_snapshot_files_by_time(snapdir: Path, count: int,
                                   focus_start: float = 0.0, focus_end: float | None = None,
                                   focus_fraction: float = 0.7):
    """Like choose_snapshot_files(), but -- if `focus_end` is given -- spends
    `focus_fraction` of the panels evenly spaced (by actual saved time, not
    save index) inside [focus_start, focus_end], and the remainder evenly
    spaced outside it. Falls back to the original uniform-in-index behavior
    when focus_end is None or there aren't more files than requested panels.

    Rationale: save_every is constant in *step* index, so
    choose_snapshot_files()'s uniform-in-index pick is only uniform in time
    if the dynamics themselves don't slow down -- for a run that settles
    early (e.g. full evaporation/lock-in) and then sits flat, that wastes
    panels on an already-static tail. Focusing on a time window puts the
    panel budget where the interesting dynamics actually are.
    """
    files = sorted(snapdir.glob("snapshot_*.npz"))
    if not files:
        return []
    if focus_end is None or len(files) <= count:
        return choose_snapshot_files(snapdir, count=count)

    times = np.array([float(np.load(f)["time"]) for f in files])
    in_focus = np.flatnonzero((times >= focus_start) & (times <= focus_end))
    outside = np.flatnonzero((times < focus_start) | (times > focus_end))

    n_focus = max(1, int(round(count*focus_fraction))) if in_focus.size else 0
    n_rest = count - n_focus

    def _pick(idx_pool, n):
        if n <= 0 or idx_pool.size == 0:
            return []
        if idx_pool.size <= n:
            return list(idx_pool)
        pick_pos = np.linspace(0, idx_pool.size - 1, n, dtype=int)
        return [int(idx_pool[i]) for i in pick_pos]

    chosen = set(_pick(in_focus, n_focus)) | set(_pick(outside, n_rest))

    # If one side ran out of available snapshots (small window, coarse
    # save_every), backfill the shortfall from whichever side has more, so
    # the panel count still matches what was asked for where possible.
    if len(chosen) < min(count, len(files)):
        remaining = np.array([i for i in range(len(files)) if i not in chosen])
        chosen |= set(_pick(remaining, min(count, len(files)) - len(chosen)))

    return [files[i] for i in sorted(chosen)]


def _history_arrays(hist):
    """Convert a diagnostics history list to NumPy arrays."""
    keys = []
    for h in hist:
        for k in h.keys():
            if k not in keys:
                keys.append(k)
    return {k: np.array([h.get(k, np.nan) for h in hist], dtype=float) for k in keys}



def _contact_angle_contour_snapshots(outdir: Path):
    """Load the first and last saved phase-field states."""
    files = sorted((outdir/"snapshots").glob("snapshot_*.npz"))
    if not files:
        return None
    return np.load(files[0]), np.load(files[-1])


def make_contact_angle_relaxation_figure(outdir: Path, test: str, p: Params,
                                         H: dict, basename: str):
    """Create the journal-level angle history plus initial/final contours."""
    t = H["time"]
    theta = H["apparent_contact_angle_deg"]
    valid = np.isfinite(t) & np.isfinite(theta)
    if np.count_nonzero(valid) < 2:
        return np.nan

    target = float(p.equilibrium_contact_angle_deg)
    tol = float(p.contact_angle_tolerance_deg)
    t_settle = contact_angle_settling_time(t, theta, target, tol)
    snapshots = _contact_angle_contour_snapshots(outdir)

    figdir = outdir/"manuscript_figures"
    figdir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        1, 2, figsize=(9.0, 3.45),
        gridspec_kw={"width_ratios": [1.18, 1.0]},
        constrained_layout=True,
    )

    # (a) Quantitative relaxation and the one-degree equilibrium band.
    ax = axes[0]
    ax.axhspan(target-tol, target+tol, color="#009E73", alpha=0.14,
               label=rf"$|\theta_{{\rm app}}-\theta_Y|<{tol:g}^\circ$")
    ax.plot(t[valid], theta[valid], color="#0072B2", marker="o",
            markersize=2.7, markevery=max(1, np.count_nonzero(valid)//30),
            linewidth=1.45, label=r"measured $\theta_{\rm app}$")
    ax.axhline(p.initial_contact_angle_deg, color="0.45", linestyle=":",
               linewidth=1.05,
               label=rf"initial geometry ${p.initial_contact_angle_deg:.0f}^\circ$")
    ax.axhline(target, color="k", linestyle="--", linewidth=1.2,
               label=rf"Young–Neumann angle $\theta_Y={target:.0f}^\circ$")
    if np.isfinite(t_settle):
        ax.axvline(t_settle, color="#D55E00", linestyle="-.", linewidth=1.15)
        ax.annotate(
            rf"$t_{{1^\circ}}={t_settle:.3g}$",
            xy=(t_settle, target+tol), xytext=(6, 22),
            textcoords="offset points", ha="left", va="bottom",
            arrowprops=dict(arrowstyle="-", color="#D55E00", lw=0.8),
            color="#B44C00", fontsize=9,
        )
    final_angle = float(theta[valid][-1])
    ax.annotate(
        rf"$\theta_{{\rm app}}(t_f)={final_angle:.2f}^\circ$",
        xy=(float(t[valid][-1]), final_angle),
        xytext=(-8, 13), textcoords="offset points",
        ha="right", va="bottom", fontsize=8.5, color="#005A8D",
    )
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"apparent contact angle $\theta_{\rm app}$ [$^\circ$]")
    ax.legend(loc="best", fontsize=8.0)
    _panel_label(ax, "(a)")

    # (b) Clean initial/final interfaces.  Mask the liquid--gas level set
    # inside mineral so that phi_l = phi_g ~ 0 does not create false contours.
    ax = axes[1]
    wall_label = (
        r"rigid mineral wall" if p.rigid_wall_wetting
        else r"non-evolving diffuse substrate"
    )
    if snapshots is not None:
        first, last = snapshots
        ny, nx = first["phi_l"].shape
        x = (np.arange(nx) + 0.5)*p.lx/nx
        y = (np.arange(ny) + 0.5)*p.ly/ny
        mineral1 = last["phi_m"]
        psi0 = np.ma.masked_where(
            first["phi_m"] >= 0.45, first["phi_l"] - first["phi_g"]
        )
        psi1 = np.ma.masked_where(
            mineral1 >= 0.45, last["phi_l"] - last["phi_g"]
        )
        ax.contourf(x, y, mineral1, levels=[0.5, 1.01],
                    colors=["0.90"], alpha=0.85)
        ax.contour(x, y, mineral1, levels=[0.5], colors=["0.18"],
                   linewidths=1.25)
        ax.contour(x, y, psi0, levels=[0.0], colors=["#D55E00"],
                   linewidths=1.55, linestyles="--")
        ax.contour(x, y, psi1, levels=[0.0], colors=["#0072B2"],
                   linewidths=1.75)

        def wall_crossings(psi):
            j0 = int(np.flatnonzero(y > p.substrate_height)[0])
            row = np.asarray(psi[j0, :], dtype=float)
            crossings = []
            for i in np.flatnonzero(row[:-1]*row[1:] <= 0.0):
                if abs(row[i+1]-row[i]) < p.eps:
                    continue
                a = -row[i]/(row[i+1]-row[i])
                crossings.append((1.0-a)*x[i] + a*x[i+1])
            return crossings

        xcp0 = wall_crossings(first["phi_l"]-first["phi_g"])
        xcp1 = wall_crossings(last["phi_l"]-last["phi_g"])
        ax.plot(xcp0, [p.substrate_height]*len(xcp0), "o",
                color="#D55E00", ms=3.8, zorder=5)
        ax.plot(xcp1, [p.substrate_height]*len(xcp1), "o",
                color="#0072B2", ms=3.8, zorder=5)

        ax.legend(handles=[
            Line2D([0], [0], color="#D55E00", lw=1.55, ls="--",
                   marker="o", markersize=3.5,
                   label=rf"initial, $t={float(first['time']):.3g}$"),
            Line2D([0], [0], color="#0072B2", lw=1.65,
                   marker="o", markersize=3.5,
                   label=rf"final, $t={float(last['time']):.3g}$"),
            Line2D([0], [0], color="0.18", lw=1.25,
                   label=wall_label),
        ], loc="lower center", bbox_to_anchor=(0.5, 1.01),
           ncol=3, fontsize=7.4, frameon=False,
           handlelength=2.2, columnspacing=1.0)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_xlim(max(0.0, p.droplet_center_x-0.31),
                min(p.lx, p.droplet_center_x+0.31))
    ax.set_ylim(max(0.0, p.substrate_height-0.035),
                min(p.ly, p.substrate_height+0.325))
    ax.set_aspect("equal", adjustable="box")
    _panel_label(ax, "(b)")

    fig.savefig(figdir/f"{basename}.pdf")
    fig.savefig(figdir/f"{basename}.png", dpi=300)
    plt.close(fig)

    return t_settle


def write_run_summary(outdir: Path, test: str, p: Params, H: dict):
    """Write a small quantitative table for manuscript reporting."""
    t = H["time"]
    e0 = H["E_phase"][0] if abs(H["E_phase"][0]) > 0 else 1.0
    rows = [
        ("test", test),
        ("nx", p.nx),
        ("ny", p.ny),
        ("dt", p.dt),
        ("steps", p.steps),
        ("final_time", float(t[-1])),
        ("A_l_initial", float(H["liquid_area"][0])),
        ("A_l_final", float(H["liquid_area"][-1])),
        ("A_precip_initial", float(H["precipitated_mineral_area"][0])),
        ("A_precip_final", float(H["precipitated_mineral_area"][-1])),
        ("mean_chi_l_initial", float(H["mean_chi_c_liquid"][0])),
        ("mean_chi_l_final", float(H["mean_chi_c_liquid"][-1])),
        ("E_normalized_final", float(H["E_phase"][-1]/e0)),
        ("max_constraint_error", float(np.nanmax(H["max_phi_sum_error"]))),
        ("min_phi_over_run", float(np.nanmin(H["min_phi"]))),
    ]
    if "apparent_contact_angle_deg" in H:
        rows.append(("contact_angle_final_deg", float(H["apparent_contact_angle_deg"][-1])))
        t_settle = contact_angle_settling_time(
            H["time"], H["apparent_contact_angle_deg"],
            p.equilibrium_contact_angle_deg, p.contact_angle_tolerance_deg,
        )
        rows.extend([
            ("contact_angle_tolerance_deg", p.contact_angle_tolerance_deg),
            ("contact_angle_settling_time", float(t_settle)),
        ])
        if test == "sessile_contact_angle":
            rows.append((
                "contact_angle_theoretical_from_coeffs_deg",
                theoretical_young_angle_deg(p),
            ))
            rows.append((
                "contact_angle_mode",
                "rigid_wall" if p.rigid_wall_wetting else "diffuse_triple_junction",
            ))
    if "pore_opening_width" in H:
        rows.append(("pore_opening_final", float(H["pore_opening_width"][-1])))

    with open(outdir/"manuscript_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["quantity", "value"])
        writer.writerows(rows)


def _panel_label(ax, label):
    ax.text(0.015, 0.96, label, transform=ax.transAxes, va="top", ha="left",
            fontsize=10, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5))


def _plot_interfaces(ax, phi_l, phi_g, phi_m, precip, p: Params, title: str):
    extent = [0, p.lx, 0, p.ly]
    im = ax.imshow(precip, origin="lower", extent=extent, aspect="equal",
                   vmin=0.0, vmax=max(0.04, float(np.max(precip))),
                   interpolation="bilinear")
    x = np.linspace(0, p.lx, phi_l.shape[1])
    y = np.linspace(0, p.ly, phi_l.shape[0])
    # Contour color/style are configurable (--liquid-contour-color etc.) so
    # the N-panel snapshot figure can be tuned for print vs. screen use
    # without touching the code.
    ax.contour(x, y, phi_l, levels=[0.5], linewidths=p.contour_linewidth,
               colors=p.liquid_contour_color, linestyles=p.liquid_contour_style)
    ax.contour(x, y, phi_m, levels=[0.5], linewidths=p.contour_linewidth,
               colors=p.mineral_contour_color, linestyles=p.mineral_contour_style)
    ax.set_title(title)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_xlim(0, p.lx)
    ax.set_ylim(0, p.ly)
    return im


def _panel_labels(n):
    """'(a)', '(b)', ..., '(z)', then '(27)', '(28)', ... for n > 26."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    return [f"({letters[i]})" if i < 26 else f"({i+1})" for i in range(n)]


def make_snapshot_grid_figure(outdir: Path, figdir: Path, test: str, p: Params):
    """Configurable N-panel contour/snapshot figure.

    Replaces the previous hardcoded 4-panel row with a
    ``p.snapshot_rows``-by-``ceil(count/rows)`` grid of ``p.snapshot_count``
    evenly spaced snapshots (default 8 panels, 2 rows x 4 cols), using the
    contour styling in Params (--liquid-contour-color etc.). Returns the
    output path if a figure was written, else None.
    """
    count = max(1, int(p.snapshot_count))
    rows = max(1, int(p.snapshot_rows))
    snap_files = choose_snapshot_files_by_time(
        outdir/"snapshots", count=count,
        focus_start=p.snapshot_focus_start, focus_end=p.snapshot_focus_end,
        focus_fraction=p.snapshot_focus_fraction,
    )
    if not snap_files:
        return None

    n = len(snap_files)
    rows = min(rows, n)
    cols = int(np.ceil(n/rows))

    fig, axes = plt.subplots(
        rows, cols, figsize=(3.05*cols, 2.75*rows),
        constrained_layout=True, squeeze=False,
    )
    labels = _panel_labels(n)
    last_im = None
    for idx, sf in enumerate(snap_files):
        r, c = divmod(idx, cols)
        ax = axes[r][c]
        data = np.load(sf)
        time = float(data["time"])
        last_im = _plot_interfaces(
            ax, data["phi_l"], data["phi_g"], data["phi_m"], data["precip"], p,
            rf"$t={time:.2e}$"
        )
        _panel_label(ax, labels[idx])
        if c > 0:
            ax.set_ylabel("")
            ax.set_yticklabels([])
        if r < rows - 1:
            ax.set_xlabel("")
            ax.set_xticklabels([])

    # Blank out any unused trailing axes (e.g. 7 snapshots in a 2x4 grid).
    for idx in range(n, rows*cols):
        r, c = divmod(idx, cols)
        axes[r][c].axis("off")

    cbar = fig.colorbar(last_im, ax=axes, shrink=0.86, pad=0.02)
    cbar.set_label("new mineral")
    out = figdir/f"fig_interfaces_{test}"
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)
    return out


def make_manuscript_figures(outdir: Path, test: str, p: Params):
    """Create publication-ready figures matching the manuscript diagnostics.

    The figure set is designed for direct inclusion in the manuscript:
      1. a four-panel diagnostics figure,
      2. a contour-based snapshot figure,
      3. optional contact-angle and pore-clogging figures,
      4. a CSV summary of quantitative final values.
    """
    hist = load_history_csv(outdir/"diagnostics.csv")
    if not hist:
        return

    figdir = outdir/"manuscript_figures"
    figdir.mkdir(parents=True, exist_ok=True)
    H = _history_arrays(hist)
    t = H["time"]
    e0 = H["E_phase"][0] if abs(H["E_phase"][0]) > 0 else 1.0

    write_run_summary(figdir, test, p, H)

    # ------------------------------------------------------------------
    # fig_diagnostics_<test>: areas, mean salt fraction, mineral, energy.
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 5.45), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(t, H["liquid_area"], "-", marker="o", markersize=2.5, linewidth=1.35, label=r"$A_\ell$")
    ax.plot(t, H["gas_area"], "-", marker="s", markersize=2.5, linewidth=1.35, label=r"$A_g$")
    ax.plot(t, H["mineral_area"], "-", marker="^", markersize=2.5, linewidth=1.35, label=r"$A_m$")
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel("area")
    ax.set_title("Phase evolution")
    ax.grid(True, linewidth=0.35, alpha=0.35)
    ax.legend(frameon=False)
    _panel_label(ax, "(a)")

    ax = axes[0, 1]
    ax.plot(t, H["mean_chi_c_liquid"], "-", marker="o", markersize=2.5, linewidth=1.35,
            label=r"$\overline{\chi_\ell^c}$")
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel("liquid-phase average")
    ax.set_title("Average dissolved salt concentration")
    ax.grid(True, linewidth=0.35, alpha=0.35)
    ax.legend(frameon=False)
    _panel_label(ax, "(b)")

    ax = axes[1, 0]
    ax.plot(t, H["precipitated_mineral_area"], "-", marker="o", markersize=2.5,
            linewidth=1.35, label=r"$A_{\mathrm{precip}}$")
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"$A_{\mathrm{precip}}(t)$")
    ax.set_title("Precipitated mineral area")
    ax.grid(True, linewidth=0.35, alpha=0.35)
    if "pore" in test and np.nanmax(H["pore_opening_width"]) > 0:
        ax2 = ax.twinx()
        ax2.plot(t, H["pore_opening_width"], "--", linewidth=1.25, label="pore opening")
        ax2.set_ylabel("opening width")
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2, frameon=False, loc="best")
    else:
        ax.legend(frameon=False)
    _panel_label(ax, "(c)")

    ax = axes[1, 1]
    ax.plot(t, H["E_phase"]/e0, "-", marker="o", markersize=2.5, linewidth=1.35,
            label=r"$E_h(t)/E_h(0)$")
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"$E_h(t)/E_h(0)$")
    ax.set_title("Normalized discrete free energy")
    ax.grid(True, linewidth=0.35, alpha=0.35)
    ax2 = ax.twinx()
    ax2.semilogy(t, np.maximum(H["max_phi_sum_error"], 1.0e-16), "--", linewidth=1.15,
                 label=r"$\|\sum_i\varphi_i-1\|_\infty$")
    ax2.set_ylabel("constraint error")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, frameon=False, loc="best")
    _panel_label(ax, "(d)")

    fig.savefig(figdir/f"fig_diagnostics_{test}.pdf")
    fig.savefig(figdir/f"fig_diagnostics_{test}.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # fig_interfaces_<test>: contour snapshots.
    # ------------------------------------------------------------------
    make_snapshot_grid_figure(outdir, figdir, test, p)

    # ------------------------------------------------------------------
    # fig_contact_angle_<test> (contact-angle test only).
    # ------------------------------------------------------------------
    if "contact_angle" in test and not np.all(np.isnan(H["apparent_contact_angle_deg"])):
        make_contact_angle_relaxation_figure(
            outdir, test, p, H, f"fig_contact_angle_{test}"
        )

    # ------------------------------------------------------------------
    # fig_pore_opening_<test> (pore test only).
    # ------------------------------------------------------------------
    if "pore" in test and np.nanmax(H["pore_opening_width"]) > 0:
        fig, ax = plt.subplots(figsize=(5.0, 3.25), constrained_layout=True)
        ax.plot(t, H["pore_opening_width"], "-", marker="o", markersize=2.5,
                linewidth=1.35)
        ax.set_xlabel(r"time $t$")
        ax.set_ylabel("pore-opening width")
        ax.grid(True, linewidth=0.35, alpha=0.35)
        fig.savefig(figdir/f"fig_pore_opening_{test}.pdf")
        fig.savefig(figdir/f"fig_pore_opening_{test}.png", dpi=300)
        plt.close(fig)
    if "pore" in test and "pore_grain_substrate_gap" in H \
            and np.any(np.isfinite(H["pore_grain_substrate_gap"])):
        fig, ax = plt.subplots(figsize=(5.4, 3.3), constrained_layout=True)
        ax.plot(t, H["pore_grain_substrate_gap"], "-", linewidth=1.5,
                label="grain--substrate gap")
        ax.plot(t, H["pore_throat_width"], "--", linewidth=1.5,
                label="throat between the grains")
        gap = np.asarray(H["pore_grain_substrate_gap"], dtype=float)
        closed = np.where(gap <= 0.0)[0]
        if closed.size:
            ax.axvline(t[closed[0]], color="0.6", linewidth=0.8, linestyle=":")
            ax.annotate(rf"closed at $t\approx{t[closed[0]]:.2f}$", (t[closed[0]], 0.0),
                        xytext=(5, 12), textcoords="offset points", fontsize=8)
        ax.set_xlabel(r"time $t$")
        ax.set_ylabel(r"open width (contour $\varphi_3=0.5$)")
        ax.set_ylim(bottom=0.0)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(True, linewidth=0.35, alpha=0.35)
        fig.savefig(figdir/f"fig_pore_closure_{test}.pdf")
        fig.savefig(figdir/f"fig_pore_closure_{test}.png", dpi=300)
        plt.close(fig)

    # Keep compact single-purpose figures for optional use.
    plt.figure(figsize=(5.0, 3.25))
    plt.plot(t, H["liquid_area"], "-", marker="o", markersize=2.5, linewidth=1.35, label=r"$A_\ell$")
    plt.plot(t, H["precipitated_mineral_area"], "-", marker="s", markersize=2.5, linewidth=1.35,
             label=r"$A_{\mathrm{precip}}$")
    plt.xlabel(r"time $t$")
    plt.ylabel("area")
    plt.grid(True, linewidth=0.35, alpha=0.35)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(figdir/f"fig_area_{test}.pdf")
    plt.savefig(figdir/f"fig_area_{test}.png", dpi=300)
    plt.close()

    plt.figure(figsize=(5.0, 3.25))
    plt.plot(t, H["mean_chi_c_liquid"], "-", marker="o", markersize=2.5,
             linewidth=1.35, label=r"$\overline{\chi_\ell^c}$")
    plt.xlabel(r"time $t$")
    plt.ylabel("liquid-phase average")
    plt.grid(True, linewidth=0.35, alpha=0.35)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(figdir/f"fig_species_{test}.pdf")
    plt.savefig(figdir/f"fig_species_{test}.png", dpi=300)
    plt.close()


# ---------------------------------------------------------------------
# Additional verification figures for final manuscript strengthening
# ---------------------------------------------------------------------

def make_energy_dissipation_figure(outdir: Path, test: str):
    """Create a manuscript-level energy+dissipation-rate figure.

    This post-processing figure uses the already written diagnostics.csv and
    therefore does not change any of the existing manuscript figures.
    """
    hist_file = outdir/"diagnostics.csv"
    if not hist_file.exists():
        return
    hist = load_history_csv(hist_file)
    if len(hist) < 3:
        return
    figdir = outdir/"manuscript_figures"
    figdir.mkdir(parents=True, exist_ok=True)
    H = _history_arrays(hist)
    t = H["time"]
    E = H["E_phase"]
    E0 = E[0] if abs(E[0]) > 0 else 1.0
    En = E/E0
    dEdt = np.gradient(E, t)
    # Signed net rate of decrease: with active reactions the energy may rise
    # (see the energy-budget figure), and clipping at zero would hide it.
    D = -dEdt/E0

    # With a vapour reservoir (or the salt projection) E_h itself need not
    # decrease; the quantity of the energy-law theorem is E_h - W_con - W_bdry with the
    # accumulated constraint and boundary work.
    G = None
    if "budget_Wr_cum" in H:
        G = E - H["budget_Wr_cum"] - (H["budget_W_bdry_cum"] if "budget_W_bdry_cum" in H else 0.0)
        if np.nanmax(np.abs(G - E)) <= 1e-14*max(abs(E0), 1.0):
            G = None                      # closed system, no constraint work: G == E_h

    fig, ax1 = plt.subplots(figsize=(5.4, 3.35), constrained_layout=True)
    ax1.plot(t, En, "-", marker="o", markersize=2.5, linewidth=1.35,
             label=r"$E_h(t)/E_h(0)$")
    if G is not None:
        ax1.plot(t, G/E0, "-.", linewidth=1.3, color="0.35",
                 label=r"$(E_h-W_{\mathrm{con}}-W_{\mathrm{bdry}})/E_h(0)$")
    ax1.set_xlabel(r"time $t$")
    ax1.set_ylabel(r"normalized free energy")
    ax1.grid(True, linewidth=0.35, alpha=0.35)

    ax2 = ax1.twinx()
    ax2.plot(t, D, "--", color="tab:orange", marker="s", markersize=2.2, linewidth=1.20,
             label=r"$-\mathrm{d}(E_h/E_h(0))/\mathrm{d}t$")
    ax2.set_ylabel(r"net rate of energy decrease")
    ax2.axhline(0.0, color="0.6", linewidth=0.6)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="best")
    fig.savefig(figdir/f"fig_energy_dissipation_rate_{test}.pdf")
    fig.savefig(figdir/f"fig_energy_dissipation_rate_{test}.png", dpi=300)
    plt.close(fig)

    with open(figdir/f"energy_dissipation_rate_{test}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "E_normalized", "net_decrease_rate_normalized",
                    "E_minus_Wcon_minus_Wbdry_normalized"])
        Gn = G/E0 if G is not None else En
        for ti, ei, di, gi in zip(t, En, D, Gn):
            w.writerow([float(ti), float(ei), float(di), float(gi)])

    make_energy_budget_figure(outdir, test)


def make_energy_budget_figure(outdir: Path, test: str):
    """Discrete energy budget  E_h - E_h(0) = -int D + int W_r + int W_dep + residual.

    Panel (a): cumulative terms, normalised by E_h(0).
    Panel (b): interval-averaged rates D, W_r, W_dep and -dE_h/dt.
    Written only when the run recorded the budget columns.
    """
    hist_file = outdir/"diagnostics.csv"
    if not hist_file.exists():
        return
    hist = load_history_csv(hist_file)
    if len(hist) < 3 or "budget_D_cum" not in hist[0]:
        return
    H = _history_arrays(hist)
    t = H["time"]
    E = H["E_phase"]
    E0 = E[0] if abs(E[0]) > 0 else 1.0
    figdir = outdir/"manuscript_figures"
    figdir.mkdir(parents=True, exist_ok=True)

    if "budget_D_cap_cum" in hist[0]:
        _make_tc_energy_budget_figure(H, figdir, test)
        return

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 3.5), constrained_layout=True)
    a1.plot(t, (E - E0)/E0, "k-", linewidth=1.6, label=r"$E_h(t)-E_h(0)$")
    a1.plot(t, -H["budget_D_cum"]/E0, "--", label=r"$-\int_0^t\mathcal{D}_h$")
    a1.plot(t, H["budget_Wr_cum"]/E0, "-.", label=r"$\int_0^t\mathcal{W}_{r,h}$")
    if np.nanmax(np.abs(H["budget_Wdep_cum"])) > 0:
        a1.plot(t, H["budget_Wdep_cum"]/E0, ":", linewidth=1.6,
                label=r"$\int_0^t\mathcal{W}_{\mathrm{dep},h}$ (dry-out deposit)")
    a1.plot(t, H["budget_residual_cum"]/E0, color="0.55", linewidth=1.0,
            label="residual")
    a1.axhline(0.0, color="0.7", linewidth=0.6)
    a1.set_xlabel(r"time $t$")
    a1.set_ylabel(r"energy $/\,E_h(0)$")
    a1.set_title("(a) cumulative budget", fontsize=10)
    a1.legend(frameon=False, fontsize=8)
    a1.grid(True, linewidth=0.35, alpha=0.35)

    a2.plot(t, H["budget_D_rate"]/E0, "--", label=r"$\mathcal{D}_h$")
    a2.plot(t, H["budget_Wr_rate"]/E0, "-.", label=r"$\mathcal{W}_{r,h}$")
    if np.nanmax(np.abs(H["budget_Wdep_cum"])) > 0:
        a2.plot(t, H["budget_Wdep_rate"]/E0, ":", linewidth=1.6,
                label=r"$\mathcal{W}_{\mathrm{dep},h}$")
    a2.plot(t, -H["budget_dEdt_rate"]/E0, "k-", linewidth=1.2,
            label=r"$-\mathrm{d}E_h/\mathrm{d}t$")
    a2.axhline(0.0, color="0.7", linewidth=0.6)
    a2.set_xlabel(r"time $t$")
    a2.set_ylabel(r"rate $/\,E_h(0)$")
    a2.set_title("(b) interval-averaged rates", fontsize=10)
    a2.legend(frameon=False, fontsize=8)
    a2.grid(True, linewidth=0.35, alpha=0.35)
    fig.savefig(figdir/f"fig_energy_budget_{test}.pdf")
    fig.savefig(figdir/f"fig_energy_budget_{test}.png", dpi=300)
    plt.close(fig)

    cols = ["time", "E_phase", "budget_D_cum", "budget_Wr_cum", "budget_Wdep_cum",
            "budget_residual_cum", "budget_residual_rel", "budget_D_rate",
            "budget_Wr_rate", "budget_Wdep_rate", "budget_dEdt_rate"]
    with open(figdir/f"energy_budget_{test}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(len(t)):
            w.writerow([float(H[c][i]) for c in cols])


def _make_tc_energy_budget_figure(H, figdir: Path, test: str):
    """Energy law of the TC formulation (energy-law theorem of the paper):
        E_h(t) - E_h(0) = -int D + W_con + W_bdry + residual,
        D = D_cap + D_rx + D_diff.
    Panel (a): cumulative terms. Panel (b): interval-averaged rates on a log
    axis -- the dissipation split, the reservoir power dW_bdry/dt (open system)
    and the measured rate -dE_h/dt + dW_con/dt + dW_bdry/dt, which should lie on
    D_h."""
    t = H["time"]
    E = H["E_phase"]
    E0 = E[0] if abs(E[0]) > 0 else 1.0
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 3.5), constrained_layout=True)
    a1.plot(t, (E - E0)/E0, "k-", linewidth=1.6, label=r"$E_h(t)-E_h(0)$")
    a1.plot(t, -H["budget_D_cum"]/E0, "--", label=r"$-\int_0^t\mathcal{D}_h$")
    if np.nanmax(np.abs(H["budget_Wr_cum"])) > 0:
        a1.plot(t, H["budget_Wr_cum"]/E0, "-.", label=r"$W_{\mathrm{con}}$ (constraint)")
    has_bdry = "budget_W_bdry_cum" in H and np.nanmax(np.abs(H["budget_W_bdry_cum"])) > 0
    if has_bdry:
        # open system (vapour reservoir): show the boundary work and the closed balance
        a1.plot(t, H["budget_W_bdry_cum"]/E0, ":", linewidth=1.6, label=r"$W_{\mathrm{bdry}}$ (reservoir)")
        Wc = H["budget_Wr_cum"] if "budget_Wr_cum" in H else 0.0
        a1.plot(t, (-H["budget_D_cum"] + Wc + H["budget_W_bdry_cum"])/E0, "o", markersize=2.2,
                markevery=max(1, len(t)//25), color="tab:red",
                label=r"$-\int_0^t\mathcal{D}_h+W_{\mathrm{con}}+W_{\mathrm{bdry}}$")
    a1.plot(t, H["budget_residual_cum"]/E0, color="0.55", linewidth=1.0, label="residual")
    a1.axhline(0.0, color="0.7", linewidth=0.6)
    a1.set_xlabel(r"time $t$")
    a1.set_ylabel(r"energy $/\,E_h(0)$")
    a1.set_title("(a) cumulative energy law", fontsize=10)
    a1.legend(frameon=False, fontsize=8)
    a1.grid(True, linewidth=0.35, alpha=0.35)

    def rate(key):
        c = H[key]
        r = np.full_like(c, np.nan)
        r[1:] = np.diff(c)/np.maximum(np.diff(t), 1e-300)
        return r
    # Panel (b): every curve is a positive rate, so a plain log axis is used.
    # The measured rate is the right-hand side of the balance,
    #   -dE_h/dt + dW_con/dt + dW_bdry/dt,
    # which equals D_h (it reduces to -dE_h/dt in a closed system). In an open
    # system -dE_h/dt alone may change sign, because the reservoir supplies
    # energy at a rate comparable to the dissipation.
    zero = np.zeros_like(t)
    Wc_cum = H["budget_Wr_cum"] if "budget_Wr_cum" in H else zero
    Wb_cum = H["budget_W_bdry_cum"] if has_bdry else zero
    measured = np.full_like(t, np.nan)
    measured[1:] = (-np.diff(E) + np.diff(Wc_cum) + np.diff(Wb_cum))/np.maximum(np.diff(t), 1e-300)

    def positive(r):
        r = np.asarray(r, dtype=float).copy()
        r[~(r > 0)] = np.nan          # log axis: drop zeros (e.g. the t = 0 sample)
        return r
    _plot_rate = a2.plot

    def plot_rate(x, y, *args, **kw):  # skip channels that are zero throughout
        if np.any(np.isfinite(y)):
            _plot_rate(x, y, *args, **kw)
    plot_rate(t, positive(H["budget_D_rate"]/E0), "k--", linewidth=1.3, label=r"$\mathcal{D}_h$ (total)")
    plot_rate(t, positive(rate("budget_D_cap_cum")/E0), "-", label=r"$\mathcal{D}_{\mathrm{cap}}$")
    plot_rate(t, positive(rate("budget_D_rx_cum")/E0), "-.", label=r"$\mathcal{D}_{\mathrm{rx}}$")
    plot_rate(t, positive(rate("budget_D_diff_cum")/E0), ":", color="tab:purple", linewidth=1.6,
            label=r"$\mathcal{D}_{\mathrm{diff}}$")
    if has_bdry:
        plot_rate(t, positive(rate("budget_W_bdry_cum")/E0), ":", color="tab:green", linewidth=1.6,
                label=r"$\dot W_{\mathrm{bdry}}$ (reservoir)")
        meas_label = (r"$-\mathrm{d}E_h/\mathrm{d}t+\dot W_{\mathrm{con}}+\dot W_{\mathrm{bdry}}$")
    else:
        meas_label = (r"$-\mathrm{d}E_h/\mathrm{d}t+\dot W_{\mathrm{con}}$"
                      if np.nanmax(np.abs(Wc_cum)) > 0 else r"$-\mathrm{d}E_h/\mathrm{d}t$")
    plot_rate(t, positive(measured/E0), "o", color="tab:red", markersize=2.4,
            markevery=max(1, len(t)//25), label=meas_label + " (measured)")
    n_neg = int(np.count_nonzero(measured[1:] <= 0))
    if n_neg:
        print(f"[energy figure] {n_neg} interval(s) with non-positive measured rate omitted from the log axis")
    a2.set_xlabel(r"time $t$")
    a2.set_ylabel(r"rate $/\,E_h(0)$")
    a2.set_yscale("log")
    from matplotlib.ticker import MaxNLocator
    for _a in (a1, a2):
        _a.xaxis.set_major_locator(MaxNLocator(6))
    a2.set_title("(b) rates of the energy balance", fontsize=10)
    a2.legend(frameon=False, fontsize=8)
    a2.grid(True, linewidth=0.35, alpha=0.35)
    fig.savefig(figdir/f"fig_energy_budget_{test}.pdf")
    fig.savefig(figdir/f"fig_energy_budget_{test}.png", dpi=300)
    plt.close(fig)

    cols = ["time", "E_phase", "E_GL", "E_ch", "budget_D_cum", "budget_D_cap_cum",
            "budget_D_rx_cum", "budget_D_diff_cum", "budget_Wr_cum", "budget_W_bdry_cum",
            "budget_residual_cum",
            "budget_residual_rel", "budget_D_rate", "budget_dEdt_rate"]
    cols = [c for c in cols if c in H]
    with open(figdir/f"energy_budget_{test}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(len(t)):
            w.writerow([float(H[c][i]) for c in cols])


def make_young_neumann_angle_figure(outdir: Path, test: str, p: Params):
    """Create an optional quantitative Young--Neumann/contact-angle figure.

    In the present reduced sessile benchmark the prescribed equilibrium angle is
    the practical Young--Neumann target used for numerical verification.
    """
    hist_file = outdir/"diagnostics.csv"
    if not hist_file.exists():
        return
    hist = load_history_csv(hist_file)
    if len(hist) < 2:
        return
    H = _history_arrays(hist)
    theta = H.get("apparent_contact_angle_deg")
    if theta is None or np.all(np.isnan(theta)):
        return
    figdir = outdir/"manuscript_figures"
    figdir.mkdir(parents=True, exist_ok=True)
    t = H["time"]
    valid = np.isfinite(theta)
    if np.count_nonzero(valid) < 2:
        return
    theta_target = p.equilibrium_contact_angle_deg

    t_settle = make_contact_angle_relaxation_figure(
        outdir, test, p, H, f"fig_young_neumann_angle_{test}"
    )

    err_final = abs(float(theta[valid][-1]) - theta_target)
    with open(figdir/f"young_neumann_angle_summary_{test}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "value"])
        w.writerow(["theta_initial_geometry_deg", p.initial_contact_angle_deg])
        w.writerow(["theta_target_deg", theta_target])
        w.writerow(["theta_measured_initial_deg", float(theta[valid][0])])
        w.writerow(["theta_final_deg", float(theta[valid][-1])])
        w.writerow(["absolute_error_final_deg", err_final])
        w.writerow(["tolerance_deg", p.contact_angle_tolerance_deg])
        w.writerow(["settling_time_within_tolerance", float(t_settle)])
        w.writerow(["simulation_final_time", float(t[valid][-1])])
        if test == "sessile_contact_angle":
            mode = "rigid_wall" if p.rigid_wall_wetting else "diffuse_triple_junction"
            w.writerow(["mode", mode])
            w.writerow(["theta_theoretical_from_coeffs_deg", theoretical_young_angle_deg(p)])


def make_interface_velocity_figure(outdir: Path, test: str):
    """Optional interface-velocity verification figure.

    The measured velocity is obtained from the centreline liquid--gas contour
    motion.  The predicted curve is the reduced-model analogue of the
    asymptotic driving term, computed from the local curvature and evaporation
    law already stored in diagnostics.csv.  Because the simplified numerical
    model uses nondimensional/algorithmic coefficients, the predicted driving
    term is shown after one least-squares scalar calibration. The CSV file also
    stores the raw unscaled quantity and the correlation coefficient.
    """
    hist_file = outdir/"diagnostics.csv"
    if not hist_file.exists():
        return
    hist = load_history_csv(hist_file)
    if len(hist) < 4:
        return
    H = _history_arrays(hist)
    if ("lg_velocity_tc_prediction_center" in H
            and np.count_nonzero(np.isfinite(H["lg_velocity_tc_prediction_center"])) >= 4):
        _make_tc_interface_velocity_figure(outdir, test, H)
        return
    required = ["lg_interface_height_center", "lg_velocity_rhs_proxy_center"]
    if any(k not in H for k in required):
        return
    t = H["time"]
    h = H["lg_interface_height_center"]
    rhs = H["lg_velocity_rhs_proxy_center"]
    valid = np.isfinite(h) & np.isfinite(rhs)
    if np.count_nonzero(valid) < 4:
        return
    tv = t[valid]
    hv = h[valid]
    rv = rhs[valid]
    V = np.gradient(hv, tv)

    # Remove possible constant offsets and fit a single scale factor.
    rv0 = rv - np.nanmean(rv)
    V0 = V - np.nanmean(V)
    scale = float(np.dot(V0, rv0)/(np.dot(rv0, rv0) + 1.0e-14))
    V_pred = scale*rv0 + np.nanmean(V)
    corr = float(np.corrcoef(V, V_pred)[0, 1]) if np.std(V) > 0 and np.std(V_pred) > 0 else np.nan
    rmse = float(np.sqrt(np.nanmean((V - V_pred)**2)))

    figdir = outdir/"manuscript_figures"
    figdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.4, 3.25), constrained_layout=True)
    ax.plot(tv, V, "-", marker="o", markersize=2.5, linewidth=1.35,
            label=r"measured $V_n$")
    ax.plot(tv, V_pred, "--", marker="s", markersize=2.2, linewidth=1.20,
            label=r"asymptotic-law prediction")
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"normal interface velocity")
    ax.grid(True, linewidth=0.35, alpha=0.35)
    ax.legend(frameon=False, loc="best")
    fig.savefig(figdir/f"fig_interface_velocity_verification_{test}.pdf")
    fig.savefig(figdir/f"fig_interface_velocity_verification_{test}.png", dpi=300)
    plt.close(fig)

    with open(figdir/f"interface_velocity_verification_{test}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "height", "V_measured", "rhs_proxy_raw", "V_predicted_scaled"])
        for ti, hi, vi, ri, vp in zip(tv, hv, V, rv, V_pred):
            w.writerow([float(ti), float(hi), float(vi), float(ri), float(vp)])
    with open(figdir/f"interface_velocity_summary_{test}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "value"])
        w.writerow(["least_squares_scale", scale])
        w.writerow(["correlation", corr])
        w.writerow(["rmse", rmse])


def _make_tc_interface_velocity_figure(outdir: Path, test: str, H):
    """Measured centreline l-g velocity vs the parameter-free TC prediction
    (sharp-interface velocity law). No fitted scale: the comparison tests the sharp-interface
    law directly. Deviations are expected at O(lambda/R), from third-phase
    contamination and while the interface is near the substrate."""
    t = H["time"]; h = H["lg_interface_height_center"]; Vp = H["lg_velocity_tc_prediction_center"]
    valid = np.isfinite(h) & np.isfinite(Vp)
    if np.count_nonzero(valid) < 4:
        return
    tv, hv, Vpv = t[valid], h[valid], Vp[valid]
    V = np.gradient(hv, tv)
    # drop the first sample: the initial profile is not yet equilibrated and
    # the velocity there is a one-sided difference
    tv, hv, Vpv, V = tv[1:], hv[1:], Vpv[1:], V[1:]
    valid = np.where(valid)[0][1:]
    rel = float(np.sqrt(np.mean((V - Vpv)**2))/max(np.sqrt(np.mean(Vpv**2)), 1e-300))
    # deviation relative to the capillary term: meaningful also when curvature
    # and affinity nearly cancel and V itself is small
    cap = H.get("lg_velocity_tc_capillary_part")
    rel_cap = float("nan")
    if cap is not None:
        capv = np.asarray(cap)[valid]
        if np.any(np.isfinite(capv)):
            rel_cap = float(np.sqrt(np.mean((V - Vpv)**2))/max(np.sqrt(np.nanmean(capv**2)), 1e-300))
    corr = float(np.corrcoef(V, Vpv)[0, 1]) if np.std(V) > 0 and np.std(Vpv) > 0 else float("nan")
    figdir = outdir/"manuscript_figures"
    figdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.4, 3.25), constrained_layout=True)
    ax.plot(tv, V, "-", marker="o", markersize=2.5, linewidth=1.35, label=r"measured $V_n$")
    ax.plot(tv, Vpv, "--", marker="s", markersize=2.2, linewidth=1.20,
            label=r"$-\mathcal{E}(\beta)[M\mathcal{H}+3M\mathcal{A}_e/k]/\bar\rho$")
    ax.axhline(0.0, color="0.7", linewidth=0.6)
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"normal interface velocity")
    ax.set_title(f"no fitted parameters; RMS deviation {rel:.2f} of $|V_{{\\rm pred}}|$,\n"
                 f"{rel_cap:.2f} of the capillary term", fontsize=8)
    ax.grid(True, linewidth=0.35, alpha=0.35)
    ax.legend(frameon=False, loc="best")
    fig.savefig(figdir/f"fig_interface_velocity_verification_{test}.pdf")
    fig.savefig(figdir/f"fig_interface_velocity_verification_{test}.png", dpi=300)
    plt.close(fig)
    with open(figdir/f"interface_velocity_verification_{test}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "height", "V_measured", "V_predicted_TC"])
        for row in zip(tv, hv, V, Vpv):
            w.writerow([float(x) for x in row])
    with open(figdir/f"interface_velocity_summary_{test}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "value"])
        w.writerow(["relative_rms_deviation", rel])
        w.writerow(["rms_deviation_relative_to_capillary_term", rel_cap])
        w.writerow(["correlation", corr])


def _linear_crossing_position(x, y, level):
    """Return x-position where a monotone profile y crosses the given level."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    vals = y - level
    inds = np.where(vals[:-1]*vals[1:] <= 0.0)[0]
    if inds.size == 0:
        return np.nan
    # for a decreasing profile, choose the central crossing if several occur
    k = int(inds[len(inds)//2])
    y0, y1 = y[k], y[k+1]
    if abs(y1-y0) < 1.0e-14:
        return float(0.5*(x[k]+x[k+1]))
    return float(x[k] + (level-y0)*(x[k+1]-x[k])/(y1-y0))


def _profile_collapse_snapshot(rd: Path, min_liquid_fraction: float = 0.5):
    """Pick the latest saved snapshot of a run whose liquid area is still at
    least min_liquid_fraction of its initial value (so that the droplet apex,
    where the profile is sampled, still exists). Returns (npz, time, step) or
    (None, nan, -1)."""
    hist_file = Path(rd)/"diagnostics.csv"
    if not hist_file.exists():
        return None, float("nan"), -1
    H = _history_arrays(load_history_csv(hist_file))
    A = H["liquid_area"]
    ok = np.where(A >= min_liquid_fraction*A[0])[0]
    ok = ok[ok > 0] if np.any(ok > 0) else ok   # skip t = 0 (initial data) when possible
    for i in ok[::-1]:
        step = int(H["step"][i])
        f = Path(rd)/"snapshots"/f"snapshot_{step:06d}.npz"
        if f.exists():
            return np.load(f), float(H["time"][i]), step
    return None, float("nan"), -1


def _centreline_lg_profile(snap, p: Params, eps_if: float):
    """Liquid-gas profile of a COMPUTED solution along the droplet centreline,
    sampled across the upper crossing of phi_l - phi_g = 0 (droplet apex).
    Returns y, phi_l, phi_g, phi_m restricted to |y - y_G| <= 6*eps_if, and y_G."""
    X, Y, _, _ = make_grid(p)
    i0 = int(np.argmin(np.abs(X[0, :] - p.droplet_center_x)))
    y = Y[:, i0]
    pl, pg, pm = snap["phi_l"][:, i0], snap["phi_g"][:, i0], snap["phi_m"][:, i0]
    mask = y > p.substrate_height + 2.0*eps_if
    y, pl, pg, pm = y[mask], pl[mask], pg[mask], pm[mask]
    F = pl - pg
    cr = np.where(F[:-1]*F[1:] <= 0.0)[0]
    if cr.size == 0:
        return None
    k = int(cr[-1])
    f0, f1 = F[k], F[k+1]
    yG = float(y[k] - f0*(y[k+1]-y[k])/(f1-f0)) if abs(f1-f0) > 1e-14 else float(0.5*(y[k]+y[k+1]))
    near = np.abs(y - yG) <= 6.0*eps_if
    return y[near], pl[near], pg[near], pm[near], yG


def make_interface_profile_collapse_figure(base_outdir: Path, p: Params, eps_values=None,
                                           run_dirs=None, test: str = "sessile_precipitation",
                                           min_liquid_fraction: float = 0.5):
    """Profile-collapse figure built from COMPUTED phase fields.

    For every run (one per interface thickness lambda), the phase fields of a
    saved snapshot are sampled along the droplet centreline across the
    liquid-gas interface at the apex, shifted to the crossing y_G of
    phi_l - phi_g = 0, and plotted against xi = (y - y_G)/lambda. The
    reference is the pairwise equilibrium profile of Lemma (monotone profile),

        phi_l = 1/(1 + exp(k xi)),   k = sqrt(delta_lg) = sqrt(c_l + c_g),

    whose 10-90 width is w = 2 ln(9) lambda / k. The snapshot is the latest
    one with A_l >= min_liquid_fraction * A_l(0), so the profile is taken
    from the evolving (evaporating/precipitating) solution, not from the
    initial data.

    run_dirs: list of (lambda, run_directory). If None, the run directories of
    an interface-thickness study are looked up under
    base_outdir/interface_thickness_study/eps_<lambda>/<test>.
    (The previous version of this function evaluated the analytic initial
    profile H(x, lambda) and compared it with k = 1; it verified nothing.)
    """
    base_outdir = Path(base_outdir)
    if run_dirs is None:
        if eps_values is None:
            eps_values = [0.014, 0.018, 0.024]
        root = base_outdir/"interface_thickness_study"
        run_dirs = [(float(e), root/f"eps_{float(e):.5f}".replace(".", "p")/test) for e in eps_values]

    figdir = base_outdir/"manuscript_figures"
    figdir.mkdir(parents=True, exist_ok=True)

    k = float(np.sqrt(p.c_l + p.c_g))
    w_factor = 2.0*np.log(9.0)/k          # 10-90 width / lambda of 1/(1+exp(k xi))
    xi_common = np.linspace(-6.0, 6.0, 900)
    phi_l_asym = 1.0/(1.0 + np.exp(k*xi_common))

    rows = []
    for eps_if, rd in run_dirs:
        snap, t_s, step = _profile_collapse_snapshot(rd, min_liquid_fraction)
        if snap is None:
            print(f"[profile-collapse] no usable snapshot in {rd}; skipped")
            continue
        p_i = replace(p)
        pf = Path(rd)/"parameters.txt"          # written by write_parameters()
        if pf.exists():
            saved = {}
            for line in pf.read_text().splitlines():
                if " = " in line:
                    key, val = line.split(" = ", 1)
                    saved[key.strip()] = val.strip()
            for key in ("nx", "ny", "lx", "ly", "substrate_height", "droplet_center_x"):
                if key in saved:
                    try:
                        setattr(p_i, key, type(getattr(p_i, key))(float(saved[key])))
                    except ValueError:
                        pass
        prof = _centreline_lg_profile(snap, p_i, eps_if)
        if prof is None:
            print(f"[profile-collapse] no liquid-gas crossing in {rd}; skipped")
            continue
        y, pl, pg, pm, yG = prof
        xi = (y - yG)/eps_if
        inside = (xi_common >= xi.min()) & (xi_common <= xi.max())
        l_c = np.where(inside, np.interp(xi_common, xi, pl), np.nan)
        g_c = np.where(inside, np.interp(xi_common, xi, pg), np.nan)
        m_c = np.where(inside, np.interp(xi_common, xi, pm), np.nan)
        err = np.abs(l_c - phi_l_asym)
        x90 = _linear_crossing_position(y, pl, 0.90)
        x10 = _linear_crossing_position(y, pl, 0.10)
        width = abs(x10 - x90) if np.isfinite(x10) and np.isfinite(x90) else np.nan
        rows.append(dict(lam=float(eps_if), time=t_s, step=step, xi=xi, pl=pl, pg=pg, pm=pm,
                         l_c=l_c, g_c=g_c, m_c=m_c, width=width,
                         max_err=float(np.nanmax(err)), rms_err=float(np.sqrt(np.nanmean(err**2))),
                         max_phi_m=float(np.max(pm)), dy=float(np.min(np.diff(y)))))

    if not rows:
        print("[profile-collapse] no runs available; figure not written. Run "
              "--interface-thickness-study first (or pass run directories).")
        return None

    lam_vals = np.array([r["lam"] for r in rows])
    width_vals = np.array([r["width"] for r in rows])
    good = np.isfinite(width_vals)
    slope = (float(np.dot(lam_vals[good], width_vals[good])/np.dot(lam_vals[good], lam_vals[good]))
             if np.any(good) else float("nan"))

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.65, 3.25), constrained_layout=True,
                                   gridspec_kw={"width_ratios": [1.55, 1.0]})
    colors = {"l": "tab:blue", "g": "tab:red", "m": "tab:green"}
    markers = ["o", "s", "^", "D"]
    for j, r in enumerate(rows):
        mk = markers[j % len(markers)]
        ax0.plot(r["xi"], r["pl"], mk, color=colors["l"], markersize=3.0, alpha=0.85, linestyle="none")
        ax0.plot(r["xi"], r["pg"], mk, color=colors["g"], markersize=3.0, alpha=0.85, linestyle="none")
        ax0.plot(r["xi"], r["pm"], mk, color=colors["m"], markersize=2.4, alpha=0.85, linestyle="none")
    ax0.plot(xi_common, phi_l_asym, "k--", linewidth=1.3)
    ax0.plot(xi_common, 1.0 - phi_l_asym, "k--", linewidth=1.3)
    ax0.set_xlim(-6, 6)
    ax0.set_ylim(-0.035, 1.035)
    ax0.set_xlabel(r"$\xi=(y-y_\Gamma)/\lambda$")
    ax0.set_ylabel(r"phase fields $\varphi_i$")
    ax0.set_title("Computed profiles at the droplet apex")
    _panel_label(ax0, "(a)")
    handles = [Line2D([0], [0], color=colors["l"], lw=2.0, label=r"$\varphi_1$"),
               Line2D([0], [0], color=colors["g"], lw=2.0, label=r"$\varphi_2$"),
               Line2D([0], [0], color=colors["m"], lw=2.0, label=r"$\varphi_3$"),
               Line2D([0], [0], color="k", lw=1.3, linestyle="--",
                      label=rf"$1/(1+e^{{k\xi}})$, $k={k:.3f}$")]
    handles += [Line2D([0], [0], color="0.3", marker=markers[j % len(markers)], linestyle="none",
                       label=rf"$\lambda={r['lam']:.3f}$, $t={r['time']:.3g}$") for j, r in enumerate(rows)]
    ax0.legend(handles=handles, loc="center right", frameon=True, framealpha=0.92, fontsize=7.2)

    lam_line = np.linspace(0.0, 1.10*np.max(lam_vals), 200)
    ax1.plot(lam_vals, width_vals, "o", markersize=4.2, label="measured 10–90 width")
    if np.isfinite(slope):
        ax1.plot(lam_line, slope*lam_line, "k--", linewidth=1.2, label=rf"fit: $w={slope:.2f}\lambda$")
    ax1.plot(lam_line, w_factor*lam_line, color="0.45", linestyle=":", linewidth=1.3,
             label=rf"theory: $w=2\ln 9\,\lambda/k={w_factor:.2f}\lambda$")
    ax1.set_xlabel(r"interface thickness $\lambda$")
    ax1.set_ylabel(r"interface width $w_{10-90}$")
    ax1.set_title("Interface-width scaling")
    ax1.set_xlim(left=0.0)
    ax1.set_ylim(bottom=0.0)
    ax1.legend(frameon=True, framealpha=0.92, loc="lower right", fontsize=7.4)
    _panel_label(ax1, "(b)")
    fig.savefig(figdir/"fig_diffuse_interface_profile_collapse.pdf")
    fig.savefig(figdir/"fig_diffuse_interface_profile_collapse.png", dpi=300)
    plt.close(fig)

    with open(figdir/"diffuse_interface_profile_collapse_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lambda", "snapshot_time", "snapshot_step", "grid_dy", "lambda_over_dy",
                    "measured_10_90_width", "width_over_lambda", "fitted_width_over_lambda",
                    "theoretical_width_over_lambda", "max_abs_error_phi_l", "rms_error_phi_l",
                    "max_phi_m_in_layer"])
        for r in rows:
            w.writerow([r["lam"], r["time"], r["step"], r["dy"], r["lam"]/r["dy"], r["width"],
                        r["width"]/r["lam"] if np.isfinite(r["width"]) else np.nan, slope, w_factor,
                        r["max_err"], r["rms_err"], r["max_phi_m"]])

    caption = (
        "Computed liquid--gas profiles at the droplet apex. (a) Phase fields of the simulated solution, "
        r"sampled along the centreline and plotted against $\xi=(y-y_\Gamma)/\lambda$, where $y_\Gamma$ is "
        r"the crossing of $\varphi_1-\varphi_2=0$; each run uses its latest snapshot with "
        rf"$A_\ell\ge{min_liquid_fraction:g}A_\ell(0)$. Dashed: equilibrium profile "
        rf"$1/(1+e^{{k\xi}})$, $k=\sqrt{{\delta_{{\ell g}}}}={k:.3f}$. "
        r"(b) Measured 10--90 width versus $\lambda$ and the equilibrium value "
        rf"$w=2\ln9\,\lambda/k={w_factor:.2f}\lambda$.\n"
    )
    (figdir/"diffuse_interface_profile_collapse_caption.txt").write_text(caption)
    print(f"Wrote profile-collapse figure (computed profiles) to {figdir.resolve()}")
    return figdir/"fig_diffuse_interface_profile_collapse.pdf"

def make_additional_verification_figures(outdir: Path, test: str, p: Params):
    """Generate only new verification figures; existing figures are untouched."""
    make_energy_dissipation_figure(outdir, test)
    make_interface_velocity_figure(outdir, test)
    if "contact_angle" in test:
        make_young_neumann_angle_figure(outdir, test, p)
    else:
        # single-lambda check of the computed apex profile against the
        # equilibrium profile (the multi-lambda version is produced by
        # --interface-thickness-study)
        make_interface_profile_collapse_figure(outdir, p, run_dirs=[(p.eps_if, outdir)], test=test)


def _observed_order(h_values, f_values):
    """Estimate the observed order of convergence p from >=3 (h, f) samples,
    assuming f(h) ~ f_exact + C*h**p near h=0 (standard Richardson-extrapolation
    triplet formula):

        p = ln( |f(h1)-f(h2)| / |f(h2)-f(h3)| ) / ln(h1/h2)

    applied to every consecutive triplet (coarsest to finest), only when the
    two refinement ratios h1/h2 and h2/h3 agree to within 15% (arbitrary
    --grid-scales/--dt-values lists are not guaranteed to be a clean geometric
    sequence, and the formula is only meaningful when they roughly are).
    Returns a list of (h_mid, order) pairs; empty if fewer than 3 usable
    points or no triplet has a consistent-enough ratio.
    """
    h = np.asarray(h_values, dtype=float)
    f = np.asarray(f_values, dtype=float)
    order_idx = np.argsort(h)[::-1]  # coarsest (largest h) first
    h = h[order_idx]
    f = f[order_idx]
    results = []
    for i in range(len(h) - 2):
        h1, h2, h3 = h[i], h[i+1], h[i+2]
        f1, f2, f3 = f[i], f[i+1], f[i+2]
        if not (np.isfinite(h1) and np.isfinite(h2) and np.isfinite(h3)
                and np.isfinite(f1) and np.isfinite(f2) and np.isfinite(f3)):
            continue
        if h2 <= 0 or h3 <= 0 or h1 <= h2 or h2 <= h3:
            continue
        r1, r2 = h1/h2, h2/h3
        if abs(r1 - r2)/max(r1, r2) > 0.15:
            continue
        num, den = f1 - f2, f2 - f3
        if abs(den) < 1.0e-14 or abs(num) < 1.0e-14:
            continue
        ratio = num/den
        if ratio <= 0:
            continue
        results.append((float(h2), float(np.log(ratio)/np.log(r1))))
    return results


def _loglog_error_fit(h_values, f_values):
    """Standard Richardson/GCI-style convergence diagnostic.

    Instead of the pairwise-triplet secant order (noisy, sign-flipping when
    the sequence is not a clean geometric refinement or when finals are
    contaminated by an event-timing shift -- see run header docs), this:

      1. Sorts by h ascending, taking the *finest*-resolution run as the
         reference solution f_ref (best available proxy for f_exact).
      2. Computes the discretisation error e(h) = |f(h) - f_ref| for every
         *other* run.
      3. Fits log(e) = p*log(h) + log(C) by ordinary least squares across
         ALL points simultaneously (not just adjacent triplets), giving one
         global observed order p and prefactor C.

    This is the presentation used in Roache-style GCI reporting and in most
    phase-field / CFD mesh-convergence figures: e(h) plotted on log-log axes
    with a fitted slope p, rather than the raw diagnostic value on linear
    axes. Returns (h_sorted, err, p_fit, C_fit, mask_used) with p_fit/C_fit
    = np.nan if fewer than 2 usable (finite, positive-error) points remain.
    """
    h = np.asarray(h_values, dtype=float)
    f = np.asarray(f_values, dtype=float)
    order = np.argsort(h)
    h_s, f_s = h[order], f[order]
    f_ref = f_s[0]  # finest resolution (smallest h) as reference
    err = np.abs(f_s - f_ref)
    usable = np.isfinite(err) & (err > 0.0)
    usable[0] = False  # the reference point is trivially zero error
    p_fit, C_fit = np.nan, np.nan
    if np.count_nonzero(usable) >= 2:
        logh = np.log(h_s[usable])
        loge = np.log(err[usable])
        A = np.vstack([logh, np.ones_like(logh)]).T
        (p_fit, logC), *_ = np.linalg.lstsq(A, loge, rcond=None)
        C_fit = float(np.exp(logC))
        p_fit = float(p_fit)
    return h_s, err, p_fit, C_fit, usable


def _plot_loglog_convergence(ax, h_values, f_values, color, xlabel, reference_slope=2):
    """Plot |f(h)-f_finest| vs h on log-log axes with a fitted global order
    p and a reference slope-`reference_slope` triangle, and return the
    fitted p (np.nan if not enough usable points -- e.g. all coarser runs
    happen to match the finest one to floating-point precision, or fewer
    than 3 resolutions were supplied).

    reference_slope should match the FORMAL order of the discretization
    being tested -- 2 for the mesh study (two-point flux spatial
    discretization) but 1 for the time-step study (the semi-implicit
    scheme is only formally first order in time, since the double-well
    potential and interfacial reaction terms are evaluated explicitly at
    the previous time level; see the discretization appendix of the paper).
    Comparing a time-step fit against a slope-2 reference line, as an
    earlier version of this function always did regardless of caller,
    would visually suggest the scheme is under-performing a 2nd-order
    design it was never meant to have.
    """
    h_s, err, p_fit, C_fit, usable = _loglog_error_fit(h_values, f_values)
    ax.set_xscale("log")
    ax.set_yscale("log")
    if np.count_nonzero(usable) == 0:
        ax.text(0.5, 0.5, "no resolvable\nerror signal", transform=ax.transAxes,
                ha="center", va="center", fontsize=7, color="0.4")
        return p_fit
    ax.plot(h_s[usable], err[usable], "o", color=color, markersize=5.5, zorder=3)
    if np.isfinite(p_fit):
        h_fit = np.array([h_s[usable].min(), h_s[usable].max()])
        ax.plot(h_fit, C_fit*h_fit**p_fit, "-", color=color, linewidth=1.1, zorder=2,
                label=rf"fit $p\approx{p_fit:.2f}$")
        # Reference slope-`reference_slope` triangle anchored at the finest
        # usable point, for visual comparison against the fitted slope
        # (common convention in mesh/time-step convergence figures) --
        # matched to the formal order of THIS discretization, not always 2.
        h0, e0 = h_s[usable][np.argmin(h_s[usable])], err[usable][np.argmin(h_s[usable])]
        h_ref = np.array([h0, h_fit[-1]])
        ax.plot(h_ref, e0*(h_ref/h0)**reference_slope, "--", color="0.55", linewidth=0.9, zorder=1,
                label=rf"ref. slope {reference_slope:g}")
        ax.legend(frameon=False, fontsize=6.3, loc="upper left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$|f(h)-f_{\rm finest}|$")
    ax.grid(True, which="both", linewidth=0.3, alpha=0.3)
    return p_fit


def _value_at_time(H, key, t_eval):
    """Interpolate diagnostic `key` at a common physical time t_eval instead
    of reading the last row of the history.

    Grid- and dt-refinement runs generally do NOT land on exactly the same
    final simulation time (mesh runs share dt/steps so their final time
    matches automatically, but time-step runs only match p.steps*p.dt up to
    integer rounding of `steps`). Comparing raw last-row values therefore
    mixes genuine discretisation error with an incidental time offset --
    this is especially dangerous right at a sharp transition (e.g. full
    liquid evaporation / pore lock-in), where a few percent shift in time
    can swing the diagnostic by a large amount despite the underlying
    solution being well converged. Interpolating every run onto the same
    t_eval removes that contamination.
    """
    t = np.asarray(H["time"], dtype=float)
    y = np.asarray(H[key], dtype=float)
    valid = np.isfinite(t) & np.isfinite(y)
    if np.count_nonzero(valid) == 0:
        return np.nan
    t, y = t[valid], y[valid]
    order = np.argsort(t)
    t, y = t[order], y[order]
    if t_eval <= t[0]:
        val = float(y[0])
    elif t_eval >= t[-1]:
        val = float(y[-1])
    else:
        val = float(np.interp(t_eval, t, y))
    if key == "E_phase":
        y0 = float(y[0]) if abs(y[0]) > 0 else 1.0
        val = val/y0
    return val


def _convergence_study_fields(runs):
    """Diagnostic fields to track in the mesh/time-step convergence studies,
    including apparent_contact_angle_deg / pore_opening_width only when the
    benchmark actually produced finite values for them.
    """
    fields = [
        ("liquid_area", r"$A_\ell(t_f)$", "Liquid phase area"),
        ("precipitated_mineral_area", r"$A_{\mathrm{precip}}(t_f)$", "Precipitated mineral area"),
        ("mean_chi_c_liquid", r"$\overline{\chi_\ell^c}(t_f)$", "Mean dissolved salt"),
        ("E_phase", r"$E_h(t_f)/E_h(0)$", "Normalized discrete free energy"),
    ]
    if any(np.any(np.isfinite(H.get("apparent_contact_angle_deg", np.array([np.nan]))))
           for _, H in runs):
        fields.append(("apparent_contact_angle_deg", r"$\theta_{\rm app}(t_f)$ [$^\circ$]", "Apparent contact angle"))
    if any(np.nanmax(H.get("pore_opening_width", np.array([0.0]))) > 0 for _, H in runs):
        fields.append(("pore_opening_width", r"opening width", "Pore-opening width"))
    return fields


def _final_value(H, key):
    y = np.asarray(H[key], dtype=float)
    valid = np.isfinite(y)
    if not np.any(valid):
        return np.nan
    val = float(y[valid][-1])
    if key == "E_phase":
        y0 = float(H["E_phase"][0]) if abs(H["E_phase"][0]) > 0 else 1.0
        val = val/y0
    return val


def _common_eval_time(runs, target_time=None):
    """Largest physical time reached by every run in the sweep (each run's
    last saved diagnostics time), capped at `target_time` if given.

    Used so mesh/dt-convergence diagnostics are compared at one shared
    physical instant via interpolation (see _value_at_time) rather than at
    each run's own (possibly slightly different) last saved row.
    """
    last_times = [float(np.asarray(H["time"])[np.isfinite(H["time"])][-1])
                  for _, H in runs if np.any(np.isfinite(H.get("time", np.array([]))))]
    if not last_times:
        return float(target_time) if target_time is not None else 0.0
    t_common = min(last_times)
    if target_time is not None:
        t_common = min(t_common, float(target_time))
    return t_common


# Redraw mode for the parameter studies (--postprocess-only together with a
# study flag): the existing runs of the study are reused and only the figures
# and summary tables are rewritten; nothing is simulated or deleted.
REDRAW_STUDIES = False


def _study_root(root: Path):
    """Create the study folder; delete an old one unless in redraw mode."""
    if root.exists() and not REDRAW_STUDIES:
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)


def _study_run(test: str, p_i: Params):
    """Run one member of a study, or reuse it in redraw mode."""
    if REDRAW_STUDIES:
        rd = Path(p_i.outdir)/test
        if not (rd/"diagnostics.csv").exists():
            raise FileNotFoundError(f"--postprocess-only: missing {rd/'diagnostics.csv'}; "
                                    f"run the study once without --postprocess-only.")
        print(f"    (redraw: reusing {rd})")
        return rd
    return run_single(test, p_i, make_figs=False)


def run_mesh_convergence_study(test: str, p: Params, grid_scales, make_figs: bool,
                                convergence_t_eval: float = None):
    """Spatial (mesh/grid) convergence study.

    Holds the PHYSICAL problem fixed -- domain size, eps_if, dt, geometry,
    number of steps -- and varies ONLY the grid resolution (nx, ny), to check
    whether the diagnostics are actually mesh-independent at the resolution
    used for the manuscript figures. This is the complement of
    --interface-thickness-study (which varies eps_if at fixed grid) and
    --droplet-radius-study (which rescales geometry+grid TOGETHER to hold
    eps_if/dx fixed) -- neither of those is a genuine "does refining the mesh
    change the answer" check.

    dt is NOT rescaled automatically as the grid refines. The phase-field and
    scalar systems are solved implicitly so there is no hard CFL-type
    stability limit tying dt to dx, but accuracy can still degrade if dt is
    left too large relative to a much finer mesh; if the finest grids show
    non-monotone or noisy convergence, rerun with a smaller --dt as well
    (or use --time-step-convergence-study to check dt independently first).

    grid_scales are multipliers on the baseline p.nx, p.ny (rounded), e.g.
    [0.75, 1.0, 1.25, 1.5, 1.75] (the default; brackets the production
    baseline scale=1.0 with coarser and finer resolutions rather than
    starting from it, while keeping lambda/dx >= 4 at every tested
    resolution -- see the --grid-scales CLI help for why).

    convergence_t_eval: if given, evaluate all convergence diagnostics at
    this physical time instead of the nominal baseline final time
    (p.steps*p.dt). Useful for benchmarks like sessile_precipitation where
    the default final time falls after some diagnostics (e.g. liquid area)
    have already saturated near zero -- an "order" fitted there mostly
    reflects noise around a converged floor rather than genuine truncation
    error, and can come out implausibly high (e.g. p>5) with no physical
    meaning. Picking a t_eval still inside the active evolution window
    (e.g. before liquid area collapses) gives a meaningful order for every
    panel instead of just the ones that happen to still be evolving at the
    default final time.
    """
    root = Path(p.outdir)/"mesh_convergence_study"
    _study_root(root)

    base_nx, base_ny = p.nx, p.ny
    run_dirs = []
    for s in grid_scales:
        s = float(s)
        p_i = replace(p)
        p_i.nx = max(4, int(round(base_nx*s)))
        p_i.ny = max(4, int(round(base_ny*s)))
        p_i.outdir = str(root/f"grid_{s:.4f}".replace(".", "p"))
        dx_i = p_i.lx/p_i.nx
        print(
            f"\n[mesh-convergence-study] scale={s:.3f}  grid=({p_i.nx}x{p_i.ny})  "
            f"dx={dx_i:.4e}  dy={p_i.ly/p_i.ny:.4e}  dt={p_i.dt:.2e} (unchanged)"
        )
        if test == "sessile_contact_angle":
            configure_contact_angle_relaxation(p_i)
        rd = _study_run(test, p_i)
        run_dirs.append((s, dx_i, rd, p_i))

    make_mesh_convergence_figure(root, test, p, run_dirs, target_time=convergence_t_eval)
    print(f"Wrote mesh convergence study to {(root/'manuscript_figures').resolve()}")
    return root


def _manuscript_convergence_fields(fields):
    """Subset of _convergence_study_fields() kept for the compact
    manuscript-facing convergence figure: liquid area, precipitated mineral
    area, and normalized discrete free energy only. Mean dissolved salt,
    apparent contact angle, and pore-opening width stay in the full 6-panel
    figure (useful for the author's own diagnosis, e.g. spotting exactly
    which quantity misbehaves) but are dropped here since they are either
    usually saturated/uninformative by t_eval (salt, pore width for the
    plain precipitation benchmark) or unreliable at a near-fully-dried
    t_eval (contact angle) -- see the run notes.
    """
    keep = {"liquid_area", "precipitated_mineral_area", "E_phase"}
    return [f for f in fields if f[0] in keep]


def _render_convergence_grid(figdir: Path, filename_stub: str, suptitle: str,
                              h_values, h_label: str, runs, t_eval, fields,
                              color: str, ncols: int, csv_name: str,
                              h_column_fmt, reference_slope=2):
    """Shared log-log convergence panel-grid renderer used by both the mesh
    and time-step convergence figures, for both the full diagnostic set and
    the compact manuscript subset. `h_column_fmt(h)` formats one column
    header for the summary CSV (e.g. "dx=...(nx=...)" or "dt=...(steps=...)").
    `reference_slope` is passed straight through to _plot_loglog_convergence()
    -- see its docstring for why this must match the formal order of the
    discretization being tested (2 for mesh, 1 for time-step).
    """
    figdir.mkdir(parents=True, exist_ok=True)
    nrows = int(np.ceil(len(fields)/ncols)) if fields else 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.7*ncols, 3.05*nrows),
                             constrained_layout=True, squeeze=False)
    flat_axes = axes.ravel()

    summary_rows = [["quantity"] + [h_column_fmt(h) for h in h_values]
                    + ["fitted_global_order_p", "reference(finest)_h"]]
    for ax, (key, ylabel, title) in zip(flat_axes, fields):
        finals = np.array([_value_at_time(H, key, t_eval) for _, H in runs])
        p_fit = _plot_loglog_convergence(ax, h_values, finals, color=color, xlabel=h_label,
                                          reference_slope=reference_slope)
        ax.set_title(title)
        ax.text(0.98, 0.02, ylabel, transform=ax.transAxes, fontsize=7,
                va="bottom", ha="right", color="0.3")
        finest_h = float(h_values[np.argmin(h_values)])
        order_str = f"{p_fit:.3f}" if np.isfinite(p_fit) else "n/a"
        summary_rows.append([key] + [f"{v:.8g}" for v in finals] + [order_str, f"{finest_h:.4e}"])
    for ax in flat_axes[len(fields):]:
        ax.axis("off")

    fig.suptitle(suptitle, fontsize=10)
    fig.savefig(figdir/f"{filename_stub}.pdf")
    fig.savefig(figdir/f"{filename_stub}.png", dpi=300)
    plt.close(fig)

    with open(figdir/csv_name, "w", newline="") as f:
        csv.writer(f).writerows(summary_rows)


def _render_raw_value_grid(figdir: Path, filename_stub: str, suptitle: str,
                            h_values, h_label: str, runs, t_eval, fields,
                            color: str, ncols: int, csv_name: str,
                            h_column_fmt):
    """Companion to _render_convergence_grid(): instead of fitting a
    power-law order to |f(h)-f_finest| on log-log axes, plot the raw
    diagnostic value f(h) directly against h on linear axes, so
    convergence (or its absence) can be judged by eye without committing
    to a particular functional form.

    This exists because the fitted order in the log-log figure can be
    fragile in a way the underlying data is not: e.g. the liquid-area
    mesh-convergence order swung from p~3.22 to p~-0.07 under a small,
    physically-correct initial-condition fix, even though the actual
    values across resolutions barely moved (see the mesh-convergence
    discussion) -- the fit amplified a small, non-power-law wiggle in the
    coarsest points into a large change in the reported number. Plotting
    the values themselves sidesteps that: a reader can see directly
    whether f(h) is flattening out as h shrinks, without trusting a single
    summary statistic.
    """
    figdir.mkdir(parents=True, exist_ok=True)
    nrows = int(np.ceil(len(fields)/ncols)) if fields else 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.7*ncols, 3.05*nrows),
                             constrained_layout=True, squeeze=False)
    flat_axes = axes.ravel()

    h_arr = np.asarray(h_values, dtype=float)
    order = np.argsort(h_arr)
    h_sorted = h_arr[order]

    summary_rows = [["quantity"] + [h_column_fmt(h) for h in h_values]
                    + ["finest_value", "coarsest_value", "relative_spread"]]
    for ax, (key, ylabel, title) in zip(flat_axes, fields):
        finals = np.array([_value_at_time(H, key, t_eval) for _, H in runs])
        finals_sorted = finals[order]
        ax.plot(h_sorted, finals_sorted, "o-", color=color, markersize=5.5,
                 linewidth=1.2, zorder=3)
        f_finest = finals_sorted[0]
        ax.axhline(f_finest, color="0.55", linestyle="--", linewidth=0.9, zorder=1,
                   label=rf"finest ({h_label}={h_sorted[0]:.2e})")
        ax.set_xlabel(h_label)
        ax.set_title(title)
        ax.text(0.98, 0.02, ylabel, transform=ax.transAxes, fontsize=7,
                va="bottom", ha="right", color="0.3")
        ax.legend(frameon=False, fontsize=6.5, loc="best")
        ax.grid(True, linewidth=0.35, alpha=0.35)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3), useMathText=True)
        finite = np.isfinite(finals_sorted)
        rel_spread = (
            (float(finals_sorted[finite].max() - finals_sorted[finite].min())/abs(f_finest))
            if np.count_nonzero(finite) >= 2 and f_finest != 0 else float("nan")
        )
        summary_rows.append(
            [key] + [f"{v:.8g}" for v in finals]
            + [f"{f_finest:.8g}", f"{finals_sorted[-1]:.8g}", f"{rel_spread:.4g}"]
        )
    for ax in flat_axes[len(fields):]:
        ax.axis("off")

    fig.suptitle(suptitle, fontsize=10)
    fig.savefig(figdir/f"{filename_stub}.pdf")
    fig.savefig(figdir/f"{filename_stub}.png", dpi=300)
    plt.close(fig)

    with open(figdir/csv_name, "w", newline="") as f:
        csv.writer(f).writerows(summary_rows)


def make_mesh_convergence_figure(root: Path, test: str, p: Params, run_dirs, target_time: float = None):
    figdir = root/"manuscript_figures"
    figdir.mkdir(parents=True, exist_ok=True)

    runs, dxs, nxs = [], [], []
    for s, dx_i, rd, p_i in run_dirs:
        H = _history_arrays(load_history_csv(rd/"diagnostics.csv"))
        runs.append((s, H))
        dxs.append(dx_i)
        nxs.append(p_i.nx)
    dxs = np.array(dxs)

    # Evaluate every run at one shared physical time (interpolated) instead
    # of each run's own last saved row, so a grid-dependent shift in *when*
    # a sharp transition (e.g. full evaporation) happens doesn't get
    # misread as discretisation error. Target = nominal baseline end time,
    # unless target_time overrides it (see run_mesh_convergence_study).
    t_eval = _common_eval_time(runs, target_time=(target_time if target_time is not None else p.steps*p.dt))

    fields = _convergence_study_fields([(s, H) for s, H in runs])
    suptitle = (f"Mesh convergence: {test} (eps_if={p.eps_if}, dt={p.dt:.2e} fixed, "
                f"t_eval={t_eval:.4f})")
    nx_of = dict(zip(dxs, nxs))
    h_fmt = lambda dx: f"dx={dx:.6e}(nx={nx_of[dx]})"

    # Full diagnostic set -- kept as-is for the author's own analysis.
    _render_convergence_grid(
        figdir, f"fig_mesh_convergence_{test}", suptitle, dxs, r"$dx$", runs, t_eval,
        fields, color="#0072B2", ncols=2, csv_name=f"mesh_convergence_summary_{test}.csv",
        h_column_fmt=h_fmt,
    )
    # Compact manuscript subset: liquid area, precipitated mineral area,
    # normalized discrete free energy only.
    manuscript_fields = _manuscript_convergence_fields(fields)
    if manuscript_fields:
        _render_convergence_grid(
            figdir, f"fig_mesh_convergence_manuscript_{test}", suptitle, dxs, r"$dx$",
            runs, t_eval, manuscript_fields, color="#0072B2", ncols=len(manuscript_fields),
            csv_name=f"mesh_convergence_manuscript_summary_{test}.csv", h_column_fmt=h_fmt,
        )
    # Raw diagnostic values vs dx (linear axes, no fitted order) -- a more
    # robust, if less quantitative, complement/alternative to the fitted-
    # order figures above. See _render_raw_value_grid()'s docstring.
    _render_raw_value_grid(
        figdir, f"fig_mesh_convergence_raw_{test}", suptitle, dxs, r"$dx$", runs, t_eval,
        fields, color="#0072B2", ncols=2, csv_name=f"mesh_convergence_raw_summary_{test}.csv",
        h_column_fmt=h_fmt,
    )
    if manuscript_fields:
        _render_raw_value_grid(
            figdir, f"fig_mesh_convergence_raw_manuscript_{test}", suptitle, dxs, r"$dx$",
            runs, t_eval, manuscript_fields, color="#0072B2", ncols=len(manuscript_fields),
            csv_name=f"mesh_convergence_raw_manuscript_summary_{test}.csv", h_column_fmt=h_fmt,
        )


def run_time_step_convergence_study(test: str, p: Params, dt_values, make_figs: bool,
                                     convergence_t_eval: float = None):
    """Temporal (time-step) convergence study.

    Holds the mesh, eps_if, and the PHYSICAL final time fixed, and varies
    only dt, to check whether the diagnostics are time-step independent at
    the dt used for the manuscript figures.

    For each dt in dt_values, steps is rescaled so that steps*dt matches the
    baseline p.steps*p.dt (same physical end time for every dt), and
    save_every is rescaled to keep roughly the same NUMBER of saved
    snapshots across the sweep (not the same number of steps between saves).

    convergence_t_eval: see run_mesh_convergence_study -- same rationale,
    evaluate diagnostics at an earlier still-active time instead of the
    nominal final time when the latter falls after saturation.
    """
    root = Path(p.outdir)/"time_step_convergence_study"
    _study_root(root)

    base_final_time = p.steps*p.dt
    base_saves = max(1, p.steps//max(1, p.save_every))

    run_dirs = []
    for dt_i in dt_values:
        dt_i = float(dt_i)
        p_i = replace(p)
        p_i.dt = dt_i
        p_i.steps = max(1, int(round(base_final_time/dt_i)))
        p_i.save_every = max(1, p_i.steps//base_saves)
        p_i.outdir = str(root/f"dt_{dt_i:.8f}".replace(".", "p"))
        print(
            f"\n[time-step-convergence-study] dt={dt_i:.3e}  steps={p_i.steps}  "
            f"final_time={p_i.steps*p_i.dt:.4f} (baseline {base_final_time:.4f})"
        )
        if test == "sessile_contact_angle":
            configure_contact_angle_relaxation(p_i)
        rd = _study_run(test, p_i)
        run_dirs.append((dt_i, rd, p_i))

    make_time_step_convergence_figure(root, test, p, run_dirs, target_time=convergence_t_eval)
    print(f"Wrote time-step convergence study to {(root/'manuscript_figures').resolve()}")
    return root


def make_time_step_convergence_figure(root: Path, test: str, p: Params, run_dirs, target_time: float = None):
    figdir = root/"manuscript_figures"
    figdir.mkdir(parents=True, exist_ok=True)

    runs, dts, steps_list = [], [], []
    for dt_i, rd, p_i in run_dirs:
        H = _history_arrays(load_history_csv(rd/"diagnostics.csv"))
        runs.append((dt_i, H))
        dts.append(dt_i)
        steps_list.append(p_i.steps)
    dts = np.array(dts)

    # Same rationale as the mesh study: interpolate onto one shared physical
    # time so integer-rounding of `steps` (which makes each dt's actual
    # final time only approximately match the baseline) doesn't masquerade
    # as time-integration error. Target = nominal baseline end time, unless
    # target_time overrides it (see run_time_step_convergence_study).
    t_eval = _common_eval_time(runs, target_time=(target_time if target_time is not None else p.steps*p.dt))

    fields = _convergence_study_fields([(dt_i, H) for dt_i, H in runs])
    suptitle = (f"Time-step convergence: {test} (nx={p.nx}, ny={p.ny}, eps_if={p.eps_if} fixed, "
                f"t_eval={t_eval:.4f})")
    steps_of = dict(zip(dts, steps_list))
    h_fmt = lambda dt: f"dt={dt:.6e}(steps={steps_of[dt]})"

    # Full diagnostic set -- kept as-is for the author's own analysis.
    # reference_slope=1: the semi-implicit scheme is only formally first
    # order in time (double-well and reaction terms evaluated explicitly at
    # the previous time level), so the reference triangle should compare
    # against slope 1, not the mesh study's slope 2 -- see
    # _plot_loglog_convergence()'s docstring.
    _render_convergence_grid(
        figdir, f"fig_time_step_convergence_{test}", suptitle, dts, r"$dt$", runs, t_eval,
        fields, color="#D55E00", ncols=2, csv_name=f"time_step_convergence_summary_{test}.csv",
        h_column_fmt=h_fmt, reference_slope=1,
    )
    # Compact manuscript subset: liquid area, precipitated mineral area,
    # normalized discrete free energy only.
    manuscript_fields = _manuscript_convergence_fields(fields)
    if manuscript_fields:
        _render_convergence_grid(
            figdir, f"fig_time_step_convergence_manuscript_{test}", suptitle, dts, r"$dt$",
            runs, t_eval, manuscript_fields, color="#D55E00", ncols=len(manuscript_fields),
            csv_name=f"time_step_convergence_manuscript_summary_{test}.csv", h_column_fmt=h_fmt,
            reference_slope=1,
        )
    # Raw diagnostic values vs dt (linear axes, no fitted order).
    _render_raw_value_grid(
        figdir, f"fig_time_step_convergence_raw_{test}", suptitle, dts, r"$dt$", runs, t_eval,
        fields, color="#D55E00", ncols=2, csv_name=f"time_step_convergence_raw_summary_{test}.csv",
        h_column_fmt=h_fmt,
    )
    if manuscript_fields:
        _render_raw_value_grid(
            figdir, f"fig_time_step_convergence_raw_manuscript_{test}", suptitle, dts, r"$dt$",
            runs, t_eval, manuscript_fields, color="#D55E00", ncols=len(manuscript_fields),
            csv_name=f"time_step_convergence_raw_manuscript_summary_{test}.csv", h_column_fmt=h_fmt,
        )


def run_interface_thickness_study(test: str, p: Params, eps_values, make_figs: bool):
    """Run the same benchmark for several interface thicknesses and compare.

    The outputs are written under ``p.outdir/interface_thickness_study``. Existing
    manuscript figures from standard runs are not touched.
    """
    root = Path(p.outdir)/"interface_thickness_study"
    _study_root(root)

    run_dirs = []
    for eps_if in eps_values:
        p_i = replace(p)
        p_i.eps_if = float(eps_if)
        p_i.outdir = str(root/f"eps_{eps_if:.5f}".replace(".", "p"))
        # Keep the same test name subfolder convention used by run_single.
        rd = _study_run(test, p_i)
        run_dirs.append((float(eps_if), rd))

    # Load histories and create a manuscript-level lambda/epsilon comparison.
    runs = []
    for eps_if, rd in run_dirs:
        H = _history_arrays(load_history_csv(rd/"diagnostics.csv"))
        runs.append((eps_if, H))

    figdir = root/"manuscript_figures"
    figdir.mkdir(parents=True, exist_ok=True)
    fields = [
        ("liquid_area", r"$A_\ell(t)$", "Liquid phase area"),
        ("precipitated_mineral_area", r"$A_{\mathrm{precip}}(t)$", "Precipitated mineral area"),
        ("mean_chi_c_liquid", r"$\overline{\chi_\ell^c}(t)$", "Average dissolved salt concentration"),
        ("E_phase", r"$E_h(t)/E_h(0)$", "Normalized discrete free energy"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 5.35), constrained_layout=True)
    labels = ["(a)", "(b)", "(c)", "(d)"]
    for ax, (key, ylabel, title), lab in zip(axes.ravel(), fields, labels):
        for eps_if, H in runs:
            y = H[key]
            if key == "E_phase":
                y = y/(y[0] if abs(y[0]) > 0 else 1.0)
            ax.plot(H["time"], y, "-", marker="o", markersize=2.2,
                    linewidth=1.25, label=rf"$\lambda={eps_if:.3f}$")
        ax.set_xlabel(r"time $t$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, linewidth=0.35, alpha=0.35)
        ax.legend(frameon=False, loc="best")
        _panel_label(ax, lab)
    fig.savefig(figdir/f"fig_interface_thickness_study_{test}.pdf")
    fig.savefig(figdir/f"fig_interface_thickness_study_{test}.png", dpi=300)
    plt.close(fig)

    with open(figdir/f"interface_thickness_study_summary_{test}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lambda", "final_liquid_area", "final_A_precip", "final_mean_chi_c", "final_E_normalized"])
        for eps_if, H in runs:
            E = H["E_phase"]
            w.writerow([
                eps_if,
                float(H["liquid_area"][-1]),
                float(H["precipitated_mineral_area"][-1]),
                float(H["mean_chi_c_liquid"][-1]),
                float(E[-1]/(E[0] if abs(E[0]) > 0 else 1.0)),
            ])

    # Profile-collapse figure from the computed solutions of the same runs.
    make_interface_profile_collapse_figure(root, p, run_dirs=run_dirs, test=test)

    # Quantitative Young--Neumann verification is intentionally disabled by default
    # because the reduced diffusion-dominated simulations do not solve the full
    # capillary force-balance problem.
    if False and all("apparent_contact_angle_deg" in H for _, H in runs):
        yn_rows = []
        theta_theory = float(p.equilibrium_contact_angle_deg)
        for eps_if, H in runs:
            theta = H["apparent_contact_angle_deg"]
            valid = np.isfinite(theta)
            if np.count_nonzero(valid) == 0:
                continue
            theta_sim = float(theta[valid][-1])
            yn_rows.append((eps_if, theta_sim, theta_theory, abs(theta_sim-theta_theory)))
        if yn_rows:
            with open(figdir/f"young_neumann_verification_table_{test}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["lambda", "theta_sim_deg", "theta_theory_deg", "absolute_error_deg"])
                for row in yn_rows:
                    w.writerow([float(row[0]), float(row[1]), float(row[2]), float(row[3])])

            tex = [
                "\\begin{table}[t]",
                "\\centering",
                "\\caption{Quantitative Young--Neumann verification for the sessile contact-angle benchmark.}",
                "\\label{tab:young_neumann_verification}",
                "\\begin{tabular}{cccc}",
                "\\hline",
                '$\\lambda$ & $\\theta_{\\mathrm{sim}}$ & $\\theta_{\\mathrm{theory}}$ & $|\\theta_{\\mathrm{sim}}-\\theta_{\\mathrm{theory}}|$ \\\\',
                ' & $[^{\\circ}]$ & $[^{\\circ}]$ & $[^{\\circ}]$ \\\\',
                "\\hline",
            ]
            for eps_if, theta_sim, theta_theory, err in yn_rows:
                tex.append(f"{eps_if:.4f} & {theta_sim:.2f} & {theta_theory:.2f} & {err:.2f} " + r"\\")
            tex += ["\\hline", "\\end{tabular}", "\\end{table}"]
            (figdir/f"young_neumann_verification_table_{test}.tex").write_text("\n".join(tex) + "\n")
            fig, ax = plt.subplots(figsize=(4.8, 3.15), constrained_layout=True)
            ax.plot([r[0] for r in yn_rows], [r[3] for r in yn_rows], "-o", markersize=3.0)
            ax.set_xlabel(r"interface thickness $\lambda$")
            ax.set_ylabel(r"angle error $[^{\circ}]$")
            ax.grid(True, linewidth=0.35, alpha=0.35)
            fig.savefig(figdir/f"fig_young_neumann_error_vs_lambda_{test}.pdf")
            fig.savefig(figdir/f"fig_young_neumann_error_vs_lambda_{test}.png", dpi=300)
            plt.close(fig)

    print(f"Wrote interface-thickness study to {figdir.resolve()}")
    return root

def _droplet_radius_study_geometry(p: Params, s: float, domain_margin_factor: float = None):
    """Compute the scaled geometry for one radius-study scale `s`, shared by
    run_droplet_radius_study(), run_droplet_radius_study_until_settled(),
    and postprocess_droplet_radius_study() so they can never drift apart
    the way the plotting code and run_dirs list once did (see the
    lambda/R-vs-scale mislabeling fix).

    domain_margin_factor sets the domain width as a multiple of the
    droplet radius (lx = domain_margin_factor * radius), INDEPENDENT of s.
    None (default) computes it from the baseline p (p.lx/p.droplet_radius),
    reproducing the historical behavior of scaling the whole domain by s
    exactly like the radius and grid. Passing an explicit, typically
    smaller, domain_margin_factor lets larger radii (smaller lambda/R) be
    tested without paying for the full historical domain margin at every
    scale: the grid must still grow with the domain to keep lambda/dx
    (interface resolution) fixed, so cost scales with the SQUARE of the
    domain margin at fixed radius -- this is a genuine, direct cost lever,
    not just bookkeeping.

    IMPORTANT: use the SAME domain_margin_factor for every scale within one
    sweep. Mixing margins across scales would confound the lambda/R trend
    with an uncontrolled, scale-dependent boundary-proximity effect.
    """
    s = float(s)
    base_lx, base_ly = p.lx, p.ly
    base_nx, base_ny = p.nx, p.ny
    base_radius = p.droplet_radius
    base_ys = p.substrate_height
    base_dx = base_lx/base_nx
    base_dy = base_ly/base_ny

    if domain_margin_factor is None:
        domain_margin_factor = base_lx/base_radius

    radius = base_radius*s
    lx = domain_margin_factor*radius
    ly = lx*(base_ly/base_lx)
    nx = max(20, int(round(lx/base_dx)))
    ny = max(20, int(round(ly/base_dy)))
    return dict(
        lx=lx, ly=ly, nx=nx, ny=ny, droplet_radius=radius,
        droplet_center_x=lx/2.0,
        substrate_height=(base_ys/base_radius)*radius,
    )


def postprocess_droplet_radius_study(test: str, p: Params, radius_scales, domain_margin_factor: float = None):
    """Re-analyze an EXISTING --droplet-radius-study run's output (e.g. to
    apply a different p.radius_study_settling_criterion) without
    resimulating anything.

    Reconstructs each scale's geometry/output-directory exactly as
    run_droplet_radius_study() does (pass the SAME domain_margin_factor
    used for the original run, if it was non-default), but only to locate
    the already-completed diagnostics.csv for each -- raises
    FileNotFoundError if any are missing (rerun without --postprocess-only
    first in that case).
    """
    root = Path(p.outdir)/"droplet_radius_study"
    if not root.exists():
        raise FileNotFoundError(
            f"--postprocess-only --droplet-radius-study requires an existing {root} "
            f"(run --droplet-radius-study without --postprocess-only first)."
        )

    run_dirs = []
    for s in radius_scales:
        s = float(s)
        p_i = replace(p)
        geom = _droplet_radius_study_geometry(p, s, domain_margin_factor)
        for k, v in geom.items():
            setattr(p_i, k, v)
        p_i.outdir = str(root/f"scale_{s:.4f}".replace(".", "p"))
        rd = Path(p_i.outdir)/test
        if not (rd/"diagnostics.csv").exists():
            raise FileNotFoundError(
                f"--postprocess-only --droplet-radius-study: expected {rd/'diagnostics.csv'} "
                f"not found. Check --radius-scales (and --radius-study-domain-margin) "
                f"matches the original run."
            )
        # Recover the step count actually used from the saved parameters
        # file rather than recomputing it, since the original run may have
        # been extended (--radius-study-until-settled) beyond whatever a
        # fresh time_scaling_power computation would give.
        params_file = rd/"parameters.txt"
        if params_file.exists():
            for line in params_file.read_text().splitlines():
                if line.strip().startswith("steps"):
                    try:
                        p_i.steps = int(line.split("=")[-1].strip())
                    except ValueError:
                        pass
        print(f"[droplet-radius-study/postprocess] scale={s:.3f}  R={p_i.droplet_radius:.4f}  "
              f"eps_if/R={p.eps_if/p_i.droplet_radius:.4f}  found {rd}")
        run_dirs.append((s, p_i.droplet_radius, rd, p_i))

    return root, run_dirs


def run_interface_thickness_limit_study(test: str, p: Params, eps_values, make_figs: bool,
                                        lambda_over_dx=None, t_evals=(0.15, 0.5),
                                        dt_scaling="quadratic", dt_override=(),
                                        fit_max_lambda=0.02):
    """Sharp-interface (lambda -> 0) study at FIXED lambda/dx.

    The linear fits use only lambda <= fit_max_lambda (the asymptotic
    regime); larger lambda are plotted as crosses and are not fitted.

    Unlike --interface-thickness-study (fixed grid, so lambda/dx changes with
    lambda), every run here uses nx = round(lambda_over_dx * lx / lambda) and
    ny scaled with nx, so the interface is resolved equally well at every
    lambda and the variation of the diagnostics isolates the model's
    finite-lambda dependence. Each diagnostic at the times t_evals is fitted
    linearly in lambda, f(lambda) = f_0 + b*lambda, and f_0 is reported as the
    lambda -> 0 (sharp-interface) estimate, in the same spirit as the
    lambda/R -> 0 extrapolation of the droplet-radius study.

    Outputs (under p.outdir/interface_thickness_limit_study/manuscript_figures):
      fig_interface_thickness_limit_<test>.{pdf,png}
        row 1: time series of A_l/A_l(0), A_precip, mean chi^c for every lambda
        row 2: the same diagnostics at t_evals versus lambda, with linear fits
               and the extrapolated lambda -> 0 values
      interface_thickness_limit_runs_<test>.csv   per run and t_eval
      interface_thickness_limit_fits_<test>.csv   f_0, slope, R^2, O(lambda) share,
                                                  two-finest-point f_0 as a check
    Finished runs found in the output tree are reused, so an interrupted study
    can be restarted with the same command.
    """
    root = Path(p.outdir)/"interface_thickness_limit_study"
    root.mkdir(parents=True, exist_ok=True)
    if lambda_over_dx is None:
        lambda_over_dx = p.eps_if*p.nx/p.lx
    lambda_over_dx = float(lambda_over_dx)
    eps_values = sorted(float(e) for e in eps_values)
    t_final_target = p.steps*p.dt

    print(f"[lambda-limit] lambda/dx fixed at {lambda_over_dx:.3f}")
    overrides = {}
    for item in dt_override or ():
        lam_s, dt_s = str(item).split(":")
        overrides[round(float(lam_s), 6)] = float(dt_s)
    run_dirs = []
    for eps_if in eps_values:
        p_i = replace(p)
        p_i.eps_if = eps_if
        p_i.nx = max(8, int(round(lambda_over_dx*p.lx/eps_if)))
        p_i.ny = max(8, int(round(p.ny*p_i.nx/p.nx)))
        # time step scaled with lambda: exchange coefficients ~ 1/lambda^2
        expo = {"quadratic": 2.0, "linear": 1.0, "none": 0.0}[dt_scaling]
        ratio = min(1.0, eps_if/p.eps_if)
        sub_n = max(1, int(round(1.0/ratio**expo)))   # integer refinement keeps output times
        if round(eps_if, 6) in overrides:               # per-run time step
            sub_n = max(1, int(round(p.dt/overrides[round(eps_if, 6)])))
        p_i.dt = p.dt/sub_n
        p_i.steps = p.steps*sub_n
        p_i.save_every = p.save_every*sub_n
        if p.diag_every:
            p_i.diag_every = p.diag_every*sub_n
        p_i.outdir = str(root/f"eps_{eps_if:.5f}".replace(".", "p"))
        rd = Path(p_i.outdir)/test
        hist = rd/"diagnostics.csv"
        reuse = False
        if hist.exists():
            try:
                Hc = _history_arrays(load_history_csv(hist))
                reuse = float(Hc["time"][-1]) >= t_final_target - 0.5*p.dt
                # reuse only a run made with the same time step, with a
                # valid liquid area and without FAILED.txt
                prm = rd/"parameters.txt"
                dt_old = None
                if prm.exists():
                    for line in prm.read_text().splitlines():
                        if line.startswith("dt = "):
                            dt_old = float(line.split("=", 1)[1])
                if dt_old is None or abs(dt_old - p_i.dt) > 1e-12*max(p_i.dt, 1e-30):
                    reuse = False
                if not np.all(np.isfinite(Hc["liquid_area"])) or float(np.min(Hc["liquid_area"])) < 0.0:
                    reuse = False
                if (rd/"FAILED.txt").exists():
                    reuse = False
            except Exception:
                reuse = False
        print(f"[lambda-limit] lambda={eps_if:.5f}: nx={p_i.nx}, ny={p_i.ny}, "
              f"lambda/dx={eps_if*p_i.nx/p.lx:.3f}, dt={p_i.dt:.3g} "
              f"({'override' if round(eps_if, 6) in overrides else dt_scaling + ' scaling'})"
              + ("  (finished run reused)" if reuse else ""))
        if not reuse:
            rd = run_single(test, p_i, make_figs=False)
        run_dirs.append((eps_if, Path(rd), p_i.nx, p_i.ny))

    runs = []
    t_valid = {}
    wcon = {}
    for eps_if, rd, nx_i, ny_i in run_dirs:
        H = _history_arrays(load_history_csv(rd/"diagnostics.csv"))
        # first invalid diagnostic time (or +inf)
        tt = np.asarray(H["time"], dtype=float)
        bad = ~np.isfinite(np.asarray(H["E_phase"], dtype=float))
        bad |= np.asarray(H["liquid_area"], dtype=float) < 0.0
        mc = np.asarray(H["mean_chi_c_liquid"], dtype=float)
        bad |= (mc < 0.0) | (mc > 1.0) | ~np.isfinite(mc)
        if "min_phi" in H:
            bad |= np.asarray(H["min_phi"], dtype=float) < -0.05
        t_bad = float(tt[np.argmax(bad)]) if np.any(bad) else np.inf
        t_valid[eps_if] = t_bad
        wcon[eps_if] = float(np.asarray(H["budget_Wr_cum"], dtype=float)[-1]) if "budget_Wr_cum" in H else np.nan
        failed = (rd/"FAILED.txt").exists()
        print(f"[lambda-limit] lambda={eps_if:.5f}: final W_con={wcon[eps_if]:.3e}"
              + (f"; INVALID from t={t_bad:.4g}" if np.isfinite(t_bad) else "; valid over the whole run")
              + ("; FAILED.txt present" if failed else ""))
        runs.append((eps_if, H, nx_i, ny_i))

    figdir = root/"manuscript_figures"
    figdir.mkdir(parents=True, exist_ok=True)

    def series(H, key):
        y = np.asarray(H[key], dtype=float)
        if key == "liquid_area":
            y = y/(y[0] if abs(y[0]) > 0 else 1.0)
        return y

    def value(H, key, t, eps_if=None):
        if eps_if is not None and t >= t_valid.get(eps_if, np.inf):
            return np.nan
        if key == "liquid_loss_between":
            a = value(H, "liquid_area", t_evals[0], eps_if)
            b = value(H, "liquid_area", t, eps_if)
            return a - b
        v = _value_at_time(H, key, t)
        if key == "liquid_area":
            a0 = float(H["liquid_area"][0])
            v = v/(a0 if abs(a0) > 0 else 1.0)
        return v

    fields = [
        # short titles: four panels share the text width
        ("liquid_area", r"$A_\ell(t)/A_\ell(0)$", "Liquid area"),
        ("precipitated_mineral_area", r"$A_{\mathrm{precip}}(t)$", "Precipitated area"),
        ("mean_chi_c_liquid", r"$\overline{\chi_\ell^c}(t)$", "Mean salt fraction"),
    ]
    if all("lg_arrest_gap" in H for _, H, _, _ in runs):
        fields.append(("lg_arrest_gap", r"$\chi^c_{\mathrm{int}}-\chi^\ast$", r"Distance from $\chi^\ast$"))
    lam = np.array([r[0] for r in runs])
    t_evals = [float(t) for t in t_evals]

    fit_rows, run_rows = [], []
    fig, axes = plt.subplots(2, len(fields), figsize=(3.4*len(fields), 6.0), constrained_layout=True)
    labels = iter([f"({c})" for c in "abcdefghij"])
    for j, (key, ylabel, title) in enumerate(fields):
        ax = axes[0, j]
        for eps_if, H, nx_i, ny_i in runs:
            tt = np.asarray(H["time"], dtype=float)
            ok = tt < t_valid.get(eps_if, np.inf)
            lbl = rf"$\lambda={eps_if:.4f}$" + ("" if np.all(ok) else rf" (invalid from $t={t_valid[eps_if]:.2f}$)")
            ax.plot(tt[ok], series(H, key)[ok], "-", marker="o", markersize=2.0, linewidth=1.2,
                    label=lbl)
        ax.set_xlabel(r"time $t$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, linewidth=0.35, alpha=0.35)
        ax.legend(frameon=False, loc="best", fontsize=7.5)
        _panel_label(ax, next(labels))

    for j, (key, ylabel, title) in enumerate(fields):
        ax = axes[1, j]
        lam_line = np.linspace(0.0, 1.08*min(lam.max(), fit_max_lambda), 100)
        for k_t, t in enumerate(t_evals):
            vals = np.array([value(H, key, t, e) for e, H, _, _ in runs])
            for (eps_if, H, nx_i, ny_i), v in zip(runs, vals):
                run_rows.append([key, t, eps_if, nx_i, ny_i, eps_if*nx_i/p.lx, v, wcon.get(eps_if, np.nan),
                                 t_valid.get(eps_if, np.inf)])
            finite = np.isfinite(vals)
            good = finite & (lam <= fit_max_lambda + 1e-12)   # fit range
            excl = finite & ~good
            color = f"C{k_t}"
            ax.plot(lam[good], vals[good], "o", color=color, markersize=4.0,
                    label=rf"$t={t:g}$")
            if np.any(excl):
                ax.plot(lam[excl], vals[excl], "x", color=color, markersize=5.0, markeredgewidth=1.2)
            if np.count_nonzero(good) >= 2:
                b, f0 = np.polyfit(lam[good], vals[good], 1)
                pred = f0 + b*lam[good]
                ss_res = float(np.sum((vals[good] - pred)**2))
                ss_tot = float(np.sum((vals[good] - np.mean(vals[good]))**2))
                r2 = 1.0 - ss_res/ss_tot if ss_tot > 0 else np.nan
                # two finest levels only: an independent estimate of f_0
                i1, i2 = np.argsort(lam[good])[:2]
                l1, l2 = lam[good][i1], lam[good][i2]
                v1, v2 = vals[good][i1], vals[good][i2]
                f0_fine = v1 - (v2 - v1)/(l2 - l1)*l1
                ax.plot(lam_line, f0 + b*lam_line, "--", color=color, linewidth=1.1)
                ax.plot([0.0], [f0], "s", color=color, markersize=4.5, markerfacecolor="white")
                for eps_if, v in zip(lam[good], vals[good]):
                    share = (v - f0)/v if v != 0 else np.nan
                    fit_rows.append([key, t, f0, b, r2, f0_fine, eps_if, v, share])
            ax.axvline(0.0, color="0.6", linewidth=0.6)
        ax.set_xlabel(r"$\lambda$ (at fixed $\lambda/\Delta x$)")
        ax.set_ylabel(ylabel.replace("(t)", r"(t_{\mathrm{eval}})"))
        ax.set_title(title)   # the lambda axis marks the extrapolation row
        ax.set_xlim(left=-0.02*lam.max())
        ax.grid(True, linewidth=0.35, alpha=0.35)
        ax.legend(frameon=False, loc="best", fontsize=7.5)
        _panel_label(ax, next(labels))

    # liquid lost between the first and the last t_eval (rate after the transient)
    if len(t_evals) >= 2:
        t_last = t_evals[-1]
        vals = np.array([value(H, "liquid_loss_between", t_last, e) for e, H, _, _ in runs])
        for (eps_if, H, nx_i, ny_i), v in zip(runs, vals):
            run_rows.append(["liquid_loss_between", t_last, eps_if, nx_i, ny_i, eps_if*nx_i/p.lx, v,
                             wcon.get(eps_if, np.nan), t_valid.get(eps_if, np.inf)])
        good = np.isfinite(vals) & (lam <= fit_max_lambda + 1e-12)   # fit range
        if np.count_nonzero(good) >= 2:
            b, f0 = np.polyfit(lam[good], vals[good], 1)
            pred = f0 + b*lam[good]
            ss_tot = float(np.sum((vals[good] - np.mean(vals[good]))**2))
            r2 = 1.0 - float(np.sum((vals[good] - pred)**2))/ss_tot if ss_tot > 0 else np.nan
            i1, i2 = np.argsort(lam[good])[:2]
            l1, l2 = lam[good][i1], lam[good][i2]
            v1, v2 = vals[good][i1], vals[good][i2]
            f0_fine = v1 - (v2 - v1)/(l2 - l1)*l1
            for eps_if, v in zip(lam[good], vals[good]):
                fit_rows.append(["liquid_loss_between", t_last, f0, b, r2, f0_fine, eps_if, v,
                                 (v - f0)/v if v != 0 else np.nan])

    fig.savefig(figdir/f"fig_interface_thickness_limit_{test}.pdf")
    fig.savefig(figdir/f"fig_interface_thickness_limit_{test}.png", dpi=300)
    plt.close(fig)

    with open(figdir/f"interface_thickness_limit_runs_{test}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["diagnostic", "t_eval", "lambda", "nx", "ny", "lambda_over_dx", "value",
                    "W_con_final", "invalid_from_t"])
        w.writerows(run_rows)
    with open(figdir/f"interface_thickness_limit_fits_{test}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["diagnostic", "t_eval", "f0_linear_fit", "slope", "R2", "f0_two_finest",
                    "lambda", "value", "O_lambda_share_(value-f0)/value"])
        w.writerows(fit_rows)
    caption = (
        r"Sharp-interface study of the evaporation--precipitation benchmark at fixed "
        rf"$\lambda/\Delta x={lambda_over_dx:.2f}$. " + (r"(a)--(d)" if len(fields) == 4 else r"(a)--(c)") + r" Time series for "
        + ", ".join(rf"$\lambda={e:.4f}$" for e in lam)
        + (r". (e)--(h)" if len(fields) == 4 else r". (d)--(f)") + r" The same diagnostics at "
        + ", ".join(rf"$t={t:g}$" for t in t_evals) +
        r" versus $\lambda$, with linear fits (dashed) through "
        rf"$\lambda\le{fit_max_lambda:g}$ and the extrapolated "
        r"$\lambda\to0$ values (open squares)"
        + (r"; crosses mark values outside the fit range." if np.any(lam > fit_max_lambda + 1e-12) else r".")
        + "\n"
    )
    (figdir/f"interface_thickness_limit_caption_{test}.txt").write_text(caption)
    print(f"Wrote lambda -> 0 study to {figdir.resolve()}")
    return figdir


def run_droplet_radius_study(test: str, p: Params, radius_scales, make_figs: bool,
                              time_scaling_power: float = 2.0,
                              require_settled_for_extrapolation: bool = True,
                              domain_margin_factor: float = None):
    """Vary the droplet radius at FIXED interface thickness eps_if to probe
    convergence of the apparent contact angle theta_app -> theta_Y as the
    ratio lambda/R -> 0.

    Rationale
    ---------
    theoretical_young_angle_deg() (cos theta_Y = (sigma_gm-sigma_lm)/sigma_lg)
    is a formal SHARP-INTERFACE (lambda -> 0) result (matched
    asymptotics). At finite lambda/R, the diffuse liquid-gas-mineral triple
    junction (unlike the rigid-wall benchmark, whose wall
    energy gives an EXACT finite-lambda boundary condition) is only expected
    to recover theta_Y in the lambda/R -> 0 limit. This sweep makes that
    convergence quantitative and visible, analogous in spirit to the
    interface-width scaling check but for the measured contact angle.

    Geometry scaling
    ----------------
    By default (domain_margin_factor=None), every run rescales the ENTIRE
    geometry (lx, ly, droplet_radius, droplet_center_x, substrate_height)
    by the same factor `s` relative to the baseline configuration in `p`,
    and scales (nx, ny) by the same factor so that dx, dy -- and hence
    eps_if/dx, the numerical resolution of the diffuse interface itself --
    stay fixed across the sweep. Only the ratio eps_if/R changes from run
    to run; eps_if itself is never touched. Pass an explicit
    domain_margin_factor to decouple the domain-to-radius ratio from the
    baseline's (see _droplet_radius_study_geometry()) -- e.g. a smaller
    margin when testing large radii to reduce cost, at the cost of reduced
    boundary clearance; use the SAME value for every scale in one sweep.

    Time scaling
    ------------
    Capillary relaxation of a droplet of radius R is diffusive in character,
    so its natural relaxation time grows roughly like R^time_scaling_power
    (default quadratic, i.e. motion-by-mean-curvature scaling). To let each
    scale reach a comparably-converged state, p.steps is multiplied by
    s**time_scaling_power for each run (rounded). This means the cost of the
    sweep grows quickly with the largest scale requested -- expect the
    largest-radius run to dominate the total runtime.
    """
    root = Path(p.outdir)/"droplet_radius_study"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    base_steps = p.steps

    run_dirs = []
    for s in radius_scales:
        s = float(s)
        p_i = replace(p)
        geom = _droplet_radius_study_geometry(p, s, domain_margin_factor)
        for k, v in geom.items():
            setattr(p_i, k, v)
        p_i.steps = max(1, int(round(base_steps*(s**time_scaling_power))))
        p_i.outdir = str(root/f"scale_{s:.4f}".replace(".", "p"))
        print(
            f"\n[droplet-radius-study] scale={s:.3f}  R={p_i.droplet_radius:.4f}  "
            f"eps_if/R={p.eps_if/p_i.droplet_radius:.4f}  "
            f"grid=({p_i.nx}x{p_i.ny})  steps={p_i.steps}  "
            f"final_time={p_i.steps*p_i.dt:.3f}"
        )
        rd = run_single(test, p_i, make_figs=False)
        run_dirs.append((s, p_i.droplet_radius, rd, p_i))

    make_droplet_radius_convergence_figure(
        root, p, run_dirs, require_settled_for_extrapolation=require_settled_for_extrapolation
    )
    print(f"Wrote droplet-radius (lambda/R) convergence study to {(root/'manuscript_figures').resolve()}")
    return root


def run_droplet_radius_study_until_settled(test: str, p: Params, radius_scales, make_figs: bool,
                                            initial_time_scaling_power: float = 2.0,
                                            extend_factor: float = 1.6,
                                            max_extensions: int = 5,
                                            min_settled_fraction: float = 0.15,
                                            require_settled_for_extrapolation: bool = True,
                                            domain_margin_factor: float = None):
    """Like run_droplet_radius_study(), but doesn't just trust the
    steps ~ scale**time_scaling_power heuristic for how long each droplet
    size needs to relax. Instead, each run is checked against
    contact_angle_settling_time() after it finishes, and -- if not yet
    settled within p.contact_angle_tolerance_deg of the theoretical Young
    angle -- extended by `extend_factor` more steps and continued from its
    own checkpoint (via run_single(..., resume=True), so nothing already
    computed is thrown away), up to `max_extensions` extra rounds per
    radius before giving up and flagging that case as unsettled.

    "Settled" additionally requires the angle to have stayed within
    tolerance for at least `min_settled_fraction` of the run's elapsed
    physical time (not just the last saved sample), so a single lucky
    sample near a noisy tail isn't mistaken for having reached steady
    state.

    Only meaningful for test == "sessile_contact_angle" -- raises
    ValueError otherwise, since apparent_contact_angle_deg is only a
    physically meaningful settling target for that benchmark.
    """
    if test != "sessile_contact_angle":
        raise ValueError(
            "run_droplet_radius_study_until_settled requires "
            "test='sessile_contact_angle' (apparent_contact_angle_deg vs. "
            "the theoretical Young angle is only a meaningful settling "
            "criterion for that benchmark)."
        )

    root = Path(p.outdir)/"droplet_radius_study"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    base_steps = p.steps
    theta_target = float(p.equilibrium_contact_angle_deg)
    tol = float(p.contact_angle_tolerance_deg)

    run_dirs = []
    for s in radius_scales:
        s = float(s)
        p_i = replace(p)
        geom = _droplet_radius_study_geometry(p, s, domain_margin_factor)
        for k, v in geom.items():
            setattr(p_i, k, v)
        p_i.steps = max(1, int(round(base_steps*(s**initial_time_scaling_power))))
        p_i.outdir = str(root/f"scale_{s:.4f}".replace(".", "p"))

        resume, settled, outdir = False, False, None
        flat_last_round = False  # was the PREVIOUS attempt also flat?
        for attempt in range(max_extensions + 1):
            print(
                f"\n[droplet-radius-study/settle] scale={s:.3f}  R={p_i.droplet_radius:.4f}  "
                f"eps_if/R={p.eps_if/p_i.droplet_radius:.4f}  grid=({p_i.nx}x{p_i.ny})  "
                f"steps={p_i.steps}  final_time={p_i.steps*p_i.dt:.3f}  "
                f"attempt={attempt}{' [resuming]' if resume else ''}"
            )
            outdir = run_single(test, p_i, make_figs=False, resume=resume)
            H = _history_arrays(load_history_csv(outdir/"diagnostics.csv"))
            theta = H.get("apparent_contact_angle_deg")
            t = np.asarray(H["time"], dtype=float)
            settled_frac = 0.0
            t_settle_target = t_settle_flat = np.nan
            if theta is not None and np.any(np.isfinite(theta)) and np.any(np.isfinite(t)):
                _, t_settle_target, t_settle_flat = contact_angle_settled_check(t, theta, p_i)
                t_final = float(t[np.isfinite(t)][-1])
                if np.isfinite(t_settle_target) and t_final > 0:
                    settled_frac = (t_final - t_settle_target)/t_final
            flat_this_round = np.isfinite(t_settle_flat)
            crit = p_i.radius_study_settling_criterion
            if crit == "target":
                # extra persistence check on top of contact_angle_settling_time's
                # own definition, preserved from the original "target" behavior
                settled = np.isfinite(t_settle_target) and settled_frac >= min_settled_fraction
            elif crit == "flatness":
                # Require flatness on TWO CONSECUTIVE checks (this round AND
                # the immediately preceding one), not just the first window
                # that happens to satisfy the drift threshold. Without this,
                # a still-relaxing trajectory can be falsely declared
                # settled after its very first (un-extended) run: the
                # window_fraction is a PERCENTAGE of elapsed time, so at an
                # early attempt the absolute window is short, and a locally
                # slow-changing stretch can satisfy max_drift_deg purely by
                # chance even though the trajectory is still far from its
                # true plateau -- this was found to cause every radius to
                # settle after just 1-2 extension rounds instead of the 5
                # a matched earlier run needed, with visibly different
                # (still-transient) final angles as a result. Requiring two
                # consecutive rounds means the SECOND check is being asked
                # about a window that includes genuinely new, independent
                # steps beyond the first -- a fluke in one window is very
                # unlikely to repeat in the next.
                settled = flat_this_round and flat_last_round
            else:  # "either"
                settled = (np.isfinite(t_settle_target) and settled_frac >= min_settled_fraction) or (flat_this_round and flat_last_round)
            print(
                f"    -> t_settle(target)={'n/a' if not np.isfinite(t_settle_target) else f'{t_settle_target:.4f}'}  "
                f"settled_fraction={settled_frac:.2f} (need >= {min_settled_fraction:.2f} for 'target')  "
                f"t_settle(flatness)={'n/a' if not np.isfinite(t_settle_flat) else f'{t_settle_flat:.4f}'} "
                f"(flat_this_round={flat_this_round}, flat_last_round={flat_last_round}, "
                f"need both for 'flatness')  "
                f"criterion={crit!r} -> {'SETTLED' if settled else 'not yet'}"
            )
            flat_last_round = flat_this_round
            if settled:
                break
            if attempt == max_extensions:
                print(
                    f"    [warning] scale={s:.3f} did not settle within "
                    f"max_extensions={max_extensions} (final steps={p_i.steps}); keeping "
                    f"the longest run available. Its theta_app(t_f) may still be transient "
                    f"-- treat with caution in the lambda/R -> 0 extrapolation, or rerun "
                    f"with a larger --radius-study-max-extensions / --radius-study-extend-factor."
                )
                break
            p_i.steps = max(p_i.steps + 1, int(round(p_i.steps*extend_factor)))
            resume = True

        run_dirs.append((s, p_i.droplet_radius, outdir, p_i))

    make_droplet_radius_convergence_figure(
        root, p, run_dirs, require_settled_for_extrapolation=require_settled_for_extrapolation
    )
    print(f"Wrote settled droplet-radius (lambda/R) convergence study to "
          f"{(root/'manuscript_figures').resolve()}")
    return root


def _lambda_over_R_fits(x, y):
    """Fit theta_app(lambda/R) with the leading-order linear form and return
    its lambda/R -> 0 intercept alongside an evaluable function.

    - linear: theta = a*x + c

    Quadratic and x*ln(x) forms were tried during development and
    deliberately removed: with the small number of radii this study can
    afford (4-6), those three-parameter forms have only 1-3 residual
    degrees of freedom, and their extrapolated intercepts proved highly
    sensitive to exactly which points were included -- moving by several
    degrees, and in one case developing a non-physical upward bend near
    lambda/R=0, when the point set grew from four to six radii. Neither
    form is derived anywhere in this model (only the leading-order O(lambda/R)
    linear correction is), so reporting numbers from them invites a
    question -- "why these two forms, and why trust either" -- with no good
    answer, and risks the reader trusting whichever one they cite even
    though it is symptomatically the least reliable of the three. The
    linear fit is both the theoretically motivated form and, with few
    points, the best-determined one (2 free parameters, hence at least 2
    residual degrees of freedom for any set of >=4 radii), so it is kept
    as the sole quantitative extrapolation reported.

    Requires at least 2 points to be well-determined; returns an empty
    list otherwise.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    fits = []

    if len(x) >= 2:
        A = np.column_stack([x, np.ones_like(x)])
        (a, c), *_ = np.linalg.lstsq(A, y, rcond=None)
        fits.append({
            "kind": "linear", "intercept": float(c),
            "func": (lambda xx, a=a, c=c: a*xx + c),
            "label": rf"linear fit ($\theta\to{c:.2f}^\circ$)",
            "style": dict(linestyle="--", color="k"),
        })

    return fits


def make_droplet_radius_convergence_figure(root: Path, p: Params, run_dirs,
                                            require_settled_for_extrapolation: bool = True):
    """Create the lambda/R convergence figure and summary table for
    run_droplet_radius_study().

    By default (``require_settled_for_extrapolation=True``), the
    lambda/R -> 0 extrapolation panel and its fitted intercepts are only
    produced if EVERY run settled -- per ``p.radius_study_settling_criterion``
    (see contact_angle_settled_check()): "target" (proximity to
    equilibrium_contact_angle_deg, the right choice when every run is
    expected to converge to the same target), "flatness" (has theta_app
    stopped moving, regardless of where -- the right choice for a
    droplet-radius sweep, whose individual equilibria are themselves
    expected to differ from theta_Y by an O(lambda/R) amount), or "either".
    A theta_app(t_f) taken from a genuinely still-relaxing run is not an
    equilibrium value at that lambda/R -- feeding it into the extrapolation
    fit would silently mix genuine finite-thickness bias with leftover
    transient, and reporting the resulting intercept as "theta_Y recovered
    as lambda/R -> 0" would be a specific, wrong quantitative claim. The
    qualitative relaxation-curve panel remains valid regardless (it needs
    no equilibrium assumption), so it is always produced; only the
    quantitative extrapolation is gated.

    Pass ``require_settled_for_extrapolation=False`` to force the
    extrapolation panel anyway (e.g. exploratory checks) -- the figure will
    still gray out and label unsettled points so the caveat is visible.
    """
    figdir = root/"manuscript_figures"
    figdir.mkdir(parents=True, exist_ok=True)

    theta_theory = theoretical_young_angle_deg(p)
    rows = []
    for s, radius, rd, p_i in run_dirs:
        hist_file = rd/"diagnostics.csv"
        if not hist_file.exists():
            continue
        H = _history_arrays(load_history_csv(hist_file))
        theta = H.get("apparent_contact_angle_deg")
        if theta is None or np.all(np.isnan(theta)):
            continue
        valid = np.isfinite(theta)
        settled, t_settle_target, t_settle_flat = contact_angle_settled_check(H["time"], theta, p)
        rows.append({
            "scale": s,
            "radius": radius,
            "lambda_over_R": p.eps_if/radius,
            "final_time": float(H["time"][valid][-1]),
            "theta_final_deg": float(theta[valid][-1]),
            "theta_theory_deg": theta_theory,
            "absolute_error_deg": abs(float(theta[valid][-1]) - theta_theory),
            "settled_within_tolerance": settled,
            "settled_via_target": bool(np.isfinite(t_settle_target)),
            "settled_via_flatness": bool(np.isfinite(t_settle_flat)),
            "nx": p_i.nx, "ny": p_i.ny, "steps": p_i.steps,
            "rd": rd,
        })

    if not rows:
        print("[droplet-radius-study] no contact-angle history found; skipping figure.")
        return

    rows.sort(key=lambda r: r["lambda_over_R"])
    x = np.array([r["lambda_over_R"] for r in rows])
    y = np.array([r["theta_final_deg"] for r in rows])
    settled = np.array([r["settled_within_tolerance"] for r in rows])
    all_settled = bool(np.all(settled))

    if not all_settled:
        unsettled_desc = ", ".join(
            f"scale={r['scale']:.2f} (lambda/R={r['lambda_over_R']:.4f})"
            for r in rows if not r["settled_within_tolerance"]
        )
        print(
            f"[droplet-radius-study] WARNING: {np.count_nonzero(~settled)}/{len(rows)} "
            f"run(s) had NOT settled (criterion={p.radius_study_settling_criterion!r}) by "
            f"their final time: {unsettled_desc}."
        )

    show_extrapolation = all_settled or not require_settled_for_extrapolation
    if not show_extrapolation:
        print(
            "[droplet-radius-study] Not all runs settled -- suppressing the lambda/R -> 0 "
            "extrapolation panel and fitted intercepts (would misrepresent still-relaxing "
            "theta_app values as equilibrium points). Keeping the qualitative relaxation-"
            "curve panel, which does not require settling. Rerun with "
            "--radius-study-until-settled (more --radius-study-max-extensions / "
            "--radius-study-extend-factor) to recover the quantitative extrapolation, or "
            "pass require_settled_for_extrapolation=False / --radius-study-force-extrapolation "
            "to force it anyway."
        )

    fits = _lambda_over_R_fits(x, y) if show_extrapolation else []
    x_fit = np.linspace(0.0, 1.05*np.max(x), 200) if (show_extrapolation and len(x) >= 2) else None

    # Single panel: relaxation curves only. The lambda/R -> 0 linear
    # extrapolation is no longer plotted; its intercept is still written to
    # droplet_radius_study_summary.csv when all runs have settled.
    fig, ax0 = plt.subplots(1, 1, figsize=(5.6, 3.8), constrained_layout=True)

    # (a) time histories for each scale, for context. Unsettled runs are
    # flagged in the legend so it's clear which curves are still relaxing.
    # Iterate `rows` alone (already sorted by lambda_over_R above) rather
    # than zip-ing against the separately-ordered `run_dirs` list -- the
    # latter is in whatever order --radius-scales was given, which is
    # essentially never already sorted by lambda_over_R (larger scale ==
    # smaller lambda_over_R), so a positional zip against the sorted `rows`
    # silently paired each row with the WRONG run's diagnostics.csv/scale
    # label. Storing `rd` directly on each row when it is built removes
    # this class of bug entirely.
    for r in rows:
        H = _history_arrays(load_history_csv(r["rd"]/"diagnostics.csv"))
        theta = H["apparent_contact_angle_deg"]
        valid = np.isfinite(theta)
        lam_over_R = r["lambda_over_R"]
        flag = "" if r["settled_within_tolerance"] else " (not settled)"
        ax0.plot(H["time"][valid], theta[valid], marker="o", markersize=2.2,
                 linewidth=1.3, label=rf"$\lambda/R={lam_over_R:.3f}$ ($s={r['scale']:.2f}${flag})")
    ax0.axhline(theta_theory, color="k", linestyle="--", linewidth=1.2,
                label=rf"$\theta_Y={theta_theory:.1f}^\circ$ (Young–Neumann, sharp-interface)")
    ax0.set_xlabel(r"time $t$")
    ax0.set_ylabel(r"apparent contact angle $\theta_{\rm app}$ [$^\circ$]")
    ax0.set_title("Relaxation for each droplet size"
                   + ("" if show_extrapolation else " (qualitative -- not all runs settled)"))
    ax0.legend(frameon=False, fontsize=7.2, loc="best")
    _panel_label(ax0, "(a)")

    if False:  # linear-fit panel (b) dropped; the intercept is still written to the CSV
        marker_colors = ["#0072B2" if s else "#999999" for s in settled]
        ax1.scatter(x, y, s=32, c=marker_colors, zorder=3,
                    label=r"measured $\theta_{\rm app}(t_f)$" + ("" if np.all(settled) else "\n(gray = not settled)"))
        for fit in fits:
            ax1.plot(x_fit, fit["func"](x_fit), linewidth=1.3, label=fit["label"], **fit["style"])
        ax1.axhline(theta_theory, color="0.4", linestyle=(0, (1, 1)), linewidth=1.2,
                    label=rf"theory (Young–Neumann) $\theta_Y={theta_theory:.1f}^\circ$")
        ax1.set_xlabel(r"$\lambda/R$")
        ax1.set_ylabel(r"$\theta_{\rm app}(t_f)$ [$^\circ$]")
        ax1.set_title("Finite-interface-thickness convergence")
        ax1.legend(frameon=False, fontsize=7.2, loc="best")
        _panel_label(ax1, "(b)")

    fig.savefig(figdir/"fig_droplet_radius_convergence.pdf")
    fig.savefig(figdir/"fig_droplet_radius_convergence.png", dpi=300)
    plt.close(fig)

    with open(figdir/"droplet_radius_study_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        cols = ["scale", "radius", "lambda_over_R", "final_time", "theta_final_deg",
                "theta_theory_deg", "absolute_error_deg", "settled_within_tolerance",
                "settled_via_target", "settled_via_flatness",
                "nx", "ny", "steps"]
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] for c in cols])
        w.writerow([])
        w.writerow(["settling_criterion", p.radius_study_settling_criterion])
        w.writerow(["all_points_settled_within_tolerance", all_settled])
        w.writerow([])
        if show_extrapolation:
            w.writerow(["fit_kind", "extrapolated_theta_as_lambda_over_R_to_0_deg"])
            for fit in fits:
                w.writerow([fit["kind"], fit["intercept"]])
        else:
            w.writerow(["fit_kind", "extrapolated_theta_as_lambda_over_R_to_0_deg"])
            w.writerow(["SUPPRESSED", "not all runs settled within tolerance -- rerun with "
                                       "--radius-study-until-settled, or force with "
                                       "--radius-study-force-extrapolation, to compute"])



def write_parameters(p: Params, outdir: Path, test: str):
    with open(outdir/"parameters.txt", "w") as f:
        f.write(f"test = {test}\n")
        f.write("method = cell-centered finite volume method\n")
        f.write("phase_time_scheme = semi-implicit FVM\n")
        f.write("scalar_update = conservative phase-weighted FVM\n")
        if test == "sessile_contact_angle" and p.rigid_wall_wetting:
            f.write("boundary_conditions = no-flux outer boundary; variational Young wall energy at mineral substrate\n")
        elif test == "sessile_contact_angle":
            f.write("boundary_conditions = homogeneous Neumann/no-flux; full ternary model with non-evolving diffuse mineral substrate (real liquid-gas-mineral triple junction, c_l/c_g calibrated for target angle)\n")
        elif p.formulation == "tc" and p.tc_vapour_reservoir and (p.R_evap > 0 or p.R_prec > 0):
            f.write("boundary_conditions = homogeneous Neumann/no-flux for phases and salt; "
                    f"vapour reservoir chi_v = {p.tc_chi_v_ambient} on the top boundary\n")
        else:
            f.write("boundary_conditions = homogeneous Neumann/no-flux\n")
        for k, v in asdict(p).items():
            f.write(f"{k} = {v}\n")


# ---------------------------------------------------------------------
# Time stepping
# ---------------------------------------------------------------------

def salt_rejection_transfer(phi_l_old, chi_c_old, phi_l_new, p: Params):
    """Return the salt field phi_l^n chi^n after passing the salt of lost liquid uphill.

    In every cell, the salt held by the liquid volume lost this step,
    chi^n*max(phi_l^n - phi_l^{n+1}, 0), is moved to the 4-neighbours whose
    phi_l^{n+1} is larger, weighted by the phi_l difference. The transfer
    only moves salt between cells, so the total is unchanged to round-off.
    """
    u = phi_l_old*chi_c_old
    if not p.salt_rejection:
        return u
    s_out = np.minimum(chi_c_old*np.maximum(phi_l_old - phi_l_new, 0.0), u)
    f = phi_l_new
    wE = np.zeros_like(f); wW = np.zeros_like(f); wN = np.zeros_like(f); wS = np.zeros_like(f)
    wE[:, :-1] = np.maximum(f[:, 1:] - f[:, :-1], 0.0)
    wW[:, 1:] = np.maximum(f[:, :-1] - f[:, 1:], 0.0)
    wN[:-1, :] = np.maximum(f[1:, :] - f[:-1, :], 0.0)
    wS[1:, :] = np.maximum(f[:-1, :] - f[1:, :], 0.0)
    wsum = wE + wW + wN + wS
    has = wsum > 0.0
    s_out = np.where(has, s_out, 0.0)
    inv = np.where(has, 1.0/np.where(has, wsum, 1.0), 0.0)
    out = u - s_out
    tE = s_out*wE*inv; tW = s_out*wW*inv; tN = s_out*wN*inv; tS = s_out*wS*inv
    out[:, 1:] += tE[:, :-1]
    out[:, :-1] += tW[:, 1:]
    out[1:, :] += tN[:-1, :]
    out[:-1, :] += tS[1:, :]
    return out


def conservative_salt_update(phi_l_old, chi_c_old, phi_l_new, q_m, p: Params, ops):
    """Conservative, backward-Euler update of the dissolved salt.

    Discretises  d(phi_l chi_c)/dt = div(Dc phi_l grad chi_c) - rho_m q_m/eps^2
    with the unknown chi_c^{n+1}:

        (phi_l^{n+1} chi_c^{n+1}) - dt L_h[Dc phi_l^{n+1}] chi_c^{n+1}
            = phi_l^n chi_c^n - dt rho_m q_m/eps^2 .

    * The sink uses the SAME (capped) q_m that grows phi_m in the phase-field
      solve, so every unit of mineral created removes rho_m units of
      dissolved salt: dissolved + rho_m*precipitated salt is conserved, which
      is exactly the 'total_salt_like' diagnostic.
    * The harmonic-face flux operator carries no flux into cells with
      phi_l = 0, so salt cannot leak into gas or mineral.
    * The storage term uses phi_l^{n+1}: as liquid evaporates, the salt it
      held stays in the remaining liquid (evaporative concentration) instead
      of being deleted by masking.
    No clipping, change limiter, smoothing or masking is applied: each of
    those would destroy or create salt.
    """
    ny, nx = phi_l_new.shape
    dt = ops.dt
    storage = np.maximum(phi_l_new, p.salt_storage_floor).ravel()
    L = build_harmonic_flux_matrix(nx, ny, ops.dx, ops.dy, p.Dc*phi_l_new)
    A = (sp.diags(storage) - dt*L).tocsc()
    u_old = salt_rejection_transfer(phi_l_old, chi_c_old, phi_l_new, p)
    rhs = np.maximum(u_old - dt*p.rho_m*q_m/(p.eps_if*p.eps_if), 0.0).ravel()
    chi = spla.spsolve(A, rhs).reshape(ny, nx)
    # Round-off guard only (the q_m cap keeps rhs >= 0); the amount removed
    # is at machine-precision level and is reported by the salt budget.
    return np.maximum(chi, 0.0)


def vapour_update_legacy(phi, chi_c, chi_v, new_phi, p: Params, ops, fixed_mineral):
    """Vapour update, unchanged from the legacy scheme.

    Kept separate so the salt fix does not alter the evaporation behaviour
    (the gas acts as a water sink in the reduced model).
    """
    phi_l, phi_g, _ = new_phi
    active_v = np.maximum(phi_l + phi_g, p.min_active_phase_for_scalar)
    u_v_old = (phi[0] + phi[1])*chi_v
    q_new = reactions(new_phi, chi_c, chi_v, p)
    rhs_uv = u_v_old + ops.dt*0.40*q_new[1]
    if p.variable_scalar_diffusion:
        coeff_v = np.maximum(p.Dw*phi_l + p.Dv*phi_g, 1.0e-12)
        u_v_new = ops.solve_scalar_uv(rhs_uv, coeff=coeff_v)
    else:
        u_v_new = ops.solve_scalar_uv(rhs_uv, coeff=None)
    new_chi_v_raw = u_v_new/active_v
    dv = np.clip(new_chi_v_raw - chi_v, -p.max_scalar_change_per_step, p.max_scalar_change_per_step)
    new_chi_v = np.clip(chi_v + dv, 0.0, 1.5)
    new_chi_v = smooth_scalar(new_chi_v, phi_l + phi_g, p, ops.dx, ops.dy)
    new_chi_v[(phi_l + phi_g) < p.min_active_phase_for_scalar] = 0.0
    core = fixed_mineral > p.scalar_cutoff_in_mineral
    new_chi_v[core] = 0.0
    return new_chi_v



# ---------------------------------------------------------------------
# Thermodynamically consistent (TC) exchange formulation
# with separate brine water and gas vapour (manuscript: diffuse model and energy law)
# ---------------------------------------------------------------------
#   State (Phi, S, V):
#     S = rho_l phi1~ chi_c + rho_m phi_3      total salt (dissolved + mineral)
#     V = rho_g phi2~ chi_v                    vapour in the gas only
#     liquid water = rho_l phi1~ - (S - rho_m phi_3)  (implied; brine of density rho_l)
#   Energy  E = E_GL + E_ch,
#     E_GL = sum [ W/eps + eps/2 |grad_h phi|^2 ] dx dy   (face differences)
#     f_ch = rho_l phi1~ psi_c(chi_c) + rho_g phi2~ psi_v(chi_v) + sum rho_i e_i phi_i
#   Exchanges (immobile crystal):
#     rho d_t phi_i = - sum_j H_ij d_ij,
#     d_12 = mu_1 - mu_2 - rho_l mu_V   (evaporation releases the water rho_l per
#                                        unit volume of converted brine; its salt
#                                        stays in the liquid)
#     d_13 = mu_1 - mu_3,  H_12 = mobility/(2 eps) + K_12/eps^2, H_13 = K_13/eps^2, H_23 = 0
#   Species:
#     d_t S = div(D_c rho_l phi_1 grad chi_c)
#     d_t V = div(D_v rho_g phi_2 grad chi_v) + rho_l * (liquid->gas volume rate)
#   Optional vapour reservoir: Dirichlet chi_v = chi_v_ambient on the top boundary
#   (ambient humidity); its energy exchange is recorded as boundary work W_bdry.
# ---------------------------------------------------------------------

def tc_chemistry_active(p: Params) -> bool:
    """The chemical energy is switched off for the source-free benchmarks."""
    return p.tc_chemistry and (p.R_evap > 0.0 or p.R_prec > 0.0)


def tc_psi_c(x, p):  return 0.5*p.tc_a_c*(x - p.chi_c_eq)**2
def tc_dpsi_c(x, p): return p.tc_a_c*(x - p.chi_c_eq)
def tc_psi_v(x, p):  return 0.5*p.tc_a_v*(x - p.chi_v_sat)**2
def tc_dpsi_v(x, p): return p.tc_a_v*(x - p.chi_v_sat)
def tc_omega_c(x, p): return tc_psi_c(x, p) - x*tc_dpsi_c(x, p)
def tc_omega_v(x, p): return tc_psi_v(x, p) - x*tc_dpsi_v(x, p)


def tc_set_reference_energies(p: Params):
    """Reference energies (manuscript): e_2 = 0, e_1 = -omega_c(chi_c_ref),
    rho_m e_3 = rho_l e_1. Then A_e = 0 at (chi_v_sat, chi_c_ref) and A_c = 0 at
    chi_c_eq exactly (no cross term)."""
    chi_c_ref = p.chi_c_eq if p.tc_chi_c_ref is None else p.tc_chi_c_ref
    p.tc_e2 = 0.0
    p.tc_e1 = -float(tc_omega_c(chi_c_ref, p))
    p.tc_e3 = p.rho_l*p.tc_e1/p.rho_m


def _tc_weights(phi, p: Params):
    phi1t = np.maximum(phi[0], 0.0) + p.tc_eps_liquid
    phi2t = np.maximum(phi[1], 0.0) + p.tc_eps_liquid
    return phi1t, phi2t


def tc_fractions(phi, S, V, p: Params):
    """Mass fractions from the inventories, Eq. (tc_massfractions)."""
    phi1t, phi2t = _tc_weights(phi, p)
    chi_c = (S - p.rho_m*phi[2])/(p.rho_l*phi1t)
    chi_v = V/(p.rho_g*phi2t)
    return chi_c, chi_v, phi1t, phi2t


def tc_inventories(phi, chi_c, chi_v, p: Params):
    """Inverse of tc_fractions: (S, V) from (phi, chi_c, chi_v), exact to round-off."""
    phi1t, phi2t = _tc_weights(phi, p)
    return p.rho_l*phi1t*chi_c + p.rho_m*phi[2], p.rho_g*phi2t*chi_v


def tc_total_water_density(phi, S, V, p: Params):
    """Water per unit volume: liquid water rho_l phi_1 - (S - rho_m phi_3) plus vapour V.
    Linear in phi_1 (not regularised), so that the discrete water balance
    W^{n+1} - W^n = inflow + (rho_m - rho_l) y13 holds exactly."""
    return p.rho_l*phi[0] - (S - p.rho_m*phi[2]) + V


def tc_chem_energy_density(phi, S, V, p: Params):
    if not tc_chemistry_active(p):
        return np.zeros_like(phi[0])
    chi_c, chi_v, phi1t, phi2t = tc_fractions(phi, S, V, p)
    return (p.rho_l*phi1t*tc_psi_c(chi_c, p) + p.rho_g*phi2t*tc_psi_v(chi_v, p)
            + p.rho_l*p.tc_e1*phi[0] + p.rho_g*p.tc_e2*phi[1] + p.rho_m*p.tc_e3*phi[2])


def tc_chem_derivatives(phi, S, V, p: Params):
    """d f_ch/d phi_i at fixed (S, V), Eq. (tc_dg), and mu_S, mu_V:
       d1 = rho_l(omega_c + e1), d2 = rho_g(omega_v + e2), d3 = rho_m(e3 - mu_S)."""
    chi_c, chi_v, _, _ = tc_fractions(phi, S, V, p)
    if not tc_chemistry_active(p):
        z = np.zeros_like(phi[0])
        return np.stack([z, z, z]), z, z, chi_c, chi_v
    mu_S, mu_V = tc_dpsi_c(chi_c, p), tc_dpsi_v(chi_v, p)
    pos1 = (phi[0] > 0.0).astype(float)
    pos2 = (phi[1] > 0.0).astype(float)
    d1 = p.rho_l*(pos1*tc_omega_c(chi_c, p) + p.tc_e1)
    d2 = p.rho_g*(pos2*tc_omega_v(chi_v, p) + p.tc_e2)
    d3 = p.rho_m*(p.tc_e3 - mu_S)
    return np.stack([d1, d2, d3]), mu_S, mu_V, chi_c, chi_v


def tc_total_energy(phi, S, V, p: Params, dx, dy):
    E_gl = tc_gl_energy(phi, p, dx, dy)
    E_ch = float(np.sum(tc_chem_energy_density(phi, S, V, p)))*dx*dy
    return E_gl, E_ch


def tc_potentials(phi, S, V, p: Params, dx, dy):
    """Phase potentials mu_i = dW_i/eps - eps L_h phi_i + d f_ch/d phi_i (Eq. tc_mu_phase)."""
    _, dW = W_dW(phi, p)
    mu_gl = np.stack([dW[i]/p.eps_if - p.eps_if*fvm_laplacian(phi[i], dx, dy)
                      for i in range(3)])
    dg, mu_S, mu_V, chi_c, chi_v = tc_chem_derivatives(phi, S, V, p)
    return mu_gl + dg, mu_gl, dg, mu_S, mu_V, chi_c, chi_v


def tc_pair_differences(mu, mu_V, p: Params):
    """d_12 = mu_1 - mu_2 - rho_l mu_V (stoichiometric vapour), d_13 = mu_1 - mu_3."""
    return mu[0] - mu[1] - p.rho_l*mu_V, mu[0] - mu[2]


def tc_Q(chi_c, chi_v, p: Params):
    """Positive prefactors of the affinities, Eq. (tc_affinities):
       Q_c = a_c chi_eq [rho_m - rho_l (chi_c + chi_eq)/2],
       Q_e = a_v chi_sat [rho_l - rho_g (chi_v + chi_sat)/2].
    Mass fractions are evaluated on [0, 1] (any bounded ell >= 0 keeps the energy law)."""
    cc = np.clip(chi_c, 0.0, 1.0)
    cv = np.clip(chi_v, 0.0, 1.0)
    Qc = p.tc_a_c*p.chi_c_eq*(p.rho_m - 0.5*p.rho_l*(cc + p.chi_c_eq))
    Qe = p.tc_a_v*p.chi_v_sat*(p.rho_l - 0.5*p.rho_g*(cv + p.chi_v_sat))
    return np.maximum(Qc, p.tc_Q_floor), np.maximum(Qe, p.tc_Q_floor)


def tc_onsager(chi_c, chi_v, phi, fixed_mineral, p: Params):
    """Onsager coefficients ell_e, ell_c >= 0 (calibrated in the sharp-interface limit).

    pointwise: ell_e = R_lg/Q_e, ell_c = R_lm (chi/chi_eq + 1)/Q_c, which gives
               gamma*f (linear law) and exactly gamma*r with the quadratic law
               r = R_lm((chi/chi_eq)^2 - 1).
    sharp:     l-g: E(beta) 3 Q_e/(tau k) = (g/k) R_lg, beta = 2 tau g ell_e.
               l-m: the pointwise coefficient is already exact in the sharp
               limit (no capillary mobility of the crystal, J_0 = 1/beta)."""
    Qc, Qe = tc_Q(chi_c, chi_v, p)
    R_prec_eff = p.R_prec*(np.clip(chi_c, 0.0, 1.0)/p.chi_c_eq + 1.0)
    ell_c = R_prec_eff/Qc
    if p.tc_calibration == "pointwise":
        ell_e = p.R_evap/Qe
    elif p.tc_calibration == "sharp":
        if p.R_evap <= 0.0:
            ell_e = np.zeros_like(Qe)
        else:
            tau = 1.0/p.mobility
            k = np.sqrt(p.c_l + p.c_g)
            g = p.interface_weight*k
            Et = (g/k)*p.R_evap*tau*k/(3.0*Qe)
            ell_e = tc_beta_from_E(Et)/(2.0*tau*g)
    else:
        raise ValueError(f"unknown tc_calibration '{p.tc_calibration}'")
    return ell_e, ell_c


def tc_exchange_coefficients(phi, chi_c, chi_v, fixed_mineral, p: Params):
    """Exchange coefficients of the immobile crystal, Eq. (pf_exchange_coeffs):
       capillary part only on the liquid-gas pair, Hcap_12 = mobility/(2 eps)
       (= 1/(2 tau lambda)); reaction parts K_12/eps^2, K_13/eps^2; nothing on 2-3."""
    if p.tc_capillary_pairs != "fluid":
        raise ValueError(
            "tc_capillary_pairs must be 'fluid': with separate brine water and vapour, "
            "capillary exchange with the mineral would convert liquid into gas without "
            "releasing its water (manuscript: immobile crystal).")
    eps = p.eps_if
    hcap = p.mobility/(2.0*eps)
    z = np.zeros_like(phi[0])
    if not tc_chemistry_active(p):
        return hcap, z, z
    ell_e, ell_c = tc_onsager(chi_c, chi_v, phi, fixed_mineral, p)
    k12 = np.sqrt(max(p.c_l + p.c_g, 0.0))
    k13 = np.sqrt(max(p.c_l + p.c_m, 0.0))
    K12 = p.interface_weight*eps*k12*np.abs(phi[0]*phi[1])*ell_e/eps**2
    K13 = p.interface_weight*eps*k13*np.abs(phi[0]*phi[2])*ell_c/eps**2
    return hcap, K12, K13


def tc_admissibility(hcap, K12, K13, d12, d13, phi, S, V, rho, fixed_mineral, p: Params, dt):
    """State-dependent, nonnegative scaling of the exchange coefficients
    (the energy law admits it; each factor is applied to a symmetric pair):
      * inert substrate: K13 = 0 where precipitation would dissolve the
        substrate (d13 < 0 and phi_3 <= substrate);
      * salt availability: growth (d13 > 0) limited so that rho_m dt K13 d13/rho
        does not exceed the dissolved salt S - rho_m phi_3;
      * vapour availability: condensation (d12 < 0) limited so that
        rho_l dt H12 |d12|/rho does not exceed the vapour V.
    Returns the capillary coefficient as a field and the scaled K12, K13."""
    H12cap = hcap*np.ones_like(phi[0])
    if not tc_chemistry_active(p):
        return H12cap, K12, K13
    if p.tc_inert_substrate:
        K13 = np.where((d13 < 0.0) & (phi[2] <= fixed_mineral + 1.0e-12), 0.0, K13)
    X = np.maximum(S - p.rho_m*phi[2], 0.0)
    need = p.rho_m*dt*K13*np.maximum(d13, 0.0)/rho
    K13 = K13*np.where(need > X, X/np.maximum(need, 1e-300), 1.0)
    need_v = p.rho_l*dt*(H12cap + K12)*np.maximum(-d12, 0.0)/rho
    Vp = np.maximum(V, 0.0)
    th = np.where(need_v > Vp, Vp/np.maximum(need_v, 1e-300), 1.0)
    # phase availability: an exchange converts at most the volume of the
    # donor phase that is present (evaporation needs liquid, condensation gas,
    # precipitation liquid). Without it the stoichiometric vapour term would
    # "evaporate" liquid in bulk gas where phi_1 ~ 0 and create water.
    rate12 = (H12cap + K12)*np.abs(d12)*dt/rho
    donor12 = np.where(d12 > 0.0, np.maximum(phi[0], 0.0), np.maximum(phi[1], 0.0))
    th = th*np.where(rate12 > donor12, donor12/np.maximum(rate12, 1e-300), 1.0)
    rate13 = K13*np.maximum(d13, 0.0)*dt/rho
    l1 = np.maximum(phi[0], 0.0)
    K13 = K13*np.where(rate13 > l1, l1/np.maximum(rate13, 1e-300), 1.0)
    return H12cap*th, K12*th, K13


def tc_E_beta(beta):
    """Enhancement factor E(beta) = 1/(6 J(beta)), Eq. (tc_enhancement)."""
    b = np.asarray(beta, dtype=float)
    out = np.empty_like(b)
    small = b < 1e-6
    out[small] = 1.0/(6.0*(1.0/6.0 - b[small]/30.0))
    bb = b[~small]
    I0 = 4.0/np.sqrt(bb*(bb + 4.0))*np.arctanh(np.sqrt(bb/(bb + 4.0)))
    out[~small] = bb/(6.0*(1.0 - I0))
    return out




def tc_beta_from_E(Et):
    """Invert E(beta) (monotone, E(0)=1) by bisection."""
    Et = np.maximum(np.asarray(Et, dtype=float), 1.0)
    lo = np.zeros_like(Et); hi = np.full_like(Et, 8.0)
    while np.any(tc_E_beta(hi) < Et):
        hi = np.where(tc_E_beta(hi) < Et, 2.0*hi, hi)
    for _ in range(60):
        mid = 0.5*(lo + hi)
        low = tc_E_beta(mid) < Et
        lo = np.where(low, mid, lo); hi = np.where(low, hi, mid)
    return 0.5*(lo + hi)




def tc_gl_energy(phi, p: Params, dx, dy):
    """E_GL with face-difference gradients (exact derivative -eps L_h phi)."""
    W, _ = W_dW(phi, p)
    E = float(np.sum(W))/p.eps_if
    for i in range(3):
        E += 0.5*p.eps_if*(float(np.sum(np.diff(phi[i], axis=1)**2))/dx**2
                           + float(np.sum(np.diff(phi[i], axis=0)**2))/dy**2)
    return E*dx*dy




def harmonic_dirichlet_form(coeff, u, dx, dy):
    """sum over faces of a_f |grad u|^2 dx dy with harmonic face means
    (the quadratic form of build_harmonic_flux_matrix)."""
    a = np.maximum(coeff, 0.0)
    def hm(a1, a2):
        s = a1 + a2
        return np.where(s > 0.0, 2.0*a1*a2/np.where(s > 0.0, s, 1.0), 0.0)
    fx = hm(a[:, :-1], a[:, 1:])*(np.diff(u, axis=1)/dx)**2
    fy = hm(a[:-1, :], a[1:, :])*(np.diff(u, axis=0)/dy)**2
    return (float(np.sum(fx)) + float(np.sum(fy)))*dx*dy




def _spd_solve(A, b, x0):
    """Solve the SPD species system A x = b by Jacobi-preconditioned CG with a
    warm start (A = diag(storage) - dt L_h is strongly diagonally dominant,
    so a few iterations suffice). Falls back to a direct solve if CG does not
    reach the tolerance. The tolerance is tight enough that the conservation
    error of S and M stays at round-off level."""
    d = A.diagonal()
    Minv = spla.LinearOperator(A.shape, matvec=lambda v: v/d)
    try:
        x, info = spla.cg(A, b, x0=x0, rtol=1.0e-13, atol=0.0, maxiter=500, M=Minv)
    except TypeError:                     # SciPy < 1.12 uses tol=
        x, info = spla.cg(A, b, x0=x0, tol=1.0e-13, maxiter=500, M=Minv)
    if info != 0:
        x = spla.spsolve(A.tocsc(), b)
    return x




def tc_density(phi, p: Params):
    """Mixture density rho(Phi) = rho_l phi_1 + rho_g phi_2 + rho_m phi_3 (Eq. rho_pf),
    floored at a small positive value against round-off overshoots."""
    return np.maximum(p.rho_l*phi[0] + p.rho_g*phi[1] + p.rho_m*phi[2],
                      1.0e-3*min(p.rho_l, p.rho_g, p.rho_m))




def tc_salt_projection(phi, S, fixed_mineral, p: Params):
    """Numerical constraint: where the phase step left S - rho_m phi_3 < 0,
    return the excess mineral (never below the substrate) to the fluids in
    proportion to their shares. Its energy change is recorded as W_con."""
    X = S - p.rho_m*phi[2]
    bad = X < 0.0
    if not np.any(bad):
        return phi
    m = phi[2].copy()
    m[bad] = np.maximum(m[bad] + X[bad]/p.rho_m, np.minimum(fixed_mineral[bad], m[bad]))
    return set_mineral_field(phi, m, p)




class TCOperators:
    """Stabilised semi-implicit operator for rho(Phi) d_t phi = F (Eq. reduced_phase).

    With the explicit exchange rate F^n, the increment Delta = phi^{n+1} - phi^n solves

        [ diag(rho^n) - dt c L_h + dt c (S/eps^2) (I - 1 1^T/N) ] Delta = dt F^n,
        c = mobility + sigma,

    where sigma >= the largest effective diffusivity 2 eps sum_j K_ij/eps^2
    of the reaction channel and S is the solver's linear stabilisation. The
    rank-one term leaves the uniform mode unstabilised, so reaction-driven
    volume changes are not damped; it is handled by Sherman-Morrison with one
    extra back-substitution. The same operator acts on all three components
    and sum_i F_i = 0, hence sum_i Delta_i = 0 exactly (simplex preserved).

    The matrix depends on rho^n; it is refactorised when rho has changed by
    more than tc_refactor_tol (relative, max norm) since the last
    factorisation, or when sigma leaves [0.25, 1] x its factorised value.
    Between refactorisations the lagged rho is a positive-definite metric,
    so every step is still a dissipative step of a gradient flow.
    """
    def __init__(self, p: Params, dx, dy, dt, S_stab):
        self.p, self.dx, self.dy, self.dt, self.S = p, dx, dy, dt, S_stab
        self.L = build_fvm_diffusion_matrix(p.nx, p.ny, dx, dy, coeff=1.0).tocsc()
        self.N = p.nx*p.ny
        self.sigma = None
        self.rho_f = None
        self.n_factor = 0

    def _factor(self, rho, sigma):
        p = self.p
        c = p.mobility + sigma
        diag = rho.ravel() + self.dt*c*self.S/(p.eps_if**2)
        B = (sp.diags(diag) - self.dt*c*self.L).tocsc()
        self.solveB = spla.factorized(B)
        # Sherman-Morrison data for A = B - beta 1 1^T, beta = dt c S/(eps^2 N)
        self.beta = self.dt*c*self.S/(p.eps_if**2*self.N)
        self.w = self.solveB(np.ones(self.N))
        self.denom = 1.0 - self.beta*float(np.sum(self.w))
        self.sigma = sigma
        self.rho_f = rho.copy()
        self.n_factor += 1

    def prepare(self, rho, sigma_needed):
        if (self.rho_f is None
                or sigma_needed > self.sigma or sigma_needed < 0.25*self.sigma
                or float(np.max(np.abs(rho - self.rho_f)/rho)) > self.p.tc_refactor_tol):
            self._factor(rho, 1.5*sigma_needed if sigma_needed > 0 else 0.0)

    def solve_scalar(self, r):
        """y = A^{-1}(dt r) for one pair rate r (Sherman-Morrison as in increment)."""
        p = self.p
        y = self.solveB((self.dt*r).ravel())
        y = y + self.w*(self.beta*float(np.sum(y))/self.denom)
        return y.reshape(p.ny, p.nx)

    def increment(self, F):
        p = self.p
        out = np.empty_like(F)
        for i in range(3):
            b = (self.dt*F[i]).ravel()
            y = self.solveB(b)
            y = y + self.w*(self.beta*float(np.sum(y))/self.denom)
            out[i] = y.reshape(p.ny, p.nx)
        out -= np.sum(out, axis=0, keepdims=True)/3.0      # round-off only
        return out





def tc_species_update(phi_new, S_old, V_old, y12, p: Params, dt, dx, dy, guess=None):
    """Backward-Euler species step, Eqs. (reduced_salt)-(reduced_vapor):
        rho_l phi1~ chi_c - dt L_h[D_c rho_l phi_1^+] chi_c = S^n - rho_m phi_3^{n+1},
        rho_g phi2~ chi_v - dt L_h[D_v rho_g phi_2^+] chi_v (+ reservoir) = V^n + rho_l y12,
    with y12 the liquid volume converted into gas in this step (evaporation
    source; negative for condensation). Harmonic face means; the optional
    Dirichlet reservoir chi_v = chi_v_ambient on the top boundary adds
    2 a_top/dy^2 to the diagonal of the top row. Conserves S exactly and the
    water inventory up to the reservoir exchange."""
    ny, nx = phi_new.shape[1:]
    phi1t, phi2t = _tc_weights(phi_new, p)
    a_c = p.Dc*p.rho_l*np.maximum(phi_new[0], 0.0)
    a_v = p.tc_Dv*p.rho_g*np.maximum(phi_new[1], 0.0)
    Lc = build_harmonic_flux_matrix(nx, ny, dx, dy, a_c)
    Lv = build_harmonic_flux_matrix(nx, ny, dx, dy, a_v)
    Ac = (sp.diags((p.rho_l*phi1t).ravel()) - dt*Lc).tocsr()
    rhs_v = V_old + p.rho_l*y12
    clipped = float(np.sum(np.minimum(rhs_v, 0.0)))*dx*dy
    rhs_v = np.maximum(rhs_v, 0.0)
    diag_v = (p.rho_g*phi2t).ravel().copy()
    use_res = p.tc_vapour_reservoir and tc_chemistry_active(p)
    btop = np.zeros((ny, nx))
    if use_res:
        btop[-1, :] = 2.0*a_v[-1, :]/dy**2          # boundary face at distance dy/2
        diag_v += dt*btop.ravel()
        rhs_v = rhs_v + dt*btop*p.tc_chi_v_ambient
    Av = (sp.diags(diag_v) - dt*Lv).tocsr()
    g_c = None if guess is None else guess[0].ravel()
    g_v = None if guess is None else guess[1].ravel()
    chi_c = _spd_solve(Ac, (S_old - p.rho_m*phi_new[2]).ravel(), g_c).reshape(ny, nx)
    chi_v = _spd_solve(Av, rhs_v.ravel(), g_v).reshape(ny, nx)
    S_new = p.rho_l*phi1t*chi_c + p.rho_m*phi_new[2]
    V_new = p.rho_g*phi2t*chi_v
    D_diff = 0.0
    W_bdry = 0.0
    inflow = 0.0
    if tc_chemistry_active(p):
        D_diff = (p.tc_a_c*harmonic_dirichlet_form(a_c, chi_c, dx, dy)
                  + p.tc_a_v*harmonic_dirichlet_form(a_v, chi_v, dx, dy))
        if use_res:
            jump = p.tc_chi_v_ambient - chi_v
            inflow = dt*float(np.sum(btop*jump))*dx*dy
            mu_inf = float(tc_dpsi_v(p.tc_chi_v_ambient, p))
            W_bdry = mu_inf*inflow
            D_diff += p.tc_a_v*float(np.sum(btop*jump**2))*dx*dy
    return chi_c, chi_v, S_new, V_new, D_diff, W_bdry, inflow, clipped


_TC_OPS = {}


def one_step_tc(phi, chi_c, chi_v, p: Params, ops: Operators, fixed_mineral, lock_mask=None):
    """One step of the TC exchange law with separate brine water and vapour.

    1. potentials mu^n and mu_V^n at (phi^n, S^n, V^n);
    2. pair differences d12 (with -rho_l mu_V), d13; admissibility factors;
    3. per-pair increments y = A^{-1}(dt H d) with the stabilised operator
       (TCOperators): Delta phi_1 = -y12 - y13, Delta phi_2 = y12, Delta phi_3 = y13,
       so the liquid-to-gas volume y12 is known exactly;
    4. salt projection (numerical constraint, W_con);
    5. species step with the vapour source rho_l y12 and the optional reservoir.
    Energy: D_phase = sum (y12 d12 + y13 d13)/dt, split into capillary and
    reaction parts; water: the vapour gains exactly the water rho_l y12 lost by
    the liquid, so total water changes only by the reservoir inflow and by
    (rho_m - rho_l) y13 at the liquid-mineral interface.
    """
    global _ENERGY_STAGES
    dx, dy, dt = ops.dx, ops.dy, ops.dt
    cell = dx*dy
    tcops = getattr(ops, "_tc_ops", None)
    if tcops is None or tcops.N != p.nx*p.ny or tcops.dt != dt:
        tcops = TCOperators(p, dx, dy, dt, ops.S)
        ops._tc_ops = tcops
    _TC_OPS.clear()
    _TC_OPS[id(ops)] = tcops

    S, V = tc_inventories(phi, chi_c, chi_v, p)
    E0 = sum(tc_total_energy(phi, S, V, p, dx, dy))
    W0 = float(np.sum(tc_total_water_density(phi, S, V, p)))*cell
    mu, mu_gl, dg, mu_S, mu_V, chi_c_n, chi_v_n = tc_potentials(phi, S, V, p, dx, dy)
    d12, d13 = tc_pair_differences(mu, mu_V, p)
    rho = tc_density(phi, p)
    hcap, K12, K13 = tc_exchange_coefficients(phi, chi_c_n, chi_v_n, fixed_mineral, p)
    H12cap, K12, K13 = tc_admissibility(hcap, K12, K13, d12, d13, phi, S, V, rho,
                                        fixed_mineral, p, dt)

    d12cap = d12
    if p.tc_volume_constraint:
        # Rubinstein-Sternberg multiplier in the rho-weighted metric (Sec. B.5)
        wgt = H12cap/rho
        d12cap = d12 - float(np.sum(wgt*d12))/max(float(np.sum(wgt)), 1e-300)

    sigma = 2.0*p.eps_if*float(np.max(K12 + K13))
    tcops.prepare(rho, sigma)
    y12cap = tcops.solve_scalar(H12cap*d12cap)
    if p.tc_volume_constraint:
        w = H12cap/rho
        y12cap -= float(np.sum(y12cap))/max(float(np.sum(w)), 1e-300)*w
    y12rx = tcops.solve_scalar(K12*d12) if np.any(K12) else np.zeros_like(d12)
    y13 = tcops.solve_scalar(K13*d13) if np.any(K13) else np.zeros_like(d13)
    y12 = y12cap + y12rx
    new_phi = np.stack([phi[0] - y12 - y13, phi[1] + y12, phi[2] + y13])

    D_cap = float(np.sum(y12cap*d12))*cell/dt
    D_rx = float(np.sum(y12rx*d12 + y13*d13))*cell/dt
    D_phase = D_cap + D_rx

    W_con = 0.0
    water_proj = 0.0
    if tc_chemistry_active(p) and np.any(S - p.rho_m*new_phi[2] < 0.0):
        E_before = sum(tc_total_energy(new_phi, S, V + p.rho_l*y12, p, dx, dy))
        Wp0 = float(np.sum(tc_total_water_density(new_phi, S, V, p)))*cell
        new_phi = tc_salt_projection(new_phi, S, fixed_mineral, p)
        W_con = sum(tc_total_energy(new_phi, S, V + p.rho_l*y12, p, dx, dy)) - E_before
        water_proj = float(np.sum(tc_total_water_density(new_phi, S, V, p)))*cell - Wp0

    (new_chi_c, new_chi_v, S_new, V_new, D_diff, W_bdry, inflow,
     clipped) = tc_species_update(new_phi, S, V, y12, p, dt, dx, dy,
                                  guess=(chi_c_n, chi_v_n))
    E1 = sum(tc_total_energy(new_phi, S_new, V_new, p, dx, dy))
    W1 = float(np.sum(tc_total_water_density(new_phi, S_new, V_new, p)))*cell

    _ENERGY_STAGES = {
        "tc": True,
        "E_old": E0, "E_new": E1,
        "D_cap": D_cap, "D_rx": D_rx, "D_diff": D_diff,
        "D_phase": D_phase, "W_con": W_con, "W_bdry": W_bdry,
        "water_change": W1 - W0,
        "water_inflow": inflow,
        "water_lm": (p.rho_m - p.rho_l)*float(np.sum(y13))*cell + water_proj,
        "water_clip": -clipped,
    }
    return new_phi, new_chi_c, new_chi_v, lock_mask


class TCEnergyBudget:
    """Discrete energy law of the TC formulation (energy-law theorem, open top):
        E_h(t) - E_h(0) = -int D + int W_con + int W_bdry + residual,
    D = D_phase + D_diff (D_phase = sum (y12 d12 + y13 d13)/dt split exactly into
    D_cap + D_rx), W_con the salt projection, W_bdry = mu_V(chi_ambient) x vapour
    inflow from the reservoir. Also accumulates the water balance:
        W(t) - W(0) = inflow + (rho_m - rho_l) int y13 + clip + err."""

    KEYS = ("D", "Wr", "Wdep", "residual", "D_cap", "D_rx", "D_diff", "W_bdry",
            "water_change", "water_inflow", "water_lm", "water_clip")

    def __init__(self, E_init, p: Params, prior=None):
        self.p = p
        self.E = E_init
        self.E0 = E_init
        self.cum = {k: 0.0 for k in self.KEYS}
        if prior:
            for k in self.KEYS:
                self.cum[k] = float(prior.get(f"budget_{k}_cum", 0.0))
            self.E0 = float(prior.get("budget_E0", E_init))
        self._last_save = None
        self.max_increase = 0.0
        # The linearly stabilized scheme does not guarantee D_cap, D_rx >= 0
        # step by step (A^{-1} diag(H) is not symmetric for spatially varying
        # H); track the most negative per-step value of each.
        self.min_D_cap = float("inf")
        self.min_D_rx = float("inf")
        if prior:
            self.max_increase = float(prior.get("tc_max_energy_increase", 0.0))
            self.min_D_cap = float(prior.get("tc_min_D_cap_step", float("inf")))
            self.min_D_rx = float(prior.get("tc_min_D_rx_step", float("inf")))

    def update(self, stages):
        dt = self.p.dt
        D = stages["D_phase"] + stages["D_diff"]
        self.cum["D"] += dt*D
        self.cum["D_cap"] += dt*stages["D_cap"]
        self.cum["D_rx"] += dt*stages["D_rx"]
        self.cum["D_diff"] += dt*stages["D_diff"]
        self.cum["Wr"] += stages["W_con"]
        self.cum["W_bdry"] += stages.get("W_bdry", 0.0)
        for k in ("water_change", "water_inflow", "water_lm", "water_clip"):
            self.cum[k] += stages.get(k, 0.0)
        dE = stages["E_new"] - stages["E_old"]
        external = stages["W_con"] + stages.get("W_bdry", 0.0)
        self.cum["residual"] += dE - (-dt*D + external)
        self.max_increase = max(self.max_increase, dE - external)
        self.min_D_cap = min(self.min_D_cap, float(stages["D_cap"]))
        self.min_D_rx = min(self.min_D_rx, float(stages["D_rx"]))
        self.E = stages["E_new"]

    def record(self, d, time):
        for k in self.KEYS:
            d[f"budget_{k}_cum"] = self.cum[k]
        d["budget_E0"] = self.E0
        d["tc_formulation"] = 1.0
        d["tc_max_energy_increase"] = self.max_increase
        d["tc_min_D_cap_step"] = self.min_D_cap if np.isfinite(self.min_D_cap) else 0.0
        d["tc_min_D_rx_step"] = self.min_D_rx if np.isfinite(self.min_D_rx) else 0.0
        scale = max(abs(self.cum["D"]) + abs(self.cum["Wr"]) + abs(self.cum["W_bdry"]), self.p.eps)
        d["budget_residual_rel"] = self.cum["residual"]/scale
        wc = self.cum
        d["water_balance_error"] = wc["water_change"] - wc["water_inflow"] - wc["water_lm"] - wc["water_clip"]
        if self._last_save is None:
            for k in ("D", "Wr", "Wdep", "dEdt"):
                d[f"budget_{k}_rate"] = float("nan")
        else:
            t0, cum0, E_prev = self._last_save
            dt_int = max(time - t0, self.p.eps)
            for k in ("D", "Wr", "Wdep"):
                d[f"budget_{k}_rate"] = (self.cum[k] - cum0[k])/dt_int
            d["budget_dEdt_rate"] = (self.E - E_prev)/dt_int
        self._last_save = (time, dict(self.cum), self.E)



def one_step(phi, chi_c, chi_v, p: Params, ops: Operators, fixed_mineral,
             lock_mask=None):
    if p.formulation == "tc":
        return one_step_tc(phi, chi_c, chi_v, p, ops, fixed_mineral, lock_mask)
    if p.reaction_only_interfaces and not p.exact_substrate_lock:
        return one_step_reaction_only(phi, chi_c, chi_v, p, ops, fixed_mineral,
                                      lock_mask)
    return one_step_legacy(phi, chi_c, chi_v, p, ops, fixed_mineral, lock_mask)


def set_mineral_field(phi, mineral, p: Params):
    """Set phi_m = mineral exactly; the fluids fill 1 - mineral in proportion."""
    out = phi.copy()
    fluid = 1.0 - mineral                      # exact simplex, no clamp
    pos_l = np.maximum(out[0], 0.0)            # shares from positive parts
    pos_g = np.maximum(out[1], 0.0)
    fsum = pos_l + pos_g
    share_l = np.where(fsum > p.eps, pos_l/np.maximum(fsum, p.eps), 0.0)
    share_l = np.clip(share_l, 0.0, 1.0)
    out[0] = fluid*share_l
    out[1] = fluid - out[0]
    out[2] = mineral
    return out


def one_step_reaction_only(phi, chi_c, chi_v, p: Params, ops: Operators,
                           fixed_mineral, mineral=None):
    """One time step with reaction-only interface motion and conservative salt.

    State carried between steps in ``mineral`` (the slot previously used for
    the ratchet lock mask): the mineral phase field m = substrate + precipitate.

    1. Reaction sources from the old state; q_m is capped by the dissolved
       salt locally available (forming dm of mineral consumes rho_m*dm salt).
    2. Mineral update by the reaction ONLY:
           m^{n+1} = min(m^n + dt q_m/eps^2, 1)      (no Allen-Cahn term)
       With q_m ~ phi_l*phi_m this is a logistic law that translates a
       tanh profile rigidly, i.e. the l-m interface moves with the reaction
       velocity and keeps its diffuse profile; the substrate (q_m = 0 away
       from liquid) and every g-m interface are stationary (nu_gm = 0).
    3. Semi-implicit Allen-Cahn solve for the fluids; phi_m is then set to
       m^{n+1} and the fluids fill 1 - m^{n+1} in proportion.
    4. Liquid area constraint: sum(phi_l) is set to its old value minus the
       liquid removed by evaporation and by precipitation, via the nonlocal
       correction on the l-g interface. This removes the curvature-driven
       area loss of Allen-Cahn while keeping the capillary shape relaxation.
    5. Conservative salt update with sink rho_m*dm/dt (exact salt budget).
    """
    dt, S = ops.dt, ops.S
    eps2 = p.eps_if*p.eps_if
    m_old = fixed_mineral.copy() if mineral is None else mineral

    q = reactions(phi, chi_c, chi_v, p)
    q_g = q[1]
    q_m = np.minimum(q[2], np.maximum(eps2*phi[0]*chi_c/(p.rho_m*dt), 0.0))

    m_new = np.minimum(np.maximum(m_old + dt*q_m/eps2, fixed_mineral), 1.0 - 2.0*p.eps)
    dm = m_new - m_old
    q_m_eff = eps2*dm/dt

    force = constrained_force(phi, p)
    q_eff = np.stack([-q_g - q_m_eff, q_g, q_m_eff])
    new_phi = np.empty_like(phi)
    for i in range(2):
        rhs = (
            phi[i]
            - dt*p.mobility/eps2*(force[i] - S*phi[i])
            + dt*q_eff[i]/eps2
        )
        new_phi[i] = ops.solve_phi(rhs.ravel()).reshape(p.ny, p.nx)
    new_phi[2] = phi[2]
    # Reaction increment as the step actually applies it: evaporation moves
    # liquid to gas; the new mineral dm displaces the fluids in proportion to
    # their local shares (set_mineral_field below).
    fs = np.maximum(phi[0] + phi[1], p.eps)
    d_reaction = np.stack([
        -dt*q_g/eps2 - dm*phi[0]/fs,
        dt*q_g/eps2 - dm*phi[1]/fs,
        dm,
    ])
    new_phi[0] = np.maximum(new_phi[0], 0.0)
    new_phi[1] = np.maximum(new_phi[1], 0.0)
    new_phi = set_mineral_field(new_phi, m_new, p)

    # Liquid removed this step: evaporation, plus the liquid share of the
    # newly formed mineral.
    old_fsum = np.maximum(phi[0] + phi[1], p.eps)
    liquid_to_mineral = float(np.sum(dm*phi[0]/old_fsum))
    target = float(np.sum(phi[0])) - dt*float(np.sum(q_g))/eps2 - liquid_to_mineral
    new_phi = enforce_liquid_volume(new_phi, target, p)
    new_phi[2] = m_new
    phi_before_deposit = new_phi.copy()

    new_chi_c = conservative_salt_update(phi[0], chi_c, new_phi[0],
                                         q_m_eff, p, ops)

    # Dry-out: salt still dissolved in cells whose liquid has vanished is
    # deposited as precipitate (rho_m salt per unit mineral), taking the
    # volume from the gas. If a cell has no room left, the remainder is
    # passed on to its neighbours. Exactly salt-conserving.
    dry = new_phi[0] < p.salt_deposit_liquid
    if np.any(dry):
        u_dep = np.where(dry, new_phi[0]*new_chi_c, 0.0)
        new_chi_c = np.where(dry, 0.0, new_chi_c)
        room = np.maximum(new_phi[1], 0.0)
        for _ in range(200):
            if not np.any(u_dep > 0.0):
                break
            dm_dep = np.minimum(u_dep/p.rho_m, room)
            m_new = m_new + dm_dep
            room = room - dm_dep
            new_phi[1] = new_phi[1] - dm_dep
            u_dep = u_dep - p.rho_m*dm_dep
            u_dep = np.where(u_dep > 1.0e-15, u_dep, 0.0)
            if not np.any(u_dep > 0.0):
                break
            # pass the remainder to the 4-neighbours (no-flux at the walls)
            nE = np.zeros_like(u_dep); nE[:, :-1] = 1.0
            nW = np.zeros_like(u_dep); nW[:, 1:] = 1.0
            nN = np.zeros_like(u_dep); nN[:-1, :] = 1.0
            nS = np.zeros_like(u_dep); nS[1:, :] = 1.0
            share = u_dep/(nE + nW + nN + nS)
            moved = np.zeros_like(u_dep)
            moved[:, 1:] += (share*nE)[:, :-1]
            moved[:, :-1] += (share*nW)[:, 1:]
            moved[1:, :] += (share*nN)[:-1, :]
            moved[:-1, :] += (share*nS)[1:, :]
            u_dep = moved
        new_phi[2] = m_new
        if np.any(u_dep > 0.0):
            # no room anywhere nearby: keep it dissolved in the local liquid
            new_chi_c = new_chi_c + u_dep/np.maximum(new_phi[0], p.salt_storage_floor)

    global _ENERGY_STAGES
    # Relaxation = every non-reactive change of the phase fields in this
    # step: the Allen-Cahn solve together with its discrete constraints
    # (fluids filling 1 - m, the liquid-area multiplier, positivity). Its
    # mineral row is zero, since the mineral changes only by dm.
    _ENERGY_STAGES = {
        "relax": phi_before_deposit - phi - d_reaction,
        "reaction": d_reaction,
        "phi_before_deposit": phi_before_deposit,
    }

    new_chi_v = vapour_update_legacy(phi, chi_c, chi_v, new_phi, p, ops,
                                     fixed_mineral)
    return new_phi, new_chi_c, new_chi_v, m_new


def one_step_legacy(phi, chi_c, chi_v, p: Params, ops: Operators, fixed_mineral,
                    lock_mask=None):
    dt, S = ops.dt, ops.S

    force = constrained_force(phi, p)
    q = reactions(phi, chi_c, chi_v, p)
    if p.salt_conservative:
        # Mineral can only form from dissolved salt that exists: forming
        # d(phi_m) = dt*q_m/eps^2 consumes rho_m*d(phi_m) of salt, so cap
        # q_m by the salt locally available in this step.
        q_m_avail = (p.eps_if*p.eps_if)*phi[0]*chi_c/(p.rho_m*dt)
        q_m_capped = np.minimum(q[2], np.maximum(q_m_avail, 0.0))
        q = np.stack([-q[1] - q_m_capped, q[1], q_m_capped])

    # Semi-implicit phase-field update.
    new_phi = np.empty_like(phi)
    for i in range(3):
        rhs = (
            phi[i]
            - dt*p.mobility/(p.eps_if*p.eps_if)*(force[i] - S*phi[i])
            + dt*q[i]/(p.eps_if*p.eps_if)
        )
        new_phi[i] = ops.solve_phi(rhs.ravel()).reshape(p.ny, p.nx)
    d_reaction_l = dt*q/(p.eps_if*p.eps_if)

    new_phi -= (np.sum(new_phi, axis=0, keepdims=True)-1.0)/3.0
    new_phi = project_simplex(new_phi, p.eps)

    # --- Irreversible-precipitate lock (Q1 fix) ---------------------------
    # apply_substrate_lock() only pins the *original* substrate footprint,
    # so freshly precipitated mineral (formed away from that footprint) is
    # still a free, non-conserved Allen-Cahn field and can lose area again
    # via ordinary curvature relaxation (Gibbs-Thomson-type shrinkage of the
    # newly formed, highly curved gas-mineral boundary) even after the
    # local precipitation reaction q_m has switched off. The sharp-interface
    # model imposes nu_gm = 0: the gas-mineral interface is
    # stationary once formed, since no reaction acts there. We enforce this
    # numerically with a ratcheting lock mask: any cell whose mineral
    # fraction has ever crossed the threshold is floored at that value from
    # then on, making precipitation (but not the liquid-mineral/liquid-gas
    # curvature terms elsewhere) effectively irreversible, consistent with
    # the model's own reaction law.
    if lock_mask is None:
        lock_mask = fixed_mineral
    new_phi = apply_substrate_lock(new_phi, lock_mask, p)
    if p.conserve_liquid_volume:
        new_phi = enforce_liquid_volume(new_phi, np.sum(phi[0]), p)

    global _ENERGY_STAGES
    _ENERGY_STAGES = {
        "relax": new_phi - phi - d_reaction_l,
        "reaction": d_reaction_l,
        "phi_before_deposit": None,
    }

    if p.lock_precipitate:
        grown = new_phi[2] > p.precipitate_lock_threshold
        new_lock_mask = np.where(grown, np.maximum(lock_mask, new_phi[2]), lock_mask)
    else:
        new_lock_mask = lock_mask

    phi_l, phi_g, _ = new_phi

    if p.salt_conservative:
        new_chi_c = conservative_salt_update(phi[0], chi_c, phi_l, q[2], p, ops)
        new_chi_v = vapour_update_legacy(phi, chi_c, chi_v, new_phi, p, ops, fixed_mineral)
        return new_phi, new_chi_c, new_chi_v, new_lock_mask

    active_c = np.maximum(phi_l, p.min_active_phase_for_scalar)
    active_v = np.maximum(phi_l + phi_g, p.min_active_phase_for_scalar)

    # Conservative scalar variables.
    u_c_old = phi[0]*chi_c
    u_v_old = (phi[0] + phi[1])*chi_v

    q_new = reactions(new_phi, chi_c, chi_v, p)
    q_evap, q_prec = q_new[1], q_new[2]

    rhs_uc = u_c_old - dt*0.50*q_prec
    rhs_uv = u_v_old + dt*0.40*q_evap

    if p.variable_scalar_diffusion:
        # Phase-weighted coefficients for div(a grad chi) type diffusion,
        # lagged in time. This is more faithful but slower.
        coeff_c = np.maximum(p.Dc*phi_l, 1.0e-12)
        coeff_v = np.maximum(p.Dw*phi_l + p.Dv*phi_g, 1.0e-12)
        u_c_new = ops.solve_scalar_uc(rhs_uc, coeff=coeff_c)
        u_v_new = ops.solve_scalar_uv(rhs_uv, coeff=coeff_v)
    else:
        # Fast denoised conservative update, matching the previous script.
        u_c_new = ops.solve_scalar_uc(rhs_uc, coeff=None)
        u_v_new = ops.solve_scalar_uv(rhs_uv, coeff=None)

    new_chi_c_raw = u_c_new/active_c
    new_chi_v_raw = u_v_new/active_v

    # Pointwise scalar change limiter.
    dc = np.clip(new_chi_c_raw - chi_c, -p.max_scalar_change_per_step, p.max_scalar_change_per_step)
    dv = np.clip(new_chi_v_raw - chi_v, -p.max_scalar_change_per_step, p.max_scalar_change_per_step)
    new_chi_c = np.clip(chi_c + dc, 0.0, 1.5)
    new_chi_v = np.clip(chi_v + dv, 0.0, 1.5)

    new_chi_c = smooth_scalar(new_chi_c, phi_l, p, ops.dx, ops.dy)
    new_chi_v = smooth_scalar(new_chi_v, phi_l + phi_g, p, ops.dx, ops.dy)

    # Mask inactive regions.
    new_chi_c[phi_l < p.min_active_phase_for_scalar] = 0.0
    new_chi_v[(phi_l + phi_g) < p.min_active_phase_for_scalar] = 0.0
    core = fixed_mineral > p.scalar_cutoff_in_mineral
    new_chi_c[core] = 0.0
    new_chi_v[core] = 0.0

    return new_phi, new_chi_c, new_chi_v, new_lock_mask


def one_step_rigid_wall_contact_angle(phi, chi_c, chi_v, p: Params,
                                      ops: RigidWallContactAngleOperators,
                                      fixed_mineral):
    """Advance the source-free Young-angle benchmark above a rigid wall.

    Used only by the optional --rigid-wall-benchmark comparison mode.
    """
    j0 = ops.j0
    u = np.clip(phi[0, j0:, :], p.eps, 1.0-p.eps)
    dW_l = 2.0*p.c_l*u*(1.0-u)*(1.0-2.0*u)
    g = 1.0-u
    dW_g = 2.0*p.c_g*g*(1.0-g)*(1.0-2.0*g)
    force = 0.5*(dW_l-dW_g)

    rhs = u - ops.dt*p.mobility/(p.eps_if*p.eps_if)*(force-ops.S*u)

    # Cubic wall energy g_w(u) with
    # gamma_gm - gamma_lm = gamma_lg cos(theta_Y).
    # The resulting natural boundary flux is added to the first fluid row.
    cos_theta = np.cos(np.deg2rad(p.equilibrium_contact_angle_deg))
    sigma_scale = np.sqrt(p.c_l+p.c_g)
    q_out = (
        sigma_scale*cos_theta*u[0, :]*(1.0-u[0, :])
        / p.eps_if
    )
    rhs[0, :] += ops.dt*p.mobility*q_out/ops.dy

    u_new = ops.solve(rhs.ravel()).reshape(ops.nyf, ops.nx)
    u_new = np.clip(u_new, p.eps, 1.0-p.eps)

    # Nonlocal correction preserves droplet area without changing the wall law.
    target = float(np.sum(u))
    weight = np.maximum(u_new*(1.0-u_new), 0.0)
    lo, hi = -1.0, 1.0

    def corrected(alpha):
        return np.clip(u_new+alpha*weight, p.eps, 1.0-p.eps)

    while np.sum(corrected(lo)) > target:
        lo *= 2.0
    while np.sum(corrected(hi)) < target:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if np.sum(corrected(mid)) < target:
            lo = mid
        else:
            hi = mid
    u_new = corrected(0.5*(lo+hi))

    new_phi = np.empty_like(phi)
    new_phi[0] = p.eps
    new_phi[1] = p.eps
    new_phi[2] = 1.0-2.0*p.eps
    new_phi[0, j0:, :] = u_new
    new_phi[1, j0:, :] = 1.0-u_new
    new_phi[2, j0:, :] = p.eps
    new_phi = project_simplex(new_phi, p.eps)
    return new_phi, np.zeros_like(chi_c), np.zeros_like(chi_v)


def save_checkpoint(outdir: Path, step, time, phi, chi_c, chi_v, lock_mask, fixed_mineral):
    """Persist the full solver state so a long run can be resumed later.

    Overwrites a single checkpoint.npz each time it is called (only the most
    recent state is needed to resume); the per-step snapshots/diagnostics.csv
    history are unaffected and keep accumulating.
    """
    np.savez_compressed(
        outdir/"checkpoint.npz",
        step=step, time=time,
        phi=phi, chi_c=chi_c, chi_v=chi_v,
        lock_mask=lock_mask, fixed_mineral=fixed_mineral,
    )


def load_checkpoint(outdir: Path):
    ck = outdir/"checkpoint.npz"
    if not ck.exists():
        return None
    data = np.load(ck)
    return {
        "step": int(data["step"]), "time": float(data["time"]),
        "phi": data["phi"], "chi_c": data["chi_c"], "chi_v": data["chi_v"],
        "lock_mask": data["lock_mask"], "fixed_mineral": data["fixed_mineral"],
    }


def tc_prepare(test: str, p: Params):
    """Fix the reference energies of the TC formulation from the initial state
    (deterministic, so identical on resume) and return the initial fields."""
    phi0, chi_c0, chi_v0, fixed0 = initialise(test, p)
    if p.tc_chi_v_ambient is None:
        w = np.maximum(phi0[1], 0.0)
        p.tc_chi_v_ambient = float(np.sum(w*chi_v0)/max(np.sum(w), p.eps))
    tc_set_reference_energies(p)
    return phi0, chi_c0, chi_v0, fixed0


def tc_parameter_report(p: Params):
    """Print the dimensionless groups that control the TC dynamics
    (manuscript), evaluated at the reference states.

    beta      = 2 tau g ell        (reaction/capillary mobility ratio)
    E(beta)   Kelvin enhancement of the curvature term on reactive interfaces
    tilt      tilt-only kinetic coefficient 3 Q/(tau k) vs the reaction R
    kelvin    capillary pressure sigma/R0 relative to the affinity scale Q
    """
    if not tc_chemistry_active(p):
        print("TC formulation: chemistry off (source-free benchmark); "
              f"capillary pairs={p.tc_capillary_pairs}, volume constraint={p.tc_volume_constraint}")
        return
    tau = 1.0/p.mobility
    cc = np.array([p.chi_c_eq]); cv = np.array([p.tc_chi_v_ambient])
    Qc, Qe = tc_Q(cc, cv, p)
    rows = []
    for name, R, Q, delta in (("evaporation", p.R_evap, float(Qe[0]), p.c_l + p.c_g),
                              ("precipitation", p.R_prec, float(Qc[0]), p.c_l + p.c_m)):
        k = np.sqrt(delta); g = p.interface_weight*np.sqrt(delta)
        if name == "precipitation":
            R = 2.0*R       # quadratic law: d r/d(chi/chi_eq) = 2 R at equilibrium
        ell = R/Q
        beta = 2.0*tau*g*ell
        E = float(tc_E_beta(np.array([beta]))[0])
        tilt = 3.0*Q/(tau*k)
        sigma = k/3.0
        if name == "precipitation":
            beta, E, tilt = float("inf"), float("inf"), 0.0   # no capillary mobility of the crystal
        rows.append((name, Q, ell, beta, E, tilt, R*g/k, sigma/p.droplet_radius/max(Q, 1e-30)))
    print("TC formulation (brine water + gas vapour, immobile crystal): calibration=%s, "
          "rho_l=%.3g, rho_g=%.3g, a_c=%.3g, a_v=%.3g, D_v=%.3g, reservoir=%s (chi_v_amb=%.4f)"
          % (p.tc_calibration, p.rho_l, p.rho_g, p.tc_a_c, p.tc_a_v, p.tc_Dv,
             p.tc_vapour_reservoir, p.tc_chi_v_ambient))
    # vapour-transport-limited time scale for the droplet: water rho_l*A_l must
    # leave through the gas with capacity rho_g*(chi_sat - chi_amb) and diffusivity D_v
    t_vap = p.rho_l*p.droplet_radius**2/max(p.tc_Dv*p.rho_g*(p.chi_v_sat - p.tc_chi_v_ambient), 1e-30)
    print(f"  vapour-transport time scale rho_l R0^2/(D_v rho_g (chi_sat - chi_amb)) = {t_vap:.3g}")
    print("  %-14s %9s %9s %9s %8s %12s %12s %12s" % ("channel", "Q", "ell", "beta", "E(beta)",
                                                    "tilt coeff", "(g/k) R", "sigma/(R0 Q)"))
    for r in rows:
        print("  %-14s %9.3g %9.3g %9.3g %8.3g %12.3g %12.3g %12.3g" % r)
    print("  (tilt coeff > (g/k) R: the 'sharp' calibration is infeasible for that channel;"
          " sigma/(R0 Q) >~ 1: curvature (Kelvin) competes with the chemical affinity)")
    # Interface Peclet number of the salt: the sharp-interface limit needs
    # the salt boundary layer D_c/V to be wider than the diffuse layer.
    rh = p.tc_chi_v_ambient/p.chi_v_sat
    V_kin = p.R_evap*max(1.0 - rh, 0.0)/(0.5*(p.rho_l + p.rho_g))
    Pe = p.eps_if*V_kin/max(p.Dc, 1e-30)
    L_diff = np.sqrt(p.Dc*p.steps*p.dt)
    print(f"  salt: D_c = {p.Dc:.3g}; kinetic interface speed V ~ R_evap(1-RH)/rho_bar = {V_kin:.3g}; "
          f"interface Peclet lambda V/D_c = {Pe:.3g}; diffusion length sqrt(D_c t_f)/lambda = "
          f"{L_diff/p.eps_if:.3g}")
    if Pe > 1.0:
        print(f"  [warning] lambda V/D_c > 1: the salt layer is thinner than the diffuse interface. "
              f"Salt is left behind on the gas side of the receding layer (chi_c > 1 there) and the "
              f"rates depend on lambda. Need D_c > {p.eps_if*V_kin:.3g} for lambda V/D_c < 1.")
    # Raoult-Kelvin arrest estimate at the initial radius (H = 1/R0), see
    # tc_arrest_chi_c(); the actual arrest uses the current curvature.
    H0 = 1.0/p.droplet_radius
    chi_star = tc_arrest_chi_c(p.tc_chi_v_ambient, H0, p)
    chi_star_sat = tc_arrest_chi_c(p.chi_v_sat, H0, p)
    a_min = tc_min_a_c_for_physical_brine(p.tc_chi_v_ambient, H0, p)
    print(f"  zero-evaporation salt fraction at H = 1/R0: chi* = {chi_star:.3f} at RH = "
          f"{p.tc_chi_v_ambient/p.chi_v_sat:.2f}; chi* = {chi_star_sat:.3f} at RH = 1 "
          f"(Kelvin-driven evaporation persists while chi_c < {chi_star_sat:.3f})")
    if np.isfinite(chi_star) and chi_star > 1.0:
        print(f"  [warning] chi* > 1: the brine will exceed a salt mass fraction of 1 "
              f"(negative liquid water). Need tc_a_c > {a_min:.1f} (now {p.tc_a_c:g}) "
              f"to keep chi* < 1 at this humidity and radius.")


def tc_preequilibrate(phi, chi_c, chi_v, p: Params, ops, fixed_mineral):
    """Capillary pre-equilibration before t = 0 (TC formulation).

    Runs the TC step for p.tc_preequilibrate_time with the chemistry off
    (R_evap = R_prec = 0, so no evaporation, precipitation or reservoir
    exchange) and the Rubinstein-Sternberg volume multiplier on, so the
    liquid area, the salt inventory and the gas vapour are unchanged and only
    the diffuse-interface profile relaxes. The measured dynamics then start
    from an equilibrated interface; without this, the initial relaxation of
    the analytic profile is part of the "initial evaporation rate".

    Only the relaxed PHASE field is kept; the composition fields are reset to
    their initial (uniform) values. With the chemistry off the 1<->2 exchange
    still converts pure water, so salt stays behind where the profile recedes
    and chi_c in the brine can exceed 1 (observed: 1.03 after t = 0.05).
    The initial state at t = 0 is therefore: relaxed interface, uniform
    composition; the salt and water budgets are referenced to it."""
    global _ENERGY_STAGES
    chi_c0, chi_v0 = chi_c.copy(), chi_v.copy()
    p_eq = replace(p, R_evap=0.0, R_prec=0.0, tc_volume_constraint=True)
    n_eq = max(1, int(round(p.tc_preequilibrate_time/p.dt)))
    A0 = float(np.sum(phi[0]))
    lock = fixed_mineral.copy()
    for _ in range(n_eq):
        _ENERGY_STAGES = None
        phi, chi_c, chi_v, lock = one_step(phi, chi_c, chi_v, p_eq, ops, fixed_mineral, lock)
    _ENERGY_STAGES = None
    # the TC operator cache may hold the pre-equilibration Params; drop it
    if hasattr(ops, "_tc_ops"):
        del ops._tc_ops
    print(f"[pre-equilibration] {n_eq} capillary steps (t = {n_eq*p.dt:.3g}), "
          f"liquid area change {float(np.sum(phi[0]))/A0 - 1.0:+.2e} (relative); "
          f"composition reset to the initial fields")
    return phi, chi_c0, chi_v0


def evaporation_rate(H, t_start, t_end, key="liquid_area"):
    """Mean rate -dA/dt over [t_start, t_end] from a diagnostics history, by
    least-squares slope over ALL samples in the window (not a two-point
    difference). Returns (rate, n_samples). Use with --diag-every small and a
    window that starts after the initial transient (e.g. t in [0.01, 0.05]
    with --tc-preequilibrate-time > 0); n_samples < 5 means the window is
    under-sampled and the rate should not be reported."""
    t = np.asarray(H["time"], dtype=float)
    y = np.asarray(H[key], dtype=float)
    m = np.isfinite(t) & np.isfinite(y) & (t >= t_start) & (t <= t_end)
    if np.count_nonzero(m) < 2:
        return float("nan"), int(np.count_nonzero(m))
    slope = np.polyfit(t[m], y[m], 1)[0]
    return float(-slope), int(np.count_nonzero(m))


def run_single(test: str, p: Params, make_figs: bool, resume: bool = False):
    p._test_name = test          # lets diagnostics() skip the pore-only measures
    if test == "sessile_contact_angle":
        configure_contact_angle_relaxation(p)
    tc_mode = (p.formulation == "tc"
               and not (test == "sessile_contact_angle" and p.rigid_wall_wetting))
    if tc_mode:
        tc_prepare(test, p)

    _, _, dx, dy = make_grid(p)
    outdir = Path(p.outdir)/test
    checkpoint = None
    if resume and outdir.exists():
        checkpoint = load_checkpoint(outdir)
        if checkpoint is None:
            print(f"[warning] --resume given but no checkpoint.npz found in {outdir}; starting fresh.")
    if checkpoint is None and outdir.exists():
        shutil.rmtree(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    write_parameters(p, outdir, test)

    print(f"\nRUN {test}")
    print(f"method=cell-centered FVM")
    print(f"nx={p.nx}, ny={p.ny}, dx={dx:.4e}, dy={dy:.4e}")
    print(f"dt={p.dt:.4e}, eps_if={p.eps_if:.4e}, steps={p.steps}")
    print(f"variable_scalar_diffusion={p.variable_scalar_diffusion}")
    if test == "sessile_contact_angle":
        mode = "rigid_wall" if p.rigid_wall_wetting else "diffuse_triple_junction"
        print(
            f"contact-angle relaxation [{mode}]: "
            f"theta_initial={p.initial_contact_angle_deg:.2f} deg, "
            f"theta_equilibrium(target)={p.equilibrium_contact_angle_deg:.2f} deg, "
            f"R_evap={p.R_evap:.1e}, R_prec={p.R_prec:.1e}"
        )
        if not p.rigid_wall_wetting:
            print(
                f"  calibrated (c_l, c_g)=({p.c_l:.5f}, {p.c_g:.5f}), c_m={p.c_m}; "
                f"theoretical Young angle from these coefficients: "
                f"{theoretical_young_angle_deg(p):.3f} deg"
            )

    if test == "sessile_contact_angle" and p.rigid_wall_wetting:
        ops = RigidWallContactAngleOperators(p, dx, dy)
    else:
        ops = Operators(p, dx, dy, p.dt)
    print(f"linear stabilization S={ops.S:.4e}")
    print(f"formulation={p.formulation if tc_mode or p.formulation != 'tc' else 'rigid_wall'}")
    if tc_mode:
        tc_parameter_report(p)

    if checkpoint is not None:
        phi = checkpoint["phi"]
        chi_c = checkpoint["chi_c"]
        chi_v = checkpoint["chi_v"]
        lock_mask = checkpoint["lock_mask"]
        fixed_mineral = checkpoint["fixed_mineral"]
        start_step = checkpoint["step"]
        hist = load_history_csv(outdir/"diagnostics.csv") if (outdir/"diagnostics.csv").exists() else []
        # diagnostics may be written more often than checkpoints: drop rows
        # beyond the checkpointed step so the resumed history has no duplicates
        hist = [h for h in hist if int(h.get("step", 0)) <= start_step]
        print(f"Resuming from checkpoint at step={start_step}, time={checkpoint['time']:.4e} "
              f"({len(hist)} prior diagnostic records)")
    else:
        phi, chi_c, chi_v, fixed_mineral = initialise(test, p)
        lock_mask = fixed_mineral.copy()
        if tc_mode or (p.reaction_only_interfaces and not p.exact_substrate_lock):
            # Start from the exact inert substrate, so that the
            # precipitate (phi_m - substrate) and the salt budget are zero
            # and closed from t = 0.
            phi = set_mineral_field(phi, fixed_mineral, p)
        if tc_mode and p.tc_preequilibrate_time > 0.0 and tc_chemistry_active(p):
            phi, chi_c, chi_v = tc_preequilibrate(phi, chi_c, chi_v, p, ops, fixed_mineral)
        start_step = 0
        hist = []

    rigid_wall_active = (test == "sessile_contact_angle" and p.rigid_wall_wetting)
    salt0 = None
    # The rigid-wall mode adds a wall energy and uses its own stepper; the
    # stage budget is only defined for the diffuse ternary steppers.
    if rigid_wall_active:
        budget = None
    elif tc_mode:
        S0, M0 = tc_inventories(phi, chi_c, chi_v, p)
        budget = TCEnergyBudget(sum(tc_total_energy(phi, S0, M0, p, dx, dy)), p,
                                prior=(hist[-1] if hist else None))
    else:
        budget = EnergyBudget(phi, p, dx, dy, prior=(hist[-1] if hist else None))

    diag_every = max(1, int(p.diag_every)) if p.diag_every else p.save_every
    brine_warned = False
    for n in range(start_step, p.steps + 1):
        time = n*p.dt
        is_save = (n % p.save_every == 0) or (n == p.steps)
        is_diag = is_save or (n % diag_every == 0)

        if is_diag and not (checkpoint is not None and n == start_step):
            d = diagnostics(phi, chi_c, chi_v, p, dx, dy, time, n, fixed_mineral)
            if salt0 is None:
                salt0 = hist[0]["total_salt_like"] if hist else d["total_salt_like"]
            d["salt_budget_rel_error"] = (
                (d["total_salt_like"] - salt0)/salt0 if salt0 > p.eps else 0.0
            )
            if "total_water" in d:
                water0 = hist[0]["total_water"] if hist else d["total_water"]
                d["water_budget_rel_error"] = (
                    (d["total_water"] - water0)/water0 if water0 > p.eps else 0.0
                )
            if budget is not None:
                budget.record(d, time)
            if "water_balance_error" in d and "total_water" in d:
                water0 = hist[0]["total_water"] if hist else d["total_water"]
                # water balance: change - reservoir inflow - (rho_m - rho_l) y13
                # (liquid-mineral displacement) - clipping; round-off if exact
                d["water_budget_rel_error"] = d["water_balance_error"]/water0 if water0 > p.eps else 0.0
            hist.append(d)
            if tc_mode and (not np.isfinite(d.get("E_phase", 0.0))
                            or float(d.get("min_phi", 0.0)) < p.blowup_min_phi):
                save_history(hist, outdir)
                msg = (f"run stopped at step {n}, t={time:.4e}: min(phi)={d.get('min_phi', float('nan')):.3e}"
                       f" < {p.blowup_min_phi} or non-finite energy (E={d.get('E_phase', float('nan')):.3e});"
                       f" cumulative W_con={d.get('budget_Wr_cum', float('nan')):.3e}")
                (outdir/"FAILED.txt").write_text(msg + "\n")
                print("[blow-up] " + msg)
                break
            if (p.warn_brine_bound and not brine_warned
                    and d.get("max_chi_c_brine", 0.0) > 1.0):
                brine_warned = True
                print(f"[warning] t={time:.4e}: brine salt fraction max chi_c = "
                      f"{d['max_chi_c_brine']:.3f} > 1 (liquid water "
                      f"{d.get('min_liquid_water_density', float('nan')):+.3e} < 0); chi_c is no "
                      f"longer a mass fraction. Increase --tc-a-c (see the zero-evaporation salt fraction above).")
            if is_save:
                save_snapshot(phi, chi_c, chi_v, p, outdir, n, time, fixed_mineral)
                if not rigid_wall_active:
                    save_checkpoint(outdir, n, time, phi, chi_c, chi_v, lock_mask, fixed_mineral)
                save_history(hist, outdir)
                print(
                    f"step={n:06d} time={time:.4e} "
                    f"E={d['E_phase']:.5e} "
                    f"Al={d['liquid_area']:.5e} "
                    f"Am_new={d['precipitated_mineral_area']:.5e} "
                    f"TVc={d['chi_c_total_variation']:.4e} "
                    f"salt_err={d['salt_budget_rel_error']:+.2e} "
                    f"E_res={d.get('budget_residual_rel', float('nan')):+.1e}"
                    + (f" water_err={d['water_budget_rel_error']:+.2e}"
                       f" water_in={d.get('budget_water_inflow_cum', 0.0):+.2e}"
                       f" maxdE={d.get('tc_max_energy_increase', 0.0):+.1e}"
                       f" minDcap={d.get('tc_min_D_cap_step', 0.0):+.1e}"
                       f" minDrx={d.get('tc_min_D_rx_step', 0.0):+.1e}" if tc_mode else "")
                )

        if n < p.steps:
            if rigid_wall_active:
                phi, chi_c, chi_v = one_step_rigid_wall_contact_angle(
                    phi, chi_c, chi_v, p, ops, fixed_mineral
                )
            else:
                global _ENERGY_STAGES
                _ENERGY_STAGES = None
                phi, chi_c, chi_v, lock_mask = one_step(
                    phi, chi_c, chi_v, p, ops, fixed_mineral, lock_mask
                )
                if tc_mode:
                    budget.update(_ENERGY_STAGES)
                else:
                    budget.update(phi, _ENERGY_STAGES)

    save_history(hist, outdir)
    plot_diagnostic_curves(outdir)
    if make_figs:
        make_manuscript_figures(outdir, test, p)
        make_additional_verification_figures(outdir, test, p)
    print(f"Finished: {outdir.resolve()}")
    return outdir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", default="sessile_precipitation",
                        choices=["sessile_evaporation", "sessile_precipitation",
                                 "sessile_contact_angle", "sessile_pore_clogging"])
    parser.add_argument("--steps", type=int)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--nx", type=int)
    parser.add_argument("--ny", type=int)
    parser.add_argument("--dt", type=float)
    parser.add_argument("--eps-if", type=float)
    parser.add_argument("--mobility", type=float)
    parser.add_argument("--stabilization", type=float)
    parser.add_argument("--source-limiter", type=float)
    parser.add_argument("--R-evap", type=float)
    parser.add_argument("--R-prec", type=float)
    parser.add_argument("--contact-angle", type=float)
    parser.add_argument("--initial-contact-angle", type=float)
    parser.add_argument("--equilibrium-contact-angle", type=float)
    parser.add_argument("--contact-angle-tolerance", type=float,
                        help="degree tolerance used to report the contact-angle settling time")
    parser.add_argument("--rigid-wall-benchmark", action="store_true",
                        help="For --test sessile_contact_angle: use the legacy single-field "
                             "rigid-wall Young-angle benchmark instead of the "
                             "default full ternary diffuse-triple-junction model. The rigid "
                             "wall imposes theta_Y exactly at any finite lambda; the diffuse "
                             "triple junction only recovers it asymptotically as lambda/R -> 0 "
                             "(see --droplet-radius-study).")
    parser.add_argument("--diffuse-triple-junction", action="store_true",
                        help="No-op / kept for backward compatibility: the full ternary "
                             "diffuse-triple-junction model is now the DEFAULT for "
                             "--test sessile_contact_angle. Use --rigid-wall-benchmark to opt "
                             "into the legacy single-field comparison mode instead.")
    parser.add_argument("--radius", type=float)
    parser.add_argument("--outdir")
    parser.add_argument("--no-scalar-smoothing", action="store_true")
    parser.add_argument("--legacy", action="store_true",
                        help="use the pre-fix dynamics: substrate floor-lock with "
                             "precipitate ratchet, unconstrained (curvature-driven) "
                             "liquid area, non-conservative salt update, "
                             "R_evap=0.010. Reproduces figures generated before the fix.")
    parser.add_argument("--scalar-smoothing-strength", type=float)
    parser.add_argument("--max-scalar-change", type=float)
    parser.add_argument("--variable-scalar-diffusion", action="store_true")
    parser.add_argument("--make-manuscript-figures", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="resume an interrupted run from outdir/test/checkpoint.npz "
                             "(state + diagnostics.csv are written incrementally at every "
                             "--save-every step, so this lets a long relaxation be run in "
                             "several shorter sessions). Increase --steps beyond the "
                             "checkpointed step to keep advancing. Not available in "
                             "--rigid-wall-benchmark mode.")
    parser.add_argument("--postprocess-only", action="store_true",
                        help="re-generate manuscript figures (including the N-panel snapshot "
                             "grid and additional verification figures) from an existing run's "
                             "diagnostics.csv and snapshots/ directory, without resimulating. "
                             "Combine with --snapshot-count/--snapshot-rows/--*-contour-* to "
                             "restyle an already-completed run's figures cheaply.")
    parser.add_argument("--compare-dirs", nargs="+",
                        help="completed run directories to compare, each containing diagnostics.csv")
    parser.add_argument("--compare-outdir", default="robustness_comparison",
                        help="output directory for --compare-dirs")
    parser.add_argument("--compare-figure-name", default="fig_robustness_sessile_precipitation",
                        help="base filename for the three-panel manuscript robustness figure")
    parser.add_argument("--interface-thickness-study", action="store_true",
                        help="run the selected test for several interface thicknesses and write a new comparison figure")
    parser.add_argument("--lambda-values", nargs="+", type=float, default=[0.014, 0.018, 0.024],
                        help="interface thickness values used by --interface-thickness-study")
    parser.add_argument("--interface-thickness-limit-study", action="store_true",
                        help="lambda -> 0 study at FIXED lambda/dx (nx, ny scaled with 1/lambda): "
                             "time series plus linear extrapolation of the diagnostics to lambda = 0. "
                             "Complements --interface-thickness-study (fixed grid).")
    parser.add_argument("--limit-lambda-values", nargs="+", type=float,
                        default=[0.009, 0.0127, 0.018, 0.0255],
                        help="interface thicknesses for --interface-thickness-limit-study "
                             "(default: ratio sqrt(2) ladder through the production value 0.018)")
    parser.add_argument("--limit-lambda-over-dx", type=float, default=None,
                        help="fixed lambda/dx for --interface-thickness-limit-study "
                             "(default: that of the baseline grid, eps_if*nx/lx = 5.76)")
    parser.add_argument("--limit-dt-scaling", choices=["quadratic", "linear", "none"],
                        default="quadratic",
                        help="time step of the lambda -> 0 runs: dt (lambda/lambda_ref)^p, "
                             "p = 2 (default), 1 or 0, for lambda < --eps-if")
    parser.add_argument("--blowup-min-phi", type=float, default=-0.25,
                        help="TC runs stop (FAILED.txt) when min(phi) falls below this value")
    parser.add_argument("--limit-dt-override", nargs="+", default=[],
                        help="per-run time step for --interface-thickness-limit-study, as LAMBDA:DT "
                             "(e.g. 0.009:1.25e-5); rounded to an integer refinement of --dt")
    parser.add_argument("--limit-t-eval", nargs="+", type=float, default=[0.15, 0.5],
                        help="times at which the diagnostics are extrapolated to lambda -> 0")
    parser.add_argument("--limit-fit-max-lambda", type=float, default=0.02,
                        help="largest lambda used in the linear lambda -> 0 fits; larger values "
                             "are plotted as crosses but not fitted")
    parser.add_argument("--mesh-convergence-study", action="store_true",
                        help="hold the physical problem fixed (domain, eps_if, dt, steps) and "
                             "vary ONLY the grid resolution (nx, ny) to check mesh-independence "
                             "of the diagnostics. Complements --interface-thickness-study (which "
                             "varies eps_if at fixed grid) and --droplet-radius-study (which "
                             "rescales geometry+grid together) -- neither of those is a genuine "
                             "grid-refinement check.")
    parser.add_argument("--grid-scales", nargs="+", type=float, default=[0.75, 1.0, 1.25, 1.5, 1.75],
                        help="multipliers applied to the baseline nx, ny for "
                             "--mesh-convergence-study. Default brackets the production "
                             "baseline (scale=1.0, nx=320) with two coarser and two finer "
                             "resolutions, all at lambda/dx >= 4 (scale=0.75 -> nx=240 -> "
                             "lambda/dx=4.32; scale=1.75 -> nx=560 -> lambda/dx=10.08). An "
                             "earlier default, [1.0, 1.25, 1.5, 1.75, 2.0], made the production "
                             "resolution the COARSEST point tested rather than bracketing it -- "
                             "that only shows refining PAST production resolution doesn't change "
                             "results much, not that production resolution itself sits inside a "
                             "converged plateau, since nothing coarser than it was ever tested. "
                             "An even earlier default, [0.5, 0.75, 1.0, 1.5, 2.0] (relative to "
                             "the old nx=240 baseline), included under-resolved grids "
                             "(lambda/dx=2.16, 3.24) that caused non-monotonic, non-power-law "
                             "convergence for resolution-sensitive diagnostics like liquid area "
                             "-- see the mesh-convergence discussion.")
    parser.add_argument("--time-step-convergence-study", action="store_true",
                        help="hold the mesh, eps_if, and physical final time fixed, and vary "
                             "only dt, to check time-step independence of the diagnostics. "
                             "steps is rescaled per dt so every run reaches the same physical "
                             "final time.")
    parser.add_argument("--dt-values", nargs="+", type=float, default=[2.0e-4, 1.0e-4, 5.0e-5, 2.5e-5],
                        help="dt values used by --time-step-convergence-study")
    parser.add_argument("--convergence-t-eval", type=float, default=None,
                        help="evaluate --mesh-convergence-study / --time-step-convergence-study "
                             "diagnostics at this physical time instead of the nominal final time "
                             "(p.steps*p.dt). Use this when the default final time falls after a "
                             "diagnostic has already saturated (e.g. liquid area fully evaporated "
                             "for sessile_precipitation) -- fitting an observed order there mostly "
                             "measures noise around a converged floor and can give an implausible "
                             "order (e.g. p>5) with no physical meaning. Pick a time still inside "
                             "the active evolution window instead.")
    parser.add_argument("--droplet-radius-study", action="store_true",
                        help="For --test sessile_contact_angle: hold eps_if fixed and vary the "
                             "droplet radius (rescaling the whole geometry and grid to keep dx "
                             "fixed) to quantify convergence of the apparent contact angle to "
                             "theta_Y as lambda/R -> 0. Most informative in the default diffuse "
                             "triple-junction mode, where theta_Y is only an asymptotic "
                             "(lambda/R -> 0) prediction.")
    parser.add_argument("--radius-scales", nargs="+", type=float,
                        default=[0.75, 1.0, 1.25, 1.5, 1.75, 2.0],
                        help="multipliers applied to the baseline droplet_radius (and the rest "
                             "of the geometry/grid) for --droplet-radius-study")
    parser.add_argument("--radius-study-time-power", type=float, default=2.0,
                        help="p.steps is multiplied by scale**this_power for each run in "
                             "--droplet-radius-study, to let larger droplets reach a comparably "
                             "converged state (capillary relaxation time grows with droplet "
                             "size; default is quadratic). Also used as the INITIAL guess when "
                             "--radius-study-until-settled is given.")
    parser.add_argument("--radius-study-until-settled", action="store_true",
                        help="For --test sessile_contact_angle only. Instead of trusting the "
                             "steps ~ scale**radius-study-time-power heuristic, run each radius, "
                             "check whether apparent_contact_angle_deg has actually settled "
                             "within --contact-angle-tolerance of the theoretical Young angle "
                             "for --radius-study-min-settled-fraction of its elapsed time, and "
                             "if not, extend it (resuming from checkpoint) by "
                             "--radius-study-extend-factor and recheck, up to "
                             "--radius-study-max-extensions times.")
    parser.add_argument("--radius-study-extend-factor", type=float, default=1.6,
                        help="multiplier applied to steps each time a radius has not yet "
                             "settled, when using --radius-study-until-settled")
    parser.add_argument("--radius-study-max-extensions", type=int, default=5,
                        help="maximum number of extension rounds per radius before giving up "
                             "and flagging that case as unsettled, when using "
                             "--radius-study-until-settled")
    parser.add_argument("--radius-study-min-settled-fraction", type=float, default=0.15,
                        help="a run is only accepted as settled if theta_app stayed within "
                             "tolerance for at least this fraction of its elapsed physical "
                             "time (guards against a lucky single sample near a noisy tail), "
                             "when using --radius-study-until-settled")
    parser.add_argument("--radius-study-force-extrapolation", action="store_true",
                        help="by default, --droplet-radius-study suppresses the lambda/R -> 0 "
                             "extrapolation panel and fitted intercepts unless every run "
                             "settled within tolerance (using a still-relaxing theta_app as an "
                             "equilibrium point would bias the fit). Pass this flag to force "
                             "the extrapolation panel to be drawn anyway; unsettled points "
                             "will still be grayed out and labeled in the figure.")
    parser.add_argument("--radius-study-settling-criterion", choices=["target", "flatness", "either"],
                        default="target",
                        help="how --droplet-radius-study decides a run is settled. 'target' "
                             "(default): proximity to --equilibrium-contact-angle within "
                             "--contact-angle-tolerance -- right when every radius should "
                             "converge to the same target. 'flatness': has theta_app stopped "
                             "moving over the trailing --radius-study-flatness-window-fraction "
                             "of the run, regardless of where -- right for a droplet-radius "
                             "sweep, where each radius's true equilibrium is itself expected "
                             "to differ from theta_Y by an O(lambda/R) amount, so a run can be "
                             "fully converged and still fail the 'target' test forever. "
                             "'either': settled if either criterion holds.")
    parser.add_argument("--radius-study-flatness-window-fraction", type=float, default=0.15,
                        help="for the 'flatness'/'either' settling criterion: a run counts as "
                             "flat if theta_app's peak-to-peak range over the trailing this-"
                             "fraction (by time span) of the run is at most "
                             "--radius-study-flatness-max-drift degrees")
    parser.add_argument("--radius-study-flatness-max-drift", type=float, default=0.5,
                        help="max degrees of peak-to-peak drift allowed in the trailing window "
                             "for the 'flatness'/'either' settling criterion (see "
                             "--radius-study-flatness-window-fraction)")
    parser.add_argument("--radius-study-domain-margin", type=float, default=None,
                        help="for --droplet-radius-study: sets the domain width as this many "
                             "multiples of the droplet radius (lx = margin * R), INDEPENDENT of "
                             "the radius scale s. Default (unset) computes it from the baseline "
                             "p.lx/p.droplet_radius, reproducing the historical behavior of "
                             "scaling the whole domain by s exactly like the radius. Since the "
                             "grid must still grow with the domain to keep lambda/dx fixed, cost "
                             "at fixed radius scales with the SQUARE of this margin, so passing "
                             "a smaller explicit value is a direct, real cost reduction when "
                             "testing large radii (small lambda/R) -- at the cost of reduced "
                             "boundary clearance, which should be checked, not just assumed, "
                             "before trusting results from a reduced margin. Use the SAME value "
                             "for every scale within one sweep (including --postprocess-only "
                             "re-analysis of an existing sweep) -- mixing margins across scales "
                             "confounds the lambda/R trend with an uncontrolled, scale-dependent "
                             "boundary-proximity effect.")
    parser.add_argument("--additional-verification-only", action="store_true",
                        help="post-process an existing run and create only the new verification figures")
    parser.add_argument("--profile-collapse-figure", action="store_true",
                        help="create only the diffuse-interface profile-collapse figure from the "
                             "computed runs of an existing --interface-thickness-study (same "
                             "--outdir, --test, --lambda-values)")

    parser.add_argument("--snapshot-count", type=int, default=8,
                        help="number of evenly spaced snapshots shown in the fig_interfaces_* grid")
    parser.add_argument("--snapshot-rows", type=int, default=2,
                        help="number of rows in the fig_interfaces_* snapshot grid "
                             "(columns = ceil(snapshot-count/snapshot-rows))")
    parser.add_argument("--snapshot-focus-end", type=float, default=None,
                        help="if given, spend --snapshot-focus-fraction of the panels evenly "
                             "spaced (by actual time) within [--snapshot-focus-start, this], and "
                             "the rest evenly spaced outside it -- concentrates the snapshot grid "
                             "on an early/active window instead of spreading uniformly across "
                             "the whole run. Omit for the original uniform-in-index behavior.")
    parser.add_argument("--snapshot-focus-start", type=float, default=0.0,
                        help="start of the focus time window (see --snapshot-focus-end)")
    parser.add_argument("--snapshot-focus-fraction", type=float, default=0.7,
                        help="fraction of --snapshot-count spent inside the focus window "
                             "(see --snapshot-focus-end)")
    parser.add_argument("--formulation", choices=["tc", "reaction_only", "legacy"], default=None,
                        help="model formulation: 'tc' (default) thermodynamically consistent "
                             "exchange law of the manuscript; 'reaction_only' previous default; "
                             "'legacy' pre-salt-fix behaviour (same as --legacy)")
    parser.add_argument("--rho-l", type=float)
    parser.add_argument("--rho-g", type=float)
    parser.add_argument("--tc-a-c", type=float, help="thermodynamic factor of psi_c")
    parser.add_argument("--Dc", type=float,
                        help="salt diffusivity in the brine (see the interface Peclet number "
                             "printed at start-up; Pe_lambda < 1 needs D_c > lambda V)")
    parser.add_argument("--tc-a-v", type=float, help="thermodynamic factor of psi_v")
    parser.add_argument("--tc-calibration", choices=["pointwise", "sharp"])
    parser.add_argument("--tc-capillary-pairs", choices=["fluid"],
                        help="only 'fluid' is consistent with the brine/vapour split (immobile crystal)")
    parser.add_argument("--tc-volume-constraint", action="store_true",
                        help="Rubinstein-Sternberg multiplier on the capillary channel: phase "
                             "volumes change only through the reactions")
    parser.add_argument("--tc-eps-liquid", type=float)
    parser.add_argument("--tc-refactor-tol", type=float)
    parser.add_argument("--tc-dv", type=float, help="vapour diffusivity in the gas (TC)")
    parser.add_argument("--tc-chi-v-ambient", type=float,
                        help="ambient vapour fraction of the top reservoir (relative humidity = "
                             "chi_v_ambient/chi_v_sat); default: initial gas value")
    parser.add_argument("--diag-every", type=int,
                        help="write a diagnostics.csv row every N steps (default: --save-every). "
                             "Snapshots and checkpoints stay on --save-every.")
    parser.add_argument("--tc-chi-c-initial", type=float,
                        help="initial brine salt fraction for the TC tests (default 0.76 for "
                             "sessile_precipitation, i.e. supersaturated vs chi_c_eq = 0.65)")
    parser.add_argument("--tc-preequilibrate-time", type=float,
                        help="capillary pre-equilibration time before t = 0 with chemistry off "
                             "and liquid volume fixed (TC only; 0 = off)")
    parser.add_argument("--no-tc-vapour-reservoir", action="store_true",
                        help="closed top boundary for vapour (no ambient reservoir)")
    parser.add_argument("--liquid-contour-color", default="tab:blue")
    parser.add_argument("--mineral-contour-color", default="tab:orange")
    parser.add_argument("--liquid-contour-style", default="-")
    parser.add_argument("--mineral-contour-style", default="--")
    parser.add_argument("--contour-linewidth", type=float, default=1.20)
    args = parser.parse_args()

    if args.snapshot_count < 1:
        parser.error("--snapshot-count must be at least 1")
    if args.snapshot_rows < 1:
        parser.error("--snapshot-rows must be at least 1")
    if args.contour_linewidth <= 0:
        parser.error("--contour-linewidth must be positive")

    if args.compare_dirs:
        compare_diagnostic_histories(
            args.compare_dirs,
            Path(args.compare_outdir),
            manuscript_name=args.compare_figure_name,
        )
        print(f"Wrote robustness comparison to {Path(args.compare_outdir).resolve()}")
        return

    p = Params()
    mapping = {
        "steps": "steps",
        "save_every": "save_every",
        "nx": "nx",
        "ny": "ny",
        "dt": "dt",
        "eps_if": "eps_if",
        "mobility": "mobility",
        "stabilization": "stabilization",
        "source_limiter": "source_limiter",
        "R_evap": "R_evap",
        "R_prec": "R_prec",
        "contact_angle": "contact_angle_deg",
        "initial_contact_angle": "initial_contact_angle_deg",
        "equilibrium_contact_angle": "equilibrium_contact_angle_deg",
        "contact_angle_tolerance": "contact_angle_tolerance_deg",
        "radius": "droplet_radius",
        "outdir": "outdir",
        "scalar_smoothing_strength": "scalar_smoothing_strength",
        "max_scalar_change": "max_scalar_change_per_step",
        "snapshot_count": "snapshot_count",
        "snapshot_rows": "snapshot_rows",
        "snapshot_focus_start": "snapshot_focus_start",
        "snapshot_focus_end": "snapshot_focus_end",
        "snapshot_focus_fraction": "snapshot_focus_fraction",
        "radius_study_settling_criterion": "radius_study_settling_criterion",
        "radius_study_flatness_window_fraction": "radius_study_flatness_window_fraction",
        "radius_study_flatness_max_drift": "radius_study_flatness_max_drift_deg",
        "liquid_contour_color": "liquid_contour_color",
        "mineral_contour_color": "mineral_contour_color",
        "liquid_contour_style": "liquid_contour_style",
        "mineral_contour_style": "mineral_contour_style",
        "contour_linewidth": "contour_linewidth",
        "formulation": "formulation",
        "rho_l": "rho_l",
        "rho_g": "rho_g",
        "tc_a_c": "tc_a_c",
        "Dc": "Dc",
        "tc_a_v": "tc_a_v",
        "tc_calibration": "tc_calibration",
        "tc_capillary_pairs": "tc_capillary_pairs",
        "tc_eps_liquid": "tc_eps_liquid",
        "tc_refactor_tol": "tc_refactor_tol",
        "tc_dv": "tc_Dv",
        "tc_chi_v_ambient": "tc_chi_v_ambient",
        "diag_every": "diag_every",
        "tc_chi_c_initial": "tc_chi_c_initial",
        "tc_preequilibrate_time": "tc_preequilibrate_time",
        "blowup_min_phi": "blowup_min_phi",
    }
    for arg, attr in mapping.items():
        val = getattr(args, arg)
        if val is not None:
            setattr(p, attr, val)

    if args.tc_volume_constraint:
        p.tc_volume_constraint = True
    if args.no_tc_vapour_reservoir:
        p.tc_vapour_reservoir = False
    if p.formulation == "legacy":
        args.legacy = True
    if args.legacy:
        p.formulation = "legacy"
        p.salt_conservative = False
        p.reaction_only_interfaces = False
        if args.R_evap is None:
            p.R_evap = 0.010
    if args.no_scalar_smoothing:
        p.scalar_smoothing = False
    if args.variable_scalar_diffusion:
        p.variable_scalar_diffusion = True
    if args.rigid_wall_benchmark:
        p.rigid_wall_wetting = True

    if args.profile_collapse_figure:
        # Post-process an existing --interface-thickness-study (same --outdir,
        # --test and --lambda-values); nothing is recomputed.
        root = Path(p.outdir)/"interface_thickness_study"
        make_interface_profile_collapse_figure(Path(p.outdir), p, eps_values=args.lambda_values,
                                               test=args.test)
        print(f"Profile-collapse figure written from runs under {root.resolve()}")
        return

    if args.additional_verification_only:
        outdir = Path(p.outdir)/args.test
        make_additional_verification_figures(outdir, args.test, p)
        print(f"Wrote additional verification figures to {(outdir/'manuscript_figures').resolve()}")
        return

    study_flags = (args.droplet_radius_study or args.mesh_convergence_study
                   or args.time_step_convergence_study or args.interface_thickness_study
                   or args.interface_thickness_limit_study)
    if args.postprocess_only and study_flags:
        # mesh / time-step / interface-thickness studies: reuse the runs and
        # redraw (the lambda -> 0 study reuses finished runs anyway)
        global REDRAW_STUDIES
        REDRAW_STUDIES = True
    if args.postprocess_only and not study_flags:
        if args.test == "sessile_contact_angle":
            configure_contact_angle_relaxation(p)
        outdir = Path(p.outdir)/args.test
        if not (outdir/"diagnostics.csv").exists():
            raise FileNotFoundError(
                f"--postprocess-only requires an existing {outdir/'diagnostics.csv'} "
                f"(run without --postprocess-only first)."
            )
        make_manuscript_figures(outdir, args.test, p)
        make_additional_verification_figures(outdir, args.test, p)
        print(f"Wrote postprocessed manuscript figures to {(outdir/'manuscript_figures').resolve()}")
        return

    if args.interface_thickness_limit_study:
        run_interface_thickness_limit_study(args.test, p, args.limit_lambda_values,
                                            args.make_manuscript_figures,
                                            lambda_over_dx=args.limit_lambda_over_dx,
                                            t_evals=args.limit_t_eval,
                                            dt_scaling=args.limit_dt_scaling,
                                            dt_override=args.limit_dt_override,
                                            fit_max_lambda=args.limit_fit_max_lambda)
        return
    if args.interface_thickness_study:
        run_interface_thickness_study(args.test, p, args.lambda_values, args.make_manuscript_figures)
        return

    if args.mesh_convergence_study:
        run_mesh_convergence_study(args.test, p, args.grid_scales, args.make_manuscript_figures,
                                    convergence_t_eval=args.convergence_t_eval)
        return

    if args.time_step_convergence_study:
        run_time_step_convergence_study(args.test, p, args.dt_values, args.make_manuscript_figures,
                                         convergence_t_eval=args.convergence_t_eval)
        return

    if args.droplet_radius_study:
        if args.postprocess_only:
            root, run_dirs = postprocess_droplet_radius_study(
                args.test, p, args.radius_scales, domain_margin_factor=args.radius_study_domain_margin,
            )
            make_droplet_radius_convergence_figure(
                root, p, run_dirs, require_settled_for_extrapolation=not args.radius_study_force_extrapolation,
            )
            print(f"Wrote postprocessed droplet-radius (lambda/R) convergence study to "
                  f"{(root/'manuscript_figures').resolve()}")
        elif args.radius_study_until_settled:
            if args.test != "sessile_contact_angle":
                parser.error("--radius-study-until-settled requires --test sessile_contact_angle")
            run_droplet_radius_study_until_settled(
                args.test, p, args.radius_scales, args.make_manuscript_figures,
                initial_time_scaling_power=args.radius_study_time_power,
                extend_factor=args.radius_study_extend_factor,
                max_extensions=args.radius_study_max_extensions,
                min_settled_fraction=args.radius_study_min_settled_fraction,
                require_settled_for_extrapolation=not args.radius_study_force_extrapolation,
                domain_margin_factor=args.radius_study_domain_margin,
            )
        else:
            run_droplet_radius_study(
                args.test, p, args.radius_scales, args.make_manuscript_figures,
                time_scaling_power=args.radius_study_time_power,
                require_settled_for_extrapolation=not args.radius_study_force_extrapolation,
                domain_margin_factor=args.radius_study_domain_margin,
            )
        return

    run_single(args.test, p, args.make_manuscript_figures, resume=args.resume)


if __name__ == "__main__":
    main()
