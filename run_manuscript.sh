#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# =============================================================================
# run_manuscript.sh -- reproduce every computed figure and number of
#   "A ternary phase-field model for evaporation-induced salt precipitation:
#    Sharp-interface asymptotics and numerical verification"
# with ternary_pf_solver.py and validation_plots.py (same folder).
#
# Usage (run from this folder)
#   bash run_manuscript.sh                    full production run (many hours)
#   SMOKE=1 bash run_manuscript.sh            pipeline check on a coarse grid
#                                             (minutes; figures NOT publishable)
#   POSTONLY=1 bash run_manuscript.sh         redraw the figures of the single
#                                             runs (ca, ca60, evap, ep, pc), the
#                                             validation figures and the figure
#                                             folders from existing runs
#   ONLY="ep pc" bash run_manuscript.sh       run only the named steps (keeps
#                                             existing results; see STEP KEYS)
#
# STEP KEYS (log file = <key>.log in $OUTDIR/logs/)
#   ca            contact-angle relaxation from 120 deg          Sec. 6.1
#   ca60          contact-angle relaxation from 60 deg           Sec. 6.1
#   evap          evaporation only (same set-up, --R-prec 0)    Sec. 6.2
#   ep            sessile precipitation baseline                 Sec. 6.3, App. B
#   pc            pore clogging to t = 4                         Sec. 6.5
#   lambda        interface thickness at fixed grid              App. B
#   lambda_limit  lambda -> 0 at fixed lambda/dx                 App. B
#   mesh          mesh convergence                               App. B
#   dt            time-step convergence                          App. B
#   radius        droplet-radius (lambda/R -> 0) study           Sec. 6.1
#   rh            relative-humidity sweep                        Sec. 6.4
#   dv            vapour-diffusivity sweep                       Sec. 6.4
#   The validation figures (validation_plots.py), the evaporation/precipitation
#   comparison (compare_evaporation_precipitation.py, needs evap and ep) and the
#   figure collection always run at the end.
#
# WARNING: a full run (ONLY and POSTONLY unset) deletes $OUTDIR and $FIGDIR
# first. To continue an interrupted single run, call the solver by hand with
# the same arguments plus --resume. The lambda -> 0 study reuses finished runs
# automatically when it is restarted with the same arguments.
#
# OUTPUT
#   $OUTDIR/                   all runs (diagnostics.csv, snapshots, checkpoints)
#   $OUTDIR/logs/              one log per step
#   $FIGDIR/main/              the 11 computed figures of Section 6 (PNG + PDF)
#   $FIGDIR/appendix/          the 7 computed figures of Appendix B (PNG + PDF)
#   $FIGDIR/extra/             produced but not used in the manuscript
#   $FIGDIR/validation/        raw output of validation_plots.py
#   $FIGDIR/comparison/        comparison figure and summary table
# =============================================================================
set -euo pipefail

SCRIPT="ternary_pf_solver.py"
POST="validation_plots.py"
COMPARE="compare_evaporation_precipitation.py"
SMOKE="${SMOKE:-0}"
POSTONLY="${POSTONLY:-0}"
ONLY="${ONLY:-}"
PYTHON="${PYTHON:-python3}"
export MPLBACKEND="${MPLBACKEND:-Agg}"

for f in "$SCRIPT" "$POST" "$COMPARE" figure_style.py; do
    [[ -f "$f" ]] || { echo "ERROR: $f not found in $(pwd)" >&2; exit 1; }
done
if [[ -f SHA256SUMS ]]; then
    if sha256sum --check --quiet --ignore-missing SHA256SUMS 2>/dev/null; then
        echo "Code checksums match SHA256SUMS (the version used for the manuscript)."
    else
        echo "WARNING: code differs from the archived version (see SHA256SUMS)." >&2
    fi
fi

# --- model choices passed to every run (manuscript, Table of parameters) -----
TC_A_C="${TC_A_C:-30}"      # thermodynamic factor a_c of the salt energy
DC="${DC:-3e-2}"            # salt diffusivity in the brine

if [[ "$SMOKE" == "1" ]]; then
    OUTDIR="smoke_run";            FIGDIR="smoke_figures"
    GRID=(--nx 96 --ny 56);        SAVE=(--save-every 50)
    DT=1.0e-4;   STEPS=200;        CA_STEPS=200
    PC_STEPS=300; PC_TF=0.03;      PC_SAVE=(--save-every 50)
    DT_VALUES=(2.0e-4 1.0e-4);     GRID_SCALES=(1.0 1.5)
    LAMBDA_VALUES=(0.018 0.024)
    LIMIT_LAMBDA=(0.024 0.034);    LIMIT_T_EVAL=(0.01 0.02); LIMIT_FIT_MAX=0.05
    RADIUS_SCALES=(0.75 1.0);      RADIUS_EXTRA=(--radius-study-max-extensions 1 --steps 200)
    RH_CHI=(0.02 0.08 0.35);       DV_VALUES=(0.02 0.6)
    SWEEP_STEPS=300; DIAG_EVERY=10; CONV_T_EVAL=0.01
    PREEQ="${PREEQ:-0.005}"
else
    OUTDIR="manuscript_final_run"; FIGDIR="figures"
    GRID=();                       SAVE=()          # nx = 320, ny = 186: lambda/dx = 5.76
    DT=1.0e-4;   STEPS=5000;       CA_STEPS=20000   # EP final time 0.5, CA final time 2.0
    PC_STEPS=40000; PC_TF=4.0;     PC_SAVE=(--save-every 2500 --diag-every 100)
    DT_VALUES=(2.0e-4 1.0e-4 5.0e-5 2.5e-5)
    GRID_SCALES=(0.75 1.0 1.25 1.5 1.75)
    LAMBDA_VALUES=(0.014 0.018 0.024)
    LIMIT_LAMBDA=(0.009 0.0127 0.018 0.0255); LIMIT_T_EVAL=(0.15 0.5); LIMIT_FIT_MAX=0.02
    RADIUS_SCALES=(0.75 1.0 1.25 1.5 1.75 2.0); RADIUS_EXTRA=()
    RH_CHI=(0.02 0.08 0.14 0.20 0.26 0.35)  # 0.08 = baseline humidity
    DV_VALUES=(0.01 0.02 0.05 0.1 0.2 0.6 1.8)
    SWEEP_STEPS=5000; DIAG_EVERY=10; CONV_T_EVAL=0.15
    PREEQ="${PREEQ:-0.05}"
fi

if [[ "$POSTONLY" == "1" ]]; then
    [[ -d "$OUTDIR" ]] || { echo "ERROR: POSTONLY=1 needs an existing $OUTDIR" >&2; exit 1; }
    rm -rf "$FIGDIR"
elif [[ -z "$ONLY" ]]; then
    rm -rf "$OUTDIR" "$FIGDIR"
fi
mkdir -p "$FIGDIR/main" "$FIGDIR/appendix" "$FIGDIR/extra" "$OUTDIR/logs"

MODEL=(--tc-a-c "$TC_A_C" --Dc "$DC" --tc-preequilibrate-time "$PREEQ")
COMMON=(--outdir "$OUTDIR" --make-manuscript-figures "${GRID[@]}" "${SAVE[@]}" "${MODEL[@]}")
echo "Solver: $SCRIPT   model flags: ${MODEL[*]}   output: $OUTDIR/, $FIGDIR/"

want() {   # want <key>: true if the step is to be run
    [[ "$POSTONLY" == "1" ]] && return 1
    [[ -z "$ONLY" ]] && return 0
    [[ " $ONLY " == *" $1 "* ]]
}
run() {    # run <label> <logname> <solver args...>
    local label="$1" log="$2"; shift 2
    echo "=== $label ==="
    local t0=$SECONDS
    "$PYTHON" "$SCRIPT" "$@" 2>&1 | tee "$OUTDIR/logs/$log.log"
    echo "    ($(( SECONDS - t0 )) s)"
}

# --- 6.1 capillary relaxation ------------------------------------------------
want ca && run "contact angle from 120 deg" ca \
    "${COMMON[@]}" --test sessile_contact_angle --steps "$CA_STEPS"
# Same liquid area started at 60 deg: R = 0.416 gives the area of the 120-deg
# cap of radius R0 = 0.205; the droplet must retract to the same 90 deg.
want ca60 && run "contact angle from 60 deg" ca60 \
    "${COMMON[@]}" --outdir "$OUTDIR/ca_60" --test sessile_contact_angle --steps "$CA_STEPS" \
    --initial-contact-angle 60 --radius 0.416
# Each radius equilibrates at an O(lambda/R)-offset angle, so a run counts as
# settled when the angle stops moving (flatness criterion).
want radius && run "droplet-radius (lambda/R -> 0) study" radius \
    "${COMMON[@]}" --test sessile_contact_angle \
    --droplet-radius-study --radius-scales "${RADIUS_SCALES[@]}" \
    --radius-study-until-settled --radius-study-settling-criterion flatness "${RADIUS_EXTRA[@]}"

# --- 6.2, 6.3, 6.5: evaporation only, baseline, pore clogging -----------------
# Evaporation only: the baseline set-up with the precipitation channel off
# (R_prec = 0, so K_13 = 0 and the salt stays dissolved).
want evap && run "evaporation only (precipitation off)" evap \
    "${COMMON[@]}" --outdir "$OUTDIR/evap_only" --test sessile_precipitation \
    --steps "$STEPS" --dt "$DT" --R-prec 0
want ep && run "sessile precipitation baseline" ep \
    "${COMMON[@]}" --test sessile_precipitation --steps "$STEPS" --dt "$DT"
want pc && run "pore clogging to t = $PC_TF" pc \
    "${COMMON[@]}" "${PC_SAVE[@]}" --test sessile_pore_clogging --steps "$PC_STEPS" --dt "$DT" \
    --snapshot-focus-end "$PC_TF"

# --- Appendix B: interface thickness, discretization -------------------------
want lambda && run "interface thickness at fixed grid (profile collapse)" lambda \
    "${COMMON[@]}" --test sessile_precipitation --steps "$STEPS" --dt "$DT" \
    --interface-thickness-study --lambda-values "${LAMBDA_VALUES[@]}"
# lambda/dx fixed; dt scaled with (lambda/0.018)^2 for lambda < 0.018; the
# linear lambda -> 0 fits use lambda <= LIMIT_FIT_MAX. Finished runs are reused.
want lambda_limit && run "lambda -> 0 at fixed lambda/dx" lambda_limit \
    "${COMMON[@]}" --test sessile_precipitation --steps "$STEPS" --dt "$DT" \
    --interface-thickness-limit-study --limit-lambda-values "${LIMIT_LAMBDA[@]}" \
    --limit-t-eval "${LIMIT_T_EVAL[@]}" --limit-fit-max-lambda "$LIMIT_FIT_MAX"
want mesh && run "mesh convergence" mesh \
    "${COMMON[@]}" --test sessile_precipitation --steps "$STEPS" --dt "$DT" \
    --mesh-convergence-study --grid-scales "${GRID_SCALES[@]}" --convergence-t-eval "$CONV_T_EVAL"
want dt && run "time-step convergence" dt \
    "${COMMON[@]}" --test sessile_precipitation --steps "$STEPS" --dt "$DT" \
    --time-step-convergence-study --dt-values "${DT_VALUES[@]}" --convergence-t-eval "$CONV_T_EVAL"

# --- 6.4 evaporation law: humidity and vapour-diffusivity sweeps --------------
SWEEP_COMMON=(--test sessile_precipitation --steps "$SWEEP_STEPS" --dt "$DT" "${GRID[@]}" "${SAVE[@]}"
              "${MODEL[@]}" --diag-every "$DIAG_EVERY")
if want rh; then
    for chi in "${RH_CHI[@]}"; do
        run "humidity sweep: chi_v_ambient = $chi" "rh_$chi" \
            --outdir "$OUTDIR/rh_sweep/chi_$chi" "${SWEEP_COMMON[@]}" --tc-chi-v-ambient "$chi"
    done
fi
if want dv; then
    for dv in "${DV_VALUES[@]}"; do
        run "vapour-diffusivity sweep: D_v = $dv" "dv_$dv" \
            --outdir "$OUTDIR/dv_sweep/dv_$dv" "${SWEEP_COMMON[@]}" --tc-dv "$dv"
    done
fi

# --- POSTONLY: redraw the figures of the single runs from their saved output -----
# (--postprocess-only re-reads diagnostics.csv and snapshots/; nothing is simulated)
if [[ "$POSTONLY" == "1" ]]; then
    replot() {   # replot <label> <run dir> <solver args...>
        local label="$1" dir="$2"; shift 2
        if [[ -f "$dir/diagnostics.csv" || -d "$dir/manuscript_figures" ]]; then
            echo "=== redraw: $label ==="
            "$PYTHON" "$SCRIPT" "$@" --postprocess-only 2>&1 | tail -n 1
        else
            echo "(redraw skipped, no run: $dir)"
        fi
    }
    replot "contact angle from 120 deg" "$OUTDIR/sessile_contact_angle" \
        "${COMMON[@]}" --test sessile_contact_angle --steps "$CA_STEPS"
    replot "contact angle from 60 deg" "$OUTDIR/ca_60/sessile_contact_angle" \
        "${COMMON[@]}" --outdir "$OUTDIR/ca_60" --test sessile_contact_angle \
        --steps "$CA_STEPS" --initial-contact-angle 60 --radius 0.416
    replot "evaporation only" "$OUTDIR/evap_only/sessile_precipitation" \
        "${COMMON[@]}" --outdir "$OUTDIR/evap_only" --test sessile_precipitation \
        --steps "$STEPS" --dt "$DT" --R-prec 0
    replot "sessile precipitation baseline" "$OUTDIR/sessile_precipitation" \
        "${COMMON[@]}" --test sessile_precipitation --steps "$STEPS" --dt "$DT"
    replot "pore clogging" "$OUTDIR/sessile_pore_clogging" \
        "${COMMON[@]}" "${PC_SAVE[@]}" --test sessile_pore_clogging \
        --steps "$PC_STEPS" --dt "$DT" --snapshot-focus-end "$PC_TF"
    # parameter studies: the runs are reused, only figures and tables are rewritten
    replot "droplet-radius study" "$OUTDIR/droplet_radius_study" \
        "${COMMON[@]}" --test sessile_contact_angle \
        --droplet-radius-study --radius-scales "${RADIUS_SCALES[@]}" \
        --radius-study-until-settled --radius-study-settling-criterion flatness "${RADIUS_EXTRA[@]}"
    replot "interface thickness at fixed grid" "$OUTDIR/interface_thickness_study" \
        "${COMMON[@]}" --test sessile_precipitation --steps "$STEPS" --dt "$DT" \
        --interface-thickness-study --lambda-values "${LAMBDA_VALUES[@]}"
    replot "lambda -> 0 study" "$OUTDIR/interface_thickness_limit_study" \
        "${COMMON[@]}" --test sessile_precipitation --steps "$STEPS" --dt "$DT" \
        --interface-thickness-limit-study --limit-lambda-values "${LIMIT_LAMBDA[@]}" \
        --limit-t-eval "${LIMIT_T_EVAL[@]}" --limit-fit-max-lambda "$LIMIT_FIT_MAX"
    replot "mesh convergence" "$OUTDIR/mesh_convergence_study" \
        "${COMMON[@]}" --test sessile_precipitation --steps "$STEPS" --dt "$DT" \
        --mesh-convergence-study --grid-scales "${GRID_SCALES[@]}" --convergence-t-eval "$CONV_T_EVAL"
    replot "time-step convergence" "$OUTDIR/time_step_convergence_study" \
        "${COMMON[@]}" --test sessile_precipitation --steps "$STEPS" --dt "$DT" \
        --time-step-convergence-study --dt-values "${DT_VALUES[@]}" --convergence-t-eval "$CONV_T_EVAL"
fi

# --- validation figures --------------------------------------------------------
# Rate windows: humidity sweep [0.002, 0.01] (after the start-up adjustment);
# D_v sweep [0, 0.05] so that vapour transport can act. < 5 samples -> NaN.
echo "=== validation figures (evaporation law, Raoult-Kelvin arrest, salt skin, two-sided angle) ==="
if ! "$PYTHON" "$POST" --root "$OUTDIR" --out "$FIGDIR/validation" \
        --rate-window-start 0.002 --rate-window 0.01 \
        --dv-rate-window-start 0 --dv-rate-window 0.05 --min-samples 5 \
        2>&1 | tee "$OUTDIR/logs/validation.log"; then
    echo "WARNING: validation_plots.py failed (missing sweeps?) -- see $OUTDIR/logs/validation.log" >&2
fi

# --- evaporation only versus evaporation with precipitation -------------------
EVRUN="$OUTDIR/evap_only/sessile_precipitation"; EPRUN="$OUTDIR/sessile_precipitation"
if [[ -f "$EVRUN/diagnostics.csv" && -f "$EPRUN/diagnostics.csv" ]]; then
    echo "=== comparison: evaporation only vs. with precipitation ==="
    if ! "$PYTHON" "$COMPARE" --evap "$EVRUN" --precip "$EPRUN" --out "$FIGDIR/comparison" \
            --t-eval "$CONV_T_EVAL" 2>&1 | tee "$OUTDIR/logs/comparison.log"; then
        echo "WARNING: $COMPARE failed -- see $OUTDIR/logs/comparison.log" >&2
    fi
else
    echo "(comparison skipped: needs the evap and ep runs)"
fi

# --- collect the figures used by the manuscript ---------------------------------
echo "=== collecting figures into $FIGDIR/main, $FIGDIR/appendix, $FIGDIR/extra ==="
MISSING=0
PDF_MISSING=0
copy() {   # copy <source.png> <destination dir/ or file.png>; the .pdf next to it is copied too
    if [[ -f "$1" ]]; then cp "$1" "$2"; else echo "  missing: $1" >&2; MISSING=$((MISSING + 1)); return 0; fi
    local pdf="${1%.png}.pdf"
    if [[ -f "$pdf" ]]; then
        if [[ -d "$2" ]]; then cp "$pdf" "$2"; else cp "$pdf" "${2%.png}.pdf"; fi
    else
        echo "  no pdf: $pdf" >&2; PDF_MISSING=$((PDF_MISSING + 1))
    fi
}
R="$OUTDIR"; M="$FIGDIR/main"; A="$FIGDIR/appendix"; X="$FIGDIR/extra"; V="$FIGDIR/validation"
EPF="$R/sessile_precipitation/manuscript_figures"
PCF="$R/sessile_pore_clogging/manuscript_figures"
CAF="$R/sessile_contact_angle/manuscript_figures"
# Section 6 (11 figures)
copy "$R/droplet_radius_study/manuscript_figures/fig_droplet_radius_convergence.png" "$M/"
copy "$V/fig_contact_angle_two_sided.png"                         "$M/"
copy "$FIGDIR/comparison/fig_evaporation_vs_precipitation.png"      "$M/"
copy "$EPF/fig_interfaces_sessile_precipitation.png"              "$M/"
copy "$EPF/fig_diagnostics_sessile_precipitation.png"             "$M/"
copy "$CAF/fig_energy_budget_sessile_contact_angle.png"           "$M/fig_energy_law_contact_angle.png"
copy "$EPF/fig_energy_budget_sessile_precipitation.png"           "$M/fig_energy_law_sessile_precipitation.png"
copy "$V/fig_evaporation_rate.png"                                "$M/"
copy "$V/fig_raoult_kelvin_arrest.png"                            "$M/"
copy "$PCF/fig_interfaces_sessile_pore_clogging.png"              "$M/"
copy "$PCF/fig_pore_closure_sessile_pore_clogging.png"            "$M/"
# Appendix B (7 figures)
copy "$R/mesh_convergence_study/manuscript_figures/fig_mesh_convergence_raw_manuscript_sessile_precipitation.png" "$A/"
copy "$R/time_step_convergence_study/manuscript_figures/fig_time_step_convergence_raw_manuscript_sessile_precipitation.png" "$A/"
copy "$R/interface_thickness_study/manuscript_figures/fig_diffuse_interface_profile_collapse.png" "$A/"
copy "$V/fig_salt_skin.png"                                       "$A/fig_salt_skin_sessile_precipitation.png"
copy "$EPF/fig_interface_velocity_verification_sessile_precipitation.png" "$A/"
copy "$R/interface_thickness_study/manuscript_figures/fig_interface_thickness_study_sessile_precipitation.png" "$A/"
copy "$R/interface_thickness_limit_study/manuscript_figures/fig_interface_thickness_limit_sessile_precipitation.png" "$A/"
# produced but not used in the manuscript
for f in "$CAF/fig_contact_angle_sessile_contact_angle.png" \
         "$PCF/fig_energy_budget_sessile_pore_clogging.png" \
         "$PCF/fig_pore_opening_sessile_pore_clogging.png" \
         "$EPF/fig_energy_dissipation_rate_sessile_precipitation.png" \
         "$R/mesh_convergence_study/manuscript_figures/fig_mesh_convergence_manuscript_sessile_precipitation.png" \
         "$R/time_step_convergence_study/manuscript_figures/fig_time_step_convergence_manuscript_sessile_precipitation.png" \
         "$V/fig_humidity_evaporation.png" "$V/fig_transport_kinetics_crossover.png" \
         "$V/fig_contact_angle_two_sided_shapes.png"; do
    [[ -f "$f" ]] && cp "$f" "$X/"
    [[ -f "${f%.png}.pdf" ]] && cp "${f%.png}.pdf" "$X/"
done

# --- run summary ------------------------------------------------------------------
echo "=== run summary ==="
for log in ca evap ep pc; do
    if [[ -f "$OUTDIR/logs/$log.log" ]]; then
        echo "  $log: $(grep -E '^step=' "$OUTDIR/logs/$log.log" | tail -1 || true)"
    fi
done
echo "  warnings and failed runs:"
grep -H '\[warning\]\|^WARNING\|\[blow-up\]' "$OUTDIR"/logs/*.log 2>/dev/null | sed 's/^/    /' || echo "    none"
N_MAIN=$(find "$M" -maxdepth 1 -name '*.png' | wc -l)
N_APP=$(find "$A" -maxdepth 1 -name '*.png' | wc -l)
P_MAIN=$(find "$M" -maxdepth 1 -name '*.pdf' | wc -l)
P_APP=$(find "$A" -maxdepth 1 -name '*.pdf' | wc -l)
echo "Done: $N_MAIN/11 figures in $FIGDIR/main/, $N_APP/7 in $FIGDIR/appendix/ (PNG);"
echo "      $P_MAIN/11 and $P_APP/7 as PDF."
[[ "$PDF_MISSING" -gt 0 ]] && echo "($PDF_MISSING figure(s) without a PDF version, listed above.)"
if [[ "$MISSING" -gt 0 ]]; then
    if [[ -n "$ONLY" ]]; then
        echo "($MISSING figure(s) not available; expected when ONLY runs a subset of the steps.)"
    else
        echo "ERROR: $MISSING expected figure(s) missing -- see $OUTDIR/logs/." >&2
        exit 1
    fi
fi
