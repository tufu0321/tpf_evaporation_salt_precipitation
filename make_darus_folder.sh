#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# =============================================================================
# make_darus_folder.sh -- assemble the data publication (DaRUS / Dataverse)
# from a finished run of run_manuscript.sh.
#
# Usage (from the folder that contains manuscript_final_run/ and figures/):
#   bash make_darus_folder.sh                      -> darus_upload/ and darus_upload.zip
#   SNAPSHOTS=all  bash make_darus_folder.sh       keep the snapshots of every run
#   SNAPSHOTS=none bash make_darus_folder.sh       no snapshots at all
#
# What is copied
#   README.md  dataset description (from DATA_README.md)
#   code/      the released code (this folder's scripts and documentation)
#   results/   per run: parameters.txt, diagnostics.csv, FAILED.txt (if any),
#              manuscript_figures/*.csv and *.txt (summary tables, captions);
#              logs/ of every step; snapshots/*.npz (see SNAPSHOTS)
#   figures/   the figures of the paper (main, appendix: PNG + PDF) and the
#              summary tables of the comparison and validation post-processing
# What is left out (reproducible or only needed to continue a run)
#   checkpoint.npz, snapshots/*.png, figures/ quick-look plots of single runs,
#   manuscript_figures/*.png|pdf of single runs (the paper's figures are in figures/)
#
# SNAPSHOTS=figures (default) keeps the .npz snapshots only of the runs whose
# figures need them (contact angle, evaporation only, precipitation, pore
# clogging, interface-thickness study), so that POSTONLY=1 can redraw every
# figure of the paper from the published data.
# =============================================================================
set -euo pipefail

RUN="${RUN:-manuscript_final_run}"
FIG="${FIG:-figures}"
OUT="${OUT:-darus_upload}"
SNAPSHOTS="${SNAPSHOTS:-figures}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

[[ -d "$RUN" ]] || { echo "ERROR: $RUN/ not found (run run_manuscript.sh first)" >&2; exit 1; }
[[ -d "$FIG" ]] || { echo "ERROR: $FIG/ not found" >&2; exit 1; }
rm -rf "$OUT" "$OUT.zip"
mkdir -p "$OUT/code" "$OUT/results" "$OUT/figures"

# --- code ----------------------------------------------------------------------
for f in ternary_pf_solver.py validation_plots.py compare_evaporation_precipitation.py \
         figure_style.py run_manuscript.sh make_darus_folder.sh requirements.txt \
         README.md CODE_REFERENCE.md CHANGELOG.md CITATION.cff LICENSE SHA256SUMS DATA_README.md; do
    [[ -f "$HERE/$f" ]] && cp "$HERE/$f" "$OUT/code/"
done
# dataset description (top level of the upload)
[[ -f "$HERE/DATA_README.md" ]] && cp "$HERE/DATA_README.md" "$OUT/README.md"

# --- results ---------------------------------------------------------------------
snapshot_wanted() {   # snapshot_wanted <run dir relative to $RUN>
    case "$SNAPSHOTS" in
        all)  return 0 ;;
        none) return 1 ;;
        *)    case "$1" in
                  sessile_contact_angle|ca_60/sessile_contact_angle|evap_only/sessile_precipitation|\
                  sessile_precipitation|sessile_pore_clogging|interface_thickness_study/*) return 0 ;;
                  *) return 1 ;;
              esac ;;
    esac
}
n_runs=0
while IFS= read -r diag; do
    rd="$(dirname "$diag")"; rel="${rd#"$RUN"/}"
    dest="$OUT/results/$rel"; mkdir -p "$dest"
    cp "$rd/diagnostics.csv" "$dest/"
    for f in parameters.txt FAILED.txt; do [[ -f "$rd/$f" ]] && cp "$rd/$f" "$dest/"; done
    if [[ -d "$rd/manuscript_figures" ]]; then
        mkdir -p "$dest/manuscript_figures"
        find "$rd/manuscript_figures" -maxdepth 1 \( -name '*.csv' -o -name '*.txt' \) -exec cp {} "$dest/manuscript_figures/" \;
    fi
    if snapshot_wanted "$rel" && [[ -d "$rd/snapshots" ]]; then
        mkdir -p "$dest/snapshots"
        find "$rd/snapshots" -maxdepth 1 -name '*.npz' -exec cp {} "$dest/snapshots/" \;
    fi
    n_runs=$((n_runs + 1))
done < <(find "$RUN" -name diagnostics.csv | sort)

# study-level summary tables (e.g. mesh_convergence_study/manuscript_figures)
while IFS= read -r d; do
    rel="${d#"$RUN"/}"; mkdir -p "$OUT/results/$rel"
    find "$d" -maxdepth 1 \( -name '*.csv' -o -name '*.txt' \) -exec cp {} "$OUT/results/$rel/" \;
done < <(find "$RUN" -mindepth 2 -maxdepth 2 -type d -name manuscript_figures | sort)
[[ -d "$RUN/logs" ]] && cp -r "$RUN/logs" "$OUT/results/"

# --- figures -----------------------------------------------------------------------
for d in main appendix; do
    [[ -d "$FIG/$d" ]] && cp -r "$FIG/$d" "$OUT/figures/"
done
for d in comparison validation; do
    if [[ -d "$FIG/$d" ]]; then
        mkdir -p "$OUT/figures/$d"
        find "$FIG/$d" -maxdepth 1 \( -name '*.csv' -o -name '*.txt' \) -exec cp {} "$OUT/figures/$d/" \;
    fi
done

# --- checksums of all data files and one zip (Dataverse unpacks it on upload) -------
( cd "$OUT" && find . -type f ! -name MANIFEST.sha256 | sort | xargs sha256sum > MANIFEST.sha256 )
( cd "$OUT" && zip -qr "../$OUT.zip" . )
echo "Runs: $n_runs   snapshots: $SNAPSHOTS"
du -sh "$OUT" "$OUT.zip"
echo "Upload $OUT.zip to DaRUS: it is unpacked into the folder structure above."
