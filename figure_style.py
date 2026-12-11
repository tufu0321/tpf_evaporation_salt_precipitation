# SPDX-License-Identifier: MIT
"""
figure_style.py -- one plot style and one printed text size for all figures
of the manuscript (used by ternary_pf_solver.py, validation_plots.py and
compare_evaporation_precipitation.py).

The figures are drawn at different sizes (5 to 16 inches wide) but are all
included at (a fraction of) the text width. With fixed font sizes in the
figure, the printed text would therefore differ by up to a factor of two
between figures. Before a manuscript figure is saved, normalize_fonts()
sets every text element to a fixed PRINTED size, by role:

    role                         printed size (pt)
    panel title, suptitle        PRINTED["title"]
    axis label, colorbar label   PRINTED["label"]
    tick label, offset text      PRINTED["tick"]
    legend text and title        PRINTED["legend"]
    panel label "(a)"            PRINTED["panel"]
    other text in a panel        PRINTED["annotation"]

The size in the figure is printed size x figure width / (displayed fraction x
TEXT_WIDTH_IN). DISPLAY_FRACTION lists, for every manuscript figure (by the
file name stem that the code writes), the fraction of the text width at which
the LaTeX source includes it. Figures not listed keep their own sizes.
install() makes this automatic for every Figure.savefig call.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

# Text width of the manuscript (article class, 11pt): 452.97 pt.
TEXT_WIDTH_IN = 452.97/72.27

# Printed font sizes in pt (the caption is set in about 10 pt).
PRINTED = {
    "title": 9.0,
    "label": 8.5,
    "tick": 7.5,
    "legend": 7.5,
    "panel": 8.5,
    "annotation": 7.5,
}

# Width at which each figure is included in the LaTeX source
# (\includegraphics[width=<fraction>\textwidth]{...}).
DISPLAY_FRACTION = {
    # Section 6
    "fig_droplet_radius_convergence": 1.0,
    "fig_contact_angle_two_sided": 1.0,
    "fig_evaporation_vs_precipitation": 1.0,
    "fig_interfaces_sessile_precipitation": 1.0,
    "fig_diagnostics_sessile_precipitation": 0.95,
    "fig_energy_budget_sessile_contact_angle": 1.0,     # -> fig_energy_law_contact_angle
    "fig_energy_budget_sessile_precipitation": 1.0,     # -> fig_energy_law_sessile_precipitation
    "fig_raoult_kelvin_arrest": 1.0,
    "fig_evaporation_rate": 1.0,
    "fig_interfaces_sessile_pore_clogging": 1.0,
    "fig_pore_closure_sessile_pore_clogging": 0.62,
    # Appendix B
    "fig_mesh_convergence_raw_manuscript_sessile_precipitation": 1.0,
    "fig_time_step_convergence_raw_manuscript_sessile_precipitation": 1.0,
    "fig_diffuse_interface_profile_collapse": 0.95,
    "fig_salt_skin": 1.0,                               # -> fig_salt_skin_sessile_precipitation
    "fig_interface_velocity_verification_sessile_precipitation": 0.70,
    "fig_interface_thickness_study_sessile_precipitation": 0.72,
    "fig_interface_thickness_limit_sessile_precipitation": 1.0,
}

# Common style (the solver's style; font family: Matplotlib's DejaVu Sans
# with DejaVu mathtext everywhere).
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "lines.linewidth": 1.35,
    "lines.markersize": 3.0,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "axes.grid": True,
    "grid.linewidth": 0.35,
    "grid.alpha": 0.35,
    "legend.frameon": False,
}

_PANEL_LABEL = re.compile(r"^\s*\(?[a-h]\)?\s*$")


def apply_style():
    plt.rcParams.update(STYLE)


def display_fraction(fname) -> float | None:
    stem = Path(str(fname)).stem
    return DISPLAY_FRACTION.get(stem)


def normalize_fonts(fig: Figure, fraction: float):
    """Set every text of fig to its printed size for a figure shown at
    fraction x text width."""
    k = fig.get_figwidth()/(fraction*TEXT_WIDTH_IN)    # figure pt per printed pt
    size = {role: pt*k for role, pt in PRINTED.items()}
    if fig._suptitle is not None:
        fig._suptitle.set_fontsize(size["title"])
    for t in fig.texts:
        t.set_fontsize(size["annotation"])
    for ax in fig.axes:
        for t in (ax.title, ax._left_title, ax._right_title):
            t.set_fontsize(size["title"])
        ax.xaxis.label.set_fontsize(size["label"])
        ax.yaxis.label.set_fontsize(size["label"])
        ax.tick_params(axis="both", which="both", labelsize=size["tick"])
        ax.xaxis.get_offset_text().set_fontsize(size["tick"])
        ax.yaxis.get_offset_text().set_fontsize(size["tick"])
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                t.set_fontsize(size["legend"])
            leg.get_title().set_fontsize(size["legend"])
        for t in ax.texts:
            t.set_fontsize(size["panel"] if _PANEL_LABEL.match(t.get_text()) else size["annotation"])
    for leg in fig.legends:
        for t in leg.get_texts():
            t.set_fontsize(size["legend"])


_original_savefig = Figure.savefig


def _savefig(self, fname, *args, **kwargs):
    if isinstance(fname, (str, Path)):
        frac = display_fraction(fname)
        if frac is not None:
            normalize_fonts(self, frac)
    return _original_savefig(self, fname, *args, **kwargs)


def install():
    """Apply the common style and normalize the text of every manuscript
    figure when it is saved."""
    apply_style()
    if Figure.savefig is not _savefig:
        Figure.savefig = _savefig
