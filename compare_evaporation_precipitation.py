#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
compare_evaporation_precipitation.py -- evaporation only versus evaporation
with precipitation (companion of ternary_pf_solver.py).

Reads two runs of the sessile-droplet test that differ only in the
precipitation channel:
    <evap>/diagnostics.csv, <evap>/snapshots/      --R-prec 0 (evaporation only)
    <precip>/diagnostics.csv, <precip>/snapshots/  baseline (both channels)
and writes to --out:
    fig_evaporation_vs_precipitation.png/.pdf
        (a) initial state, (b) evaporation only and (c) with precipitation at
        the final time: liquid-gas (phi_l = 0.5) and mineral (phi_m = 0.5)
        contours over the new mineral, with one colour scale for (a)-(c);
        (d) liquid area A_l(t)/A_l(0);
        (e) brine salt fraction at the apex interface and the Raoult-Kelvin
            zero-evaporation salt fraction chi*;
        (f) precipitated salt relative to the initial salt inventory (the rest
            stays dissolved; the total is conserved to round-off).
    Panel titles are short because three panels share the text width
    (printed text size: figure_style.py).
    evaporation_vs_precipitation_summary.csv
        both runs at --t-eval times and at the final time. The liquid loss is
        split into the brine converted into mineral (liquid_to_mineral_rel,
        the new mineral area, since precipitation exchanges volume 1:1) and the
        evaporated liquid (liquid_evaporated_rel, the rest); all areas are
        relative to A_l(0), the energy terms relative to E_h(0).

Usage (from run_manuscript.sh):
    python3 compare_evaporation_precipitation.py \
        --evap manuscript_final_run/evap_only/sessile_precipitation \
        --precip manuscript_final_run/sessile_precipitation --out figures/comparison
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ternary_pf_solver as tpf   # same plot style, Params and panel labels


def read_diag(run: Path):
    with open(run/"diagnostics.csv") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"empty diagnostics: {run}")
    out = {}
    for k in rows[0]:
        try:
            out[k] = np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows])
        except ValueError:
            pass
    return out


def snapshot_at(run: Path, t):
    files = sorted((run/"snapshots").glob("snapshot_*.npz"))
    if not files:
        raise SystemExit(f"no snapshots in {run/'snapshots'}")
    times = np.array([float(np.load(f)["time"]) for f in files])
    return np.load(files[int(np.argmin(np.abs(times - t)))])


def value_at(D, key, t):
    """Linear interpolation of a diagnostics column at time t (NaN outside)."""
    tt, v = D["time"], D.get(key)
    if v is None or t < tt[0] - 1e-12 or t > tt[-1] + 1e-12:
        return float("nan")
    return float(np.interp(t, tt, v))


def salt_fractions(D):
    S0 = D["total_salt_like"][0]
    return D["total_dissolved_salt"]/S0, D["total_precipitated_salt_like"]/S0


def interfaces_panel(ax, snap, p, vmax, title):
    extent = [0, p.lx, 0, p.ly]
    im = ax.imshow(snap["precip"], origin="lower", extent=extent, aspect="equal",
                   vmin=0.0, vmax=vmax, interpolation="bilinear")
    ny, nx = snap["phi_l"].shape
    x, y = np.linspace(0, p.lx, nx), np.linspace(0, p.ly, ny)
    ax.contour(x, y, snap["phi_l"], levels=[0.5], linewidths=p.contour_linewidth,
               colors=p.liquid_contour_color, linestyles=p.liquid_contour_style)
    ax.contour(x, y, snap["phi_m"], levels=[0.5], linewidths=p.contour_linewidth,
               colors=p.mineral_contour_color, linestyles=p.mineral_contour_style)
    ax.set_title(title)
    ax.set_xlabel(r"$x$")
    ax.set_xlim(0, p.lx)
    ax.set_ylim(0, p.ly)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--evap", required=True, type=Path, help="run directory, evaporation only")
    ap.add_argument("--precip", required=True, type=Path, help="run directory, with precipitation")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--t-eval", type=float, nargs="*", default=[0.15],
                    help="additional times reported in the summary")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    E, P = read_diag(args.evap), read_diag(args.precip)
    t_end = min(E["time"][-1], P["time"][-1])
    p = tpf.Params()

    s0 = snapshot_at(args.precip, 0.0)
    sE, sP = snapshot_at(args.evap, t_end), snapshot_at(args.precip, t_end)
    vmax = max(0.04, float(np.max(sP["precip"])))

    fig = plt.figure(figsize=(12.6, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    top = [fig.add_subplot(gs[0, k]) for k in range(3)]
    bot = [fig.add_subplot(gs[1, k]) for k in range(3)]
    im = interfaces_panel(top[0], s0, p, vmax, r"initial state, $t=0$")
    interfaces_panel(top[1], sE, p, vmax, rf"evaporation only, $t={float(sE['time']):.2f}$")
    interfaces_panel(top[2], sP, p, vmax, rf"with precipitation, $t={float(sP['time']):.2f}$")
    top[0].set_ylabel(r"$y$")
    for ax in top[1:]:
        ax.set_yticklabels([])
    cb = fig.colorbar(im, ax=top, shrink=0.8, pad=0.01)
    cb.set_label("new mineral")

    styles = [(E, "evaporation only", "C0", "-"), (P, "with precipitation", "C3", "--")]
    ax = bot[0]
    for D, lab, c, ls in styles:
        ax.plot(D["time"], D["liquid_area"]/D["liquid_area"][0], color=c, ls=ls, label=lab)
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"$A_\ell(t)/A_\ell(0)$")
    ax.set_title("Liquid area")
    ax.legend()

    ax = bot[1]
    for D, lab, c, ls in styles:
        ax.plot(D["time"], D["lg_chi_c_interface"], color=c, ls=ls, label=rf"$\chi^c_{{\rm int}}$, {lab}")
        ax.plot(D["time"], D["lg_chi_c_arrest"], color=c, ls=":", lw=1.2, label=rf"$\chi^*$, {lab}")
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel("brine salt fraction")
    ax.set_title("Interface composition")
    ax.legend(fontsize=7)

    ax = bot[2]
    for D, lab, c, ls in styles:
        _, pre = salt_fractions(D)
        ax.plot(D["time"], pre, color=c, ls=ls, label=lab)
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel("precipitated / initial salt")
    ax.set_title("Salt in the mineral")
    ax.legend()

    for k, a in enumerate(top + bot):
        tpf._panel_label(a, f"({'abcdef'[k]})")
    out = args.out/"fig_evaporation_vs_precipitation"
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)

    # ---- summary table -------------------------------------------------------
    times = sorted(set([t for t in args.t_eval if t <= t_end] + [t_end]))
    keys = [("liquid_area_rel", None), ("liquid_to_mineral_rel", None), ("liquid_evaporated_rel", None),
            ("precipitated_mineral_area", "precipitated_mineral_area"),
            ("mean_chi_c_liquid", "mean_chi_c_liquid"), ("lg_chi_c_interface", "lg_chi_c_interface"),
            ("lg_chi_c_arrest", "lg_chi_c_arrest"), ("lg_arrest_gap", "lg_arrest_gap"),
            ("max_chi_c_brine", "max_chi_c_brine"), ("dissolved_salt_rel", None),
            ("precipitated_salt_rel", None), ("energy_change_rel", None),
            ("W_con_rel", None), ("W_bdry_rel", None), ("D_rx_rel", None),
            ("budget_residual_rel", "budget_residual_rel"),
            ("salt_budget_rel_error", "salt_budget_rel_error"),
            ("tc_max_energy_increase", "tc_max_energy_increase")]
    with open(args.out/"evaporation_vs_precipitation_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "time"] + [k for k, _ in keys])
        for D, lab, *_ in styles:
            E0 = D["budget_E0"][0] if "budget_E0" in D else D["E_phase"][0]
            dis, pre = salt_fractions(D)
            for t in times:
                row = []
                for k, col in keys:
                    if col is not None:
                        row.append(value_at(D, col, t))
                    elif k == "liquid_area_rel":
                        row.append(value_at(D, "liquid_area", t)/D["liquid_area"][0])
                    elif k == "liquid_to_mineral_rel":
                        # brine volume converted into mineral (precipitation
                        # exchanges volume 1:1): the new mineral area
                        row.append(value_at(D, "precipitated_mineral_area", t)/D["liquid_area"][0])
                    elif k == "liquid_evaporated_rel":
                        # liquid lost minus the part converted into mineral
                        row.append(1.0 - value_at(D, "liquid_area", t)/D["liquid_area"][0]
                                   - value_at(D, "precipitated_mineral_area", t)/D["liquid_area"][0])
                    elif k == "dissolved_salt_rel":
                        row.append(float(np.interp(t, D["time"], dis)))
                    elif k == "precipitated_salt_rel":
                        row.append(float(np.interp(t, D["time"], pre)))
                    elif k == "energy_change_rel":
                        row.append((value_at(D, "E_phase", t) - D["E_phase"][0])/E0)
                    elif k == "W_con_rel":
                        row.append(value_at(D, "budget_Wr_cum", t)/E0)
                    elif k == "W_bdry_rel":
                        row.append(value_at(D, "budget_W_bdry_cum", t)/E0)
                    elif k == "D_rx_rel":
                        row.append(value_at(D, "budget_D_rx_cum", t)/E0)
                w.writerow([lab, f"{t:g}"] + [f"{v:.6g}" for v in row])
    print(f"wrote {out}.png/.pdf and {args.out/'evaporation_vs_precipitation_summary.csv'}")


if __name__ == "__main__":
    main()
