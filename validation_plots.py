#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
validation_plots.py -- validation figures of the evaporation law and of the
two-sided contact-angle test (companion of ternary_pf_solver.py).

Reads the runs produced by run_manuscript.sh:

    <root>/rh_sweep/chi_<value>/sessile_precipitation/{diagnostics.csv, parameters.txt}
    <root>/dv_sweep/dv_<value>/sessile_precipitation/{diagnostics.csv, parameters.txt}
    <root>/sessile_precipitation/{diagnostics.csv, parameters.txt}      (baseline)

and writes to <out>/:

  fig_humidity_evaporation.png        (a) A_l(t)/A_l(0) for each ambient humidity
                                      (b) initial evaporation rate vs undersaturation
                                          chi_sat - chi_amb, with a linear fit
                                      (c) precipitated area at t_f vs relative humidity
  fig_transport_kinetics_crossover.png
                                      evaporation rate vs vapour diffusivity D_v and
                                      the series-resistance form 1/r = a + b/D_v
                                      (kinetic + transport resistance; cf. the
                                      diffusion/reaction crossover of Zendehroud et al.
                                      2026, Eq. (7))
  fig_raoult_kelvin_arrest.png        measured interfacial brine salt fraction at t_f vs
                                      the root chi* of A_e(chi*, chi_v) = -sigma_lg H
                                      (Raoult-Kelvin equilibrium, velocity law with V = 0),
                                      no fitted parameters
  fig_salt_skin.png                   interfacial vs mean brine salt fraction and the
                                      interface Peclet number lambda |V| / D_c (baseline)
  fig_evaporation_rate.png            main-text figure (manuscript, evaporation law):
                                      (a) humidity rate vs undersaturation,
                                      (b) rate vs D_v with the fit 1/r = a' + b'/sqrt(D_v),
                                      (c) 1/rate vs 1/sqrt(D_v)
  validation_summary.csv              fitted slopes/intercepts and deviations

Only the rate fits in (1)-(2) contain fitted constants; they test the functional
form (linearity in undersaturation, series resistance), not a model parameter.
The arrest test (3) and the predicted zero-rate point in (1b) are parameter-free.

Also written:
  fig_contact_angle_two_sided.png     apparent angle versus time for the contact-angle
                                      benchmark started at 120 deg
                                      (<root>/sessile_contact_angle) and at 60 deg
                                      (<root>/ca_60/sessile_contact_angle); both relax
                                      to theta_Y = 90 deg.
  fig_contact_angle_two_sided_shapes.png
                                      initial and final liquid-gas interfaces of both.

Rate windows: rates are least-squares slopes of the liquid area over all
diagnostics samples in a window [t0, t1] (run the sweeps with --diag-every);
fewer than --min-samples samples give NaN and a warning. The humidity window
starts at t = 0.002, after the start-up adjustment of the diffuse profile to
the chemical energy. The D_v sweep uses a longer window so that vapour
transport can act; within it the vapour field is not quasi-steady at small
D_v, so fig_evaporation_rate fits the transient form 1/r = a' + b'/sqrt(D_v)
(the quasi-steady form 1/r = a + b/D_v is reported in the summary).

Usage: python3 validation_plots.py --root manuscript_final_run --out figures/validation
"""
import argparse
import csv
import math
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
import figure_style   # common style and printed text size (same folder)
figure_style.install()


# ---------------------------------------------------------------- I/O helpers
def read_params(path: Path):
    out = {}
    for line in path.read_text().splitlines():
        if " = " not in line:
            continue
        k, v = line.split(" = ", 1)
        v = v.strip()
        try:
            out[k.strip()] = float(v)
        except ValueError:
            out[k.strip()] = {"None": None, "True": True, "False": False}.get(v, v)
    return out


def read_diag(path: Path):
    rows = list(csv.DictReader(path.open()))
    keys = rows[0].keys()
    def f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return float("nan")
    return {k: np.array([f(r[k]) for r in rows]) for k in keys}


def find_runs(base: Path):
    runs = []
    if not base.exists():
        return runs
    for d in sorted(base.iterdir()):
        run = d/"sessile_precipitation"
        if (run/"diagnostics.csv").exists() and (run/"parameters.txt").exists():
            runs.append((read_params(run/"parameters.txt"), read_diag(run/"diagnostics.csv")))
    return runs


# ---------------------------------------------------------------- theory (closed forms of the paper)
def omega_c(x, p):
    psi = 0.5*p["tc_a_c"]*(x - p["chi_c_eq"])**2
    return psi - x*p["tc_a_c"]*(x - p["chi_c_eq"])


def Q_e(chi_v, p):
    return p["tc_a_v"]*p["chi_v_sat"]*(p["rho_l"] - 0.5*p["rho_g"]*(chi_v + p["chi_v_sat"]))


def A_e(chi_c, chi_v, p):
    chi_ref = p["chi_c_eq"] if p.get("tc_chi_c_ref") is None else p["tc_chi_c_ref"]
    return Q_e(chi_v, p)*(1.0 - chi_v/p["chi_v_sat"]) + p["rho_l"]*(omega_c(chi_c, p) - omega_c(chi_ref, p))


def arrest_concentration(chi_v, H, p):
    """Root chi* of A_e(chi*, chi_v) = -sigma_lg H (V = 0 in the velocity law); A_e is
    decreasing in chi_c > 0, so bisection on [0, 5] is safe."""
    sigma = math.sqrt(p["c_l"] + p["c_g"])/3.0          # omega = 1
    target = -sigma*H
    lo, hi = 0.0, 5.0
    if (A_e(lo, chi_v, p) - target)*(A_e(hi, chi_v, p) - target) > 0:
        return float("nan")
    for _ in range(80):
        mid = 0.5*(lo + hi)
        if (A_e(mid, chi_v, p) - target) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5*(lo + hi)


def zero_rate_chi_v(chi_c0, H0, p):
    """Ambient vapour fraction at which the t = 0 driving force of the
    liquid-gas interface vanishes, A_e(chi_c0, chi_v) + sigma H0 = 0 (velocity law
    with V = 0 at the initial state). A_e is decreasing in chi_v, so bisection
    on [0, 4 chi_sat] is safe. Returns nan if there is no root there."""
    sigma = math.sqrt(p["c_l"] + p["c_g"])/3.0
    g = lambda cv: A_e(chi_c0, cv, p) + sigma*H0
    lo, hi = 0.0, 4.0*p["chi_v_sat"]
    if g(lo)*g(hi) > 0:
        return float("nan")
    for _ in range(80):
        mid = 0.5*(lo + hi)
        if g(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5*(lo + hi)


# ---------------------------------------------------------------- measurements
def window_rate(t, A, t0, t1, min_samples=5, label=""):
    """Mean rate -dA_l/dt over [t0, t1]: least-squares slope over ALL samples
    in the window. Returns (rate, n_samples); NaN if n < min_samples."""
    m = (t >= t0 - 1e-12) & (t <= t1 + 1e-12) & np.isfinite(A)
    n = int(np.count_nonzero(m))
    if n < min_samples:
        warnings.warn(f"{label}: only {n} diagnostics samples in [{t0:g}, {t1:g}] "
                      f"(need {min_samples}); rerun with a smaller --diag-every. Rate set to NaN.")
        return float("nan"), n
    return float(-np.polyfit(t[m], A[m], 1)[0]), n


def local_slope(t, y, lag):
    """dy/dt from a linear least-squares fit over |t - t_i| <= lag/2 (at least
    three samples). Robust to the sample spacing, unlike np.gradient on
    densely written diagnostics."""
    out = np.full_like(y, np.nan, dtype=float)
    for i in range(len(t)):
        m = np.abs(t - t[i]) <= 0.5*lag + 1e-12
        if np.count_nonzero(m) < 3:
            j = np.argsort(np.abs(t - t[i]))[:3]
            m = np.zeros_like(t, dtype=bool); m[j] = True
        out[i] = np.polyfit(t[m], y[m], 1)[0]
    return out


def run_label(p):
    return f"RH={p['tc_chi_v_ambient']/p['chi_v_sat']:.2f}, Dv={p['tc_Dv']:g}"


def linfit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(ok) < 2:
        return float("nan"), float("nan"), float("nan")
    k, c = np.polyfit(x[ok], y[ok], 1)
    yhat = k*x[ok] + c
    ss = np.sum((y[ok] - np.mean(y[ok]))**2)
    r2 = 1.0 - np.sum((y[ok] - yhat)**2)/ss if ss > 0 else float("nan")
    return float(k), float(c), float(r2)


def brine_check(runs, summary):
    """Largest brine salt fraction over all runs (needs the max_chi_c_brine column)."""
    vals = [(run_label(p), float(np.nanmax(d["max_chi_c_brine"])))
            for p, d in runs if "max_chi_c_brine" in d]
    if not vals:
        return
    lab, vmax = max(vals, key=lambda x: x[1])
    summary.append(("max_brine_chi_c_all_runs", vmax))
    if vmax > 1.0:
        print(f"WARNING: brine salt fraction exceeds 1 (max {vmax:.3f}, {lab}): negative "
              f"liquid water, chi_c is not a mass fraction. Increase tc_a_c.")


def save(fig, out: Path, name: str):
    from matplotlib.ticker import MaxNLocator
    for a in fig.axes:
        if a.get_xscale() == "linear":
            a.xaxis.set_major_locator(MaxNLocator(6))
    fig.savefig(out/f"{name}.png", dpi=300)
    fig.savefig(out/f"{name}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- figures
def humidity_figure(rh, out, win, min_samples, summary):
    t0, t1 = win
    rh = sorted(rh, key=lambda r: r[0]["tc_chi_v_ambient"])
    fig, ax = plt.subplots(1, 3, figsize=(12.0, 3.5), constrained_layout=True)
    under, rates, RH, Ap, nsamp, x0_pred = [], [], [], [], [], []
    for p, d in rh:
        chi_amb = p["tc_chi_v_ambient"]
        t, A = d["time"], d["liquid_area"]
        ax[0].plot(t, A/A[0], label=f"RH = {chi_amb/p['chi_v_sat']:.2f}")
        under.append(p["chi_v_sat"] - chi_amb)
        r, n = window_rate(t, A, t0, t1, min_samples, run_label(p))
        rates.append(r); nsamp.append(n)
        RH.append(chi_amb/p["chi_v_sat"])
        Ap.append(d["precipitated_mineral_area"][-1])
        cc0 = d.get("lg_chi_c_interface"); kap = d.get("lg_interface_curvature_center")
        if cc0 is not None and kap is not None:
            cv_star = zero_rate_chi_v(float(cc0[0]), -float(kap[0]), p)
            x0_pred.append(p["chi_v_sat"] - cv_star)
    ax[0].set_xlabel(r"time $t$"); ax[0].set_ylabel(r"$A_\ell(t)/A_\ell(0)$")
    ax[0].set_title("(a) liquid area", fontsize=10); ax[0].legend(frameon=False, fontsize=7)
    k, c, r2 = linfit(under, rates)
    x0p = float(np.nanmean(x0_pred)) if x0_pred else float("nan")
    xlo = min(0.0, x0p*1.1 if np.isfinite(x0p) else 0.0, (-c/k)*1.1 if np.isfinite(k) and k else 0.0)
    xs = np.linspace(xlo, max(under)*1.05, 50)
    ax[1].plot(under, rates, "o")
    ax[1].axhline(0.0, color="0.7", linewidth=0.6)
    ax[1].axvline(0.0, color="0.7", linewidth=0.6)
    if np.isfinite(k):
        ax[1].plot(xs, k*xs + c, "--", label=f"linear fit, $R^2$ = {r2:.3f}")
    ax[1].set_xlabel(r"undersaturation $\chi^v_{\rm sat}-\chi^v_{\rm amb}$")
    ax[1].set_ylabel(rf"initial rate $-\dot A_\ell$, $t\in[{t0:g},{t1:g}]$")
    ax[1].set_title("(b) evaporation rate", fontsize=10); ax[1].legend(frameon=False, fontsize=7)
    ax[2].plot(RH, Ap, "s-")
    ax[2].set_xlabel(r"relative humidity $\chi^v_{\rm amb}/\chi^v_{\rm sat}$")
    ax[2].set_ylabel(r"$A_{\rm precip}(t_f)$")
    ax[2].set_title("(c) precipitate at $t_f$", fontsize=10)
    for a in ax:
        a.grid(True, linewidth=0.35, alpha=0.35)
    save(fig, out, "fig_humidity_evaporation")
    _RATE_DATA["humidity"] = dict(under=np.asarray(under, float), rates=np.asarray(rates, float),
                                  k=k, c=c, r2=r2, x0p=x0p, win=(t0, t1))
    summary += [("humidity_rate_window_start", t0), ("humidity_rate_window_end", t1),
                ("humidity_rate_min_samples", float(min(nsamp))),
                ("humidity_rate_slope", k), ("humidity_rate_intercept", c), ("humidity_rate_R2", r2),
                ("humidity_zero_rate_undersaturation_fit", -c/k if k else float("nan")),
                ("humidity_zero_rate_undersaturation_predicted", x0p)]


def transport_figure(dv, out, win, min_samples, summary):
    t0, t1 = win
    dv = sorted(dv, key=lambda r: r[0]["tc_Dv"])
    D = np.array([p["tc_Dv"] for p, _ in dv])
    rn = [window_rate(d["time"], d["liquid_area"], t0, t1, min_samples, run_label(p)) for p, d in dv]
    r = np.array([x[0] for x in rn]); nsamp = [x[1] for x in rn]
    b, a, r2 = linfit(1.0/D, 1.0/r)            # 1/r = a + b/D   (quasi-steady vapour field)
    bs, as_, r2s = linfit(1.0/np.sqrt(D), 1.0/r)   # 1/r = a + b'/sqrt(D) (transient diffusion)
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.5), constrained_layout=True)
    ax[0].loglog(D, r, "o", label="simulation")
    if np.isfinite(a) and a > 0 and b > 0:
        Ds = np.logspace(np.log10(D.min()/2), np.log10(D.max()*2), 100)
        ax[0].loglog(Ds, 1.0/(a + b/Ds), "--", label=r"$1/(a+b/D_v)$")
        ax[0].loglog(Ds, Ds/b, ":", color="0.5", label="transport limit")
        ax[0].axhline(1.0/a, color="0.5", linestyle="-.", linewidth=0.8, label="kinetic limit")
        ax[0].axvline(b/a, color="0.75", linewidth=0.8, label=rf"crossover $D_v^*=b/a$ = {b/a:.3g}")
        if np.isfinite(as_) and as_ > 0 and bs > 0:
            ax[0].loglog(Ds, 1.0/(as_ + bs/np.sqrt(Ds)), "-", color="0.6", linewidth=0.8,
                         label=r"$1/(a'+b'/\sqrt{D_v})$")
    ax[0].set_xlabel(r"vapour diffusivity $D_v$")
    ax[0].set_ylabel(rf"initial rate $-\dot A_\ell$, $t\in[{t0:g},{t1:g}]$")
    ax[0].set_title("(a) transport–kinetics crossover", fontsize=10); ax[0].legend(frameon=False, fontsize=7)
    ax[1].plot(1.0/D, 1.0/r, "o")
    if np.isfinite(a):
        xs = np.linspace(0, (1.0/D).max()*1.05, 50)
        ax[1].plot(xs, a + b*xs, "--", label=f"$a$={a:.3g}, $b$={b:.3g}, $R^2$={r2:.3f}")
    if np.isfinite(as_):
        xs2 = np.linspace((1.0/D).min()*0.5, (1.0/D).max()*1.05, 80)
        ax[1].plot(xs2, as_ + bs/np.sqrt(1.0/xs2), "-", color="0.6", linewidth=0.8,
                   label=rf"$a'+b'/\sqrt{{D_v}}$, $R^2$={r2s:.3f}")
    ax[1].set_xlabel(r"$1/D_v$"); ax[1].set_ylabel(r"$1/(-\dot A_\ell)$")
    ax[1].set_title("(b) series resistances", fontsize=10); ax[1].legend(frameon=False, fontsize=8)
    for x in ax:
        x.grid(True, which="both", linewidth=0.35, alpha=0.35)
    save(fig, out, "fig_transport_kinetics_crossover")
    _RATE_DATA["dv"] = dict(D=D, r=r, a=a, b=b, r2=r2, as_=as_, bs=bs, r2s=r2s, win=(t0, t1))
    summary += [("dv_rate_window_start", t0), ("dv_rate_window_end", t1),
                ("dv_rate_min_samples", float(min(nsamp))),
                ("kinetic_resistance_a", a), ("transport_resistance_b", b), ("series_fit_R2", r2),
                ("crossover_Dv_b_over_a", b/a if a else float("nan")),
                ("sqrtD_fit_a", as_), ("sqrtD_fit_b", bs), ("sqrtD_fit_R2", r2s)]


_RATE_DATA = {}


def evaporation_rate_figure(out):
    """Main-text figure: (a) initial rate vs undersaturation, (b) rate vs D_v
    with the transient-diffusion fit 1/(a' + b'/sqrt(D_v)), (c) 1/rate vs
    1/sqrt(D_v)."""
    h, v = _RATE_DATA.get("humidity"), _RATE_DATA.get("dv")
    if h is None or v is None:
        print("WARNING: fig_evaporation_rate needs both sweeps; not written")
        return
    fig, ax = plt.subplots(1, 3, figsize=(12.0, 3.4), constrained_layout=True)
    ax[0].plot(h["under"], h["rates"], "o")
    if np.isfinite(h["k"]):
        x0f = -h["c"]/h["k"] if h["k"] else 0.0
        xs = np.linspace(min(0.0, x0f*1.1), float(np.nanmax(h["under"]))*1.05, 50)
        ax[0].plot(xs, h["k"]*xs + h["c"], "--", label=f"linear fit, $R^2$ = {h['r2']:.4f}")
    ax[0].axhline(0.0, color="0.7", linewidth=0.6); ax[0].axvline(0.0, color="0.7", linewidth=0.6)
    ax[0].set_xlabel(r"undersaturation $\chi^v_{\rm sat}-\chi^v_{\rm amb}$")
    ax[0].set_ylabel(r"liquid-loss rate $-\dot A_\ell$")
    ax[0].set_title("(a) humidity", fontsize=10); ax[0].legend(frameon=False, fontsize=7)
    D, r, a, b = v["D"], v["r"], v["as_"], v["bs"]
    ax[1].loglog(D, r, "o", label="simulation")
    if np.isfinite(a) and a > 0 and b > 0:
        Ds = np.logspace(np.log10(D.min()/2), np.log10(D.max()*2), 100)
        ax[1].loglog(Ds, 1.0/(a + b/np.sqrt(Ds)), "--", label=r"$1/(a'+b'/\sqrt{D_v})$")
        ax[1].loglog(Ds, np.sqrt(Ds)/b, ":", color="0.5", label="transport limit")
        ax[1].axhline(1.0/a, color="0.5", linestyle="-.", linewidth=0.8, label="kinetic limit")
        ax[1].set_ylim(0.6*np.nanmin(r), 2.0/a)
    ax[1].set_xlabel(r"vapour diffusivity $D_v$"); ax[1].set_ylabel(r"liquid-loss rate $-\dot A_\ell$")
    ax[1].set_title("(b) vapour transport", fontsize=10); ax[1].legend(frameon=False, fontsize=7)
    x = 1.0/np.sqrt(D)
    ax[2].plot(x, 1.0/r, "o")
    if np.isfinite(a):
        xs = np.linspace(0, x.max()*1.05, 50)
        ax[2].plot(xs, a + b*xs, "--", label=f"$a'$={a:.3g}, $b'$={b:.3g}, $R^2$={v['r2s']:.3f}")
    ax[2].set_xlabel(r"$1/\sqrt{D_v}$"); ax[2].set_ylabel(r"$1/(-\dot A_\ell)$")
    ax[2].set_title("(c) kinetic and transport resistances", fontsize=10)
    ax[2].legend(frameon=False, fontsize=8)
    for x_ in ax:
        x_.grid(True, which="both", linewidth=0.35, alpha=0.35)
    save(fig, out, "fig_evaporation_rate")


def _settling_time(t, th, theta_y, tol=1.0):
    """First saved time after which |theta - theta_Y| < tol for good."""
    ok = np.abs(th - theta_y) < tol
    for i in range(len(t)):
        if np.all(ok[i:]):
            return float(t[i])
    return float("nan")


def _final_snapshot_interfaces(run: Path, p):
    """(x, y) arrays of the phi_l - phi_g = 0 contour for the first and the
    last snapshot of a run, restricted to above the substrate."""
    snaps = sorted((run/"snapshots").glob("snapshot_*.npz"))
    if len(snaps) < 2:
        return None
    out = []
    for f in (snaps[0], snaps[-1]):
        d = np.load(f)
        pl, pg = d["phi_l"], d["phi_g"]
        ny, nx = pl.shape
        x = (np.arange(nx) + 0.5)*p["lx"]/nx
        y = (np.arange(ny) + 0.5)*p["ly"]/ny
        cs = plt.figure().add_subplot().contour(x, y, pl - pg, levels=[0.0])
        segs = cs.allsegs[0]
        plt.close("all")
        pts = np.concatenate(segs) if segs else np.zeros((0, 2))
        pts = pts[pts[:, 1] > p["substrate_height"] + 0.25*p["eps_if"]]
        out.append((float(d["time"]), pts))
    return out


def contact_angle_two_sided_figure(root: Path, out: Path, summary):
    runs = []
    for label, sub_ in (("120", root/"sessile_contact_angle"),
                        ("60", root/"ca_60"/"sessile_contact_angle")):
        if (sub_/"diagnostics.csv").exists() and (sub_/"parameters.txt").exists():
            runs.append((label, sub_, read_params(sub_/"parameters.txt"), read_diag(sub_/"diagnostics.csv")))
    if len(runs) < 2:
        print("WARNING: two-sided contact-angle figure needs both CA runs; not written")
        return
    theta_y = float(runs[0][2].get("equilibrium_contact_angle_deg", 90.0))
    fig, ax = plt.subplots(figsize=(5.4, 3.5), constrained_layout=True)
    ax.axhspan(theta_y - 1.0, theta_y + 1.0, color="tab:green", alpha=0.15, linewidth=0,
               label=r"$|\theta_{\rm app}-\theta_Y|<1^\circ$")
    for (label, _, p, d), c in zip(runs, ("tab:blue", "tab:orange")):
        t, th = d["time"], d["apparent_contact_angle_deg"]
        m = np.isfinite(th)
        t1 = _settling_time(t[m], th[m], theta_y)
        ax.plot(t[m], th[m], "-", color=c,
                label=rf"start at ${float(p['initial_contact_angle_deg']):.0f}^\circ$"
                      + (rf", $t_{{1^\circ}}={t1:.2g}$" if np.isfinite(t1) else ""))
        summary += [(f"ca_{label}_theta_final", float(th[m][-1])),
                    (f"ca_{label}_t_1deg", t1)]
    ax.axhline(theta_y, color="k", linestyle="--", linewidth=1.0,
               label=rf"$\theta_Y={theta_y:.0f}^\circ$")
    ax.set_xlabel(r"time $t$"); ax.set_ylabel(r"apparent contact angle $\theta_{\rm app}$ [$^\circ$]")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(True, linewidth=0.35, alpha=0.35)
    save(fig, out, "fig_contact_angle_two_sided")

    fig, ax = plt.subplots(figsize=(5.4, 3.0), constrained_layout=True)
    for (label, run, p, _), c in zip(runs, ("tab:blue", "tab:orange")):
        sh = _final_snapshot_interfaces(run, p)
        if sh is None:
            continue
        (t0, a), (t1, b) = sh
        ax.plot(a[:, 0], a[:, 1], ".", ms=1.2, color=c, alpha=0.5)
        ax.plot(b[:, 0], b[:, 1], ".", ms=2.0, color=c,
                label=rf"{float(p['initial_contact_angle_deg']):.0f}$^\circ$: initial (light), $t={t1:.2g}$")
    p0 = runs[0][2]
    ax.axhline(p0["substrate_height"], color="0.2", linewidth=1.0)
    ax.set_aspect("equal"); ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$y$")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.grid(True, linewidth=0.35, alpha=0.35)
    save(fig, out, "fig_contact_angle_two_sided_shapes")


def arrest_figure(rh, out, summary):
    rh = sorted(rh, key=lambda r: r[0]["tc_chi_v_ambient"])
    RH, meas, pred_local, pred_amb, vfrac, gaps = [], [], [], [], [], []
    for p, d in rh:
        chi_amb = p["tc_chi_v_ambient"]
        cc = d.get("lg_chi_c_interface"); cv = d.get("lg_chi_v_interface")
        kap = d.get("lg_interface_curvature_center")
        if cc is None or cv is None or kap is None:
            continue
        t = d["time"]
        if "lg_chi_c_arrest" in d:              # same closed form, every sample
            star = d["lg_chi_c_arrest"]; star_amb = d["lg_chi_c_arrest_ambient"]
        else:                                   # older runs: bisection here
            star = np.array([arrest_concentration(float(v), -float(k), p) for v, k in zip(cv, kap)])
            star_amb = np.array([arrest_concentration(chi_amb, -float(k), p) for k in kap])
        RH.append(chi_amb/p["chi_v_sat"])
        meas.append(float(cc[-1]))
        pred_local.append(float(star[-1]))
        pred_amb.append(float(star_amb[-1]))
        gaps.append((RH[-1], t, cc - star))
        V = local_slope(t, d["lg_interface_height_center"], lag=max(0.01, 3*np.median(np.diff(t))))
        vfrac.append(abs(V[-1])/max(np.nanmax(np.abs(V[1:])), 1e-30))
    if not RH:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 3.7), constrained_layout=True)
    ax[0].plot(RH, meas, "o", label=r"measured $\chi^c$ at the interface, $t_f$")
    ax[0].plot(RH, pred_local, "--s", label=r"root of $\mathcal{A}_e(\chi^{\ast},\chi^v_{\rm int})=-\sigma\mathcal{H}$")
    ax[0].plot(RH, pred_amb, ":", color="0.4", label=r"same with $\chi^v=\chi^v_{\rm amb}$")
    if max(meas + pred_local) > 0.97:
        ax[0].axhline(1.0, color="0.75", linewidth=0.6)
    ax[0].set_xlabel(r"relative humidity $\chi^v_{\rm amb}/\chi^v_{\rm sat}$")
    ax[0].set_ylabel(r"interfacial brine salt fraction $\chi^c$")
    ax[0].set_title("(a) where evaporation stops (no fitted parameters)", fontsize=10)
    ax[0].legend(frameon=False, fontsize=7)
    for rhv, t, g in gaps:
        ax[1].plot(t, g, label=f"RH = {rhv:.2f}")
    ax[1].axhline(0.0, color="0.5", linewidth=0.7)
    ax[1].set_xlabel(r"time $t$")
    ax[1].set_ylabel(r"$\chi^c_{\rm int}-\chi^{\ast}$")
    ax[1].set_title(r"(b) approach to $\chi^\ast$", fontsize=10)
    ax[1].legend(frameon=False, fontsize=7)
    for a in ax:
        a.grid(True, linewidth=0.35, alpha=0.35)
    save(fig, out, "fig_raoult_kelvin_arrest")
    dev = np.array(meas) - np.array(pred_local)
    summary += [("arrest_max_abs_deviation", float(np.nanmax(np.abs(dev)))),
                ("arrest_mean_deviation", float(np.nanmean(dev))),
                ("arrest_final_velocity_fraction_max", float(np.max(vfrac)))]
    with (out/"raoult_kelvin_arrest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["RH", "chi_c_interface_measured", "chi_star_local", "chi_star_ambient",
                    "gap_measured_minus_local", "V_final_over_V_max"])
        for row in zip(RH, meas, pred_local, pred_amb, dev, vfrac):
            w.writerow(row)


def skin_figure(base, out, summary):
    if base is None:
        return
    p, d = base
    t = d["time"]
    cc = d.get("lg_chi_c_interface")
    if cc is None:
        return
    lag = max(0.01, 3*np.median(np.diff(t)))
    V = np.abs(local_slope(t, d["lg_interface_height_center"], lag))
    Pe = p["eps_if"]*V/p["Dc"]
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.4), constrained_layout=True)
    ax[0].plot(t, cc, label=r"interface $\chi^c$")
    ax[0].plot(t, d["mean_chi_c_liquid"], label=r"mean $\chi^c$ in the brine")
    ax[0].axhline(p["chi_c_eq"], color="0.6", linestyle=":", label=r"$\chi^c_{\rm eq}$")
    ax[0].set_xlabel(r"time $t$"); ax[0].set_ylabel(r"brine salt fraction $\chi^c$")
    ax[0].set_title(f"(a) salt-enriched skin (RH = {p['tc_chi_v_ambient']/p['chi_v_sat']:.2f}, "
                    f"$D_c$ = {p['Dc']:g})", fontsize=10)
    ax[0].legend(frameon=False, fontsize=8, loc="center right")
    ax[1].semilogy(t[1:], Pe[1:])
    ax[1].axhline(1.0, color="0.6", linewidth=0.6)
    ax[1].set_xlabel(r"time $t$"); ax[1].set_ylabel(r"$\lambda|V_n|/D_\ell^c$")
    ax[1].set_title("(b) interface Péclet number", fontsize=10)
    for a in ax:
        a.grid(True, which="both", linewidth=0.35, alpha=0.35)
    save(fig, out, "fig_salt_skin")
    below = np.where(Pe[1:] < 1.0)[0]
    summary += [("skin_max_interface_chi_c", float(np.nanmax(cc))),
                ("skin_final_interface_minus_mean", float(cc[-1] - d["mean_chi_c_liquid"][-1])),
                ("skin_max_Peclet", float(np.nanmax(Pe[1:]))),
                ("skin_time_Peclet_below_1", float(t[1:][below[0]]) if below.size else float("nan"))]


def pick_skin_run(rh, base, chi_amb=None):
    """Densely sampled humidity run at the baseline humidity (else baseline)."""
    target = chi_amb if chi_amb is not None else (base[0]["tc_chi_v_ambient"] if base else None)
    if target is not None:
        for p, d in rh:
            if abs(p["tc_chi_v_ambient"] - target) < 1e-9:
                return (p, d)
    return base


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="manuscript_final_run")
    ap.add_argument("--out", default="figures/validation")
    ap.add_argument("--rate-window-start", type=float, default=0.002,
                    help="start of the rate window of the humidity sweep")
    ap.add_argument("--rate-window", type=float, default=0.01,
                    help="end of the rate window of the humidity sweep (initial kinetics)")
    ap.add_argument("--dv-rate-window-start", type=float, default=0.0)
    ap.add_argument("--dv-rate-window", type=float, default=0.05,
                    help="end of the rate window of the D_v sweep (long enough for vapour transport)")
    ap.add_argument("--min-samples", type=int, default=5,
                    help="minimum number of diagnostics samples in a rate window")
    ap.add_argument("--skin-chi-amb", type=float, default=None,
                    help="ambient vapour fraction of the run used for fig_salt_skin "
                         "(default: that of the baseline EP run)")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rh = find_runs(root/"rh_sweep")
    dv = find_runs(root/"dv_sweep")
    base = None
    if (root/"sessile_precipitation"/"diagnostics.csv").exists():
        base = (read_params(root/"sessile_precipitation"/"parameters.txt"),
                read_diag(root/"sessile_precipitation"/"diagnostics.csv"))
    summary = []
    brine_check(rh + dv + ([base] if base else []), summary)
    if len(rh) >= 2:
        humidity_figure(rh, out, (a.rate_window_start, a.rate_window), a.min_samples, summary)
        arrest_figure(rh, out, summary)
    else:
        print("WARNING: fewer than two humidity runs found")
    if len(dv) >= 2:
        transport_figure(dv, out, (a.dv_rate_window_start, a.dv_rate_window), a.min_samples, summary)
    else:
        print("WARNING: fewer than two diffusivity runs found")
    evaporation_rate_figure(out)
    contact_angle_two_sided_figure(root, out, summary)
    skin_figure(pick_skin_run(rh, base, a.skin_chi_amb), out, summary)
    with (out/"validation_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "value"])
        w.writerows(summary)
    for k, v in summary:
        print(f"  {k:46s} {v:.4g}")
    print(f"Wrote validation figures to {out}")


if __name__ == "__main__":
    main()
