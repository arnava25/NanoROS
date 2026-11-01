"""
make_fig2.py
============
Figure 2 for PONE-D-26-28903: calibrated model fit against Ludke et al. 2017,
with a 17-parameter uncertainty band and a residual panel split by whether the
timepoint was used for fitting.

PROVENANCE NOTE (2026-10-06). This is a RECONSTRUCTION. The script that
produced the submitted Fig 2 was not retained in the repository; only the PNG
was. This file was rebuilt to match that figure and reproduces it: the
calibrated fit line, the 400-sample calibrated-centred 90 % band (plateau
~111-147 % of the t = 1 h value), the five Ludke points normalised to t = 1 h,
and residuals of 0, +3.9, -3.5, -24.3, -41.1 %. It is not the original
artifact and should not be represented as such.

R2 CHANGES relative to the submitted figure (all presentational, no numbers
move):
  - Title: "Model validation after calibration" -> "Model fit after
    calibration and out-of-window comparison". Reviewer #1 point 1: the 1-6 h
    points were used to estimate k_cl and k_gsh, so that window is calibration
    fit quality, not validation.
  - Residual legend: "early-phase (1-6 h)" / "late (12-24 h)" ->
    "calibration window (1-6 h, fitted)" / "out-of-window (12-24 h, not
    fitted)".
  - Band legend: "full-parameter uncertainty" -> "17-parameter uncertainty".
    k_damage_acute and k_repair_acute are excluded (they do not affect this
    output); k_syn IS sampled, contrary to the submitted Methods text.
  - Stats box: adds the held-out RMSE (33.8 %, n = 2). R2 is deliberately
    omitted for the out-of-window pair -- it is arithmetically unstable at
    n = 2 and would read as catastrophic rather than informative.

Output: FIG2-figure_calibrated_validation.png
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.stats import qmc

import sys as _sys, os as _os
# ros_core_paper.py lives one level up (ros-ode/); this file runs from
# ros-ode/revision-2026-07-28/, so put the parent directory on the path.
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import ros_core_paper as M
from parameters_calibrated import CALIBRATED

HERE = os.path.dirname(os.path.abspath(__file__))
OUTFILE = os.path.join(HERE, "FIG2-figure_calibrated_validation.png")

CENTRE_P = dict(M.BASE)
CENTRE_P.update(CALIBRATED)

# Ludke et al. 2017 Dox arm, digitised from Fig 2, normalised to t = 1 h --
# the same convention applied to the model.
LUDKE_T = np.array([1.0, 3.0, 6.0, 12.0, 24.0]) * 60.0
LUDKE_Y = np.array([100.0, 120.8, 129.2, 150.0, 166.7])
LUDKE_E = np.array([6.67, 8.33, 8.33, 10.0, 10.0])
CAL_IDX = np.array([0, 1, 2])
OUT_IDX = np.array([3, 4])

# Band sampling: the 15 parameters that affect the acute H2O2 trajectory,
# multiplicative ranges set by the Table 1 confidence tier, centred on the
# CALIBRATED set (not on the uncalibrated base).
TIER = {'k_in': 'M', 'k_cl': 'M', 'k_ros': 'W', 'k_sod': 'S', 'k_gsh': 'M',
        'Km_gsh': 'M', 'k_syn': 'M', 'k_deg': 'M', 'k_ox': 'W', 'k_nrf2': 'M',
        'k_nrf2deg': 'M', 'k_gshsyn': 'M', 'k_gshdeg': 'M',
        'k_gshsyn_basal': 'M', 'k_gsh_turn': 'M'}
FACTOR = {'S': 1.25, 'M': 1.5, 'W': 2.0}
NAMES = list(TIER)
N_SAMPLES = 400
SEED = 13


def h2o2_pct(p, t_grid):
    """H2O2 as % of its own t = 1 h value, on t_grid (minutes)."""
    Ke, Nr, Gs = M.steady_state(p)
    sol = solve_ivp(M._rhs, (0, t_grid[-1]), [0, 0, 0, Ke, Nr, Gs, 0, 0],
                    t_eval=t_grid, args=(p, p['k_in'], Gs),
                    method="LSODA", rtol=1e-6, atol=1e-9)
    h = sol.y[2]
    return 100.0 * h / max(np.interp(60.0, t_grid, h), 1e-9)


def gof(pred, idx):
    o, m = LUDKE_Y[idx], pred[idx]
    rmse = float(np.sqrt(np.mean((m - o) ** 2)))
    mae = float(np.mean(np.abs(m - o)))
    ss_tot = float(np.sum((o - np.mean(o)) ** 2))
    r2 = 1 - float(np.sum((o - m) ** 2)) / ss_tot if ss_tot > 0 else float('nan')
    return rmse, mae, r2


def main():
    t_grid = np.linspace(0.0, 1500.0, 600)

    fit_trace = h2o2_pct(CENTRE_P, t_grid)
    pred = np.interp(LUDKE_T, t_grid, fit_trace)

    lo = np.array([CENTRE_P[n] / FACTOR[TIER[n]] for n in NAMES])
    hi = np.array([CENTRE_P[n] * FACTOR[TIER[n]] for n in NAMES])
    X = qmc.scale(qmc.LatinHypercube(d=len(NAMES), seed=SEED).random(N_SAMPLES),
                  lo, hi)
    traces = np.empty((N_SAMPLES, t_grid.size))
    for i, row in enumerate(X):
        p = dict(CENTRE_P)
        p.update({n: float(v) for n, v in zip(NAMES, row)})
        traces[i] = h2o2_pct(p, t_grid)
    band_lo, band_hi = np.percentile(traces, [5, 95], axis=0)

    rmse_c, mae_c, r2_c = gof(pred, CAL_IDX)
    rmse_f, mae_f, r2_f = gof(pred, np.arange(5))
    rmse_o, mae_o, _ = gof(pred, OUT_IDX)

    # pre-calibration early R2, for the stats box
    pre = np.interp(LUDKE_T, t_grid, h2o2_pct(dict(M.BASE), t_grid))
    _, _, r2_pre = gof(pre, CAL_IDX)

    plt.rcParams.update({"font.family": "serif", "font.size": 11,
                         "axes.grid": True, "grid.alpha": 0.25,
                         "savefig.dpi": 300})
    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(11, 7.5), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})

    ax.axvspan(1, 6, color="#2f7d4f", alpha=0.08, zorder=0,
               label="calibration window (1-6 h)")
    ax.fill_between(t_grid / 60, band_lo, band_hi, color="#4a6fa5", alpha=0.22,
                    lw=0, label="Model 90% band (17-parameter uncertainty)")
    ax.plot(t_grid / 60, fit_trace, color="#1f3f66", lw=2.6,
            label="Calibrated model fit")
    ax.errorbar(LUDKE_T / 60, LUDKE_Y, yerr=LUDKE_E, fmt="o", color="#8c1c1c",
                ms=7, capsize=4, lw=1.5, zorder=5,
                label="Ludke 2017 (Dox), mean$\\pm$SEM, n=5")

    box = (f"calibration window (1-6 h, fitted):\n"
           f"$R^2$={r2_c:.2f}, RMSE={rmse_c:.1f}%, MAE={mae_c:.1f}%\n"
           f"(pre-calibration $R^2$={r2_pre:.2f})\n"
           f"out-of-window (12-24 h, not fitted): RMSE={rmse_o:.1f}%\n"
           f"full 24 h: $R^2$={r2_f:.2f}, RMSE={rmse_f:.1f}%")
    ax.text(0.985, 0.42, box, transform=ax.transAxes, ha="right", va="top",
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#888888"))

    ax.set_ylabel("H$_2$O$_2$ (% of t = 1 h)")
    ax.set_title("Model fit after calibration and out-of-window comparison "
                 "(Ludke 2017)", fontsize=13)
    ax.set_ylim(0, None)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5, framealpha=0.95)

    resid = pred - LUDKE_Y
    colors = ["#2f7d4f" if i in CAL_IDX else "#b06060" for i in range(5)]
    axr.axhline(0, color="#444444", lw=1)
    axr.bar(LUDKE_T / 60, resid, width=0.7, color=colors)
    axr.axvspan(1, 6, color="#2f7d4f", alpha=0.08, zorder=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color="#2f7d4f"),
               plt.Rectangle((0, 0), 1, 1, color="#b06060")]
    axr.legend(handles,
               ["calibration window (1-6 h, fitted)",
                "out-of-window (12-24 h, not fitted)"],
               loc="lower left", frameon=True, fontsize=9)
    axr.set_xlabel("Time (h)")
    axr.set_ylabel("Residual\n(model $-$ data, %)")
    axr.set_xlim(-1, 26)

    fig.subplots_adjust(left=0.085, right=0.985, top=0.93, bottom=0.085)
    plt.savefig(OUTFILE)
    plt.close()

    print(f"band plateau (24 h): [{band_lo[-1]:.1f}, {band_hi[-1]:.1f}] "
          f"% of t=1h   (submitted figure reads ~111-147)")
    print(f"model at Ludke t   : {[round(float(v), 1) for v in pred]}")
    print(f"residuals          : {[round(float(v), 1) for v in resid]}")
    print(f"  calibration 1-6 h  RMSE={rmse_c:.1f}%  R2={r2_c:.3f}")
    print(f"  out-of-window      RMSE={rmse_o:.1f}%  (n=2, R2 omitted)")
    print(f"  full 24 h          RMSE={rmse_f:.1f}%  R2={r2_f:.3f}")
    print(f"saved {os.path.basename(OUTFILE)}")


if __name__ == "__main__":
    main()
