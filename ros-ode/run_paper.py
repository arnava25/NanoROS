"""
run_paper.py
============
Canonical reproduction entry point for PONE-D-26-28903.

Running this script prints every headline number in the manuscript, computed
from the CALIBRATED parameter set (Table 1). Use this rather than importing
ros_core_paper.BASE directly: BASE is the uncalibrated literature starting
point and reproduces the pre-calibration state, not the submitted results.

    python run_paper.py            # calibrated (Table 1)  -- the manuscript
    python run_paper.py --base     # uncalibrated literature start

Expected output under the calibrated set:
    peak H2O2             3.430 nM
    steady-state Dox     18.73 nM
    steady-state O2.-     1.87 nM
    cycle-6 D_chronic    19.15 AU
    cycle-6 protection   sulforaphane 32.48 %, dexrazoxane 55.10 %,
                         combination 73.33 %
    Ludke 1-6 h fit      RMSE 3.0 %, R2 0.940   (CALIBRATION window, fitted)
    Ludke 12-24 h        RMSE 33.8 %            (out-of-window, not fitted)
"""
import argparse
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "revision-2026-07-28"))

import ros_core_paper as M
from parameters_calibrated import CALIBRATED

# Ludke et al. 2017 (PLoS ONE 12:e0179452), Dox arm, digitised from Fig 2,
# expressed as % of the t = 1 h value. k_cl and k_gsh were fitted to the
# first three points only; 12 h and 24 h were not used.
LUDKE_T = np.array([1, 3, 6, 12, 24], dtype=float) * 60.0
LUDKE_Y = np.array([100.0, 120.8, 129.2, 150.0, 166.7])
CAL_IDX = np.array([0, 1, 2])
OUT_IDX = np.array([3, 4])


def calibrated_params():
    p = dict(M.BASE)
    p.update(CALIBRATED)
    return p


def h2o2_pct(p, t_query, t_end=1440.0, n=2000):
    """H2O2 as % of its own t = 1 h value (the Ludke normalisation)."""
    Ke, Nr, Gs = M.steady_state(p)
    tg = np.linspace(0, t_end, n)
    sol = solve_ivp(M._rhs, (0, t_end), [0, 0, 0, Ke, Nr, Gs, 0, 0],
                    t_eval=tg, args=(p, p["k_in"], Gs),
                    method="LSODA", rtol=1e-6, atol=1e-9)
    h = sol.y[2]
    return 100.0 * np.interp(t_query, tg, h) / max(np.interp(60.0, tg, h), 1e-9)


def fit_stats(pred, idx):
    o, m = LUDKE_Y[idx], pred[idx]
    rmse = float(np.sqrt(np.mean((m - o) ** 2)))
    ss_tot = float(np.sum((o - np.mean(o)) ** 2))
    r2 = 1 - float(np.sum((o - m) ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    return rmse, r2


def main(use_base=False):
    p = dict(M.BASE) if use_base else calibrated_params()
    label = "UNCALIBRATED literature base" if use_base else "CALIBRATED (Table 1)"

    print("=" * 70)
    print(f"PONE-D-26-28903 reproduction  --  {label}")
    print("=" * 70)
    print(f"  k_cl = {p['k_cl']:.6g}   k_gsh = {p['k_gsh']:.6g}   "
          f"k_syn = {p['k_syn']:.6g}   k_deg = {p['k_deg']:.6g}")

    Keap1_ss, Nrf2_ss, GSH_ss = M.steady_state(p)
    print(f"\n[steady state]  Keap1 = {Keap1_ss:.2f} nM   "
          f"Nrf2 = {Nrf2_ss:.3f} nM   GSH = {GSH_ss:.1f} nM")

    t, Y = M.acute_run(p)
    print(f"[acute run]     plateau Dox = {Y[0][-1]:.2f} nM   "
          f"plateau O2.- = {Y[1][-1]:.3f} nM   peak H2O2 = {np.max(Y[2]):.3f} nM")

    d0 = M.simulate_patient_cycle6(p)
    arms = [("sulforaphane", M.with_sulforaphane),
            ("dexrazoxane", M.with_dexrazoxane),
            ("combination", M.with_combination)]
    print(f"\n[cycle-6 irreversible damage]  untreated D_chronic = {d0:.2f} AU")
    for name, fn in arms:
        d = M.simulate_patient_cycle6(fn(p))
        print(f"  {name:14s} D = {d:7.2f} AU   protection = "
              f"{100 * (1 - d / d0):6.2f} %")

    pred = h2o2_pct(p, LUDKE_T)
    rmse_c, r2_c = fit_stats(pred, CAL_IDX)
    rmse_o, _ = fit_stats(pred, OUT_IDX)
    print(f"\n[vs Ludke 2017, model and data both normalised to t = 1 h]")
    print(f"  observed (%) : {list(LUDKE_Y)}")
    print(f"  model (%)    : {[round(float(x), 1) for x in pred]}")
    print(f"  t=1-6 h   CALIBRATION window (k_cl, k_gsh fitted here): "
          f"RMSE {rmse_c:.1f} %, R2 {r2_c:.3f}")
    print(f"  t=12-24 h out-of-window (not fitted, n=2):            "
          f"RMSE {rmse_o:.1f} %")
    print("  The 1-6 h statistics are fit statistics, not validation. R2 is not")
    print("  reported for the n=2 out-of-window points because it is unstable")
    print("  at that sample size; RMSE is the interpretable statistic there.")

    print("\n[uncertainty / sensitivity]")
    print("  run revision-2026-07-28/sensitivity_uncertainty.py")
    print("  (defaults to the calibrated centre; ROS_UQ_CENTER=base reproduces")
    print("   the R1 base-centred behaviour)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", action="store_true",
                    help="use the uncalibrated literature base instead of Table 1")
    main(use_base=ap.parse_args().base)
