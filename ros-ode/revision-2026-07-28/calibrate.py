"""
calibrate.py
============
Weighted least-squares calibration of k_cl and k_gsh to Ludke et al. 2017,
with structural and practical identifiability analysis.

PROVENANCE NOTE (2026-10-06). This is a RECONSTRUCTION. The original script
that produced calibration_report.txt and parameters_calibrated.py during the
July 2026 revision was not retained in the repository; only its outputs were
committed. This file was rebuilt from the procedure and numbers recorded in
calibration_report.txt and in the manuscript Methods, and reproduces the
published values (see the verification block printed at the end of a run).
It is not the original artifact and should not be represented as such.

Procedure, as described in the manuscript Methods:
  - Two parameters governing the normalised H2O2 response, k_cl and k_gsh,
    are fitted to the Ludke 2017 Dox arm over the early-phase window
    (t = 1, 3, 6 h) by weighted least squares, using the reported SEM as
    weights.
  - Model and data are both normalised to their t = 1 h value, so the fit is
    on relative dynamics; this is why magnitude-only parameters cancel.
  - Search bounds are the Table 1 Moderate confidence tier, base/1.5 to
    base*1.5, about the uncalibrated literature base.
  - Structural identifiability is checked by adding k_ros and k_in to the fit
    and testing for any reduction in the residual sum of squares.
  - Practical identifiability is assessed by profile likelihood, with the 95%
    interval taken at dSSR = 3.84 (chi-square, 1 df).

Outputs: calibration_report_reconstructed.txt, parameters_calibrated.py
(written only with --write), and two figures.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

import sys as _sys, os as _os
# ros_core_paper.py lives one level up (ros-ode/); this file runs from
# ros-ode/revision-2026-07-28/, so put the parent directory on the path.
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import ros_core_paper as M

HERE = os.path.dirname(os.path.abspath(__file__))

# --- Ludke et al. 2017 (PLoS ONE 12:e0179452), Dox arm, digitised from Fig 2.
# Raw values are % of untreated control; the fit uses them normalised to the
# t = 1 h reading, which is the same convention applied to the model.
RAW_Y = np.array([120.0, 145.0, 155.0, 180.0, 200.0])
RAW_E = np.array([8.0, 10.0, 10.0, 12.0, 12.0])
LUDKE_T = np.array([1.0, 3.0, 6.0, 12.0, 24.0]) * 60.0
LUDKE_Y = 100.0 * RAW_Y / RAW_Y[0]          # [100, 120.8, 129.2, 150.0, 166.7]
LUDKE_E = 100.0 * RAW_E / RAW_Y[0]          # SEM carried through the same scaling
CAL_IDX = np.array([0, 1, 2])               # 1-6 h: the fitting window
OUT_IDX = np.array([3, 4])                  # 12-24 h: not fitted

FIT_NAMES = ["k_cl", "k_gsh"]
TIER_FACTOR = 1.5                           # Moderate tier, Table 1


def model_pct(p, t_query, t_end=1440.0, n=2000):
    """H2O2 as % of its own t = 1 h value."""
    Ke, Nr, Gs = M.steady_state(p)
    tg = np.linspace(0, t_end, n)
    sol = solve_ivp(M._rhs, (0, t_end), [0, 0, 0, Ke, Nr, Gs, 0, 0],
                    t_eval=tg, args=(p, p["k_in"], Gs),
                    method="LSODA", rtol=1e-6, atol=1e-9)
    h = sol.y[2]
    return 100.0 * np.interp(t_query, tg, h) / max(np.interp(60.0, tg, h), 1e-9)


def ssr(names, values, idx=CAL_IDX):
    """Weighted residual sum of squares over the given index set."""
    p = dict(M.BASE)
    for n, v in zip(names, values):
        p[n] = float(v)
    pred = model_pct(p, LUDKE_T[idx])
    return float(np.sum(((pred - LUDKE_Y[idx]) / LUDKE_E[idx]) ** 2))


def bounds(names):
    return [(M.BASE[n] / TIER_FACTOR, M.BASE[n] * TIER_FACTOR) for n in names]


def fit(names, x0=None, n_grid=9):
    """Coarse grid followed by Nelder-Mead polish.

    The k_gsh direction of the objective is near-flat (SSR varies by ~0.004
    across the entire allowed range), so a gradient method terminates on its
    tolerance well short of the bound and returns an arbitrary interior point.
    A grid start plus a derivative-free polish is robust to that. See the
    identifiability section of the report: the flatness is a property of the
    problem, not of the optimiser, and the MLE sits at the upper bound.
    """
    b = bounds(names)
    starts = []
    if x0 is not None:
        starts.append(list(x0))
    axes = [np.linspace(lo, hi, n_grid) for lo, hi in b]
    mesh = np.meshgrid(*axes, indexing="ij")
    grid_pts = np.column_stack([m.ravel() for m in mesh])
    grid_ssr = np.array([ssr(names, pt) for pt in grid_pts])
    starts.append(list(grid_pts[int(np.argmin(grid_ssr))]))

    best_x, best_s = None, np.inf
    for st in starts:
        res = minimize(lambda x: ssr(names, np.clip(x, [lo for lo, _ in b],
                                                    [hi for _, hi in b])),
                       st, method="Nelder-Mead",
                       options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000})
        xc = np.clip(res.x, [lo for lo, _ in b], [hi for _, hi in b])
        sc = ssr(names, xc)
        if sc < best_s:
            best_x, best_s = xc, sc
    return best_x, float(best_s)


def gof(pred, idx):
    o, m = LUDKE_Y[idx], pred[idx]
    rmse = float(np.sqrt(np.mean((m - o) ** 2)))
    mae = float(np.mean(np.abs(m - o)))
    ss_tot = float(np.sum((o - np.mean(o)) ** 2))
    r2 = 1 - float(np.sum((o - m) ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    return rmse, mae, r2


def profile(name, mle, other_name, other_mle, ssr_min, n_grid=25):
    """Profile likelihood for one parameter, re-optimising the other."""
    lo, hi = bounds([name])[0]
    grid = np.linspace(lo, hi, n_grid)
    prof = []
    for v in grid:
        b = bounds([other_name])[0]
        r = minimize(lambda x: ssr([name, other_name], [v, x[0]]),
                     [other_mle], method="L-BFGS-B", bounds=[b],
                     options={"ftol": 1e-12})
        prof.append(float(r.fun))
    prof = np.array(prof)
    inside = grid[prof <= ssr_min + 3.84]
    ci = (float(inside.min()), float(inside.max())) if inside.size else (np.nan, np.nan)
    return grid, prof, ci


def main(write=False):
    out = []
    def log(s=""):
        print(s); out.append(str(s))

    log("=" * 70)
    log("CALIBRATION TO LUDKE 2017  (PONE-D-26-28903 revision)")
    log("RECONSTRUCTED SCRIPT -- see provenance note in the file header")
    log("=" * 70)
    log(f"data (norm to 1h): {[round(float(x), 1) for x in LUDKE_Y]}")
    log(f"weights (SEM)    : {[round(float(x), 2) for x in LUDKE_E]}")
    log(f"fitting window   : t = 1, 3, 6 h   (12, 24 h held out)")

    base_pred = model_pct(dict(M.BASE), LUDKE_T)
    r_e, m_e, q_e = gof(base_pred, CAL_IDX)
    r_f, m_f, q_f = gof(base_pred, np.arange(5))
    log(f"\nPRE-calibration model: {[round(float(x), 1) for x in base_pred]}")
    log(f"  early(1-6h) RMSE={r_e:.1f}% R2={q_e:.3f}  |  "
        f"full(1-24h) RMSE={r_f:.1f}% R2={q_f:.3f}")

    x, s = fit(FIT_NAMES)
    log(f"\nCALIBRATED {FIT_NAMES} = {[round(float(v), 4) for v in x]}   "
        f"(base {[M.BASE[n] for n in FIT_NAMES]})")
    p_cal = dict(M.BASE)
    p_cal.update({n: float(v) for n, v in zip(FIT_NAMES, x)})
    cal_pred = model_pct(p_cal, LUDKE_T)
    r_e, m_e, q_e = gof(cal_pred, CAL_IDX)
    r_f, m_f, q_f = gof(cal_pred, np.arange(5))
    r_o, m_o, _ = gof(cal_pred, OUT_IDX)
    log(f"POST-calibration model: {[round(float(v), 1) for v in cal_pred]}")
    log(f"  early(1-6h) RMSE={r_e:.1f}% R2={q_e:.3f}  |  "
        f"full(1-24h) RMSE={r_f:.1f}% R2={q_f:.3f}")
    log(f"  SSR(early)={s:.2f} on {len(CAL_IDX)} pts, {len(FIT_NAMES)} params "
        f"(df={len(CAL_IDX) - len(FIT_NAMES)})")
    log(f"  OUT-OF-WINDOW (12-24 h, not fitted, n=2): RMSE={r_o:.1f}% MAE={m_o:.1f}%")
    log("  The early-window statistics are FIT statistics, not validation.")

    log("\n[Structural identifiability check]")
    log("  A parameter is counted as identifiable only if adding it to the fit")
    log("  reduces SSR by more than 0.01 -- a threshold ~380x above the residual")
    log("  optimiser noise on this near-flat surface and ~380x below the dSSR =")
    log("  3.84 interval criterion. Machine-epsilon comparisons are meaningless")
    log("  here: the surface is flat enough that re-optimisation jitter alone")
    log("  moves SSR by ~6e-5.")
    SSR_TOL = 0.01
    for extra in ["k_ros", "k_in"]:
        names = FIT_NAMES + [extra]
        xe, se = fit(names, x0=list(x) + [M.BASE[extra]])
        red = s - se
        verdict = ("no meaningful SSR reduction => not identifiable from "
                   "normalized H2O2" if red < SSR_TOL else
                   "SSR reduced => identifiable")
        log(f"  adding {extra}: SSR={se:.5f} (vs {s:.5f}); reduction={red:.2e}; "
            f"fitted {extra}={xe[-1]:.3f} -> {verdict}")
    log("  Mechanism: k_ros and k_in only rescale H2O2 magnitude, which cancels")
    log("  under the t = 1 h normalisation, so they cannot be recovered from")
    log("  this output regardless of data quality.")

    log("\n[Practical identifiability: profile likelihood, 95% CI at dSSR=3.84]")
    profiles = {}
    for i, nm in enumerate(FIT_NAMES):
        other = FIT_NAMES[1 - i]
        g, pr, ci = profile(nm, x[i], other, x[1 - i], s)
        profiles[nm] = (g, pr, ci)
        lo_b, hi_b = bounds([nm])[0]
        flag = "  [at parameter bound]" if abs(ci[1] - hi_b) < 1e-9 else ""
        log(f"  {nm}: MLE={x[i]:.4f}  95% CI [{ci[0]:.4f}, {ci[1]:.4f}]{flag}")

    log("\n[Downstream impact on published headline numbers]")
    log(f"  {'quantity':22s} {'base':>12s} {'calibrated':>12s}")
    d0b = M.simulate_patient_cycle6(dict(M.BASE))
    d0c = M.simulate_patient_cycle6(p_cal)
    rows = [("peak H2O2 (nM)", M.peak_h2o2(dict(M.BASE)), M.peak_h2o2(p_cal)),
            ("cycle-6 D (AU)", d0b, d0c)]
    for nm, fn in [("cycle-6 sulf %", M.with_sulforaphane),
                   ("cycle-6 dex %", M.with_dexrazoxane),
                   ("cycle-6 combo %", M.with_combination)]:
        rows.append((nm,
                     100 * (1 - M.simulate_patient_cycle6(fn(dict(M.BASE))) / d0b),
                     100 * (1 - M.simulate_patient_cycle6(fn(p_cal)) / d0c)))
    for nm, b, c in rows:
        log(f"  {nm:22s} {b:12.2f} {c:12.2f}")

    # --- verification against the published values -------------------------
    log("\n[Verification against the retained July 2026 outputs]")
    checks = [("k_cl", float(x[0]), 0.0267, 5e-4),
              ("k_gsh", float(x[1]), 3.0, 5e-3),
              ("SSR(early)", s, 0.38, 0.02),
              ("early R2", q_e, 0.941, 2e-3),
              ("early RMSE %", r_e, 3.0, 0.1),
              ("peak H2O2 (nM)", M.peak_h2o2(p_cal), 3.430, 5e-3),
              ("cycle-6 D (AU)", d0c, 19.15, 0.05)]
    allok = True
    for nm, got, want, tol in checks:
        ok = abs(got - want) <= tol
        allok &= ok
        log(f"  {nm:16s} got {got:10.4f}   published {want:10.4f}   "
            f"{'OK' if ok else 'MISMATCH'}")
    log(f"  => {'reconstruction reproduces the published calibration'if allok else 'RECONSTRUCTION DOES NOT MATCH -- do not use'}")

    # --- figures -----------------------------------------------------------
    plt.rcParams.update({"font.family": "serif", "font.size": 10,
                         "axes.grid": True, "grid.alpha": 0.25,
                         "savefig.dpi": 300})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, nm in zip(axes, FIT_NAMES):
        g, pr, ci = profiles[nm]
        ax.plot(g, pr, color="#1f3f66", lw=2)
        ax.axhline(s + 3.84, color="#a53b3b", ls="--", lw=1,
                   label=r"$\Delta$SSR = 3.84")
        ax.axvline(x[FIT_NAMES.index(nm)], color="#2f7d4f", ls=":", lw=1.5,
                   label="MLE")
        ax.set_xlabel(nm); ax.set_ylabel("profile SSR")
        ax.set_title(f"Profile likelihood: {nm}")
        ax.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "figure_identifiability_profiles.png"))
    plt.close()
    log("\nsaved figure_identifiability_profiles.png")

    report = os.path.join(HERE, "calibration_report_reconstructed.txt")
    with open(report, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"wrote {os.path.basename(report)}")

    if write:
        if not allok:
            raise SystemExit("refusing to write parameters_calibrated.py: "
                             "reconstruction does not reproduce published values")
        p_out = dict(M.BASE)
        p_out.update({n: float(v) for n, v in zip(FIT_NAMES, x)})
        with open(os.path.join(HERE, "parameters_calibrated.py"), "w") as f:
            f.write('"""Calibrated base parameters '
                    '(fit to Ludke 2017, early-phase window)."""\n')
            f.write("CALIBRATED = {\n")
            for k, v in p_out.items():
                f.write(f'    "{k}": {v!r},\n')
            f.write("}\n\n")
            f.write(f"# fitted: {FIT_NAMES} = "
                    f"{[round(float(v), 4) for v in x]}\n")
            f.write("# k_ros, k_in retained at literature base "
                    "(not identifiable from normalized H2O2)\n")
        print("wrote parameters_calibrated.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="overwrite parameters_calibrated.py with the fit result")
    main(write=ap.parse_args().write)
