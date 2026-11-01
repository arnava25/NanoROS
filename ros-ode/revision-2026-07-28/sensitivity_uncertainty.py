"""
sensitivity_uncertainty.py
==========================
Revision analyses for PONE-D-26-28903.

R2 CHANGES (2026-10-06)
-----------------------
(A) SAMPLING CENTRE. All analyses are now centred on the CALIBRATED parameter
set (Table 1 / parameters_calibrated.py) rather than on the uncalibrated
literature start (ros_core_paper.BASE). In R1 every sampler drew multiplicative
ranges around BASE (k_cl 0.02, k_gsh 2.0) while the deterministic protection
points reported in the text were computed at the calibrated set (k_cl 0.0267,
k_gsh 3.0). The two were not on the same nominal:

    cycle-6                 BASE        calibrated
      sulforaphane         32.66 %       32.48 %
      dexrazoxane          60.58 %       55.10 %
      combination          73.81 %       73.33 %
      D6 (AU)              39.13         19.15
      peak H2O2 (nM)        6.868         3.430

Sulforaphane is calibration-insensitive and could not reveal the mismatch;
dexrazoxane is calibration-sensitive, and the R1 UQ median (62.4 %) tracked the
BASE point plus skew rather than the calibrated point (55.1 %). Set the
environment variable ROS_UQ_CENTER=base to reproduce the R1 numbers for the
response letter.

(B) LUDKE NORMALISATION. R1 hardcoded the Ludke 2017 Dox arm as
[120, 145, 155, 180, 200] (% of untreated control) while normalising the MODEL
to 100 % at t = 1 h -- model and data on different scales. The calibration used
the t=1 h normalisation, [100, 120.8, 129.2, 150, 166.7], which is what the
manuscript reports. This file now uses the t=1 h convention throughout, which
reproduces calibration_report.txt exactly (BASE early R2 = -0.304 / RMSE 14.0 %;
calibrated early R2 = 0.940 / RMSE 3.0 %). This affected only run_gof and
run_uq_trajectory, whose outputs are not numbered manuscript figures.

(C) TERMINOLOGY (Reviewer #1, points 3 and 4). Monte Carlo ranges are reported
as UNCERTAINTY INTERVALS, not confidence intervals, and the propagation is
described as "17-parameter", not "full-parameter".

(D) CALIBRATION vs VALIDATION (Reviewer #1, point 1). run_gof now reports the
1-6 h window (used for fitting) separately from the 12-24 h points (not used),
and labels the former as fit statistics.

NOTE ON RANGES. Ranges are multiplicative about the chosen centre and tied to
the Table 1 confidence tier:
    Strong   -> +/-25 %   (c/1.25, c*1.25)
    Moderate -> +/-50 %   (c/1.50, c*1.50)
    Weak     -> factor 2  (c/2,    c*2)
Under CENTER="calibrated" the k_gsh range becomes [2.0, 4.5]. The profile
likelihood put the k_gsh MLE at the optimiser's upper bound (3.0) with a 95 %
interval [1.333, 3.0] truncated at that bound: the fit wanted a value at least
as large as 3.0 and the upper limit is not resolved by the data. The tier-based
range is the defensible choice, but the asymmetry belongs in the text -- k_gsh
is bounded from below by the data and from above only by the prior tier.

NOTE ON SAMPLED PARAMETERS. 17 of the 19 kinetic parameters are propagated.
k_damage_acute and k_repair_acute are excluded because the reported endpoint is
cycle-6 D_chronic, which does not depend on them. k_syn IS sampled here (tier
M). If the manuscript states that k_syn was held fixed during uncertainty
propagation, the manuscript is describing something this code does not do --
resolve that before resubmission.

Outputs: figures in figures/revision/ and a text log in docs/revision_outputs.txt
"""
import os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.integrate import solve_ivp
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze
from scipy.stats import qmc

import sys as _sys, os as _os
# ros_core_paper.py lives one level up (ros-ode/); this file runs from
# ros-ode/revision-2026-07-28/, so put the parent directory on the path.
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import ros_core_paper as M
from parameters_calibrated import CALIBRATED

# ---------------------------------------------------------------------------
# SAMPLING CENTRE
# ---------------------------------------------------------------------------
CENTER = os.environ.get("ROS_UQ_CENTER", "calibrated").lower()
if CENTER == "calibrated":
    CENTRE_P = dict(M.BASE); CENTRE_P.update(CALIBRATED)
    CENTRE_LABEL = "calibrated set (Table 1)"
elif CENTER == "base":
    CENTRE_P = dict(M.BASE)
    CENTRE_LABEL = "uncalibrated literature base (R1 behaviour)"
else:
    raise SystemExit(f"ROS_UQ_CENTER must be 'calibrated' or 'base', got {CENTER!r}")

SUFFIX = "" if CENTER == "calibrated" else "_basecentred"

# Ludke et al. 2017 (PLoS ONE 12:e0179452) Dox arm, digitised from Fig 2,
# expressed as % of the t = 1 h value -- the same convention used for the model.
LUDKE_T = np.array([1, 3, 6, 12, 24], dtype=float) * 60.0
LUDKE_Y = np.array([100.0, 120.8, 129.2, 150.0, 166.7])
LUDKE_E = np.array([8.0, 10.0, 10.0, 12.0, 12.0])
CAL_IDX = np.array([0, 1, 2])   # 1-6 h: used for fitting k_cl, k_gsh
OUT_IDX = np.array([3, 4])      # 12-24 h: not used for fitting

FIGDIR = os.path.join(os.path.dirname(__file__), "..", "figures", "revision")
DOCDIR = os.path.join(os.path.dirname(__file__), "..", "docs")
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(DOCDIR, exist_ok=True)
LOG = []
def log(s=""):
    print(s); LOG.append(str(s))

plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.grid": True,
    "grid.alpha": 0.25, "savefig.dpi": 300, "figure.dpi": 120,
})

# ---------------------------------------------------------------------------
TIER = {  # Table 1 confidence tier
    'k_in':'M','k_cl':'M','k_ros':'W','k_sod':'S','k_gsh':'M','Km_gsh':'M',
    'k_syn':'M','k_deg':'M','k_ox':'W','k_nrf2':'M','k_nrf2deg':'M',
    'k_gshsyn':'M','k_gshdeg':'M','k_gshsyn_basal':'M','k_gsh_turn':'M',
    'k_damage_acute':'W','k_repair_acute':'W','k_damage_chronic':'W',
    'k_chronic_gsh':'W',
}
FACTOR = {'S': 1.25, 'M': 1.5, 'W': 2.0}

def bounds_for(names):
    lo, hi = [], []
    for n in names:
        f = FACTOR[TIER[n]]; b = CENTRE_P[n]
        lo.append(b / f); hi.append(b * f)
    return np.array(lo), np.array(hi)

def make_p(names, x):
    p = dict(CENTRE_P)
    for n, v in zip(names, x):
        p[n] = float(v)
    return p

H2O2_PARAMS = ['k_in','k_cl','k_ros','k_sod','k_gsh','Km_gsh','k_syn','k_deg',
               'k_ox','k_nrf2','k_nrf2deg','k_gshsyn','k_gshdeg',
               'k_gshsyn_basal','k_gsh_turn']
DMG_PARAMS  = H2O2_PARAMS + ['k_damage_chronic', 'k_chronic_gsh']


def model_pct(p, t_query, t_end=1440.0, n=2000):
    """H2O2 trajectory as % of its own t = 1 h value, at t_query (minutes)."""
    Ke, Nr, Gs = M.steady_state(p)
    tg = np.linspace(0, t_end, n)
    sol = solve_ivp(M._rhs, (0, t_end), [0, 0, 0, Ke, Nr, Gs, 0, 0],
                    t_eval=tg, args=(p, p['k_in'], Gs),
                    method="LSODA", rtol=1e-6, atol=1e-9)
    h = sol.y[2]
    h1 = np.interp(60.0, tg, h)
    return 100.0 * np.interp(t_query, tg, h) / max(h1, 1e-9)


def protection(p):
    d0 = M.simulate_patient_cycle6(p)
    return (d0,
            100 * (1 - M.simulate_patient_cycle6(M.with_sulforaphane(p)) / d0),
            100 * (1 - M.simulate_patient_cycle6(M.with_dexrazoxane(p)) / d0),
            100 * (1 - M.simulate_patient_cycle6(M.with_combination(p)) / d0))


def log_header():
    log("=" * 78)
    log(f"SAMPLING CENTRE: {CENTRE_LABEL}   (ROS_UQ_CENTER={CENTER})")
    log("=" * 78)
    keys = ['k_in','k_cl','k_ros','k_sod','k_gsh','k_syn',
            'k_damage_chronic','k_chronic_gsh']
    log("  " + "  ".join(f"{k}={CENTRE_P[k]:.5g}" for k in keys))
    d0, s, d, c = protection(CENTRE_P)
    log(f"  deterministic at centre: peak H2O2 = {M.peak_h2o2(CENTRE_P):.3f} nM,"
        f"  cycle-6 D = {d0:.2f} AU")
    log(f"  deterministic protection: sulf {s:.2f} %   dex {d:.2f} %   combo {c:.2f} %")
    log("  UQ medians below should bracket these points; a large systematic")
    log("  offset in the dexrazoxane arm is the signature of a centre mismatch.")


# ===========================================================================
# 1. SOBOL
# ===========================================================================
def run_sobol(names, output_fn, N, label, fname):
    lo, hi = bounds_for(names)
    problem = {'num_vars': len(names), 'names': names, 'bounds': list(zip(lo, hi))}
    t0 = time.time()
    X = sobol_sample.sample(problem, N, calc_second_order=False, seed=1)
    Y = np.empty(X.shape[0])
    for i, row in enumerate(X):
        Y[i] = output_fn(make_p(names, row))
    Si = sobol_analyze.analyze(problem, Y, calc_second_order=False, seed=1)
    dt = time.time() - t0
    log(f"\n[Sobol: {label}]  centre={CENTER}  N={N}  evals={X.shape[0]}  time={dt:.0f}s")
    order = np.argsort(Si['ST'])[::-1]
    log(f"  {'param':16s} {'S1':>8s} {'ST':>8s} {'ST_conf':>9s}")
    for k in order:
        log(f"  {names[k]:16s} {Si['S1'][k]:8.3f} {Si['ST'][k]:8.3f} {Si['ST_conf'][k]:9.3f}")
    log(f"  sum(ST)-sum(S1) [interaction load] = "
        f"{float(np.sum(Si['ST']) - np.sum(Si['S1'])):.3f}")

    fig, ax = plt.subplots(figsize=(7, 5))
    yv = np.arange(len(names))[::-1]
    ax.barh(yv + 0.18, Si['S1'][order], height=0.36, color="#3b6ea5",
            xerr=Si['S1_conf'][order], capsize=2, label="First-order $S_1$")
    ax.barh(yv - 0.18, Si['ST'][order], height=0.36, color="#a53b3b",
            xerr=Si['ST_conf'][order], capsize=2, label="Total-order $S_T$")
    ax.set_yticks(yv); ax.set_yticklabels([names[k] for k in order])
    ax.set_xlabel("Sobol sensitivity index")
    ax.set_title(f"Global sensitivity (Sobol): {label}\n"
                 f"ranges centred on the {CENTRE_LABEL}")
    ax.legend(loc="lower right", frameon=False)
    ax.axvline(0, color="k", lw=0.6)
    plt.tight_layout(); plt.savefig(os.path.join(FIGDIR, fname)); plt.close()
    log(f"  saved {fname}")
    return Si, order


# ===========================================================================
# 2. PRCC (Latin hypercube)
# ===========================================================================
def run_prcc(names, output_fn, N, label, fname):
    lo, hi = bounds_for(names)
    X = qmc.scale(qmc.LatinHypercube(d=len(names), seed=7).random(N), lo, hi)
    t0 = time.time()
    Y = np.array([output_fn(make_p(names, row)) for row in X])
    R = stats.rankdata(np.column_stack([X, Y]), axis=0).astype(float)
    Cinv = np.linalg.pinv(np.corrcoef(R, rowvar=False))
    prcc = np.empty(len(names)); pval = np.empty(len(names))
    yidx = len(names); dfree = N - len(names) - 2
    for j in range(len(names)):
        pij = -Cinv[j, yidx] / np.sqrt(Cinv[j, j] * Cinv[yidx, yidx])
        prcc[j] = pij
        tstat = pij * np.sqrt(dfree / max(1 - pij ** 2, 1e-12))
        pval[j] = 2 * stats.t.sf(abs(tstat), dfree)
    dt = time.time() - t0
    log(f"\n[PRCC: {label}]  centre={CENTER}  N={N}  time={dt:.0f}s  (df={dfree})")
    order = np.argsort(np.abs(prcc))[::-1]
    log(f"  {'param':18s} {'PRCC':>8s} {'p':>10s}")
    for k in order:
        log(f"  {names[k]:18s} {prcc[k]:8.3f} {pval[k]:10.2e}")

    fig, ax = plt.subplots(figsize=(7, 5))
    yv = np.arange(len(names))[::-1]
    colors = ["#a53b3b" if prcc[k] > 0 else "#3b6ea5" for k in order]
    ax.barh(yv, prcc[order], color=colors)
    ax.set_yticks(yv); ax.set_yticklabels([names[k] for k in order])
    ax.set_xlabel("Partial rank correlation coefficient (PRCC)")
    ax.set_title(f"Global sensitivity (PRCC): {label}\n"
                 f"ranges centred on the {CENTRE_LABEL}")
    ax.axvline(0, color="k", lw=0.6); ax.set_xlim(-1, 1)
    plt.tight_layout(); plt.savefig(os.path.join(FIGDIR, fname)); plt.close()
    log(f"  saved {fname}")
    return prcc, X, Y


# ===========================================================================
# 3. UNCERTAINTY PROPAGATION -> cycle-6 protection
# ===========================================================================
def run_uq_protection(N, fname):
    names = DMG_PARAMS
    lo, hi = bounds_for(names)
    X = qmc.scale(qmc.LatinHypercube(d=len(names), seed=11).random(N), lo, hi)
    t0 = time.time()
    prot_s = np.empty(N); prot_d = np.empty(N); prot_c = np.empty(N)
    base_d = np.empty(N)
    for i, row in enumerate(X):
        d0, s, d, c = protection(make_p(names, row))
        base_d[i] = d0; prot_s[i] = s; prot_d[i] = d; prot_c[i] = c
    dt = time.time() - t0

    _, ds, dd, dc = protection(CENTRE_P)
    det = {"sulforaphane": ds, "dexrazoxane": dd, "combination": dc}

    log(f"\n[UQ: cycle-6 protection, {len(names)}-parameter uncertainty propagation]"
        f"  centre={CENTER}  N={N}  time={dt:.0f}s")
    log(f"  {'arm':13s}  {'point':>6s}  {'median':>6s}  {'offset':>7s}  "
        f"{'90% UI':>16s}  {'IQR':>16s}  {'skew':>6s}")
    for nm, a in [("sulforaphane", prot_s), ("dexrazoxane", prot_d),
                  ("combination", prot_c)]:
        med = np.median(a)
        p5, p25, p75, p95 = np.percentile(a, [5, 25, 75, 95])
        log(f"  {nm:13s}  {det[nm]:6.1f}  {med:6.1f}  {med - det[nm]:+7.1f}  "
            f"[{p5:6.1f}, {p95:6.1f}]  [{p25:6.1f}, {p75:6.1f}]  "
            f"{float(stats.skew(a)):6.2f}")
    log(f"  baseline cycle-6 damage across sample: median {np.median(base_d):.1f} AU, "
        f"range [{base_d.min():.1f}, {base_d.max():.1f}]")
    log("  'offset' = UQ median minus the deterministic point at the sampling")
    log("  centre. With a matched centre this is small and attributable to the")
    log("  skew of the protection distribution; a large positive offset in the")
    log("  dexrazoxane arm specifically indicates a centre mismatch.")
    log("  Intervals are Monte Carlo UNCERTAINTY intervals, not confidence intervals.")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for a, c, nm in [(prot_s, "#a53b3b", "Sulforaphane"),
                     (prot_d, "#2f7d4f", "Dexrazoxane"),
                     (prot_c, "#5b3b8c", "Combination")]:
        ax.hist(a, bins=40, alpha=0.55, color=c, label=nm)
        ax.axvline(np.median(a), color=c, lw=1.5, ls="--")
    for nm, c in [("sulforaphane", "#a53b3b"), ("dexrazoxane", "#2f7d4f"),
                  ("combination", "#5b3b8c")]:
        ax.axvline(det[nm], color=c, lw=1.2, ls=":")
    ax.set_xlabel("Cycle-6 damage reduction (%)")
    ax.set_ylabel("Count")
    ax.set_title("Protection under 17-parameter uncertainty propagation\n"
                 f"sampling centred on the {CENTRE_LABEL}; "
                 "dashed = median, dotted = deterministic point")
    ax.legend(frameon=False, fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(FIGDIR, fname)); plt.close()
    log(f"  saved {fname}")
    return prot_s, prot_d, prot_c


# ===========================================================================
# 4. UNCERTAINTY band on the acute H2O2 trajectory
# ===========================================================================
def run_uq_trajectory(N, fname):
    names = H2O2_PARAMS
    lo, hi = bounds_for(names)
    X = qmc.scale(qmc.LatinHypercube(d=len(names), seed=13).random(N), lo, hi)
    t_grid = np.linspace(0, 1440.0, 300)
    traces = np.array([model_pct(make_p(names, row), t_grid, n=300) for row in X])
    med = np.median(traces, axis=0)
    p5, p95 = np.percentile(traces, [5, 95], axis=0)
    centre_trace = model_pct(CENTRE_P, t_grid, n=300)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.fill_between(t_grid / 60, p5, p95, color="#3b6ea5", alpha=0.25,
                    label="Model 90 % uncertainty band (17-parameter)")
    ax.plot(t_grid / 60, med, color="#1f3f66", lw=2, label="Model median")
    ax.plot(t_grid / 60, centre_trace, color="#2f7d4f", lw=1.5, ls="--",
            label=f"Deterministic ({CENTER})")
    ax.errorbar(LUDKE_T / 60, LUDKE_Y, yerr=LUDKE_E, fmt="o", color="#a53b3b",
                capsize=3, label="Ludke 2017 (Dox), mean$\\pm$SEM, n=5")
    ax.axvspan(1, 6, color="#2f7d4f", alpha=0.08)
    ax.text(3.5, ax.get_ylim()[0] + 0.06 * np.ptp(ax.get_ylim()),
            "calibration window", fontsize=7, ha="center", color="#2f7d4f")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("H$_2$O$_2$ (% of t = 1 h)")
    ax.set_title("Model vs Ludke 2017 with uncertainty band\n"
                 "both model and data normalised to t = 1 h")
    ax.legend(frameon=False, fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(FIGDIR, fname)); plt.close()
    log(f"\n[UQ trajectory]  centre={CENTER}  N={N}  saved {fname}")


# ===========================================================================
# 5. GOODNESS OF FIT -- calibration window vs out-of-window
# ===========================================================================
def run_gof():
    """Reviewer #1, point 1. The 1-6 h points were used to estimate k_cl and
    k_gsh, so statistics on that window are CALIBRATION fit statistics, not
    validation statistics. The 12 h and 24 h points were not used for fitting
    and are the only out-of-calibration comparison this dataset affords."""
    pred = model_pct(CENTRE_P, LUDKE_T)

    def gof(idx, tag):
        o = LUDKE_Y[idx]; m = pred[idx]
        rmse = np.sqrt(np.mean((m - o) ** 2)); mae = np.mean(np.abs(m - o))
        ss_tot = np.sum((o - np.mean(o)) ** 2)
        r2 = 1 - np.sum((o - m) ** 2) / ss_tot if ss_tot > 0 else float('nan')
        log(f"  {tag:38s} n={len(idx)}  RMSE={rmse:5.1f} %  "
            f"MAE={mae:5.1f} %  R2={r2:7.3f}")

    log(f"\n[Goodness of fit vs Ludke 2017 Dox arm]  centre={CENTER}  "
        "(model and data both normalised to t = 1 h)")
    log(f"  timepoints (h) : {list((LUDKE_T / 60).astype(int))}")
    log(f"  observed (%)   : {list(LUDKE_Y)}")
    log(f"  model (%)      : {[round(x, 1) for x in pred]}")
    gof(CAL_IDX, "CALIBRATION window t=1-6 h (fitted)")
    gof(OUT_IDX, "OUT-OF-WINDOW t=12-24 h (not fitted)")
    gof(np.arange(5), "full window t=1-24 h (mixed)")
    log("  The 1-6 h statistics are fit statistics: k_cl and k_gsh were estimated")
    log("  on these points. They do not constitute validation. The 12-24 h points")
    log("  are the only held-out comparison available (n=2), too few to support a")
    log("  validation claim; describe as an out-of-window consistency check.")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    tg = np.linspace(0, 1440.0, 600)
    a1.errorbar(LUDKE_T / 60, LUDKE_Y, yerr=LUDKE_E, fmt="o", color="#a53b3b",
                capsize=3, label="Ludke (obs)")
    a1.plot(tg / 60, model_pct(CENTRE_P, tg), color="#1f3f66", lw=2, label="Model")
    a1.axvspan(1, 6, color="#2f7d4f", alpha=0.10)
    a1.text(3.5, 97, "calibration window", fontsize=7, ha="center", color="#2f7d4f")
    a1.set_xlabel("Time (h)"); a1.set_ylabel("H$_2$O$_2$ (% of t = 1 h)")
    a1.set_title("Fit"); a1.legend(frameon=False, fontsize=8)
    a2.axhline(0, color="k", lw=0.6)
    a2.stem(LUDKE_T / 60, pred - LUDKE_Y, linefmt="#3b6ea5", markerfmt="o",
            basefmt=" ")
    a2.axvspan(1, 6, color="#2f7d4f", alpha=0.10)
    a2.set_xlabel("Time (h)"); a2.set_ylabel("Residual (model - obs, %)")
    a2.set_title("Residuals")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, f"figure_gof_residuals{SUFFIX}.png")); plt.close()
    log(f"  saved figure_gof_residuals{SUFFIX}.png")


# ===========================================================================
def append_log():
    with open(os.path.join(DOCDIR, "revision_outputs.txt"), "a") as f:
        f.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    log_header()
    if stage in ("gof", "all"):
        run_gof()
    if stage in ("sobol_h2o2", "all"):
        run_sobol(H2O2_PARAMS, M.peak_h2o2, N=256, label="peak H2O2",
                  fname=f"figure_sobol_h2o2{SUFFIX}.png")
    if stage in ("sobol_dmg", "all"):
        run_sobol(DMG_PARAMS, M.simulate_patient_cycle6, N=128,
                  label="cycle-6 irreversible damage",
                  fname=f"figure_sobol_damage{SUFFIX}.png")
    if stage in ("prcc", "all"):
        run_prcc(DMG_PARAMS, M.simulate_patient_cycle6, N=1200,
                 label="cycle-6 irreversible damage",
                 fname=f"figure_prcc_damage{SUFFIX}.png")
    if stage in ("uq_prot", "all"):
        run_uq_protection(N=500, fname=f"figure_uq_protection{SUFFIX}.png")
    if stage in ("uq_traj", "all"):
        run_uq_trajectory(N=400, fname=f"figure_uq_trajectory{SUFFIX}.png")
    append_log()
