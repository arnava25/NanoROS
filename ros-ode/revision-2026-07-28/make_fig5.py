"""
make_fig5.py
============
Figure 5 for PONE-D-26-28903: dexrazoxane versus sulforaphane mechanism
comparison, with phase-portrait analysis.

PROVENANCE NOTE (2026-11-01). This is a RECONSTRUCTION, and it CORRECTS the
figure submitted in R1. The R1 Fig 5 was generated from the UNCALIBRATED model
and from a 10-hour acute damage endpoint, while its caption and the manuscript
text reported CALIBRATED CYCLE-6 values. Specifically, the R1 figure's bar
panel read 27.4 / 52.6 / 71.0 %, which are the retired acute-at-BASE numbers,
against a caption reporting 31.0 / 62.4 / 74.6 %. Its H2O2 panel plateaued near
6.9 nM (the uncalibrated value) where Fig 1 and the Results report ~3.4 nM.

This version:
  - runs every panel at the CALIBRATED parameter set (Table 1), so peak H2O2
    plateaus at 3.43 nM, consistent with Fig 1 and the Results;
  - reports CYCLE-6 protection in the bar panel, which is the endpoint the
    manuscript reports, rather than a 10-hour acute endpoint;
  - labels the time-course and phase-portrait panels explicitly as the ACUTE
    (first-exposure, 10 h) response, which is what they show and what the
    caption describes, so the two endpoints cannot be confused again.

The acute panels are retained at 10 h deliberately: they are the mechanistic
display of how the two agents act at different nodes (dexrazoxane suppresses
H2O2 at the source; sulforaphane raises Nrf2 and GSH without lowering H2O2),
and that divergence is visible within the first exposure.

Output: Fig5.png
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import ros_core_paper as M
from parameters_calibrated import CALIBRATED

HERE = _os.path.dirname(_os.path.abspath(__file__))
OUTFILE = _os.path.join(HERE, "Fig5.png")

P = dict(M.BASE)
P.update(CALIBRATED)

ARMS = [
    ("Dox only",                      lambda p: p,                 "#3b6ea5", "-"),
    ("Dox + sulforaphane (Nrf2)",     M.with_sulforaphane,         "#a53b3b", "--"),
    ("Dox + dexrazoxane (source)",    M.with_dexrazoxane,          "#2f7d4f", "-."),
    ("Dox + both",                    M.with_combination,          "#5b3b8c", ":"),
]

# ---- cycle-6 protection (the endpoint the manuscript reports) -------------
# The bar panel reports MEDIANS with 90% uncertainty intervals, matching the
# Fig 5 caption and the Results text. The deterministic point estimates are
# annotated as tick marks so both quantities are visible and distinguishable.
# Sampling reproduces sensitivity_uncertainty.run_uq_protection exactly:
# 17 parameters, Latin hypercube seed 11, N = 500, centred on the calibrated set.
from scipy.stats import qmc

TIER = {'k_in':'M','k_cl':'M','k_ros':'W','k_sod':'S','k_gsh':'M','Km_gsh':'M',
        'k_syn':'M','k_deg':'M','k_ox':'W','k_nrf2':'M','k_nrf2deg':'M',
        'k_gshsyn':'M','k_gshdeg':'M','k_gshsyn_basal':'M','k_gsh_turn':'M',
        'k_damage_chronic':'W','k_chronic_gsh':'W'}
FACTOR = {'S': 1.25, 'M': 1.5, 'W': 2.0}
UQ_NAMES = list(TIER)

d0 = M.simulate_patient_cycle6(P)
point = {
    "sulf":  100 * (1 - M.simulate_patient_cycle6(M.with_sulforaphane(P)) / d0),
    "dex":   100 * (1 - M.simulate_patient_cycle6(M.with_dexrazoxane(P)) / d0),
    "combo": 100 * (1 - M.simulate_patient_cycle6(M.with_combination(P)) / d0),
}

_lo = np.array([P[n] / FACTOR[TIER[n]] for n in UQ_NAMES])
_hi = np.array([P[n] * FACTOR[TIER[n]] for n in UQ_NAMES])
_X = qmc.scale(qmc.LatinHypercube(d=len(UQ_NAMES), seed=11).random(500), _lo, _hi)
_s = np.empty(500); _d = np.empty(500); _c = np.empty(500)
for _i, _row in enumerate(_X):
    _p = dict(P); _p.update({n: float(v) for n, v in zip(UQ_NAMES, _row)})
    _b = M.simulate_patient_cycle6(_p)
    _s[_i] = 100 * (1 - M.simulate_patient_cycle6(M.with_sulforaphane(_p)) / _b)
    _d[_i] = 100 * (1 - M.simulate_patient_cycle6(M.with_dexrazoxane(_p)) / _b)
    _c[_i] = 100 * (1 - M.simulate_patient_cycle6(M.with_combination(_p)) / _b)

def _summ(a):
    return float(np.median(a)), float(np.percentile(a, 5)), float(np.percentile(a, 95))

prot = {
    "Sulforaphane\n(Nrf2)":  _summ(_s) + (point["sulf"],),
    "Dexrazoxane\n(source)": _summ(_d) + (point["dex"],),
    "Combination":           _summ(_c) + (point["combo"],),
}

# ---- acute runs for the mechanism panels ---------------------------------
runs = {}
for name, fn, c, ls in ARMS:
    t, Y = M.acute_run(fn(P), t_end=600.0, n_eval=900)
    runs[name] = (t / 60.0, Y)

plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.grid": True,
    "grid.alpha": 0.25, "savefig.dpi": 300,
})

fig = plt.figure(figsize=(13, 13.5))
gs = fig.add_gridspec(3, 3, hspace=0.42, wspace=0.30,
                      height_ratios=[1.0, 1.25, 1.25])

# ===================== ROW 1: acute mechanism =============================
titles = [("H$_2$O$_2$ (nM)", 2, "ROS level"),
          ("Nrf2 (nM)", 4, "Nrf2 activation"),
          ("GSH (nM)", 5, "Antioxidant reserve")]
for col, (ylab, idx, title) in enumerate(titles):
    ax = fig.add_subplot(gs[0, col])
    for name, fn, c, ls in ARMS:
        tt, Y = runs[name]
        ax.plot(tt, Y[idx], color=c, ls=ls, lw=1.8, label=name)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(ylab)
    ax.set_title(title, fontsize=11)
    if col == 1:
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")

fig.text(0.5, 0.945,
         "Acute response to a single continuous exposure (0\u201310 h), calibrated model",
         ha="center", fontsize=12, weight="bold")
fig.text(0.5, 0.925,
         "Dexrazoxane lowers H$_2$O$_2$ at the source; sulforaphane raises Nrf2 and GSH "
         "without lowering H$_2$O$_2$",
         ha="center", fontsize=9, style="italic", color="#444444")

# ===================== ROW 2 LEFT: acute damage ===========================
ax = fig.add_subplot(gs[1, 0:2])
for name, fn, c, ls in ARMS:
    tt, Y = runs[name]
    ax.plot(tt, Y[7], color=c, ls=ls, lw=2, label=name)
ax.set_xlabel("Time (h)")
ax.set_ylabel("Irreversible damage (relative index)")
ax.set_title("Acute irreversible damage accumulation (0\u201310 h)\n"
             "single exposure; not the cycle-6 endpoint reported in the text",
             fontsize=11)
ax.legend(frameon=False, fontsize=8)

# ===================== ROW 2 RIGHT: CYCLE-6 bars ==========================
ax = fig.add_subplot(gs[1, 2])
names = list(prot.keys())
meds = [prot[n][0] for n in names]
p5s  = [prot[n][1] for n in names]
p95s = [prot[n][2] for n in names]
pts  = [prot[n][3] for n in names]
colors = ["#a53b3b", "#2f7d4f", "#5b3b8c"]
xs = np.arange(len(names))
bars = ax.bar(xs, meds, color=colors, width=0.62)
ax.errorbar(xs, meds,
            yerr=[np.array(meds) - np.array(p5s), np.array(p95s) - np.array(meds)],
            fmt="none", ecolor="#222222", elinewidth=1.2, capsize=6, capthick=1.2)
for x, pt in zip(xs, pts):
    ax.plot([x - 0.22, x + 0.22], [pt, pt], color="#222222", lw=1.6, ls=":")
for x, m, hi in zip(xs, meds, p95s):
    ax.text(x, hi + 2.2, f"{m:.1f}%", ha="center", fontsize=11, weight="bold")
ax.set_xticks(xs)
ax.set_xticklabels(names, fontsize=9)
ax.set_ylim(0, 100)
ax.set_ylabel("Cycle-6 damage reduction (%)")
ax.set_title("Protection at the cycle-6 endpoint\n"
             "median with 90% uncertainty interval (N = 500)", fontsize=11)
ax.grid(axis="x", visible=False)
ax.text(0.5, -0.30, "dotted line = deterministic point estimate",
        transform=ax.transAxes, ha="center", fontsize=7.5, color="#444444")

# ===================== ROW 3: phase portraits =============================
ax = fig.add_subplot(gs[2, 0])
for name, fn, c, ls in ARMS:
    tt, Y = runs[name]
    ax.plot(Y[2], Y[5], color=c, ls=ls, lw=1.6, label=name)
    ax.plot(Y[2][0], Y[5][0], "o", color=c, ms=7)
    ax.plot(Y[2][-1], Y[5][-1], "s", color=c, ms=7)
_, _, gss = M.steady_state(P)
ax.axhline(gss, color="#888888", lw=0.8, ls=":")
ax.text(ax.get_xlim()[0], gss, " baseline GSH", fontsize=7,
        va="bottom", color="#666666")
ax.set_xlabel("H$_2$O$_2$ (nM)")
ax.set_ylabel("GSH (nM)")
ax.set_title("Phase portrait: H$_2$O$_2$ vs GSH\n"
             "(circle = start, square = 10 h)", fontsize=11)
ax.legend(frameon=False, fontsize=7.5)

ax = fig.add_subplot(gs[2, 1])
for name, fn, c, ls in ARMS:
    tt, Y = runs[name]
    ax.plot(Y[3], Y[4], color=c, ls=ls, lw=1.6, label=name)
    ax.plot(Y[3][0], Y[4][0], "o", color=c, ms=7)
    ax.plot(Y[3][-1], Y[4][-1], "s", color=c, ms=7)
kss, _, _ = M.steady_state(P)
ax.axvline(kss, color="#888888", lw=0.8, ls=":")
ax.text(kss, ax.get_ylim()[1] * 0.5, " baseline Keap1", fontsize=7,
        rotation=90, va="center", color="#666666")
ax.set_xlabel("Keap1 (nM)")
ax.set_ylabel("Nrf2 (nM)")
ax.set_title("Phase portrait: Keap1 vs Nrf2\n"
             "(stress sensor / antioxidant response axis)", fontsize=11)
ax.legend(frameon=False, fontsize=7.5)

# ---- provenance / reading note -------------------------------------------
ax = fig.add_subplot(gs[2, 2])
ax.axis("off")
note = (
    "Reading this figure\n\n"
    "Top and bottom rows show the ACUTE response to a single\n"
    "continuous exposure over 10 h. They display the\n"
    "mechanism: dexrazoxane suppresses H\u2082O\u2082 at the source,\n"
    "while sulforaphane leaves H\u2082O\u2082 largely unchanged and\n"
    "instead expands the Nrf2\u2013GSH antioxidant reserve.\n\n"
    "The bar panel shows protection at the CYCLE-6 endpoint\n"
    "of the six-cycle regimen, which is the endpoint reported\n"
    "throughout the manuscript. Acute and cycle-6 protection\n"
    "are different quantities and are not comparable.\n\n"
    "All panels use the calibrated parameter set of Table 1\n"
    f"(peak H\u2082O\u2082 {M.peak_h2o2(P):.2f} nM; untreated cycle-6 damage\n"
    f"{d0:.2f} relative index units)."
)
ax.text(-0.02, 0.97, note, fontsize=8.0, va="top", ha="left",
        family="serif", color="#333333", linespacing=1.5)

fig.suptitle("Dexrazoxane vs sulforaphane: complementary mechanisms",
             fontsize=14, y=0.985)

fig.subplots_adjust(left=0.07, right=0.975, top=0.90, bottom=0.05)
plt.savefig(OUTFILE)
plt.close()

for k, v in prot.items():
    print(f"{k.replace(chr(10),' '):24s} median {v[0]:6.2f}%  90% UI [{v[1]:6.2f}, {v[2]:6.2f}]  point {v[3]:6.2f}%")
print(f"untreated cycle-6 damage = {d0:.2f} AU")
print(f"peak H2O2 = {M.peak_h2o2(P):.3f} nM")
print(f"saved {_os.path.basename(OUTFILE)}")
