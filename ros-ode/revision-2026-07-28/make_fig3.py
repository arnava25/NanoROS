"""
make_fig3.py
============
Figure 3 for PONE-D-26-28903: irreversible damage accumulation across a
standard six-cycle anthracycline regimen.

PROVENANCE NOTE. This is a RECONSTRUCTION, and it CORRECTS the figure submitted
in R1. The R1 Fig 3 was generated from the UNCALIBRATED parameter set: its
cycle-6 irreversible damage reached about 39 relative index units, which is the
value at the literature base, while the Results text reports approximately 19
units at the calibrated set of Table 1. The sulforaphane reduction ratio
happened to land near 32% in both, which is why the caption's 32.5% looked
consistent, but the absolute damage axis was wrong by roughly a factor of two.

This version runs the regimen at the CALIBRATED parameter set, reproducing the
scheme in ros_core_paper.simulate_patient_cycle6: six cycles 21 days apart,
each a 60-minute bolus with influx elevated 20-fold followed by recovery.

Output: Fig3.png
"""
import sys as _sys, os as _os
# ros_core_paper.py lives one level up (ros-ode/); this file runs from
# ros-ode/revision-2026-07-28/, so put the parent directory on the path.
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

import ros_core_paper as M
from parameters_calibrated import CALIBRATED

HERE = _os.path.dirname(_os.path.abspath(__file__))
OUTFILE = _os.path.join(HERE, "Fig3.png")

P = dict(M.BASE)
P.update(CALIBRATED)

CYCLE_DAYS = 21
N_CYCLES = 6
DOSE_MIN = 60.0
CYCLE_MIN = CYCLE_DAYS * 24 * 60


def run_regimen(p, n_dose=200, n_rec=900):
    """Six-cycle regimen with the full trajectory retained.

    Mirrors ros_core_paper.simulate_patient_cycle6 exactly (same bolus length,
    same 20-fold influx, same cycle duration); only the output differs, in that
    the whole time course is kept rather than the final damage value.
    """
    Keap1_ss, Nrf2_ss, GSH_ss = M.steady_state(p)
    state = np.array([0.0, 0.0, 0.0, Keap1_ss, Nrf2_ss, GSH_ss, 0.0, 0.0])
    T, ACUTE, CHRON = [], [], []
    cycle_end = []
    t0 = 0.0
    for _ in range(N_CYCLES):
        te = np.linspace(0, DOSE_MIN, n_dose)
        s1 = solve_ivp(M._rhs, (0, DOSE_MIN), state, t_eval=te,
                       method="LSODA", rtol=1e-6, atol=1e-9,
                       args=(p, p["k_in"] * 20, GSH_ss))
        T.append(t0 + s1.t); ACUTE.append(s1.y[6]); CHRON.append(s1.y[7])
        state = s1.y[:, -1]; t0 += DOSE_MIN

        dur = CYCLE_MIN - DOSE_MIN
        te = np.linspace(0, dur, n_rec)
        s2 = solve_ivp(M._rhs, (0, dur), state, t_eval=te,
                       method="LSODA", rtol=1e-6, atol=1e-9,
                       args=(p, 0.0, GSH_ss))
        T.append(t0 + s2.t); ACUTE.append(s2.y[6]); CHRON.append(s2.y[7])
        state = s2.y[:, -1]; t0 += dur
        cycle_end.append(float(state[7]))

    t = np.concatenate(T) / (24 * 60.0)          # days
    return t, np.concatenate(ACUTE), np.concatenate(CHRON), np.array(cycle_end)


t_d, acute_d, chron_d, ce_d = run_regimen(P)
t_s, acute_s, chron_s, ce_s = run_regimen(M.with_sulforaphane(P))

prot6 = 100 * (1 - ce_s[-1] / ce_d[-1])
per_cycle = 100 * (1 - ce_s / ce_d)

plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.grid": True,
    "grid.alpha": 0.25, "savefig.dpi": 300,
})

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

BLUE, RED = "#3b6ea5", "#a53b3b"

# ---- Panel A: total damage -----------------------------------------------
ax = axes[0]
ax.plot(t_d, acute_d + chron_d, color=BLUE, lw=1.6, label="Dox only")
ax.plot(t_s, acute_s + chron_s, color=RED, lw=1.6, ls="--",
        label="Dox + sustained sulforaphane")
for k in range(N_CYCLES):
    ax.axvline(k * CYCLE_DAYS, color="#bbbbbb", lw=0.7, ls=":")
ax.set_xlabel("Time (days)")
ax.set_ylabel("Total damage (relative index)")
ax.set_title("A. Total oxidative damage\n(acute + irreversible)", fontsize=11)
ax.legend(frameon=False, fontsize=8.5)

# ---- Panel B: irreversible staircase -------------------------------------
ax = axes[1]
ax.plot(t_d, chron_d, color=BLUE, lw=1.8, label="Dox only")
ax.plot(t_s, chron_s, color=RED, lw=1.8, ls="--",
        label="Dox + sustained sulforaphane")
for k in range(N_CYCLES):
    ax.axvline(k * CYCLE_DAYS, color="#bbbbbb", lw=0.7, ls=":")
ax.annotate(f"cycle 6: {ce_d[-1]:.1f}", xy=(t_d[-1], ce_d[-1]),
            xytext=(-6, 6), textcoords="offset points", ha="right",
            fontsize=8.5, color=BLUE)
ax.annotate(f"cycle 6: {ce_s[-1]:.1f}", xy=(t_s[-1], ce_s[-1]),
            xytext=(-6, -14), textcoords="offset points", ha="right",
            fontsize=8.5, color=RED)
ax.set_xlabel("Time (days)")
ax.set_ylabel("Irreversible damage (relative index)")
ax.set_title("B. Irreversible damage accumulation\n"
             "(staircase = cumulative per cycle)", fontsize=11)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")

# ---- Panel C: cycle-end bars ---------------------------------------------
ax = axes[2]
x = np.arange(1, N_CYCLES + 1)
w = 0.38
ax.bar(x - w / 2, ce_d, width=w, color=BLUE, label="Dox only")
ax.bar(x + w / 2, ce_s, width=w, color=RED,
       label="Dox + sustained sulforaphane")
for xi, a, b, pr in zip(x, ce_d, ce_s, per_cycle):
    ax.text(xi, max(a, b) + ce_d[-1] * 0.028, f"{pr:.1f}%",
            ha="center", fontsize=8, color="#444444")
ax.set_xlabel("Cycle number")
ax.set_ylabel("Irreversible damage (relative index)")
ax.set_title("C. Irreversible damage at end of each cycle\n"
             f"sulforaphane reduction at cycle 6: {prot6:.1f}%", fontsize=11)
ax.set_ylim(0, ce_d[-1] * 1.22)
ax.set_xticks(x)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.grid(axis="x", visible=False)

fig.suptitle("Irreversible damage accumulation across a standard six-cycle "
             "regimen (calibrated parameter set, Table 1)", fontsize=13, y=0.99)
fig.text(0.5, 0.925,
         "All damage values are a dimensionless relative index, meaningful "
         "only as comparisons between conditions",
         ha="center", fontsize=8.5, style="italic", color="#555555")

fig.subplots_adjust(left=0.055, right=0.985, top=0.80, bottom=0.12, wspace=0.28)
plt.savefig(OUTFILE)
plt.close()

print("cycle-end irreversible damage (relative index):")
for k, (a, b, pr) in enumerate(zip(ce_d, ce_s, per_cycle), start=1):
    print(f"  cycle {k}:  dox {a:7.3f}   +sulf {b:7.3f}   reduction {pr:5.2f}%")
print(f"cycle-6 reduction = {prot6:.2f}%  "
      f"(simulate_patient_cycle6 gives "
      f"{100*(1-M.simulate_patient_cycle6(M.with_sulforaphane(P))/M.simulate_patient_cycle6(P)):.2f}%)")
print(f"cycle-6 damage, dox only = {ce_d[-1]:.3f}  "
      f"(simulate_patient_cycle6 gives {M.simulate_patient_cycle6(P):.3f})")
print(f"saved {_os.path.basename(OUTFILE)}")
