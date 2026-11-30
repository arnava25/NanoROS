"""
make_fig1.py
============
Figure 1 for PONE-D-26-28903: baseline model dynamics under continuous
doxorubicin exposure.

PROVENANCE NOTE. This is a RECONSTRUCTION, and it CORRECTS the figure submitted
in R1. The R1 Fig 1 was generated from a superseded parameterisation that
predates even the uncalibrated literature base: its Keap1 panel starts at
100 nM, i.e. k_syn = 0.1, which ros_core_paper.py records as obsolete. Table 1
uses k_syn = 0.02, giving [Keap1]_ss = 20 nM. Every plateau in the R1 figure
disagreed with the Results text:

    panel        R1 figure      manuscript / calibrated model
    Dox            25 nM          18.7 nM
    O2.-            2.5 nM         1.9 nM
    H2O2            6.9 nM         3.4 nM
    Keap1 (t=0)   100 nM          20 nM
    Nrf2  (t=0)     0.1 nM         0.5 nM

The R1 figure also showed GSH declining monotonically, while the caption
described "a characteristic dip followed by partial recovery reflecting
Nrf2-driven synthesis". At the calibrated set the dip and recovery are present,
so the figure now shows what the caption claims.

This version runs at the CALIBRATED parameter set (Table 1) and annotates each
plateau with its value, so a future divergence between figure and text is
visible on the figure itself.

Output: Fig1.png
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

import ros_core_paper as M
from parameters_calibrated import CALIBRATED

HERE = _os.path.dirname(_os.path.abspath(__file__))
OUTFILE = _os.path.join(HERE, "Fig1.png")

P = dict(M.BASE)
P.update(CALIBRATED)

t, Y = M.acute_run(P, t_end=600.0, n_eval=1200)
tm = t

Keap1_ss, Nrf2_ss, GSH_ss = M.steady_state(P)

PANELS = [
    ("Doxorubicin", 0, "Dox (nM)", "#1f3f66", "plateau"),
    ("Superoxide (O$_2$$^{\\cdot-}$)", 1, "O$_2^{\\cdot-}$ (nM)", "#a53b3b", "plateau"),
    ("Hydrogen peroxide", 2, "H$_2$O$_2$ (nM)", "#2f7d4f", "plateau"),
    ("Keap1", 3, "Keap1 (nM)", "#5b3b8c", "baseline"),
    ("Nrf2", 4, "Nrf2 (nM)", "#b5651d", "baseline"),
    ("Glutathione (GSH)", 5, "GSH (nM)", "#2d6b7a", "gsh"),
]

plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.grid": True,
    "grid.alpha": 0.25, "savefig.dpi": 300,
})

fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
axes = axes.ravel()

for ax, (title, idx, ylab, color, kind) in zip(axes, PANELS):
    y = Y[idx]
    ax.plot(tm, y, color=color, lw=2.2)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel(ylab)
    ax.set_title(title, fontsize=11)
    ax.set_xlim(0, 600)

    if kind == "plateau":
        v = y[-1]
        ax.axhline(v, color="#888888", lw=0.8, ls=":")
        ax.annotate(f"plateau {v:.2f} nM", xy=(600, v), xytext=(-8, -14),
                    textcoords="offset points", ha="right", fontsize=8.5,
                    color="#444444")
        ax.set_ylim(0, v * 1.18)
    elif kind == "baseline":
        b = y[0]
        ax.axhline(b, color="#888888", lw=0.8, ls=":")
        ax.annotate(f"baseline {b:.2f} nM",
                    xy=(0.97, 0.06 if y[-1] > b else 0.92),
                    xycoords="axes fraction", ha="right", fontsize=8.5,
                    color="#444444")
    else:  # GSH: show the dip and the partial recovery
        ax.axhline(GSH_ss, color="#888888", lw=0.8, ls=":")
        imin = int(np.argmin(y))
        ax.plot(tm[imin], y[imin], "v", color="#8c1c1c", ms=7)
        ax.annotate(f"nadir {y[imin]:.1f} nM at {tm[imin]:.0f} min",
                    xy=(tm[imin], y[imin]), xytext=(0, 26),
                    textcoords="offset points", fontsize=8, ha="center",
                    color="#8c1c1c",
                    arrowprops=dict(arrowstyle="-", color="#8c1c1c", lw=0.8))
        ax.annotate(f"baseline {GSH_ss:.1f} nM", xy=(600, GSH_ss),
                    xytext=(-8, 6), textcoords="offset points",
                    ha="right", fontsize=8.5, color="#444444")
        msg = ("dip, then recovery to baseline by 600 min"
               if y[-1] >= GSH_ss else
               f"dip, then partial recovery to {y[-1]:.0f} nM by 600 min")
        ax.annotate(msg, xy=(0.5, -0.195), xycoords="axes fraction",
                    ha="center", fontsize=8, color="#2d6b7a")

fig.suptitle("Baseline model dynamics under continuous doxorubicin exposure "
             "(calibrated parameter set, Table 1)", fontsize=13, y=0.985)
fig.text(0.5, 0.945,
         f"[Keap1]$_{{ss}}$ = k_syn/k_deg = {Keap1_ss:.0f} nM; "
         f"[Nrf2]$_{{ss}}$ = {Nrf2_ss:.2f} nM; [GSH]$_{{ss}}$ = {GSH_ss:.0f} nM",
         ha="center", fontsize=9, style="italic", color="#555555")

fig.subplots_adjust(left=0.06, right=0.985, top=0.885, bottom=0.08,
                    hspace=0.38, wspace=0.28)
plt.savefig(OUTFILE)
plt.close()

print(f"Dox plateau   = {Y[0][-1]:.2f} nM")
print(f"O2.- plateau  = {Y[1][-1]:.3f} nM")
print(f"H2O2 plateau  = {Y[2][-1]:.3f} nM   (peak_h2o2 = {M.peak_h2o2(P):.3f})")
print(f"Keap1 t=0     = {Y[3][0]:.2f} nM   -> t=600 {Y[3][-1]:.2f} nM")
print(f"Nrf2  t=0     = {Y[4][0]:.3f} nM   -> t=600 {Y[4][-1]:.3f} nM")
gi = int(np.argmin(Y[5]))
print(f"GSH baseline  = {GSH_ss:.1f} nM, nadir {Y[5][gi]:.1f} at {tm[gi]:.0f} min, "
      f"end {Y[5][-1]:.1f} nM")
print(f"saved {_os.path.basename(OUTFILE)}")
