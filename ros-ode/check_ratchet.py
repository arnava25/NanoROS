"""
check_ratchet.py
================
Independent check of the manuscript's central mechanistic claim:

    "irreversible damage accumulates in a staircase pattern across cycles,
     with inter-cycle glutathione (GSH)-depletion as the hypothesized driver
     of cumulative cardiotoxicity"   (Abstract)

    "The damage increment per cycle grew slightly with each successive cycle,
     reflecting progressive GSH depletion between cycles that reduced the
     antioxidant buffer available at the onset of each subsequent dose."
                                                   (Results, Fig 3 paragraph)

If that claim holds, two things must be true:
  (1) GSH at the START of each cycle must fall from cycle 1 to cycle 6;
  (2) the per-cycle increment in irreversible damage must RISE.

This script measures both, at the calibrated set and at the uncalibrated base,
using tight solver tolerances so the answer is not a numerical artifact. It
reproduces the dosing scheme of ros_core_paper.simulate_patient_cycle6 exactly
(six cycles, 21 days apart, 60-minute bolus at 20x influx, then recovery), and
cross-checks its own cycle-6 damage against that function.

Run from the ros-ode/ directory:

    python3 check_ratchet.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "revision-2026-07-28"))

import numpy as np
from scipy.integrate import solve_ivp

import ros_core_paper as M
from parameters_calibrated import CALIBRATED

CYCLE_MIN = 21 * 24 * 60.0
DOSE_MIN = 60.0
N_CYCLES = 6


def run(p, rtol=1e-9, atol=1e-12):
    """Six-cycle regimen. Returns GSH and D_chronic at the start of each cycle."""
    Keap1_ss, Nrf2_ss, GSH_ss = M.steady_state(p)
    state = np.array([0.0, 0.0, 0.0, Keap1_ss, Nrf2_ss, GSH_ss, 0.0, 0.0])
    gsh_at_start, dmg_at_start = [], []
    for _ in range(N_CYCLES):
        gsh_at_start.append(float(state[5]))
        dmg_at_start.append(float(state[7]))
        s = solve_ivp(M._rhs, (0, DOSE_MIN), state, method="LSODA",
                      rtol=rtol, atol=atol,
                      args=(p, p["k_in"] * 20, GSH_ss))
        state = s.y[:, -1]
        s = solve_ivp(M._rhs, (0, CYCLE_MIN - DOSE_MIN), state, method="LSODA",
                      rtol=rtol, atol=atol, args=(p, 0.0, GSH_ss))
        state = s.y[:, -1]
    gsh_at_start.append(float(state[5]))
    dmg_at_start.append(float(state[7]))
    return np.array(gsh_at_start), np.array(dmg_at_start), GSH_ss


def report(label, p):
    gsh, dmg, gsh_ss = run(p)
    inc = np.diff(dmg)

    print("=" * 72)
    print(label)
    print("=" * 72)
    print(f"  baseline (pre-treatment) GSH = {gsh_ss:.4f} nM")
    print(f"  GSH recovery time constant   = {1.0 / p['k_gsh_turn']:.0f} min "
          f"({1.0 / p['k_gsh_turn'] / 60 / 24:.2f} days)")
    print(f"  inter-cycle interval         = {CYCLE_MIN / 60 / 24:.0f} days "
          f"({CYCLE_MIN * p['k_gsh_turn']:.0f} time constants)")
    print()
    print("  GSH at the start of each cycle (nM):")
    for i in range(N_CYCLES):
        print(f"    cycle {i + 1}:  {gsh[i]:.6f}")
    drop = 100 * (gsh[0] - gsh[N_CYCLES - 1]) / gsh[0]
    print(f"    depletion from cycle 1 to cycle 6: {drop:.6f} %")
    print()
    print("  irreversible damage increment per cycle (relative index):")
    for i, v in enumerate(inc, start=1):
        print(f"    cycle {i}:  {v:.6f}")
    print(f"    ratio cycle 6 / cycle 1: {inc[-1] / inc[0]:.6f}")
    print()

    # cross-check against the function the manuscript's numbers come from
    ref = M.simulate_patient_cycle6(p)
    print(f"  cycle-6 damage, this script          : {dmg[-1]:.4f}")
    print(f"  cycle-6 damage, simulate_patient_cycle6: {ref:.4f}")
    print(f"  agreement: {'OK' if abs(dmg[-1] - ref) < 0.05 else 'MISMATCH'}")
    print()

    claim1 = drop > 0.5          # GSH meaningfully depleted across cycles?
    claim2 = inc[-1] / inc[0] > 1.01   # increments meaningfully growing?
    print(f"  CLAIM 1  GSH depletes across cycles      : "
          f"{'SUPPORTED' if claim1 else 'NOT SUPPORTED'}")
    print(f"  CLAIM 2  damage increment grows per cycle: "
          f"{'SUPPORTED' if claim2 else 'NOT SUPPORTED'}")
    print()
    return claim1, claim2


if __name__ == "__main__":
    cal = dict(M.BASE)
    cal.update(CALIBRATED)

    c1, c2 = report("CALIBRATED parameter set (Table 1)", cal)
    b1, b2 = report("UNCALIBRATED literature base (pre-calibration)", dict(M.BASE))

    print("=" * 72)
    print("VERDICT")
    print("=" * 72)
    if not (c1 or c2 or b1 or b2):
        print("  The inter-cycle GSH depletion mechanism is NOT present in this")
        print("  model at either parameter set. GSH returns to its pre-treatment")
        print("  baseline before every dose, and irreversible damage accumulates")
        print("  LINEARLY rather than with a growing per-cycle increment.")
        print()
        print("  Reason: GSH turnover (k_gsh_turn) gives a recovery time constant")
        print("  of under a day, while the inter-cycle interval is 21 days. The")
        print("  pool re-equilibrates many times over between doses, so no deficit")
        print("  can carry forward. This is a structural property of the model, not")
        print("  a consequence of calibration or of solver tolerance.")
        print()
        print("  The Abstract, Introduction hypothesis, Results Fig 3 paragraph,")
        print("  Discussion 'Inter-cycle GSH depletion' section and Conclusion all")
        print("  state or rely on this mechanism and require revision.")
    else:
        print("  At least one claim is supported; re-examine the output above.")
