"""
sweep_ratchet.py
================
Where does the inter-cycle GSH ratchet switch on?

check_ratchet.py established that at the manuscript parameters the mechanism is
absent: GSH returns to its exact pre-treatment baseline before every dose and
the per-cycle irreversible-damage increment is constant to six figures. The
structural reason is a timescale mismatch, k_gsh_turn = 0.001 /min giving a
~1000 min (0.69 d) recovery constant against a 21-day inter-cycle interval,
about 30 time constants.

That reasoning implies a prediction: slow the pool enough and the ratchet must
appear. This script tests it, and locates the crossover.

Two quantities per parameter value, both measured on the dox-only arm:

  ratchet ratio  = (damage increment at cycle 6) / (increment at cycle 1)
                   1.000 means perfectly linear accumulation
  GSH deficit    = how far below pre-treatment baseline the pool sits at the
                   start of cycle 6, as a percent

The crossover is reported at two thresholds, a 1 % increase in the increment
(detectable) and a 10 % increase (the kind of effect the manuscript's
"grew slightly with each successive cycle" language would require).

Also sweeps the retired Keap1 branch (k_syn = 0.1, [Keap1]_ss = 100 nM), which
is the other candidate for the parameterisation that produced the original
non-linear result, and the combination of both.

Run from ros-ode/:

    python3 sweep_ratchet.py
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

CAL = dict(M.BASE)
CAL.update(CALIBRATED)


def regimen(p, rtol=1e-9, atol=1e-12):
    """Six-cycle regimen. Returns GSH and D_chronic at the start of each cycle."""
    Keap1_ss, Nrf2_ss, GSH_ss = M.steady_state(p)
    state = np.array([0.0, 0.0, 0.0, Keap1_ss, Nrf2_ss, GSH_ss, 0.0, 0.0])
    gsh, dmg = [], []
    for _ in range(N_CYCLES):
        gsh.append(float(state[5]))
        dmg.append(float(state[7]))
        s = solve_ivp(M._rhs, (0, DOSE_MIN), state, method="LSODA",
                      rtol=rtol, atol=atol, args=(p, p["k_in"] * 20, GSH_ss))
        state = s.y[:, -1]
        s = solve_ivp(M._rhs, (0, CYCLE_MIN - DOSE_MIN), state, method="LSODA",
                      rtol=rtol, atol=atol, args=(p, 0.0, GSH_ss))
        state = s.y[:, -1]
    gsh.append(float(state[5]))
    dmg.append(float(state[7]))
    return np.array(gsh), np.array(dmg), GSH_ss


def metrics(p):
    gsh, dmg, gsh_ss = regimen(p)
    inc = np.diff(dmg)
    ratio = inc[-1] / inc[0]
    deficit = 100.0 * (gsh_ss - gsh[N_CYCLES - 1]) / gsh_ss
    return ratio, deficit, dmg[-1], inc[0], gsh_ss


def sweep(label, base_p, values, key="k_gsh_turn"):
    print("=" * 78)
    print(label)
    print("=" * 78)
    print(f"  {key:>14s} {'tau (d)':>9s} {'tau/21d':>8s} "
          f"{'ratchet':>9s} {'GSH def %':>10s} {'D6':>9s}")
    rows = []
    for v in values:
        p = dict(base_p)
        p[key] = v
        ratio, deficit, d6, inc1, gsh_ss = metrics(p)
        tau_d = (1.0 / v) / 60.0 / 24.0 if key == "k_gsh_turn" else float("nan")
        frac = tau_d / 21.0 if key == "k_gsh_turn" else float("nan")
        rows.append((v, tau_d, ratio, deficit, d6))
        print(f"  {v:14.6g} {tau_d:9.2f} {frac:8.3f} "
              f"{ratio:9.4f} {deficit:10.4f} {d6:9.3f}")
    print()
    return rows


def crossover(base_p, lo, hi, target_ratio, key="k_gsh_turn", iters=40):
    """Bisect for the k_gsh_turn at which the ratchet ratio hits target."""
    def f(v):
        p = dict(base_p)
        p[key] = v
        return metrics(p)[0] - target_ratio
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        return None
    for _ in range(iters):
        mid = np.sqrt(lo * hi)   # geometric bisection, parameter spans decades
        fm = f(mid)
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return float(np.sqrt(lo * hi))


if __name__ == "__main__":
    print(f"Manuscript k_gsh_turn = {CAL['k_gsh_turn']}  "
          f"(tau = {(1/CAL['k_gsh_turn'])/60/24:.2f} d, "
          f"inter-cycle interval = 21 d)\n")

    vals = [1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7]
    sweep("A. k_gsh_turn sweep, calibrated set (Table 1)", CAL, vals)

    print("Crossover search (geometric bisection on k_gsh_turn):")
    for tgt, name in [(1.01, "1 % increment growth (detectable)"),
                      (1.10, "10 % increment growth (visible staircase)")]:
        x = crossover(CAL, 1e-8, 1e-3, tgt)
        if x is None:
            print(f"  {name:42s} not reached within [1e-8, 1e-3]")
        else:
            tau_d = (1.0 / x) / 60.0 / 24.0
            print(f"  {name:42s} k_gsh_turn = {x:.3e}  "
                  f"(tau = {tau_d:.1f} d = {tau_d/21:.2f} x interval; "
                  f"{CAL['k_gsh_turn']/x:.0f}x slower than Table 1)")
    print()

    # retired Keap1 branch
    keap = dict(CAL)
    keap["k_syn"] = 0.1
    r, d, d6, i1, g = metrics(keap)
    Ke, _, _ = M.steady_state(keap)
    print("=" * 78)
    print("B. Retired Keap1 branch (k_syn = 0.1)")
    print("=" * 78)
    print(f"  [Keap1]_ss = {Ke:.1f} nM")
    print(f"  ratchet ratio = {r:.6f}   GSH deficit at cycle 6 = {d:.6f} %   "
          f"D6 = {d6:.3f}")
    print(f"  verdict: ratchet {'PRESENT' if r > 1.01 else 'ABSENT'}\n")

    sweep("C. k_gsh_turn sweep on the retired Keap1 branch", keap, vals)
