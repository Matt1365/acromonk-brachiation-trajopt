"""Compute the optimal swing only and draw its figures (the full study is scripts/run_all.py).
Usage: python scripts/plan_swing.py"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from acromonk.model import hanging_equilibrium, hook_outline      # noqa: E402
from acromonk.plots import plan_figures                           # noqa: E402
from acromonk.trajopt import Settings, pregrasp_state, solve      # noqa: E402


def main():
    x0 = np.concatenate([hanging_equilibrium(), [0, 0]])
    plan = solve(Settings(), x0, pregrasp_state(), verbose=True)
    print(f"T = {plan.t[-1]:.3f} s, cost {plan.cost:.3f}, max |u| {np.abs(plan.U).max():.2f} N m, "
          f"max |qd| {np.abs(plan.X[:, 2:]).max():.1f} rad/s, {plan.solve_time:.0f} s")
    os.makedirs(os.path.join(ROOT, "results", "data"), exist_ok=True)
    tt = np.arange(0, plan.t[-1] + 1e-9, 0.005)
    np.savetxt(os.path.join(ROOT, "results", "data", "plan.csv"),
               np.column_stack([tt, plan.x_traj.vector_values(tt).T, plan.u_traj.vector_values(tt)[0]]),
               delimiter=",", header="t_s,q1_rad,q2_rad,qd1_rad_s,qd2_rad_s,tau_Nm", comments="")
    plan_figures(plan, hook_outline())


if __name__ == "__main__":
    main()
