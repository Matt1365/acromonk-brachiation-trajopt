"""Brachiation by direct collocation (Drake DirectCollocation, Hermite-Simpson, SNOPT).

The swing starts at rest in the hanging equilibrium and ends in a pre-grasp state: the next rod lies
inside the opening of the hook and the hook moves back along link 2, so that the rod slides into it."""
import time
from dataclasses import dataclass, field

import numpy as np
import pydrake.symbolic as sym
from pydrake.all import DirectCollocation, PiecewisePolynomial, SnoptSolver

from .model import (A_LINK, QD_MAX, R_ROD, ROD2, TAU_MAX, hanging_equilibrium, hook_center,
                    hook_jacobian, hook_outline, link2_axes, load_plant)
from scipy.optimize import fsolve

GRASP_OFFSET = (0.04, 0.01)     # rod position in the hook: 4 cm behind the centre along link 2, 1 cm aside
V_CAPTURE = 0.3                 # hook speed back along link 2 at the end [m/s]


def pregrasp_state(offset=GRASP_OFFSET, v_capture=V_CAPTURE, guess=(0.7, 1.9)):
    """Final state from inverse kinematics (elbow-down branch)."""
    du, dn = offset

    def res(q):
        u, n = link2_axes(q)
        return hook_center(q) - (ROD2 + du * u + dn * n)
    q = fsolve(res, guess, xtol=1e-12)
    u, _ = link2_axes(q)
    qd = np.linalg.solve(hook_jacobian(q), -v_capture * u)
    return np.concatenate([q, qd])


@dataclass
class Settings:
    N: int = 30
    h_min: float = 0.01
    h_max: float = 0.5
    w_u: float = 10.0          # torque
    w_v: float = 0.1           # joint speeds
    w_T: float = 1.0           # duration
    clearance: float = 0.005   # hook-to-rod clearance [m]
    n_outline: int = 30
    guesses: tuple = ((3.0, 1.5), (5.0, 2.5), (4.0, 2.0), (6.0, 3.0))   # (duration, time of the back-swing)
    x_final: np.ndarray = field(default=None)


@dataclass
class Plan:
    t: np.ndarray            # knot times
    X: np.ndarray            # knot states (N, 4)
    U: np.ndarray            # knot torques (N,)
    x_traj: object           # Drake PiecewisePolynomial (cubic Hermite)
    u_traj: object           # Drake PiecewisePolynomial (first-order hold)
    cost: float
    solve_time: float
    attempts: list
    settings: Settings


def _sym_hook(q1, q2):
    def r(a, v):
        return v[0] * sym.cos(a) - v[1] * sym.sin(a), v[0] * sym.sin(a) + v[1] * sym.cos(a)
    e, h = r(q1, A_LINK), r(q1 + q2, A_LINK)
    return e[0] + h[0], e[1] + h[1]


def build(s: Settings, x0, xf):
    plant = load_plant()
    ctx = plant.CreateDefaultContext()
    dc = DirectCollocation(plant, ctx, num_time_samples=s.N, minimum_time_step=s.h_min,
                           maximum_time_step=s.h_max,
                           input_port_index=plant.get_actuation_input_port().get_index())
    dc.AddEqualTimeIntervalsConstraints()
    prog, u, x = dc.prog(), dc.input(), dc.state()
    prog.AddBoundingBoxConstraint(0.0, 0.0, dc.input(0))
    dc.AddConstraintToAllKnotPoints(u[0] <= TAU_MAX)
    dc.AddConstraintToAllKnotPoints(u[0] >= -TAU_MAX)
    prog.AddBoundingBoxConstraint(x0, x0, dc.initial_state())
    prog.AddBoundingBoxConstraint(xf, xf, dc.final_state())
    for i in (2, 3):
        dc.AddConstraintToAllKnotPoints(x[i] <= QD_MAX)
        dc.AddConstraintToAllKnotPoints(x[i] >= -QD_MAX)
    hy, hz = _sym_hook(x[0], x[1])
    a = x[0] + x[1]
    for py, pz in hook_outline(s.n_outline):
        wy = hy + py * sym.cos(a) - pz * sym.sin(a)
        wz = hz + py * sym.sin(a) + pz * sym.cos(a)
        dc.AddConstraintToAllKnotPoints((wy - ROD2[0]) ** 2 + (wz - ROD2[1]) ** 2 >= (R_ROD + s.clearance) ** 2)
    dc.AddRunningCost(s.w_u * u[0] ** 2)
    dc.AddRunningCost(s.w_v * (x[2] ** 2 + x[3] ** 2))
    dc.AddFinalCost(s.w_T * dc.time()[0])
    dc._keep = (plant, ctx)          # DirectCollocation refers to them; keep them alive
    return dc


def solve(s: Settings = None, x0=None, xf=None, verbose=False):
    """Multistart: an energy-pumping guess (back-swing, then through to the rod) for several durations;
    the feasible solution with the lowest cost is kept."""
    s = s or Settings()
    x0 = np.concatenate([hanging_equilibrium(), [0, 0]]) if x0 is None else x0
    xf = (s.x_final if s.x_final is not None else pregrasp_state()) if xf is None else xf
    dc = build(s, x0, xf)
    solver = SnoptSolver()
    best, attempts = None, []
    t_all = time.perf_counter()
    for T, tb in s.guesses:
        back = np.array([-0.6, 1.0, 0.0, 0.0])
        guess = PiecewisePolynomial.FirstOrderHold([0.0, tb, T], np.column_stack([x0, back, xf]))
        dc.SetInitialTrajectory(PiecewisePolynomial(), guess)
        t0 = time.perf_counter()
        r = solver.Solve(dc.prog())
        ok = r.is_success()
        attempts.append({"guess_T": T, "success": ok, "cost": r.get_optimal_cost() if ok else None,
                         "time_s": time.perf_counter() - t0})
        if verbose:
            print(attempts[-1])
        if ok and (best is None or r.get_optimal_cost() < best.get_optimal_cost()):
            best = r
    if best is None:
        return None
    t = dc.GetSampleTimes(best)
    X = dc.GetStateSamples(best).T
    U = dc.GetInputSamples(best)[0]
    return Plan(t, X, U, dc.ReconstructStateTrajectory(best), dc.ReconstructInputTrajectory(best),
                best.get_optimal_cost(), time.perf_counter() - t_all, attempts, s)
