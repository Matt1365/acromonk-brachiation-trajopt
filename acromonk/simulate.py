"""Closed-loop simulation of the swing on the continuous robot: RK4 at 1 kHz, controller at 200 Hz
(zero-order hold), optional model errors, friction, torque noise, sensor noise and delay.

Controllers: open-loop playback of the planned torque, and time-varying LQR (TVLQR) about the plan,
computed by Drake's finite-horizon Riccati solver on the URDF plant."""
from dataclasses import dataclass

import numpy as np
from pydrake.all import (FiniteHorizonLinearQuadraticRegulator, FiniteHorizonLinearQuadraticRegulatorOptions)

from .model import R_ROD, ROD2, TAU_MAX, Perturbation, Robot, hook_center, hook_outline, hook_points, \
    link2_axes, load_plant
from .trajopt import GRASP_OFFSET

DT_SIM = 0.001
DT_CTRL = 0.005
CAPTURE_TOL = 0.015      # rod within 1.5 cm of its planned place in the hook = grasp


class OpenLoop:
    name = "open loop"

    def __init__(self, plan):
        self.plan = plan

    def __call__(self, t, x):
        return float(self.plan.u_traj.value(min(t, self.plan.t[-1]))[0, 0])


class TVLQR:
    name = "TVLQR"

    def __init__(self, plan, Q=np.diag([10.0, 10.0, 1.0, 1.0]), R=1.0, Qf=None):
        plant = load_plant()
        ctx = plant.CreateDefaultContext()
        opts = FiniteHorizonLinearQuadraticRegulatorOptions()
        opts.x0 = plan.x_traj
        opts.u0 = plan.u_traj
        opts.Qf = Q * 10 if Qf is None else Qf
        opts.input_port_index = plant.get_actuation_input_port().get_index()
        ctx.SetTime(plan.t[0])
        self.res = FiniteHorizonLinearQuadraticRegulator(plant, ctx, plan.t[0], plan.t[-1], Q,
                                                         np.atleast_2d(R), opts)
        self.plan = plan

    def __call__(self, t, x):
        t = min(t, self.plan.t[-1])
        x0 = self.plan.x_traj.value(t)[:, 0]
        u0 = self.plan.u_traj.value(t)[0, 0]
        K = self.res.K.value(t)
        return float(u0 - (K @ (x - x0))[0])


class DelayCompensated:
    """TVLQR acting on a predicted state: the measurement is time-stamped, so its age is known; the nominal
    model is integrated from the measurement time to now with the torques already sent (RK4, 2.5 ms steps)."""
    uses_timestamp = True

    def __init__(self, base, step=0.0025):
        self.base = base
        self.name = base.name + " + delay compensation"
        self.robot = Robot()
        self.step = step
        self.hist = []                      # (time, commanded torque)

    def reset(self):
        self.hist = []

    def predict(self, t_meas, y, t):
        x = np.array(y, float)
        tau = t_meas
        while tau < t - 1e-9:
            h = min(self.step, t - tau)
            u = 0.0
            for th, uh in self.hist:        # torque that was active at time tau (zero-order hold)
                if th <= tau + 1e-9:
                    u = uh
                else:
                    break
            f = self.robot.f
            k1 = f(x, u); k2 = f(x + 0.5 * h * k1, u); k3 = f(x + 0.5 * h * k2, u); k4 = f(x + h * k3, u)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            tau += h
        return x

    def __call__(self, t, y, t_meas=None):
        x = self.predict(t if t_meas is None else t_meas, y, t)
        u = float(np.clip(self.base(t, x), -TAU_MAX, TAU_MAX))
        self.hist.append((t, u))
        self.hist = self.hist[-20:]
        return u


@dataclass
class Noise:
    torque: float = 0.0              # std of additive torque noise [N m]
    q: float = 0.0                   # std of joint angle noise [rad]
    qd: float = 0.0                  # std of joint speed noise [rad/s]
    delay: float = 0.0               # measurement-to-torque delay [s]


@dataclass
class Result:
    t: np.ndarray
    X: np.ndarray
    U: np.ndarray
    rod_in_hook: np.ndarray          # rod position in the link-2 frame at the end [m]
    capture_error: float             # distance from the planned rod position in the hook [m]
    min_clearance: float             # smallest hook-to-rod distance minus rod radius during the swing [m]
    max_tau: float
    max_qd: float
    success: bool


def rod_in_hook(q):
    """Rod centre in the planar link-2 frame relative to the hook centre (u along link 2, n normal)."""
    u, n = link2_axes(q)
    d = ROD2 - hook_center(q)
    return np.array([d @ u, d @ n])


def simulate(plan, controller, x0=None, pert: Perturbation = None, noise: Noise = None, seed=0, T_extra=0.0,
             outline=None):
    robot = Robot(pert)
    noise = noise or Noise()
    rng = np.random.default_rng(seed)
    outline = hook_outline() if outline is None else outline
    x = plan.X[0].copy() if x0 is None else np.array(x0, float)
    T = plan.t[-1] + T_extra
    n = int(round(T / DT_SIM))
    every = int(round(DT_CTRL / DT_SIM))
    lag = int(round(noise.delay / DT_CTRL))
    X = np.zeros((n + 1, 4))
    U = np.zeros(n)
    X[0] = x
    buf = []
    u = 0.0
    if hasattr(controller, "reset"):
        controller.reset()
    for k in range(n):
        t = k * DT_SIM
        if k % every == 0:
            y = x + rng.normal(0, [noise.q, noise.q, noise.qd, noise.qd]) if (noise.q or noise.qd) else x.copy()
            buf.append((t, y))
            ty, yy = buf[max(0, len(buf) - 1 - lag)]
            if getattr(controller, "uses_timestamp", False):
                u = float(np.clip(controller(t, yy, ty), -TAU_MAX, TAU_MAX))
            else:
                u = float(np.clip(controller(t, yy), -TAU_MAX, TAU_MAX))
            # torque noise acts on the plant as an unknown disturbance; U stores the motor command
            u_applied = u + (rng.normal(0, noise.torque) if noise.torque else 0.0)
        U[k] = u
        h = DT_SIM
        k1 = robot.f(x, u_applied)
        k2 = robot.f(x + 0.5 * h * k1, u_applied)
        k3 = robot.f(x + 0.5 * h * k2, u_applied)
        k4 = robot.f(x + h * k3, u_applied)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        X[k + 1] = x
    t = np.arange(n + 1) * DT_SIM
    # clearance along the swing (every 5 ms) and the grasp at the planned end time
    idx = np.arange(0, int(round(plan.t[-1] / DT_SIM)) + 1, 5)
    clear = min((np.linalg.norm(hook_points(X[i, :2], outline) - ROD2, axis=1).min() - R_ROD) for i in idx)
    i_end = int(round(plan.t[-1] / DT_SIM))
    rih = rod_in_hook(X[i_end, :2])
    target = -np.array(GRASP_OFFSET)
    err = float(np.linalg.norm(rih - target))
    ok = err <= CAPTURE_TOL and clear > 0.0
    return Result(t, X, U, rih, err, float(clear), float(np.abs(U).max()), float(np.abs(X[:, 2:]).max()), ok)
