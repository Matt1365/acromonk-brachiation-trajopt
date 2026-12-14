"""Animations rendered from the simulated states with the robot meshes (MP4 + GIF + CSV of the data).
Called by run_all.py; can be run alone after it: python scripts/make_media.py"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from acromonk.viz import Renderer, hook_path, panel, write_video   # noqa: E402
import acromonk.viz as V                                           # noqa: E402

MEDIA = os.path.join(ROOT, "media")
FPS = 30


def sample(res, fps=FPS, t_end=None):
    t_end = res.t[-1] if t_end is None else t_end
    ts = np.arange(0, t_end + 1e-9, 1 / fps)
    idx = np.minimum(np.round(ts / (res.t[1] - res.t[0])).astype(int), len(res.t) - 1)
    return ts, idx


def save_csv(res, name):
    np.savetxt(os.path.join(MEDIA, name + "_data.csv"),
               np.column_stack([res.t[:-1:5], res.X[:-1:5], res.U[::5]]), delimiter=",",
               header="t_s,q1_rad,q2_rad,qd1_rad_s,qd2_rad_s,tau_Nm", comments="")


def hero(plan, cl):
    r = Renderer((900, 720))
    ts, idx = sample(cl)
    frames = []
    hp = hook_path(cl.X[::10])
    for t, i in zip(ts, idx):
        qp = plan.x_traj.value(min(t, plan.t[-1]))[:2, 0]
        img3 = r.frame(cl.X[i, :2], ghost=qp, trail=hook_path(cl.X[max(0, i - 600):i + 1:10]),
                       label=f"AcroMonk brachiation, TVLQR with delay compensation\nt = {t:4.2f} s   (transparent: planned pose)")
        img2 = panel(cl.t, cl.X, cl.U, i, plan, (700, 720), "simulated (solid) vs planned (dashed)")
        frames.append(np.concatenate([img3, img2], axis=1))
    frames += [frames[-1]] * FPS
    write_video(frames, os.path.join(MEDIA, "brachiation_tvlqr"), FPS)
    save_csv(cl, "brachiation_tvlqr")
    del hp


def side_by_side(plan, ol, cl):
    r = Renderer((800, 640))
    ts, idx = sample(cl)
    frames = []
    for t, i in zip(ts, idx):
        a = r.frame(ol.X[i, :2], trail=hook_path(ol.X[max(0, i - 600):i + 1:10]),
                    label=f"Open loop: planned torque only\nt = {t:4.2f} s")
        b = r.frame(cl.X[i, :2], trail=hook_path(cl.X[max(0, i - 600):i + 1:10]),
                    label=f"Feedback: TVLQR with delay compensation\nt = {t:4.2f} s")
        frames.append(np.concatenate([a, b], axis=1))
    frames += [frames[-1]] * FPS
    write_video(frames, os.path.join(MEDIA, "open_loop_vs_tvlqr"), FPS)
    save_csv(ol, "open_loop_vs_tvlqr_openloop")


def grasp_slowmo(plan, cl, slow=5):
    """The last 0.6 s at 1/5 speed, close to the rod."""
    r = Renderer((960, 720))
    old = V.CAM
    V.CAM = [(0.75, 0.27, 0.02), (0.0, 0.30, -0.05), (0, 0, 1)]
    t0 = plan.t[-1] - 0.6
    ts = np.arange(t0, plan.t[-1] + 1e-9, 1 / (FPS * slow))
    frames = []
    for t in ts:
        i = int(round(t / (cl.t[1] - cl.t[0])))
        frames.append(r.frame(cl.X[i, :2], trail=hook_path(cl.X[max(0, i - 300):i + 1:5]),
                              label=f"Approach to the next rod, slowed down {slow}x\nt = {t:4.2f} s"))
    frames += [frames[-1]] * FPS
    V.CAM = old
    write_video(frames, os.path.join(MEDIA, "grasp_slow_motion"), FPS)


def main(plan, ol, cl):
    os.makedirs(MEDIA, exist_ok=True)
    hero(plan, cl)
    side_by_side(plan, ol, cl)
    grasp_slowmo(plan, cl)


if __name__ == "__main__":
    from acromonk.trajopt import Settings, solve, pregrasp_state
    from acromonk.model import hanging_equilibrium
    from acromonk.simulate import DelayCompensated, OpenLoop, TVLQR, simulate
    x0 = np.concatenate([hanging_equilibrium(), [0, 0]])
    p = solve(Settings(), x0, pregrasp_state())
    Q = np.diag([50.0, 50.0, 2.0, 2.0])
    main(p, simulate(p, OpenLoop(p)), simulate(p, DelayCompensated(TVLQR(p, Q=Q))))
