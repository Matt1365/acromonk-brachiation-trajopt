"""Figures of the plan: states and torque, hook path with the hook mesh outline, and the grasp."""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402

from .model import QD_MAX, R_ROD, ROD2, TAU_MAX, hook_center, hook_points    # noqa: E402

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "figures")


def savefig(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), dpi=160, bbox_inches="tight")
    plt.close(fig)


_KIN = None


def hook_silhouette(ax, q, frame=None, **kw):
    """Fill the projected triangles of the hook mesh: its true outline in the plane of motion.
    frame=None: world (y, z); frame=q_ref: coordinates along/normal to link 2 relative to the hook centre."""
    global _KIN
    if _KIN is None:
        from .geometry import Kinematics
        _KIN = Kinematics()
    from matplotlib.collections import PolyCollection
    from .model import link2_axes
    V = _KIN.world_vertices("hook_2", q)[:, 1:]
    if frame is not None:
        u, n = link2_axes(q)
        d = V - hook_center(q)
        V = np.column_stack([d @ u, d @ n])
    F = _KIN.meshes["hook_2"][1]
    kw.setdefault("linewidths", 0)
    ax.add_collection(PolyCollection(V[F], **kw))


def plan_figures(plan, outline):
    tp = np.linspace(0, plan.t[-1], 400)
    xp = plan.x_traj.vector_values(tp)
    up = plan.u_traj.vector_values(tp)[0]
    fig, axs = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
    axs[0].plot(tp, xp[0], label="q1 (passive, hook on the rod)")
    axs[0].plot(tp, xp[1], label="q2 (elbow motor)")
    axs[0].plot(plan.t, plan.X[:, 0], ".", color="C0", ms=4)
    axs[0].plot(plan.t, plan.X[:, 1], ".", color="C1", ms=4)
    axs[0].set(ylabel="angle [rad]")
    axs[0].legend(fontsize=8)
    axs[1].plot(tp, xp[2], label="q̇1")
    axs[1].plot(tp, xp[3], label="q̇2")
    axs[1].axhline(QD_MAX, color="r", ls=":", lw=1)
    axs[1].axhline(-QD_MAX, color="r", ls=":", lw=1)
    axs[1].set(ylabel="speed [rad/s]")
    axs[1].legend(fontsize=8)
    axs[2].plot(tp, up, color="#c0392b")
    axs[2].plot(plan.t, plan.U, ".", color="#c0392b", ms=4)
    axs[2].axhline(TAU_MAX, color="r", ls=":", lw=1)
    axs[2].axhline(-TAU_MAX, color="r", ls=":", lw=1)
    axs[2].set(ylabel="elbow torque [N m]", xlabel="t [s]")
    for a in axs:
        a.grid(alpha=0.3)
    fig.suptitle(f"Optimal brachiation: T = {plan.t[-1]:.2f} s, {len(plan.t)} knots (dots)")
    fig.tight_layout()
    savefig(fig, "plan_states_torque.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    hp = np.array([hook_center(x[:2]) for x in xp.T])
    ax.plot(hp[:, 0], hp[:, 1], color="#e67e22", lw=1.5, label="hook centre path")
    for i in np.linspace(len(tp) * 0.55, len(tp) - 1, 8).astype(int):
        hook_silhouette(ax, xp[:2, i], facecolors=plt.get_cmap("viridis")(i / len(tp)), alpha=0.55)
    hook_silhouette(ax, plan.X[-1, :2], facecolors="#2c3e50")
    ax.plot([], [], "s", color="#2c3e50", label="hook at the end of the plan")
    ax.plot([], [], "s", color=plt.get_cmap("viridis")(0.8), alpha=0.6, label="hook during the approach")
    ax.add_patch(plt.Circle(ROD2, R_ROD, color="#e74c3c", label="next rod"))
    ax.add_patch(plt.Circle((0, 0), R_ROD, color="#5d6d7e", label="current rod"))
    ax.set(aspect="equal", xlabel="y [m]", ylabel="z [m]", title="Planned hook path and hook pose (mesh outline)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    savefig(fig, "plan_hook_path.png")
    # zoom on the grasp
    fig, ax = plt.subplots(figsize=(5.6, 5))
    cm = plt.get_cmap("viridis")
    for i in np.linspace(len(tp) * 0.9, len(tp) - 1, 6).astype(int):
        c = cm((i / len(tp) - 0.9) / 0.1)
        hook_silhouette(ax, xp[:2, i], facecolors=c, alpha=0.45)
    P = hook_points(plan.X[-1, :2], outline)
    ax.plot(P[:, 0], P[:, 1], ".", ms=4, color="k", label="collision points (end pose)")
    ax.plot(hp[:, 0], hp[:, 1], color="#e67e22", lw=1.2, label="hook centre path")
    ax.add_patch(plt.Circle(ROD2, R_ROD, color="#e74c3c", alpha=0.9))
    ax.add_patch(plt.Circle(ROD2, R_ROD + 0.005, fill=False, color="#e74c3c", ls="--", lw=0.8))
    ax.set(aspect="equal", xlim=(0.24, 0.42), ylim=(-0.07, 0.11), xlabel="y [m]", ylabel="z [m]",
           title=f"Last {0.1 * plan.t[-1]:.2f} s of the plan: the hook closes over the rod")
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.3)
    savefig(fig, "plan_grasp_zoom.png")
