"""3D rendering of the robot from its meshes, placed with the body poses that Drake computes for each
simulated state. Every frame is a simulated state; the data behind each animation is saved with it."""
import subprocess

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402

from .geometry import VISUALS, Kinematics           # noqa: E402
from .model import ROD2, hook_center                # noqa: E402

CAM = [(1.75, -0.2, -0.12), (0.0, -0.02, -0.3), (0, 0, 1)]   # seen from +x: y to the right, as in the plots


class Renderer:
    def __init__(self, size=(900, 720)):
        import pyvista as pv
        self.pv = pv
        self.kin = Kinematics()
        self.size = size
        self.meshes = {}
        for b, (V, F) in self.kin.meshes.items():
            if b == "Base":
                # cutaway: the side frame nearest to the camera would hide the rods, so it is not drawn
                R, p = self.kin.poses(np.zeros(2))[b]
                F = F[(V[F] @ R.T + p)[:, :, 0].min(axis=1) < 0.2]
            faces = np.hstack([np.full((len(F), 1), 3), F]).ravel()
            self.meshes[b] = pv.PolyData(V, faces)

    def scene(self, pl, q, ghost=None, trail=None, ghost_trail=None, label=None, robot_color=None):
        pv = self.pv
        pl.set_background("#f4f6fa", top="#d9e2f0")
        for q_, op in ([(ghost, 0.22)] if ghost is not None else []) + [(q, 1.0)]:
            poses = self.kin.poses(q_)
            for b, (R, p) in poses.items():
                if op < 1 and b in ("Base", "stick_1", "stick_2"):
                    continue
                m = self.meshes[b].copy()
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R, p
                m.transform(T, inplace=True)
                col = VISUALS[b][1]
                if robot_color and b == "link_2":
                    col = robot_color
                pl.add_mesh(m, color=col, opacity=op, smooth_shading=True, specular=0.3)
        if ghost_trail is not None and len(ghost_trail) > 1:
            pts = np.column_stack([np.full(len(ghost_trail), 0.0), ghost_trail])
            pl.add_mesh(pv.lines_from_points(pts), color="#7f8c8d", line_width=2)
        if trail is not None and len(trail) > 1:
            pts = np.column_stack([np.full(len(trail), 0.0), trail])
            line = pv.lines_from_points(pts)
            line["age"] = np.linspace(0, 1, len(pts))
            pl.add_mesh(line, scalars="age", cmap="Oranges", line_width=5, show_scalar_bar=False)
        for (y, z), col in (((0.0, 0.0), "#5d6d7e"), (ROD2, "#e74c3c")):   # current rod, next rod
            pl.add_mesh(pv.Cylinder(center=(0.054, y, z), direction=(1, 0, 0), radius=0.0125, height=0.41),
                        color=col, smooth_shading=True)
        if label:
            pl.add_text(label, position="upper_left", font_size=11, color="#1b2a41")
        pl.camera_position = CAM
        pl.enable_anti_aliasing("ssaa")

    def frame(self, q, **kw):
        pl = self.pv.Plotter(off_screen=True, window_size=self.size)
        self.scene(pl, q, **kw)
        img = pl.screenshot(return_img=True)[:, :, :3]
        pl.close()
        return img


def hook_path(X):
    return np.array([hook_center(x[:2]) for x in X])


def write_video(frames, out_base, fps):
    import imageio.v2 as imageio
    imageio.mimsave(out_base + ".mp4", frames, fps=fps, codec="libx264", quality=8, macro_block_size=1)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", out_base + ".mp4", "-vf",
                    f"fps={min(fps, 12)},scale=900:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160[p];"
                    "[b][p]paletteuse=dither=bayer:bayer_scale=4", out_base + ".gif"], check=True)


def panel(t, X, U, k, plan, size, title):
    """Right-hand panel: joint angles (simulated vs planned), torque, and the hook path near the rod."""
    W, H = size
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    a1 = fig.add_axes([0.13, 0.69, 0.82, 0.25])
    a2 = fig.add_axes([0.13, 0.43, 0.82, 0.18])
    a3 = fig.add_axes([0.13, 0.06, 0.82, 0.29])
    tp = np.linspace(0, plan.t[-1], 300)
    xp = plan.x_traj.vector_values(tp)
    for i, c in enumerate(("#1f4e89", "#2fb34a")):
        a1.plot(tp, xp[i], color=c, ls="--", lw=1)
        a1.plot(t[:k + 1], X[:k + 1, i], color=c, lw=1.6, label=f"q{i + 1}")
    a1.set(xlim=(0, t[-1]), ylabel="angle [rad]", title=title)
    a1.legend(fontsize=7, loc="upper left")
    a2.plot(tp, plan.u_traj.vector_values(tp)[0], color="0.5", ls="--", lw=1)
    a2.plot(t[:k], U[:k], color="#c0392b", lw=1)
    lim = max(1.2, 1.1 * float(np.abs(U).max()))
    a2.set(xlim=(0, t[-1]), ylim=(-lim, lim), ylabel="τ [N m]")
    hp = hook_path(xp.T)
    hs = hook_path(X[:k + 1:10])
    a3.plot(hp[:, 0], hp[:, 1], color="0.5", ls="--", lw=1, label="planned")
    a3.plot(hs[:, 0], hs[:, 1], color="#e67e22", lw=1.6, label="simulated")
    a3.add_patch(plt.Circle(ROD2, 0.012, color="#e74c3c"))
    a3.add_patch(plt.Circle((0, 0), 0.012, color="#555555"))
    a3.set(aspect="equal", xlim=(-0.45, 0.5), ylim=(-0.7, 0.15), xlabel="y [m]", ylabel="z [m]")
    a3.legend(fontsize=7, loc="lower right")
    for a in (a1, a2, a3):
        a.grid(alpha=0.3)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)
    return img
