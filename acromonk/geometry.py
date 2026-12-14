"""Mesh loading and rigid placement of the robot geometry for rendering and clearance checks."""
import os

import numpy as np

from .model import MESH_DIR, load_plant


def load_obj(path):
    """Vertices (n, 3) and triangles (m, 3) of a triangulated OBJ file."""
    V, F = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                F.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
    return np.array(V), np.array(F, int)


VISUALS = {  # body -> (mesh, colour)
    "Base": ("Base.obj", "#c9d1ee"),
    "stick_1": ("stick_1.obj", "#f4f4f4"),
    "stick_2": ("stick_2.obj", "#f4f4f4"),
    "hook_1": ("hook_1.obj", "#b0b4bb"),
    "link_2": ("link_2.obj", "#2fb34a"),
    "hook_2": ("hook_2.obj", "#b0b4bb"),
    "IMU": ("IMU.obj", "#333333"),
}


class Kinematics:
    """World poses of all visual bodies for a configuration q, from the Drake plant."""

    def __init__(self):
        self.plant = load_plant()
        self.ctx = self.plant.CreateDefaultContext()
        self.meshes = {b: load_obj(os.path.join(MESH_DIR, f)) for b, (f, _) in VISUALS.items()}

    def poses(self, q):
        self.plant.SetPositions(self.ctx, q)
        out = {}
        for b in VISUALS:
            X = self.plant.GetBodyByName(b).EvalPoseInWorld(self.ctx)
            out[b] = (X.rotation().matrix(), X.translation())
        return out

    def world_vertices(self, body, q):
        R, p = self.poses(q)[body]
        V, _ = self.meshes[body]
        return V @ R.T + p
