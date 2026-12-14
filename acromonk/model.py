"""AcroMonk model: the multibody plant built from the URDF of the robot (DFKI), its parameters,
the hanging equilibrium and the planar kinematics of the hook.

Coordinates: the ladder lies along the world y axis, z points up, both joints rotate about x.
q1 is the passive joint at the hook that hangs on the rod (unactuated), q2 the elbow motor."""
import os
from dataclasses import dataclass

import numpy as np
from pydrake.all import MultibodyPlant, Parser, SpatialInertia
from scipy.optimize import fsolve

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
URDF = os.path.join(ROOT, "model", "acromonk.urdf")
MESH_DIR = os.path.join(ROOT, "model", "meshes")

TAU_MAX = 2.5          # motor torque limit [N m]
QD_MAX = 20.0          # joint speed limit [rad/s]
D_LADDER = 0.34        # rod spacing [m]
R_ROD = 0.012          # rod radius [m]
ROD1 = np.array([0.0, 0.0])
ROD2 = np.array([D_LADDER, 0.0])
A_LINK = np.array([-0.02, -0.31401])   # (y, z) from one joint to the next at q = 0 (URDF)
MOVING = ("hook_1", "link_2", "hook_2", "IMU")


def load_plant(time_step=0.0):
    plant = MultibodyPlant(time_step)
    Parser(plant).AddModels(URDF)
    plant.Finalize()
    return plant


@dataclass
class Perturbation:
    """Relative model errors applied to the simulated robot (not to the planner)."""
    mass: float = 0.0          # relative change of every moving body's mass and inertia
    com_shift: float = 0.0     # COM shift of link 2 along the link [m]
    friction: float = 0.0      # viscous friction in both joints [N m s/rad]
    coulomb: float = 0.0       # Coulomb friction in the elbow [N m]


class Robot:
    """Dynamics evaluated with Drake: xdot = f(x, u) for x = [q1, q2, qd1, qd2], u = elbow torque."""

    def __init__(self, pert: Perturbation = None):
        self.plant = load_plant()
        self.ctx = self.plant.CreateDefaultContext()
        self.pert = pert or Perturbation()
        if self.pert.mass or self.pert.com_shift:
            for name in MOVING:
                body = self.plant.GetBodyByName(name)
                M = body.default_spatial_inertia()
                p = np.array(M.get_com())
                if name == "link_2":
                    p[1] += self.pert.com_shift          # along the link
                # same unit inertia about the body origin, scaled mass, shifted centre of mass
                body.SetSpatialInertiaInBodyFrame(
                    self.ctx, SpatialInertia(M.get_mass() * (1 + self.pert.mass), p, M.get_unit_inertia()))

    def mass_matrix(self, q):
        self.plant.SetPositions(self.ctx, q)
        return self.plant.CalcMassMatrix(self.ctx)

    def gravity(self, q):
        self.plant.SetPositions(self.ctx, q)
        return self.plant.CalcGravityGeneralizedForces(self.ctx)

    def f(self, x, u):
        q, v = x[:2], x[2:]
        self.plant.SetPositions(self.ctx, q)
        self.plant.SetVelocities(self.ctx, v)
        M = self.plant.CalcMassMatrix(self.ctx)
        Cv = self.plant.CalcBiasTerm(self.ctx)
        g = self.plant.CalcGravityGeneralizedForces(self.ctx)
        tau = np.array([0.0, u]) + g - Cv
        p = self.pert
        tau -= p.friction * v
        if p.coulomb:
            tau[1] -= p.coulomb * np.tanh(v[1] / 0.05)
        return np.concatenate([v, np.linalg.solve(M, tau)])

    def energy(self, x):
        self.plant.SetPositions(self.ctx, x[:2])
        self.plant.SetVelocities(self.ctx, x[2:])
        return self.plant.CalcKineticEnergy(self.ctx) + self.plant.CalcPotentialEnergy(self.ctx)


def hanging_equilibrium(robot: Robot = None):
    """Rest position with zero motor torque. Because the centres of mass are offset from the link axes,
    it is not q = 0 but a few degrees away."""
    robot = robot or Robot()
    return fsolve(robot.gravity, [0.0, 0.0])


# ---------------------------------------------------------------- planar kinematics of the hook
def rot2(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def elbow(q):
    return rot2(q[0]) @ A_LINK


def hook_center(q):
    """(y, z) of the frame hook_2, the centre of the semicircular hook of link 2."""
    return rot2(q[0]) @ A_LINK + rot2(q[0] + q[1]) @ A_LINK


def hook_jacobian(q):
    def d(a):
        return np.array([[-np.sin(a), -np.cos(a)], [np.cos(a), -np.sin(a)]])
    J2 = d(q[0] + q[1]) @ A_LINK
    return np.column_stack([d(q[0]) @ A_LINK + J2, J2])


def link2_axes(q):
    """Unit vectors along link 2 (outwards, towards the hook) and normal to it, in (y, z)."""
    a = q[0] + q[1]
    return np.array([np.sin(a), -np.cos(a)]), np.array([np.cos(a), np.sin(a)])


def hook_outline(n=30):
    """Points on the hook of link 2 in the planar link-2 frame at q = 0 (relative to the hook centre),
    taken from the hook mesh: farthest-point sample of its projection on the y-z plane."""
    from .geometry import load_obj
    V, _ = load_obj(os.path.join(MESH_DIR, "hook_2.obj"))
    plant = load_plant()
    ctx = plant.CreateDefaultContext()
    X = plant.GetFrameByName("hook_2").CalcPoseInWorld(ctx)
    W = (X.rotation().matrix() @ V.T).T + X.translation()
    P = W[:, 1:] - hook_center(np.zeros(2))
    P = np.unique(np.round(P, 4), axis=0)
    idx = [int(np.argmax(np.linalg.norm(P, axis=1)))]
    d = np.linalg.norm(P - P[idx[0]], axis=1)
    while len(idx) < n:
        i = int(np.argmax(d))
        idx.append(i)
        d = np.minimum(d, np.linalg.norm(P - P[i], axis=1))
    return P[idx]


def hook_points(q, outline):
    """World (y, z) of the hook outline at configuration q (the hook turns with link 2)."""
    return hook_center(q) + outline @ rot2(q[0] + q[1]).T
