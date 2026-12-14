"""Independent check of the Drake dynamics: mass matrix and gravity torques computed directly from the
inertial parameters in the URDF (rigid-body kinematics written out by hand, derivatives by central
differences), without using Drake."""
import xml.etree.ElementTree as ET

import numpy as np

from .model import URDF

G = 9.81


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _rx(a):
    return _rpy(a, 0, 0)


def _parse():
    root = ET.parse(URDF).getroot()
    links, joints = {}, {}
    for l in root.findall("link"):
        i = l.find("inertial")
        if i is None:
            continue
        o = [float(v) for v in i.find("origin").get("xyz").split()]
        I = {k: float(v) for k, v in i.find("inertia").attrib.items()}
        Ic = np.array([[I["ixx"], I["ixy"], I["ixz"]], [I["ixy"], I["iyy"], I["iyz"]], [I["ixz"], I["iyz"], I["izz"]]])
        links[l.get("name")] = (float(i.find("mass").get("value")), np.array(o), Ic)
    for j in root.findall("joint"):
        o = j.find("origin")
        xyz = np.array([float(v) for v in o.get("xyz").split()])
        rpy = [float(v) for v in o.get("rpy").split()]
        joints[j.find("child").get("link")] = (j.get("type"), j.find("parent").get("link"), xyz, _rpy(*rpy))
    return links, joints


LINKS, JOINTS = _parse()
ORDER = ["hook_1", "link_2", "hook_2", "IMU"]
ACTIVE = {"hook_1": 0, "link_2": 1}


def body_poses(q):
    """World rotation and origin of each moving body."""
    out = {"Base": (np.eye(3), np.zeros(3))}
    for b in ORDER:
        typ, parent, xyz, R0 = JOINTS[b]
        Rp, pp = out[parent]
        R = Rp @ R0
        if b in ACTIVE:
            R = R @ _rx(q[ACTIVE[b]])
        out[b] = (R, pp + Rp @ xyz)
    return out


def com_positions(q):
    P = body_poses(q)
    return {b: P[b][1] + P[b][0] @ LINKS[b][1] for b in ORDER}


def potential(q):
    return sum(LINKS[b][0] * G * p[2] for b, p in com_positions(q).items())


def mass_matrix(q, e=1e-6):
    q = np.asarray(q, float)
    M = np.zeros((2, 2))
    P = body_poses(q)
    for b in ORDER:
        m, _, Ic = LINKS[b]
        J = np.zeros((3, 2))
        for i in range(2):
            d = np.zeros(2)
            d[i] = e
            J[:, i] = (com_positions(q + d)[b] - com_positions(q - d)[b]) / (2 * e)
        # angular velocity about world x: joint 1 for hook_1, joints 1 + 2 for the rest
        Jw = np.zeros((3, 2))
        Jw[0, 0] = 1.0
        if b != "hook_1":
            Jw[0, 1] = 1.0
        R = P[b][0]
        Iw = R @ Ic @ R.T
        M += m * J.T @ J + Jw.T @ Iw @ Jw
    return M


def gravity(q, e=1e-6):
    """Generalised gravity force -dV/dq."""
    q = np.asarray(q, float)
    return -np.array([(potential(q + d) - potential(q - d)) / (2 * e) for d in np.eye(2) * e])
