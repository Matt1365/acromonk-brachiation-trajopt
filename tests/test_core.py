import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from acromonk import lagrange                                                    # noqa: E402
from acromonk.geometry import Kinematics                                         # noqa: E402
from acromonk.model import (R_ROD, ROD2, TAU_MAX, Perturbation, Robot, hanging_equilibrium,  # noqa: E402
                            hook_outline, hook_points)
from acromonk.trajopt import GRASP_OFFSET, Settings, pregrasp_state, solve       # noqa: E402
from acromonk.simulate import DelayCompensated, Noise, OpenLoop, TVLQR, rod_in_hook, simulate  # noqa: E402

RNG = np.random.default_rng(3)


def test_dynamics_match_independent_lagrangian():
    r = Robot()
    for _ in range(20):
        q = RNG.uniform(-3, 3, 2)
        assert np.allclose(r.mass_matrix(q), lagrange.mass_matrix(q), atol=1e-8)
        assert np.allclose(r.gravity(q), lagrange.gravity(q), atol=1e-8)


def test_mass_matrix_symmetric_positive_definite():
    r = Robot()
    for _ in range(20):
        M = r.mass_matrix(RNG.uniform(-3, 3, 2))
        assert np.allclose(M, M.T)
        assert np.all(np.linalg.eigvalsh(M) > 0)


def test_hanging_equilibrium_is_at_rest():
    q = hanging_equilibrium()
    xd = Robot().f(np.concatenate([q, [0, 0]]), 0.0)
    assert np.abs(xd).max() < 1e-8


def test_energy_conserved_without_torque_or_friction():
    r = Robot()
    x = np.array([0.6, -0.4, 0.0, 0.0])
    e0 = r.energy(x)
    h = 1e-3
    for _ in range(1000):
        k1 = r.f(x, 0); k2 = r.f(x + h / 2 * k1, 0); k3 = r.f(x + h / 2 * k2, 0); k4 = r.f(x + h * k3, 0)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    assert abs(r.energy(x) - e0) < 1e-6


def test_hook_center_matches_mesh_kinematics():
    kin = Kinematics()
    for _ in range(5):
        q = RNG.uniform(-2, 2, 2)
        outline = hook_outline()
        pts = hook_points(q, outline)
        V = kin.world_vertices("hook_2", q)
        V = V[0] if isinstance(V, tuple) else V
        d = np.linalg.norm(V[:, 1:][:, None, :] - pts[None], axis=2).min(axis=0)
        assert d.max() < 1e-3      # every outline point lies on the posed mesh


def test_pregrasp_state_places_rod_in_hook():
    xf = pregrasp_state()
    assert np.allclose(rod_in_hook(xf[:2]), -np.array(GRASP_OFFSET), atol=1e-6)
    clear = np.linalg.norm(hook_points(xf[:2], hook_outline()) - ROD2, axis=1).min() - R_ROD
    assert clear > 0


def test_perturbation_changes_dynamics():
    q = np.array([0.3, 0.2])
    assert not np.allclose(Robot().mass_matrix(q), Robot(Perturbation(mass=0.1)).mass_matrix(q))


@pytest.fixture(scope="module")
def plan():
    x0 = np.concatenate([hanging_equilibrium(), [0, 0]])
    return solve(Settings(guesses=((3, 1.5),)), x0, pregrasp_state())


@pytest.mark.slow
def test_plan_respects_limits(plan):
    assert plan is not None
    assert np.abs(plan.U).max() <= TAU_MAX + 1e-6
    assert abs(plan.U[0]) < 1e-6


@pytest.mark.slow
def test_feedback_captures_open_loop_misses(plan):
    assert not simulate(plan, OpenLoop(plan)).success
    assert simulate(plan, TVLQR(plan)).success


@pytest.mark.slow
def test_delay_compensation_helps(plan):
    Q = np.diag([50.0, 50.0, 2.0, 2.0])
    r0 = simulate(plan, TVLQR(plan, Q=Q), noise=Noise(delay=0.01))
    r1 = simulate(plan, DelayCompensated(TVLQR(plan, Q=Q)), noise=Noise(delay=0.01))
    assert r1.capture_error < r0.capture_error
    assert r1.success
