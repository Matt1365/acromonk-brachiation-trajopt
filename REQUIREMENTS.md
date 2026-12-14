# Requirements and verification

Written by `scripts/run_all.py` from `results/data/summary.json`. Closed-loop results are simulations of the continuous robot (RK4 at 1 kHz, controller at 200 Hz), not of the collocation model.

| ID | Requirement | Case | Result | Status |
|---|---|---|---|---|
| REQ-01 | Dynamics of the planner equal an independent derivation from the URDF (< 1e-8) | Drake plant | M 5.2e-11, g 8.2e-10 | ✅ pass |
| REQ-02 | Motor torque |τ| ≤ 2.5 N m (plan and closed loop, also in the Monte Carlo study) | plan | 0.76 N m | ✅ pass |
| REQ-02 | Motor torque |τ| ≤ 2.5 N m (plan and closed loop, also in the Monte Carlo study) | commanded, all closed-loop Monte Carlo runs | 2.50 N m (saturated) | ✅ pass |
| REQ-03 | Joint speeds |q̇| ≤ 20 rad/s | plan | 14.1 rad/s | ✅ pass |
| REQ-03 | Joint speeds |q̇| ≤ 20 rad/s | TVLQR + delay compensation, nominal | 15.9 rad/s | ✅ pass |
| REQ-04 | No contact between the hook and the next rod before the grasp (clearance > 0) | plan (knots, 5 mm required) | 10.8 mm | ✅ pass |
| REQ-04 | No contact between the hook and the next rod before the grasp (clearance > 0) | TVLQR + delay compensation, nominal (every 5 ms) | 9.7 mm | ✅ pass |
| REQ-04 | No contact between the hook and the next rod before the grasp (clearance > 0) | TVLQR + delay compensation, worst Monte Carlo run | 5.6 mm | ✅ pass |
| REQ-05 | Grasp: at the end the rod lies within 15 mm of its target place in the hook | open loop | 318.4 mm | ❌ fail |
| REQ-05 | Grasp: at the end the rod lies within 15 mm of its target place in the hook | TVLQR | 2.9 mm | ✅ pass |
| REQ-05 | Grasp: at the end the rod lies within 15 mm of its target place in the hook | TVLQR + delay compensation | 2.6 mm | ✅ pass |
| REQ-06 | Robust grasp: ≥ 90 % success with mass ±10 %, COM ±5 mm, friction, noise, delay ≤ 10 ms | open loop | 1 % | ❌ fail |
| REQ-06 | Robust grasp: ≥ 90 % success with mass ±10 %, COM ±5 mm, friction, noise, delay ≤ 10 ms | TVLQR | 80 % | ❌ fail |
| REQ-06 | Robust grasp: ≥ 90 % success with mass ±10 %, COM ±5 mm, friction, noise, delay ≤ 10 ms | TVLQR + delay compensation | 100 % | ✅ pass |
| REQ-07 | Plan computed in < 120 s (multistart, SNOPT) | nominal plan | 63 s | ✅ pass |
