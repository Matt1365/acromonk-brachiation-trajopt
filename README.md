# AcroMonk brachiation by trajectory optimisation

A two-link brachiating robot with a single elbow motor swings from one rod of a ladder to the next and
catches it with a passive hook. This repository plans that swing by direct collocation with torque and speed
limits and a no-contact constraint built from the hook mesh.

![plan](results/figures/plan_states_torque.png)

| Hook path and hook pose | End of the swing |
|---|---|
| ![hook path](results/figures/plan_hook_path.png) | ![grasp](results/figures/plan_grasp_zoom.png) |

## Results so far

- **Model check:** the Drake model used by the optimiser agrees with an independent Lagrangian derivation
  from the URDF to 5·10⁻¹¹ (mass matrix) and 8·10⁻¹⁰ (gravity). The robot does not hang straight down:
  the centres of mass are offset, so its rest state is q = (4.4°, −4.8°), which is used as the start.
- **Plan:** swing duration 3.71 s, peak torque 0.76 N m of 2.5 N m, peak joint speed 14.1 rad/s,
  10.8 mm clearance between the hook and the next rod; computed in about 50 s (4-start SNOPT).

## Method

1. **Model.** Drake `MultibodyPlant` from the AcroMonk URDF (passive hook joint q1, elbow motor q2), checked
   against `acromonk/lagrange.py`, an independent derivation from the same URDF without Drake.
2. **Grasp.** The end state is found by inverse kinematics: the rod lies at the mouth of the hook,
   4 cm behind the hook centre along link 2, and the hook moves at 0.3 m/s so that the rod slides in.
3. **Trajectory optimisation.** Direct collocation (Hermite–Simpson, 30 knots, free duration) with
   torque and speed limits, zero initial torque and a no-contact constraint: 30 points sampled from the hook
   mesh must stay 5 mm clear of the next rod at every knot. Cost: ∫(10 τ² + 0.1 |q̇|²) dt + T.
   Four initial guesses (back-swing, then through to the rod) are solved and the best is kept.

```bash
pip install -r requirements.txt
python scripts/plan_swing.py
pytest -q
```

Next: closed-loop verification of the plan on a continuous simulation with model and sensor errors.

## Acknowledgement

The robot description and meshes come from the open-source AcroMonk robot of the Underactuated Robotics
Lab, DFKI GmbH Robotics Innovation Center, Bremen
([dfki-ric-underactuated-lab/acromonk](https://github.com/dfki-ric-underactuated-lab/acromonk), BSD 3-Clause);
see `model/LICENSE-DFKI.txt`.

## License

Code: MIT, © 2026 Mahdi Asqarian. Robot model files: BSD 3-Clause, © DFKI GmbH.
