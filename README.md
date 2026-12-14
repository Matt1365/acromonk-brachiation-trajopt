# AcroMonk brachiation by trajectory optimisation

[![tests](https://github.com/Matt1365/acromonk-brachiation-trajopt/actions/workflows/tests.yml/badge.svg)](https://github.com/Matt1365/acromonk-brachiation-trajopt/actions/workflows/tests.yml)

A two-link brachiating robot with a single elbow motor swings from one rod of a ladder to the next and
catches it with a passive hook. This repository plans that swing by direct collocation, stabilises it with
time-varying LQR, compensates the control delay, and verifies the result against written requirements on a
continuous simulation with model, friction, sensor and timing errors.

<p align="center"><img src="media/brachiation_tvlqr.gif" width="900"></p>

*Simulated swing from rest to the next rod (TVLQR with delay compensation). Left: the robot meshes posed from
the simulated state, the transparent robot is the planned pose, the orange line is the hook path; the frame
nearest to the viewer is cut away so that the rods stay visible. Right: simulated (solid) vs planned (dashed)
joint angles and torque, and the hook path.*

## Results

| | Open loop (planned torque) | TVLQR | **TVLQR + delay compensation** |
|---|---|---|---|
| Rod-to-target distance, nominal | 318 mm | 2.9 mm | **2.6 mm** |
| Monte Carlo success (150 trials) | 1 % | 80 % | **100 %** |
| Capture error, median / 95th percentile | 393 / 503 mm | 10.7 / 18.2 mm | **6.0 / 11.6 mm** |
| Smallest hook–rod clearance before the grasp | −11.6 mm (collision) | 4.8 mm | **5.6 mm** |

Monte Carlo: mass and inertia ±10 %, centre-of-mass shift ±5 mm, viscous friction 0–0.01 N m s,
Coulomb friction 0–0.03 N m, torque noise 0.02 N m, sensor noise, control delay 0, 5 or 10 ms and a
perturbed initial state. The full requirement list is in [REQUIREMENTS.md](REQUIREMENTS.md) and is written by
the code.

- **Plan:** swing duration 3.71 s, peak torque 0.76 N m of 2.5 N m, peak joint speed 14.1 rad/s,
  10.8 mm clearance between the hook and the next rod; computed in 52 s (4-start SNOPT).
- **Model check:** the Drake model used by the optimiser agrees with an independent Lagrangian derivation
  from the URDF to 5·10⁻¹¹ (mass matrix) and 8·10⁻¹⁰ (gravity). The robot does not hang straight down:
  the centres of mass are offset, so its rest state is q = (4.4°, −4.8°), which is used as the start.
- **Transcription:** played open loop on the continuous robot, the 30-knot plan misses the rod by 318 mm;
  40 knots or more bring this to 1–3 mm. TVLQR absorbs the error at 30 knots and fails only at 20.
- **Delay:** plain TVLQR tolerates about 10 ms of delay; predicting the state over the measured age of the
  measurement with the model removes the effect of the delay, which allows four times stiffer tracking gains.

| Open loop vs feedback | Approach to the next rod (slow motion) |
|---|---|
| <img src="media/open_loop_vs_tvlqr.gif" width="440"> | <img src="media/grasp_slow_motion.gif" width="380"> |

| | |
|---|---|
| ![plan](results/figures/plan_states_torque.png) | ![hook path](results/figures/plan_hook_path.png) |
| ![monte carlo](results/figures/monte_carlo.png) | ![envelopes](results/figures/robustness_envelopes.png) |
| ![transcription](results/figures/transcription_study.png) | ![trade-off](results/figures/trade_off.png) |

## Method

1. **Model.** Drake `MultibodyPlant` from the AcroMonk URDF (passive hook joint q1, elbow motor q2), checked
   against `acromonk/lagrange.py`, an independent derivation from the same URDF without Drake.
2. **Grasp.** The end state is found by inverse kinematics: the rod lies at the mouth of the hook,
   4 cm behind the hook centre along link 2, and the hook moves at 0.3 m/s so that the rod slides in.
3. **Trajectory optimisation.** Direct collocation (Hermite–Simpson, 30 knots, free duration) with
   torque and speed limits, zero initial torque and a no-contact constraint: 30 points sampled from the hook
   mesh must stay 5 mm clear of the next rod at every knot. Cost: ∫(10 τ² + 0.1 |q̇|²) dt + T.
   Four initial guesses (back-swing, then through to the rod) are solved and the best is kept.
4. **Stabilisation.** Finite-horizon TVLQR along the plan (Drake). The delay-compensated controller
   integrates the model from the time stamp of the measurement to the present with the torques already sent.
5. **Verification.** The continuous dynamics are integrated with RK4 at 1 kHz; the controller runs at
   200 Hz with zero-order hold, torque saturation, noise and delay. Success: the rod is within 15 mm of its
   target place in the hook at the end and the hook never touched it before.

## Repository

```
acromonk/          model.py (dynamics, kinematics, perturbations), lagrange.py (independent check),
                   trajopt.py (collocation), simulate.py (controllers, simulation), geometry.py, viz.py
model/             acromonk.urdf and meshes (see model/LICENSE-DFKI.txt)
scripts/           run_all.py (every result), make_media.py (animations)
results/figures/   figures;  results/data/  summary.json, plan.csv, monte_carlo.csv, closed-loop data
media/             animations (MP4 and GIF) with the simulated data behind them (CSV)
report/            technical report (Word) and the script that builds it
tests/             unit tests (pytest; -m "not slow" skips the optimisation)
```

```bash
pip install -r requirements.txt
python scripts/run_all.py            # about 60 min; --quick for a shorter run, --no-video without animations
pytest -q
```

## Report series

| Report | Repository | Topic |
|---|---|---|
| R1 | [pendulum-swingup-dp](https://github.com/Matt1365/pendulum-swingup-dp) | Global and local optimal control of a torque-limited pendulum |
| **R2** | acromonk-brachiation-trajopt (this repository) | Brachiation by trajectory optimisation |
| R3 | quadrotor-nmpc-acados | Nonlinear model predictive control of a planar quadrotor |

The technical report is [report/acromonk_brachiation_report.docx](report/acromonk_brachiation_report.docx).

## Acknowledgement

The robot description and meshes come from the open-source AcroMonk robot of the Underactuated Robotics
Lab, DFKI GmbH Robotics Innovation Center, Bremen
([dfki-ric-underactuated-lab/acromonk](https://github.com/dfki-ric-underactuated-lab/acromonk), BSD 3-Clause);
see `model/LICENSE-DFKI.txt`. M. Javadi et al., "AcroMonk: A minimalist underactuated brachiating robot",
IEEE Robotics and Automation Letters, 2023.

## License

Code: MIT, © 2026 Mahdi Asqarian. Robot model files: BSD 3-Clause, © DFKI GmbH.
