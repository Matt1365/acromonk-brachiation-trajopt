"""Build the technical report of this repository as a Word document (needs node with the docx package).
Usage: python report/build_report.py"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from doc import Doc  # noqa: E402

FINAL = "TVLQR + delay compensation"
SERIES = [("R1", "pendulum-swingup-dp", "Global and local optimal control of a torque-limited pendulum"),
          ("R2", "acromonk-brachiation-trajopt", "Brachiation of the AcroMonk robot by trajectory optimisation"),
          ("R3", "quadrotor-nmpc-acados", "Nonlinear model predictive control of a planar quadrotor")]

REFS = {
    "javadi": "Javadi, M., Harnack, D., Stocco, P., Kumar, S., Vyas, S., Pizzutilo, D., & Kirchner, F. (2023). AcroMonk: A minimalist underactuated brachiating robot. IEEE Robotics and Automation Letters.",
    "saito": "Saito, F., Fukuda, T., & Arai, F. (1994). Swing and locomotion control for a two-link brachiation robot. IEEE Control Systems Magazine, 14(1), 5–12.",
    "nakanishi": "Nakanishi, J., Fukuda, T., & Koditschek, D. E. (2000). A brachiating robot controller. IEEE Transactions on Robotics and Automation, 16(2), 109–123.",
    "spong": "Spong, M. W. (1995). The swing up control problem for the Acrobot. IEEE Control Systems Magazine, 15(1), 49–55.",
    "hargraves": "Hargraves, C. R., & Paris, S. W. (1987). Direct trajectory optimization using nonlinear programming and collocation. Journal of Guidance, Control, and Dynamics, 10(4), 338–342.",
    "betts": "Betts, J. T. (2010). Practical Methods for Optimal Control and Estimation Using Nonlinear Programming (2nd ed.). SIAM, Philadelphia.",
    "kelly": "Kelly, M. (2017). An introduction to trajectory optimization: How to do your own direct collocation. SIAM Review, 59(4), 849–904.",
    "snopt": "Gill, P. E., Murray, W., & Saunders, M. A. (2005). SNOPT: An SQP algorithm for large-scale constrained optimization. SIAM Review, 47(1), 99–131.",
    "tedrake": "Tedrake, R. (2023). Underactuated Robotics: Algorithms for Walking, Running, Swimming, Flying, and Manipulation. Course notes, MIT, underactuated.csail.mit.edu.",
    "lqrtrees": "Tedrake, R., Manchester, I. R., Tobenkin, M., & Roberts, J. W. (2010). LQR-trees: Feedback motion planning via sums-of-squares verification. The International Journal of Robotics Research, 29(8), 1038–1052.",
    "drake": "Tedrake, R., and the Drake Development Team (2019). Drake: Model-based design and verification for robotics. drake.mit.edu.",
    "smith": "Smith, O. J. M. (1957). Closer control of loops with dead time. Chemical Engineering Progress, 53(5), 217–219.",
    "R1": "Asqarian, M. (2026). Global and local optimal control of a torque-limited pendulum. Report R1, github.com/Matt1365/pendulum-swingup-dp.",
    "R3": "Asqarian, M. (2026). Nonlinear model predictive control of a planar quadrotor. Report R3, github.com/Matt1365/quadrotor-nmpc-acados.",
}


def build(d, s):
    m, pl, nom, mc = s["model"], s["plan"], s["nominal"], s["monte_carlo"]
    tr, to, env = s["transcription"], s["trade_off"], s["envelope"]
    d.chapter("1 Introduction")
    d.p("Brachiation — swinging hand over hand along a row of supports, as gibbons do — is a demanding task "
        "for a robot: the body hangs from a passive joint, the motion is driven by one motor between the links, "
        "and the swing must end with the free gripper in a few millimetres of a rod at the right moment. "
        "Early brachiation robots used heuristic or target-dynamics controllers {R:saito, nakanishi}; the "
        "two-link robot is the acrobot of underactuated control {R:spong}. AcroMonk {R:javadi} is an open-source "
        "brachiating robot with a single motor and passive hooks, whose model is used here.")
    d.p("This report plans the swing by direct collocation {R:hargraves, betts, kelly} with a no-contact "
        "constraint built from the hook mesh, stabilises it with time-varying LQR (TVLQR) {R:tedrake, lqrtrees}, "
        "adds a model-based compensation of the control delay {R:smith}, and verifies the controllers against "
        "written requirements on a continuous simulation with model, friction, sensor and timing errors.")
    d.note("Place in the series. Report R1 {R:R1} solved a one-degree-of-freedom swing-up globally by dynamic "
           "programming and showed that a nominal trajectory needs feedback and estimation to survive model "
           "errors. The four-dimensional state of AcroMonk makes a grid impractical, so this report computes one "
           "optimal trajectory and builds the feedback around it — the DDP-plus-TVLQR architecture of R1, now "
           "with constraints on the geometry. R3 {R:R3} replaces the fixed plan by re-planning online.")
    d.table([["Report", "Repository", "Topic"]] + [[c + (" (this report)" if c == "R2" else ""), r, t]
                                                    for c, r, t in SERIES],
            "The report series.", "series", widths=[1700, 3000, 4370])

    d.chapter("2 System and requirements")
    d.p("The robot has two links joined by an elbow motor. Hook 1 hangs on the current rod, where the joint q1 is "
        "passive; the motor drives the elbow angle q2 and is limited to 2.5 N m. The next rod is 0.34 m away "
        "at the same height. With x = (q, q̇) the dynamics are")
    d.eq("M(q) q̈ + C(q, q̇) q̇ + g(q) = B τ + τ_f,   B = (0, 1)ᵀ,   |τ| ≤ 2.5 N m,   |q̇ᵢ| ≤ 20 rad/s,", "eom")
    d.p(f"where τ_f is joint friction, zero in the design model. Mass matrix and gravity come from Drake "
        f"{{R:drake}} using the URDF and meshes of the robot. Because the centres of mass are not on the link "
        f"axes, the robot does not hang straight down: at q = 0 gravity exerts {m['gravity_torque_at_q0_Nm'][0]:.2f} N m "
        f"on the hook joint, and the true rest state is q = ({m['hanging_equilibrium_deg'][0]:.1f}°, "
        f"{m['hanging_equilibrium_deg'][1]:.1f}°). It is the initial state of every swing.")
    d.table([["ID", "Requirement", "Verification"],
             ["REQ-01", "dynamics of the planner equal an independent derivation from the URDF (< 10⁻⁸)", "comparison"],
             ["REQ-02", "|τ| ≤ 2.5 N m in the plan and in closed loop", "plan, Monte Carlo"],
             ["REQ-03", "|q̇| ≤ 20 rad/s", "plan, simulation"],
             ["REQ-04", "the hook never touches the next rod before the grasp", "plan, simulation, Monte Carlo"],
             ["REQ-05", "at the end the rod lies within 15 mm of its target place in the hook", "simulation"],
             ["REQ-06", "≥ 90 % success with mass ±10 %, COM ±5 mm, friction, noise, delay ≤ 10 ms", "Monte Carlo, 150 trials"],
             ["REQ-07", "plan computed in < 120 s", "timing"]],
            "Requirements and their verification.", "req", widths=[1100, 5600, 2370])

    d.chapter("3 Methods")
    d.h2("3.1 Model and its verification")
    d.p(f"The planner uses the Drake MultibodyPlant of the URDF. As an independent check, acromonk/lagrange.py "
        f"parses the same URDF, builds the body poses and the centre-of-mass Jacobians without Drake and forms "
        f"M(q) and g(q) by the Lagrange equations. Over random configurations the two agree to "
        f"{m['mass_matrix_max_diff']:.1e} (mass matrix) and {m['gravity_max_diff']:.1e} (gravity); without "
        f"torque and friction, RK4 at 1 kHz conserves the energy to {m['energy_drift_5s_J']:.0e} J over 5 s. "
        f"Model errors for the robustness study scale all moving masses and inertias and shift the centres of "
        f"mass; viscous and Coulomb (tanh-smoothed) friction act on both joints.")
    d.h2("3.2 Grasp condition")
    d.p("The swing does not end in contact but in a pre-grasp state found by inverse kinematics: the rod lies "
        "at the mouth of hook 2, 4 cm behind the hook centre along link 2 and 1 cm to the side, and the hook "
        "moves at 0.3 m/s back along link 2 so that the rod slides into it. This fixes the final state x_f "
        f"= ({', '.join(f'{v:.2f}' for v in s['pregrasp_state'])}). The swing is counted as a capture when "
        "the rod is within 15 mm of this target place at the planned final time and the hook did not touch the "
        "rod before.")
    d.h2("3.3 Trajectory optimisation")
    d.p("Direct collocation with Hermite–Simpson defects (Drake DirectCollocation) transcribes the problem with "
        "N = 30 knots and equal, free time steps between 0.01 and 0.5 s:")
    d.eq("min ∫₀ᵀ (10 τ² + 0.1 |q̇|²) dt + T   s.t. dynamics, x(0) = x_eq, x(T) = x_f, τ(0) = 0, limits, clearance.",
         "nlp")
    d.p("The clearance constraint uses 30 points sampled from the hook mesh by farthest-point sampling and "
        "projected onto the plane of motion; at every knot each point must stay 5 mm plus the rod radius away from "
        "the rod axis. Against the mesh, the sampled outline is exact to 0.07 mm. The problem is solved by SNOPT "
        "{R:snopt} from four initial guesses — a back-swing followed by a swing through to the rod, with durations "
        "of 3 to 6 s — and the feasible solution of lowest cost is kept.")
    d.h2("3.4 Feedback and delay compensation")
    d.p("TVLQR is the finite-horizon LQR of the dynamics linearised along the plan, computed by Drake with "
        "Q = diag(10, 10, 1, 1), R = 1 and Q_f = 10 Q. The torque is u = u₀(t) − K(t)(x − x₀(t)), saturated at "
        "2.5 N m. A measurement that arrives with a delay describes the state of the past. Because every "
        "measurement carries a time stamp, its age is known; the compensated controller integrates the nominal "
        "model from that time to the present with the torques it has already sent (RK4, 2.5 ms steps) and "
        "applies the TVLQR law to the predicted state — the Smith-predictor idea {R:smith} for a nonlinear plant. "
        "With the delay removed, stiffer gains Q = diag(50, 50, 2, 2) can be used.")
    d.h2("3.5 Verification on a continuous plant")
    d.p("The closed loop is simulated with RK4 at 1 kHz; the controller runs at 200 Hz with zero-order hold, "
        "measurement noise (0.002 rad, 0.02 rad/s), torque noise (0.02 N m) and a delay. Clearance is checked "
        "every 5 ms against the same 30 hook points. The design model is never the plant: the plan is "
        "interpolated between knots, and the plant differs in mass, centre of mass and friction.")

    d.chapter("4 Results")
    d.h2("4.1 The optimal swing")
    d.p(f"The best of the four starts reaches the pre-grasp state after T = {pl['T']:.2f} s "
        f"(cost {pl['cost']:.2f}; {pl['solve_time_s']:.0f} s for the four solves). The robot pumps energy in "
        f"three back-and-forth swings of growing amplitude and then swings link 2 up and over the next rod "
        f"({{F:plan}}). The peak torque is {pl['max_tau']:.2f} N m — a third of the limit, since the cost weighs "
        f"torque strongly and the swing has time — and the peak joint speed {pl['max_qd']:.1f} rad/s. In the "
        f"last phase the hook comes down over the rod with {pl['min_clearance_knots_mm']:.1f} mm clearance "
        f"({{F:path}}, {{F:zoom}}).")
    d.fig("results/figures/plan_states_torque.png",
          "Optimal swing: joint angles, speeds and elbow torque; dots are the collocation knots; red lines are the limits.",
          "plan")
    d.fig("results/figures/plan_hook_path.png",
          "Hook path in the plane of motion and the hook pose (outline of the mesh) during the approach.", "path",
          width=470)
    d.fig("results/figures/plan_grasp_zoom.png",
          "The end of the swing: the hook comes down over the rod and stops with the rod at its mouth, moving "
          "into it. Dashed circle: rod plus the required 5 mm clearance; dots: the 30 collision points.", "zoom",
          width=380)
    d.h2("4.2 Open loop and feedback")
    d.p(f"Played open loop on the continuous robot, the planned torque misses the target by "
        f"{nom['open loop']['capture_error_mm']:.0f} mm even without any model error ({{F:olcl}}). The cause is "
        f"the transcription: 30 knots represent the dynamics only between knots, and the swing is sensitive — a "
        f"small error in the energy pumped over three swings changes the final arc. TVLQR captures the rod at "
        f"{nom['TVLQR']['capture_error_mm']:.1f} mm and the delay-compensated controller at "
        f"{nom[FINAL]['capture_error_mm']:.1f} mm, with {nom[FINAL]['min_clearance_mm']:.1f} mm clearance before "
        f"the grasp and a peak torque of {nom[FINAL]['max_tau']:.2f} N m.")
    d.fig("results/figures/open_loop_vs_tvlqr.png",
          "Nominal swing on the continuous robot: planned, open loop and with feedback.", "olcl")
    d.fig("media/open_loop_vs_tvlqr.gif",
          "Simulated swings rendered with the robot meshes: open loop (left) and with feedback (right). "
          "Every frame is a simulated state; the data are in media/*.csv.", "olcl_anim", width=600)
    d.h2("4.3 Transcription and the time–effort trade-off")
    rows = [["Knots N", "T [s]", "Solve time [s]", "Open loop [mm]", "TVLQR [mm]"]]
    for r in tr:
        if r["success"]:
            rows.append([r["N"], f"{r['T']:.2f}", f"{r['solve_time_s']:.0f}", f"{r['open_loop_error_mm']:.1f}",
                         f"{r['tvlqr_error_mm']:.1f}" + ("" if r["tvlqr_success"] else " (miss)")])
    d.table(rows, "Effect of the number of knots: the plan played on the continuous robot.", "trans",
            widths=[1500, 1500, 2000, 2000, 2070])
    d.p("Doubling the knots reduces the open-loop error from hundreds of millimetres to one to three "
        "({T:trans}, {F:trans}), at two to six times the solve time, which also varies strongly with the "
        "problem. With 20 knots the plan is so coarse that even TVLQR misses. N = 30 is kept as the design: it "
        "meets the time requirement with margin, and feedback is needed anyway once the model is uncertain "
        "(Section 4.4). Changing the weight on the duration traces the time–effort trade-off ({F:trade}): from "
        f"{to[0]['T']:.1f} s at w_T = {to[0]['w_T']:g} to {to[-1]['T']:.1f} s at w_T = {to[-1]['w_T']:g}, where "
        f"the peak torque rises to {to[-1]['max_tau']:.2f} N m. The slow plan is the hardest to track: it "
        "pumps energy over more swings, and TVLQR misses with it.")
    d.fig("results/figures/transcription_study.png", "Rod-to-target distance at T against the number of knots.",
          "trans", width=470)
    d.fig("results/figures/trade_off.png", "Duration against control effort for duration weights 0.1 to 30.",
          "trade", width=470)
    d.h2("4.4 Robustness")
    d.p(f"In 150 Monte Carlo trials ({{F:mc}}) with mass and inertia ±10 %, centre of mass ±5 mm, friction, "
        f"noise, delays of 0, 5 or 10 ms and a perturbed initial state, open-loop playback captures the rod in "
        f"{100 * mc['open loop']['success']:.0f} % of the trials and hits it in some. TVLQR reaches "
        f"{100 * mc['TVLQR']['success']:.0f} % — the failures are near misses between 15 and 23 mm, 24 of the 30 with "
        f"10 ms delay. The delay-compensated controller captures the rod in "
        f"{100 * mc[FINAL]['success']:.0f} % of the trials, with median and 95th-percentile errors of "
        f"{mc[FINAL]['capture_error_mm_median']:.1f} and {mc[FINAL]['capture_error_mm_p95']:.1f} mm and at least "
        f"{mc[FINAL]['min_clearance_mm_min']:.1f} mm clearance. The torque saturates in some trials at the "
        f"limit of 2.5 N m, which the controller respects.")
    d.fig("results/figures/monte_carlo.png",
          "Monte Carlo study. Left: where the rod ends up relative to hook 2 (grey: hook outline; green: capture "
          "region). Right: capture error against the mass error.", "mc")
    dm = env["TVLQR"]["delay"]
    first_fail = next((dd for dd, e, ok in dm if not ok), None)
    d.p(f"One error at a time ({{F:env}}): both controllers capture the rod with mass errors from −40 % to "
        f"+40 %. Plain TVLQR fails from {1000 * first_fail:.0f} ms of delay; with compensation the error stays "
        f"at {env[FINAL]['delay'][-1][1]:.1f} mm up to 50 ms. This last result holds for a perfect model and a "
        f"known delay; the Monte Carlo study combines the delay with model and sensor errors.")
    d.fig("results/figures/robustness_envelopes.png", "Capture error against the mass error and the delay alone.",
          "env")
    d.fig("media/brachiation_tvlqr.gif",
          "Delay-compensated swing: robot meshes posed from the simulated state, planned pose (transparent), "
          "hook path, and the states and torque.", "hero", width=600)

    d.chapter("5 Verification summary")
    rows = [["ID", "Case", "Result", "Status"]]
    for r in s["requirements"]:
        for k, (ok, val) in r["results"].items():
            rows.append([r["id"], k, val, "pass" if ok else "fail"])
    d.table(rows, "Requirement verification generated by the code (REQUIREMENTS.md).", "verif",
            widths=[1100, 4300, 2400, 1270])
    d.p("The delay-compensated TVLQR meets every requirement. Open-loop playback fails the grasp and the "
        "robustness requirement; plain TVLQR meets the nominal requirements but not the robustness requirement.")

    d.chapter("6 Discussion and conclusions")
    d.bullets([
        "A collocation plan is an approximation between knots; on this sensitive swing the approximation alone "
        "moves the hook by 0.3 m. Feedback along the plan is required, not optional.",
        "The hook geometry enters the optimisation directly as 30 points of the mesh; the plan keeps 10.8 mm "
        "clear of the rod, and the closed loop at least 5.6 mm in every Monte Carlo trial.",
        "Delay, not model error, limits plain TVLQR: it accepts ±40 % mass error but fails from 15 ms of "
        "delay. Predicting the state over the measured age of the measurement removes this limit and lets the "
        "gains be four times stiffer, raising the robust success from 80 % to 100 %.",
        "As in R1, a trajectory that is optimal for the nominal model becomes a robust controller only with the "
        "feedback, estimation and timing around it. R3 takes the next step and re-plans online.",
        "Limits: planar rigid-body model; the grasp itself (impact and hook dynamics) is not simulated; the "
        "delay compensation assumes time-stamped measurements; one swing between two rods at equal height. "
        "Continuous brachiation over many rods and rods at different distances are natural extensions.",
    ])


def main():
    s = json.load(open(os.path.join(ROOT, "results", "data", "summary.json")))
    d = Doc(REFS)
    build(d, s)
    refs = d.resolve()
    d.chapter("References")
    d.blocks.append({"type": "refs", "items": refs})
    mc, nom = s["monte_carlo"], s["nominal"]
    content = {
        "series_label": "Report R2 of 3",
        "series_name": "Optimal control of underactuated robots",
        "title": "Brachiation of the AcroMonk robot by trajectory optimisation",
        "subtitle": "Direct collocation with mesh-based clearance, time-varying LQR, delay compensation and "
                    "verification against requirements",
        "author": "Mahdi Asqarian", "location": "Bremen, Germany", "date": "December 2026",
        "repo": "github.com/Matt1365/acromonk-brachiation-trajopt",
        "running_head": "R2 · AcroMonk brachiation",
        "abstract": [
            "A two-link brachiating robot with one elbow motor must swing from one rod to the next and arrive "
            "with its passive hook at the rod. The swing is planned by direct collocation with torque and speed "
            "limits and a no-contact constraint built from the hook mesh, and is verified on a continuous "
            "simulation of the robot with model, friction, sensor and timing errors.",
            f"The optimal swing pumps energy over three swings and reaches the rod after {s['plan']['T']:.2f} s "
            f"with a peak torque of {s['plan']['max_tau']:.2f} N m. Played open loop it misses the rod by "
            f"{nom['open loop']['capture_error_mm']:.0f} mm because of the transcription error alone. Time-varying "
            f"LQR captures it within {nom['TVLQR']['capture_error_mm']:.1f} mm, but reaches only "
            f"{100 * mc['TVLQR']['success']:.0f} % success in a Monte Carlo study with ±10 % mass, ±5 mm centre of "
            f"mass, friction, noise and up to 10 ms delay. Compensating the delay by predicting the state over the "
            f"age of each measurement allows stiffer gains and raises the success to "
            f"{100 * mc[FINAL]['success']:.0f} %, with at least {mc[FINAL]['min_clearance_mm_min']:.1f} mm "
            f"clearance before the grasp in every trial.",
        ],
        "keywords": "brachiation; underactuated robot; AcroMonk; direct collocation; trajectory optimisation; "
                    "TVLQR; delay compensation; requirements verification; Monte Carlo",
        "blocks": d.blocks,
    }
    js = os.path.join(HERE, "report.json")
    json.dump(content, open(js, "w"), ensure_ascii=False)
    out = os.path.join(HERE, "acromonk_brachiation_report.docx")
    subprocess.run(["node", os.path.join(HERE, "render.js"), js, out], check=True)
    os.remove(js)


if __name__ == "__main__":
    main()
