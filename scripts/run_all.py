"""Reproduce every result: model verification, the brachiation plan, transcription and trade-off
studies, closed-loop verification, Monte Carlo robustness, figures, animations and REQUIREMENTS.md.
Usage: python scripts/run_all.py [--no-video] [--quick]"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from acromonk.model import (QD_MAX, R_ROD, ROD2, TAU_MAX, Perturbation, Robot, hanging_equilibrium,   # noqa: E402
                            hook_center, hook_outline, hook_points)
from acromonk.plots import hook_silhouette, plan_figures                                      # noqa: E402
from acromonk import lagrange                                                                         # noqa: E402
from acromonk.trajopt import Settings, pregrasp_state, solve, GRASP_OFFSET, V_CAPTURE                 # noqa: E402
from acromonk.simulate import (CAPTURE_TOL, DT_SIM, DelayCompensated, Noise, OpenLoop, TVLQR, simulate)                 # noqa: E402
import matplotlib                                                                                     # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                                       # noqa: E402

DATA = os.path.join(ROOT, "results", "data")
FIG = os.path.join(ROOT, "results", "figures")
MEDIA = os.path.join(ROOT, "media")
Q_FINAL = np.diag([50.0, 50.0, 2.0, 2.0])     # tighter tracking, usable once the delay is compensated
FINAL = "TVLQR + delay compensation"
COLORS = {"open loop": "#95a5a6", "TVLQR": "#e67e22", FINAL: "#1f4e89"}


def savefig(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=160, bbox_inches="tight")
    plt.close(fig)


def model_check(summary):
    rob = Robot()
    rng = np.random.default_rng(0)
    eM = eg = 0.0
    for _ in range(50):
        q = rng.uniform(-np.pi, np.pi, 2)
        eM = max(eM, np.abs(rob.mass_matrix(q) - lagrange.mass_matrix(q)).max())
        eg = max(eg, np.abs(rob.gravity(q) - lagrange.gravity(q)).max())
    q_eq = hanging_equilibrium(rob)
    # passive motion (motor off) from a released pose: energy must be conserved by the integrator
    x = np.array([0.6, -0.4, 0.0, 0.0])
    E0 = rob.energy(x)
    for _ in range(5000):
        h = DT_SIM
        k1 = rob.f(x, 0.0); k2 = rob.f(x + h / 2 * k1, 0.0); k3 = rob.f(x + h / 2 * k2, 0.0); k4 = rob.f(x + h * k3, 0.0)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    summary["model"] = {"mass_matrix_max_diff": eM, "gravity_max_diff": eg, "hanging_equilibrium_deg":
                        np.degrees(q_eq).tolist(), "gravity_torque_at_q0_Nm": rob.gravity(np.zeros(2)).tolist(),
                        "energy_drift_5s_J": float(abs(rob.energy(x) - E0))}
    return q_eq


def main(video=True, quick=False):
    for d in (DATA, FIG, MEDIA):
        os.makedirs(d, exist_ok=True)
    summary = {}
    outline = hook_outline()
    q_eq = model_check(summary)
    x0 = np.concatenate([q_eq, [0, 0]])
    xf = pregrasp_state()
    summary["pregrasp_state"] = xf.tolist()
    summary["grasp"] = {"rod_in_hook_m": [-GRASP_OFFSET[0], -GRASP_OFFSET[1]], "approach_speed_m_s": V_CAPTURE,
                        "capture_tolerance_m": CAPTURE_TOL}

    # ---------------------------------------------------------------- nominal plan
    plan = solve(Settings(), x0, xf)
    summary["plan"] = {"T": float(plan.t[-1]), "cost": plan.cost, "solve_time_s": plan.solve_time,
                       "attempts": plan.attempts, "max_tau": float(np.abs(plan.U).max()),
                       "max_qd": float(np.abs(plan.X[:, 2:]).max()),
                       "min_clearance_knots_mm": float(1000 * min(
                           np.linalg.norm(hook_points(x[:2], outline) - ROD2, axis=1).min() - R_ROD for x in plan.X))}
    tt = np.arange(0, plan.t[-1] + 1e-9, 0.005)
    np.savetxt(os.path.join(DATA, "plan.csv"), np.column_stack([tt, plan.x_traj.vector_values(tt).T,
                                                                plan.u_traj.vector_values(tt)[0]]),
               delimiter=",", header="t_s,q1_rad,q2_rad,qd1_rad_s,qd2_rad_s,tau_Nm", comments="")
    plan_figures(plan, outline)

    # ---------------------------------------------------------------- open loop vs TVLQR (nominal)
    tv = TVLQR(plan)
    fin = DelayCompensated(TVLQR(plan, Q=Q_FINAL))
    ol = simulate(plan, OpenLoop(plan), outline=outline)
    cl0 = simulate(plan, tv, outline=outline)
    cl = simulate(plan, fin, outline=outline)
    summary["controllers"] = {"TVLQR": "Q = diag(10, 10, 1, 1), R = 1, Qf = 10 Q",
                              FINAL: "Q = diag(50, 50, 2, 2), R = 1, Qf = 10 Q; state predicted over the "
                                     "measured age of the measurement with the nominal model and the torques sent"}
    summary["nominal"] = {k: {"capture_error_mm": 1000 * r.capture_error, "min_clearance_mm": 1000 * r.min_clearance,
                              "success": r.success, "max_tau": r.max_tau, "max_qd": r.max_qd}
                          for k, r in (("open loop", ol), ("TVLQR", cl0), (FINAL, cl))}
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    tp = np.linspace(0, plan.t[-1], 400)
    xp = plan.x_traj.vector_values(tp)
    for i, c in ((0, "#1f4e89"), (1, "#2fb34a")):
        axs[0].plot(tp, xp[i], "k--", lw=1)
        axs[0].plot(ol.t, ol.X[:, i], color=c, lw=1, alpha=0.6, ls=":")
        axs[0].plot(cl.t, cl.X[:, i], color=c, lw=1.6, label=f"q{i + 1}")
    axs[0].set(xlabel="t [s]", ylabel="angle [rad]", title="Planned (dashed), open loop (dotted), feedback (solid)")
    axs[0].legend(fontsize=8)
    for r, lab, c in ((ol, "open loop", "#95a5a6"), (cl, FINAL, "#1f4e89")):
        hp = np.array([hook_center(x[:2]) for x in r.X[::10]])
        axs[1].plot(hp[:, 0], hp[:, 1], color=c, lw=1.5, label=f"{lab}: rod {1000 * r.capture_error:.0f} mm from target")
    hp = np.array([hook_center(x[:2]) for x in xp.T])
    axs[1].plot(hp[:, 0], hp[:, 1], "k--", lw=1, label="planned")
    axs[1].add_patch(plt.Circle(ROD2, R_ROD, color="#e74c3c"))
    axs[1].add_patch(plt.Circle((0, 0), R_ROD, color="#555555"))
    axs[1].set(aspect="equal", xlabel="y [m]", ylabel="z [m]", title="Hook path on the continuous robot")
    axs[1].legend(fontsize=8, loc="lower right")
    for a in axs:
        a.grid(alpha=0.3)
    fig.tight_layout()
    savefig(fig, "open_loop_vs_tvlqr.png")

    # ---------------------------------------------------------------- transcription study (knot count)
    Ns = (20, 30, 45) if quick else (20, 30, 40, 60, 80)
    trans = []
    for N in Ns:
        t0 = time.time()
        p = plan if N == 30 else solve(Settings(N=N), x0, xf)
        if p is None:
            trans.append({"N": N, "success": False})
            continue
        r_ol = simulate(p, OpenLoop(p), outline=outline)
        r_cl = simulate(p, TVLQR(p), outline=outline)
        trans.append({"N": N, "success": True, "T": float(p.t[-1]), "solve_time_s": p.solve_time if N != 30 else plan.solve_time,
                      "cost": p.cost, "open_loop_error_mm": 1000 * r_ol.capture_error,
                      "tvlqr_error_mm": 1000 * r_cl.capture_error, "tvlqr_success": r_cl.success})
        print("N", N, trans[-1], time.time() - t0, flush=True)
    summary["transcription"] = trans
    fig, ax = plt.subplots(figsize=(7, 4))
    ok = [r for r in trans if r["success"]]
    ax.semilogy([r["N"] for r in ok], [r["open_loop_error_mm"] for r in ok], "o-", label="open loop")
    ax.semilogy([r["N"] for r in ok], [r["tvlqr_error_mm"] for r in ok], "s-", label="TVLQR")
    ax.axhline(1000 * CAPTURE_TOL, color="g", ls="--", lw=1, label="capture tolerance (15 mm)")
    ax.set(xlabel="number of knot points N", ylabel="rod-to-target distance at T [mm]",
           title="Transcription error: plan played on the continuous robot")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    savefig(fig, "transcription_study.png")

    # ---------------------------------------------------------------- time / effort trade-off
    trade = []
    for wT in ((0.1, 1.0, 10.0) if quick else (0.1, 1.0, 3.0, 10.0, 30.0)):
        p = plan if wT == 1.0 else solve(Settings(w_T=wT), x0, xf)
        if p is None:
            continue
        tt2 = np.linspace(0, p.t[-1], 400)
        uu = p.u_traj.vector_values(tt2)[0]
        r = simulate(p, TVLQR(p), outline=outline)
        trade.append({"w_T": wT, "T": float(p.t[-1]), "max_tau": float(np.abs(p.U).max()),
                      "effort": float(np.trapezoid(uu ** 2, tt2)), "tvlqr_success": r.success})
    summary["trade_off"] = trade
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot([r["T"] for r in trade], [r["effort"] for r in trade], "o-")
    for r in trade:
        ax.annotate(f"w_T = {r['w_T']:g}\nmax |τ| {r['max_tau']:.2f} N m", (r["T"], r["effort"]), fontsize=7,
                    xytext=(5, 5), textcoords="offset points")
    ax.set(xlabel="swing duration T [s]", ylabel="effort ∫τ² dt [N² m² s]", title="Time–effort trade-off")
    ax.grid(alpha=0.3)
    savefig(fig, "trade_off.png")

    # ---------------------------------------------------------------- Monte Carlo robustness
    rng = np.random.default_rng(7)
    n_mc = 40 if quick else 150
    draws = []
    for _ in range(n_mc):
        draws.append(dict(pert=Perturbation(mass=rng.uniform(-0.1, 0.1), com_shift=rng.uniform(-0.005, 0.005),
                                            friction=rng.uniform(0, 0.01), coulomb=rng.uniform(0, 0.03)),
                          noise=Noise(torque=0.02, q=0.002, qd=0.02, delay=rng.choice([0.0, 0.005, 0.01])),
                          x0=x0 + np.concatenate([rng.uniform(-0.02, 0.02, 2), rng.uniform(-0.05, 0.05, 2)]),
                          seed=int(rng.integers(1e9))))
    mc = {}
    for name, ctrl in (("open loop", OpenLoop(plan)), ("TVLQR", tv), (FINAL, fin)):
        res = [simulate(plan, ctrl, d["x0"], d["pert"], d["noise"], d["seed"], outline=outline) for d in draws]
        mc[name] = res
        summary.setdefault("monte_carlo", {})[name] = {
            "success": float(np.mean([r.success for r in res])),
            "capture_error_mm_median": float(1000 * np.median([r.capture_error for r in res])),
            "capture_error_mm_p95": float(1000 * np.percentile([r.capture_error for r in res], 95)),
            "min_clearance_mm_min": float(1000 * min(r.min_clearance for r in res)),
            "max_tau": float(max(r.max_tau for r in res))}
    rows = []
    for name, res in mc.items():
        for d, r in zip(draws, res):
            rows.append([list(COLORS).index(name), d["pert"].mass, d["pert"].com_shift, d["pert"].friction,
                         d["pert"].coulomb, d["noise"].delay, 1000 * r.rod_in_hook[0], 1000 * r.rod_in_hook[1],
                         1000 * r.capture_error, 1000 * r.min_clearance, int(r.success)])
    np.savetxt(os.path.join(DATA, "monte_carlo.csv"), np.array(rows), delimiter=",", fmt="%.6g",
               header="controller(0=open loop;1=TVLQR;2=TVLQR+delay comp),mass_err,com_shift_m,friction,coulomb,"
                      "delay_s,rod_along_link2_mm,rod_normal_mm,capture_error_mm,min_clearance_mm,success",
               comments="")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for name, c in COLORS.items():
        R = np.array([r.rod_in_hook for r in mc[name]])
        axs[0].scatter(1000 * R[:, 0], 1000 * R[:, 1], s=10, color=c, label=f"{name}: {100 * summary['monte_carlo'][name]['success']:.0f} % captured")
    axs[0].add_patch(plt.Circle((-1000 * GRASP_OFFSET[0], -1000 * GRASP_OFFSET[1]), 1000 * CAPTURE_TOL, fill=False,
                                color="g", lw=1.5, label="capture region"))
    from matplotlib.transforms import Affine2D
    hook_silhouette(axs[0], np.array(xf[:2]), frame=True, facecolors="#bdc3c7",
                    transform=Affine2D().scale(1000) + axs[0].transData)
    axs[0].set(aspect="equal", xlim=(-250, 150), ylim=(-200, 200), xlabel="rod along link 2 [mm]",
               ylabel="rod normal to link 2 [mm]", title="Where the rod ends up relative to the hook (at T)")
    axs[0].legend(fontsize=8, loc="lower left")
    masses = np.array([d["pert"].mass for d in draws])
    for name, c in COLORS.items():
        axs[1].semilogy(100 * masses, [1000 * r.capture_error for r in mc[name]], "o", ms=3, color=c, label=name)
    axs[1].axhline(1000 * CAPTURE_TOL, color="g", ls="--")
    axs[1].set(xlabel="mass and inertia error [%]", ylabel="capture error [mm]",
               title=f"{n_mc} trials: mass ±10 %, COM ±5 mm, friction, noise, delay ≤ 10 ms")
    axs[1].legend(fontsize=8)
    for a in axs:
        a.grid(alpha=0.3)
    fig.tight_layout()
    savefig(fig, "monte_carlo.png")

    # ---------------------------------------------------------------- robustness envelopes (TVLQR)
    env = {}
    masses_e = np.linspace(-0.3, 0.3, 7) if quick else np.linspace(-0.4, 0.4, 17)
    delays_e = (0.0, 0.01, 0.03) if quick else (0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05)
    for name, ctrl in (("TVLQR", tv), (FINAL, fin)):
        env[name] = {"mass": [], "delay": []}
        for m in masses_e:
            r = simulate(plan, ctrl, pert=Perturbation(mass=m), outline=outline)
            env[name]["mass"].append((float(m), 1000 * r.capture_error, bool(r.success)))
        for dly in delays_e:
            r = simulate(plan, ctrl, noise=Noise(delay=dly), outline=outline)
            env[name]["delay"].append((float(dly), 1000 * r.capture_error, bool(r.success)))
    summary["envelope"] = env
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, e in env.items():
        axs[0].plot([100 * m for m, _, _ in e["mass"]], [v for _, v, _ in e["mass"]], "o-", color=COLORS[name], label=name)
        axs[1].plot([1000 * d for d, _, _ in e["delay"]], [v for _, v, _ in e["delay"]], "o-", color=COLORS[name], label=name)
    for a, lab in zip(axs, ("mass and inertia error [%]", "control delay [ms]")):
        a.axhline(1000 * CAPTURE_TOL, color="g", ls="--", lw=1)
        a.set(xlabel=lab, ylabel="capture error [mm]", yscale="log")
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=8)
    axs[0].set_title("Single-parameter envelopes (one error at a time)")
    fig.tight_layout()
    savefig(fig, "robustness_envelopes.png")

    # ---------------------------------------------------------------- requirements
    reqs = []

    def add(rid, text, results):
        reqs.append({"id": rid, "requirement": text, "results": results})
    m = summary["model"]
    add("REQ-01", "Dynamics of the planner equal an independent derivation from the URDF (< 1e-8)",
        {"Drake plant": (max(m["mass_matrix_max_diff"], m["gravity_max_diff"]) < 1e-8,
                         f"M {m['mass_matrix_max_diff']:.1e}, g {m['gravity_max_diff']:.1e}")})
    add("REQ-02", "Motor torque |τ| ≤ 2.5 N m (plan and closed loop, also in the Monte Carlo study)",
        {"plan": (summary["plan"]["max_tau"] <= TAU_MAX, f"{summary['plan']['max_tau']:.2f} N m"),
         "commanded, all closed-loop Monte Carlo runs": (
             max(summary["monte_carlo"][k]["max_tau"] for k in ("TVLQR", FINAL)) <= TAU_MAX + 1e-9,
             f"{max(summary['monte_carlo'][k]['max_tau'] for k in ('TVLQR', FINAL)):.2f} N m (saturated)")})
    add("REQ-03", "Joint speeds |q̇| ≤ 20 rad/s",
        {"plan": (summary["plan"]["max_qd"] <= QD_MAX, f"{summary['plan']['max_qd']:.1f} rad/s"),
         FINAL + ", nominal": (summary["nominal"][FINAL]["max_qd"] <= QD_MAX, f"{summary['nominal'][FINAL]['max_qd']:.1f} rad/s")})
    add("REQ-04", "No contact between the hook and the next rod before the grasp (clearance > 0)",
        {"plan (knots, 5 mm required)": (summary["plan"]["min_clearance_knots_mm"] >= 5 - 1e-6,
                                         f"{summary['plan']['min_clearance_knots_mm']:.1f} mm"),
         FINAL + ", nominal (every 5 ms)": (summary["nominal"][FINAL]["min_clearance_mm"] > 0,
                                            f"{summary['nominal'][FINAL]['min_clearance_mm']:.1f} mm"),
         FINAL + ", worst Monte Carlo run": (summary["monte_carlo"][FINAL]["min_clearance_mm_min"] > 0,
                                             f"{summary['monte_carlo'][FINAL]['min_clearance_mm_min']:.1f} mm")})
    add("REQ-05", "Grasp: at the end the rod lies within 15 mm of its target place in the hook",
        {k: (v["success"], f"{v['capture_error_mm']:.1f} mm") for k, v in summary["nominal"].items()})
    add("REQ-06", "Robust grasp: ≥ 90 % success with mass ±10 %, COM ±5 mm, friction, noise, delay ≤ 10 ms",
        {k: (v["success"] >= 0.9, f"{100 * v['success']:.0f} %") for k, v in summary["monte_carlo"].items()})
    add("REQ-07", "Plan computed in < 120 s (multistart, SNOPT)",
        {"nominal plan": (summary["plan"]["solve_time_s"] < 120, f"{summary['plan']['solve_time_s']:.0f} s")})
    summary["requirements"] = reqs
    with open(os.path.join(DATA, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    lines = ["# Requirements and verification", "",
             "Written by `scripts/run_all.py` from `results/data/summary.json`. Closed-loop results are "
             "simulations of the continuous robot (RK4 at 1 kHz, controller at 200 Hz), not of the "
             "collocation model.", "", "| ID | Requirement | Case | Result | Status |", "|---|---|---|---|---|"]
    for r in reqs:
        for k, (ok, val) in r["results"].items():
            lines.append(f"| {r['id']} | {r['requirement']} | {k} | {val} | {'✅ pass' if ok else '❌ fail'} |")
    open(os.path.join(ROOT, "REQUIREMENTS.md"), "w").write("\n".join(lines) + "\n")
    np.savez(os.path.join(DATA, "closed_loop_nominal.npz"), t=cl.t, X=cl.X, U=cl.U, t_ol=ol.t, X_ol=ol.X, U_ol=ol.U,
             X_tvlqr=cl0.X, U_tvlqr=cl0.U)

    if video:
        import make_media
        make_media.main(plan, ol, cl)
    print(json.dumps({k: summary[k] for k in ("model", "plan", "nominal", "monte_carlo")}, indent=1, default=str))


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main(video="--no-video" not in sys.argv, quick="--quick" in sys.argv)
