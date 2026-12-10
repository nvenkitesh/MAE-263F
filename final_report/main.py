"""Driver: verify -> optimize EI_hinge -> plot -> numerical studies.   Run:  python main.py"""
import sys
from dataclasses import replace
import numpy as np
import matplotlib.pyplot as plt
from model import ArrayParams, build_array_geometry
from der_energy import check_derivatives
from simulation import SimParams, simulate_deployment, lockout_speed
from optimization import (optimize_hinge_stiffness, optimize_design_variable,
                          modal_damping_ratio, select_time_step)


def plot_results(res, v_target, fname="preliminary_results.png"):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    ax[0].plot(res["t"], res["tip"], lw=2, label="tip speed")
    ax[0].plot(res["t_lock"], res["v_lock"], "ro", label="lock-out")
    ax[0].axhline(v_target, ls=":", c="k", label="target")
    ax[0].set(xlabel="Time, t [s]", ylabel="Tip speed, |v_tip| [m/s]", title="Tip speed"); ax[0].legend()
    tot = res["Es"] + res["Eb"] + res["Ek"]
    for y, lab, st in ((res["Es"], "$E_s$", "-"), (res["Eb"], "$E_b$", "-"), (res["Ek"], "$E_{kin}$", "-"),
                       (tot, "mechanical total", "--"), (tot + res["Ed"], "total + dissipated", ":")):
        ax[1].plot(res["t"], y, st, label=lab)
    ax[1].set(xlabel="Time, t [s]", ylabel="Energy, E [J]", title="Energy balance"); ax[1].legend()
    ax[2].plot(res["t"], res["err"]); ax[2].axhline(0.02, ls=":", c="k")
    ax[2].set(xlabel="Time, t [s]", ylabel=r"max $|\phi-\phi_{target}|$ [rad]", title="Hinge angle error")
    for a in ax: a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(fname, dpi=300); plt.close(fig)


if __name__ == "__main__":
    p = ArrayParams(); model = build_array_geometry(p)
    sim = SimParams(dt=0.005, t_end=3.0, c_damp=15.0, integrator="euler")
    V_TARGET = 0.20

    eg, eh = check_derivatives(model)
    print(f"[verify] relative error  gradient {eg:.1e}   Hessian {eh:.1e}")

    # ---- OUTER LOOP: design variable = EI_hinge ----
    ei_opt, best, log = optimize_hinge_stiffness(model, sim, lo=20.0, hi=2000.0, v_target=V_TARGET)
    l_bar = model["l_bar"][1]
    print(f"\nEI_hinge* = {ei_opt:.2f} N m^2  ->  hinge torsional stiffness "
          f"k_theta = EI/(2 l_bar) = {ei_opt / (2 * l_bar):.1f} N m/rad (small-angle)")
    print(f"lock-out at t={best['t_lock']:.3f} s, v_lock={best['v_lock']:.4f} m/s, "
          f"peak tip speed {best['v_max']:.2f} m/s, Newton its/step {best['nr_iters'].mean():.2f}")
    md = modal_damping_ratio(model, ei_opt, sim.c_damp)
    print(f"[damping] lowest mode w={md['omega']:.1f} rad/s, c_crit={md['c_crit']:.1f}, zeta={md['zeta']:.2f}")
    plot_results(best, V_TARGET)

    # ---- numerical choices ----
    dt_star, rows = select_time_step(model, ei_opt, sim)
    print(f"\n[time step] largest dt within 1% of reference: {dt_star}")
    for dt, tl, vl, vm in rows:
        print(f"   dt={dt:7.4f}  t_lock={tl:.4f}  v_lock={vl:.5f}  v_max={vm:.3f}")

    # ---- integrator comparison (Ch. 6) ----
    for name, kw in (("euler", {}), ("newmark(b=.25,g=.5)", dict(integrator="newmark"))):
        r = simulate_deployment(model, ei_opt, replace(sim, dt=0.001, **kw))
        print(f"[integrator] {name:20s} t_lock={r['t_lock']:.4f}  v_lock={r['v_lock']:.4f}  "
              f"E_end(mech+diss)/E0={((r['Es']+r['Eb']+r['Ek']+r['Ed'])[-1]/(r['Es']+r['Eb'])[0]):.4f}")

    # ---- damping at fixed EI ----
    c_opt, r_c, _ = optimize_design_variable(model, sim, name="c_damp", lo=1.0, hi=200.0,
                                             v_target=V_TARGET, ei_hinge=ei_opt)
    print(f"[alt. variable] c_damp* = {c_opt:.2f} N s/m  (v_lock={r_c['v_lock']:.4f})")

    # ---- stiffness sensitivity? ----
    print("\n[sensitivity] EA_panel (panels ~ rigid if v_lock insensitive):")
    for ea in (1e3, 1e4, 1e5):
        m2 = build_array_geometry(ArrayParams(ea_panel=ea))
        r = simulate_deployment(m2, ei_opt, sim)
        print(f"   EA_panel={ea:8.0e}  t_lock={r['t_lock']:.4f}  v_lock={r['v_lock']:.4f}")

   
    from der_energy import hinge_angles
    def n_swings(r):
        phi = np.array([hinge_angles(qq, model) for qq in r["q"]])
        return int(sum(np.sum(np.diff(np.sign(phi[np.abs(phi[:, h]) > 1e-4, h])) != 0) for h in range(phi.shape[1])))
    print("\n[oscillation] hinge zero-crossings over 3 s (Newmark, dt=0.001):")
    for c in (0.5, md["c_crit"], sim.c_damp):
        r = simulate_deployment(model, ei_opt, replace(sim, dt=0.001, integrator="newmark",
                                                       c_damp=c, stop_at_lockout=False))
        print(f"   c={c:6.2f}  zeta={modal_damping_ratio(model, ei_opt, c)['zeta']:.2f}  "
              f"zero-crossings={n_swings(r)}  final tip speed={r['tip'][-1]:.4f} m/s")

    
    ei_z, r_z, _ = optimize_hinge_stiffness(model, replace(sim, zeta=1.0), lo=20.0, hi=5000.0,
                                            v_target=V_TARGET, verbose=False)
    print(f"\n[zeta=1 formulation] EI* = {ei_z:.1f} N m^2, c = {r_z['c_damp']:.1f} N s/m, "
          f"t_lock={r_z['t_lock']:.3f} s, v_lock={r_z['v_lock']:.4f} m/s")
