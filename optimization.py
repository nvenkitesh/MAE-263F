from dataclasses import replace
import numpy as np
from simulation import simulate_deployment, lockout_speed, SimParams
from der_energy import elastic_grad_hess


def evaluate_design(model, name, x, ei_hinge, sim):
    """One inner-loop run with design variable `name` set to x; returns the result dict."""
    if name == "ei_hinge":
        if sim.zeta is not None:      # damping tied to stiffness: c = zeta * c_crit(EI)
            sim = replace(sim, c_damp=sim.zeta * modal_damping_ratio(model, x, 1.0)["c_crit"])
        return simulate_deployment(model, x, sim)
    if name == "c_damp":
        return simulate_deployment(model, ei_hinge, replace(sim, c_damp=x))
    raise ValueError(name)


def optimize_design_variable(model, sim, name="ei_hinge", lo=20.0, hi=2000.0, v_target=0.20,
                             tol_v=0.01, max_iter=25, ei_hinge=548.0, verbose=True, metric=lockout_speed):
    """Root-find  metric(result) = v_target  over `name` in [lo, hi] (metric defaults to lock-out speed;
    any monotonic scalar of the result works)."""
    sign = +1.0 if name == "ei_hinge" else -1.0            # direction in which v_lock grows
    f = lambda x: metric(evaluate_design(model, name, x, ei_hinge, sim)) - v_target
    f_lo, f_hi = sign * f(lo), sign * f(hi)
    if verbose:
        print(f"[{name}] bracket check: f({lo:g})={f(lo):+.4f}, f({hi:g})={f(hi):+.4f}")
    if f_lo > 0 or f_hi < 0:
        print("  WARNING: target not bracketed by [lo, hi]; returning the nearest end.")
        x_best = lo if abs(f_lo) < abs(f_hi) else hi
        return x_best, evaluate_design(model, name, x_best, ei_hinge, sim), []
    log = []
    for it in range(1, max_iter + 1):
        x = np.sqrt(lo * hi)                                # geometric midpoint
        res = evaluate_design(model, name, x, ei_hinge, sim)
        err = metric(res) - v_target
        log.append((it, x, metric(res), err))
        if verbose:
            print(f"  iter {it:2d}: {name}={x:10.3f}  metric={metric(res):.4f}  err={err:+.4f}")
        if abs(err) <= tol_v:
            return x, res, log
        if sign * err > 0: hi = x
        else: lo = x
    return x, res, log


def optimize_hinge_stiffness(model, sim, **kw):
    """Convenience wrapper used by main.py: the project's actual optimization problem."""
    return optimize_design_variable(model, sim, name="ei_hinge", **kw)


def modal_damping_ratio(model, ei_hinge, c_damp):
    """Damping ratio of the lowest (deployment) mode of the deployed array, C = c I.

    Linearize about the deployed shape: K = d2E/dq2, solve K phi = w^2 M phi.  With phi
    M-normalised the modal equation is  q'' + c (phi.phi) q' + w^2 q = 0, so
    zeta = c (phi.phi) / (2 w)  and  c_crit = 2 w / (phi.phi).  zeta>=1 -> no ringing."""
    free = model["free"]; ff = np.ix_(free, free)
    _, _, _, K = elastic_grad_hess(model["q_deployed"], model, ei_hinge)
    Mh = np.diag(1.0 / np.sqrt(np.diag(model["M"])[free]))
    w2, V = np.linalg.eigh(Mh @ K[ff] @ Mh); i = np.argmax(w2 > 1e-9 * w2.max())  # lowest non-rigid mode
    w = np.sqrt(w2[i]); phi = Mh @ V[:, i]
    c_crit = 2 * w / (phi @ phi)
    return dict(omega=w, c_crit=c_crit, zeta=c_damp / c_crit)


def select_time_step(model, ei_hinge, sim, dts=(0.02, 0.01, 0.005, 0.0025, 0.001, 0.0005), tol=0.01):
    """Numerical (not physical) parameter: largest dt whose lock-out time & speed are within
    `tol` (relative) of the finest-dt reference.  Also returns the full study."""
    rows = []
    for dt in dts:
        r = simulate_deployment(model, ei_hinge, replace(sim, dt=dt))
        rows.append((dt, r["t_lock"], r["v_lock"], r["v_max"]))
    ref_t, ref_v = rows[-1][1], rows[-1][2]
    ok = [dt for dt, tl, vl, _ in rows[:-1]
          if abs(tl - ref_t) / ref_t < tol and abs(vl - ref_v) / ref_v < tol]
    return (max(ok) if ok else dts[-1]), rows
