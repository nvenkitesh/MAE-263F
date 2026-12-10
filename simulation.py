
from dataclasses import dataclass
import numpy as np
from der_energy import elastic_grad_hess, hinge_angles


@dataclass
class SimParams:
    dt: float = 0.005            # [s]   time step
    t_end: float = 3.0           # [s]   maximum simulated time
    c_damp: float = 15.0         # [N s/m] viscous damping per node (C = c I)
    integrator: str = "euler"    # "euler" | "newmark"
    beta: float = 0.25           # Newmark parameters (0.25, 0.5 = non-dissipative)
    gamma: float = 0.5
    tol_nr: float = 1e-8         # Newton tolerance on max |residual|  [N]
    iter_max: int = 30
    lock_tol: float = 0.02       # [rad] hinge is "locked" when |phi - phi_target| <= lock_tol
    stop_at_lockout: bool = True  # end the run at the lock-out event
    zeta: float = None           # if set, c_damp is chosen so the deployment mode has this damping ratio


def _step_euler(q_n, v_n, a_n, h, M, C):
    def kin(qk):
        v = (qk - q_n) / h
        return (v - v_n) / h, v
    return kin, M / h**2 + C / h


def _step_newmark(q_n, v_n, a_n, h, M, C, beta, gamma):
    def kin(qk):
        a = (qk - q_n - h * v_n) / (beta * h**2) - (0.5 - beta) / beta * a_n
        return a, v_n + h * ((1 - gamma) * a_n + gamma * a)
    return kin, M / (beta * h**2) + gamma / (beta * h) * C


def simulate_deployment(model, ei_hinge, sim: SimParams):
    if sim.integrator not in ("euler", "newmark"):
        raise ValueError(f"unknown integrator '{sim.integrator}' (use 'euler' or 'newmark')")
    n = model["n_dofs"]; M = model["M"]; C = sim.c_damp * np.eye(n)
    free, const = model["free"], model["const"]; ff = np.ix_(free, free)
    q = model["q0"].copy(); v = np.zeros(n)

    def total(qq, need_hess=True):            # E_s, E_b, gradient, Hessian
        return elastic_grad_hess(qq, model, ei_hinge, need_hess)
    phi_err = lambda qq: np.max(np.abs(hinge_angles(qq, model) - model["phi_target"]))
    tip = lambda vv: np.linalg.norm(vv[-2:])

    es, eb, g0, _ = total(q, need_hess=False)
    a = np.zeros(n); a[free] = np.linalg.solve(M[ff], -(g0 + C @ v)[free])     # initial acceleration
    H = dict(t=[0.0], q=[q.copy()], v=[v.copy()], Es=[es], Eb=[eb], Ek=[0.0], Ed=[0.0],
             err=[phi_err(q)], tip=[0.0])
    t, diss, nr_hist = 0.0, 0.0, []
    t_lock = v_lock = np.nan

    while t < sim.t_end - 1e-12:
        h = min(sim.dt, sim.t_end - t)
        q_n, v_n, a_n = q.copy(), v.copy(), a.copy()

        if sim.integrator == "euler":
            kin, Jdyn = _step_euler(q_n, v_n, a_n, h, M, C)
        else:
            kin, Jdyn = _step_newmark(q_n, v_n, a_n, h, M, C, sim.beta, sim.gamma)

        def residual(qk):                                     # r(q_{n+1}) = M a + C v + dE/dq
            a_k, v_k = kin(qk)
            _, _, gk, Hk = total(qk)
            return M @ a_k + C @ v_k + gk, Hk

        qk = q_n + h * v_n; qk[const] = q_n[const]            # Newton starting guess
        r, Hk = residual(qk); k_used = 0
        for k_used in range(1, sim.iter_max + 1):             # Newton-Raphson on free DOFs
            if np.linalg.norm(r[free], np.inf) < sim.tol_nr:
                k_used -= 1; break
            dq = np.linalg.solve(Jdyn[ff] + Hk[ff], -r[free])
            alpha, r0 = 1.0, np.linalg.norm(r[free])          # backtracking line search
            while True:
                q_try = qk.copy(); q_try[free] += alpha * dq
                r_try, H_try = residual(q_try)
                if np.linalg.norm(r_try[free]) < r0 or alpha < 1e-4:
                    break
                alpha *= 0.5
            qk, r, Hk = q_try, r_try, H_try
        nr_hist.append(k_used)
        a, v = kin(qk); q = qk
        a[const] = 0.0; v[const] = 0.0; t += h
        v_mid = v if sim.integrator == "euler" else 0.5 * (v_n + v)
        diss += float((q - q_n) @ (C @ v_mid))                # work removed by the damper

        es, eb, _, _ = total(q, need_hess=False); err = phi_err(q)
        if np.isnan(t_lock) and err <= sim.lock_tol:          # lock-out event (linear interpolation)
            s = (H["err"][-1] - sim.lock_tol) / max(H["err"][-1] - err, 1e-14)
            t_lock = H["t"][-1] + s * h
            v_lock = (1 - s) * tip(H["v"][-1]) + s * tip(v)
        for key, val in zip(("t", "q", "v", "Es", "Eb", "Ek", "Ed", "err", "tip"),
                            (t, q.copy(), v.copy(), es, eb, 0.5 * float(v @ M @ v), diss, err, tip(v))):
            H[key].append(val)
        if sim.stop_at_lockout and not np.isnan(t_lock):
            break

    out = {k: np.array(val) for k, val in H.items()}
    out.update(t_lock=t_lock, v_lock=v_lock, v_max=float(np.nanmax(out["tip"])),
               nr_iters=np.array(nr_hist), ei_hinge=ei_hinge, c_damp=sim.c_damp,
               locked=not np.isnan(t_lock))
    return out


def lockout_speed(res):
    """Objective value: tip speed at lock-out; 0 if the array never locks within t_end (too soft)."""
    return res["v_lock"] if res["locked"] else 0.0
