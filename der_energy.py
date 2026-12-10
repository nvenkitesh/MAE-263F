import numpy as np

_J90 = np.array([[0.0, -1.0], [1.0, 0.0]])


def stretching_grad_hess(x0, x1, l0, ea):
    """Energy, gradient (4,), Hessian (4,4) of one edge w.r.t. [x0,y0,x1,y1]."""
    e = x1 - x0; l = max(np.linalg.norm(e), 1e-12); n = e / l; k = ea / l0
    E = 0.5 * k * (l - l0) ** 2
    ge = k * (l - l0) * n
    He = k * ((1 - l0 / l) * np.eye(2) + (l0 / l) * np.outer(n, n))
    g = np.r_[-ge, ge]
    H = np.block([[He, -He], [-He, He]])
    return E, g, H


def turning_angle_grad_hess(x0, x1, x2):
    """Signed turning angle phi between e1=x1-x0 and e2=x2-x1, its gradient (6,) and Hessian (6,6)."""
    e1, e2 = x1 - x0, x2 - x1
    phi = np.arctan2(e1[0] * e2[1] - e1[1] * e2[0], e1 @ e2)
    d1 = -(_J90 @ e1) / (e1 @ e1)          # dphi/de1
    d2 = (_J90 @ e2) / (e2 @ e2)           # dphi/de2
    grad = np.r_[-d1, d1 - d2, d2]

    def hess_angle(e):                     # Hessian of atan2(e_y, e_x)
        x, y = e; r4 = (x * x + y * y) ** 2
        return np.array([[2 * x * y, y * y - x * x], [y * y - x * x, -2 * x * y]]) / r4
    H1, H2 = -hess_angle(e1), hess_angle(e2)
    H = np.zeros((6, 6))
    H[0:2, 0:2] += H1; H[0:2, 2:4] -= H1; H[2:4, 0:2] -= H1; H[2:4, 2:4] += H1
    H[2:4, 2:4] += H2; H[2:4, 4:6] -= H2; H[4:6, 2:4] -= H2; H[4:6, 4:6] += H2
    return phi, grad, H


def bending_grad_hess(x0, x1, x2, ei, l_bar, phi_nat):
    """Energy, gradient (6,), Hessian (6,6) of the bending energy at the vertex x1."""
    phi, gphi, Hphi = turning_angle_grad_hess(x0, x1, x2)
    kappa = 2.0 * np.tan(0.5 * phi); kappa0 = 2.0 * np.tan(0.5 * phi_nat)
    dk = 1.0 + 0.25 * kappa ** 2                 # dkappa/dphi
    d2k = 0.5 * kappa * dk                       # d2kappa/dphi2
    k = ei / l_bar; dkap = kappa - kappa0
    E = 0.5 * k * dkap ** 2
    g = k * dkap * dk * gphi
    H = k * (dk ** 2 * np.outer(gphi, gphi) + dkap * (d2k * np.outer(gphi, gphi) + dk * Hphi))
    return E, g, H


def elastic_grad_hess(q, model, ei_hinge, need_hess=True):
    """Total E_s, E_b, gradient dE/dq and Hessian d2E/dq2 (Algorithm 'Grad_Hess_Elastic')."""
    n = model["n_dofs"]; pts = q.reshape(-1, 2)
    g = np.zeros(n); H = np.zeros((n, n)); Es = Eb = 0.0
    for k in range(model["n_edges"]):                       # stretching: edge k = nodes k, k+1
        E, dg, dH = stretching_grad_hess(pts[k], pts[k + 1], model["l0"][k], model["ea"][k])
        ind = np.arange(2 * k, 2 * k + 4); Es += E; g[ind] += dg; H[np.ix_(ind, ind)] += dH
    for k in range(1, model["n_edges"]):                    # bending: vertex k = nodes k-1,k,k+1
        E, dg, dH = bending_grad_hess(pts[k - 1], pts[k], pts[k + 1], ei_hinge,
                                      model["l_bar"][k], model["vert_target"][k])
        ind = np.arange(2 * (k - 1), 2 * (k - 1) + 6); Eb += E; g[ind] += dg
        H[np.ix_(ind, ind)] += dH
    return Es, Eb, g, H


def hinge_angles(q, model):
    """Relative fold angle of every hinge [rad] (= sum of the two vertex turning angles)."""
    pts = q.reshape(-1, 2); phi = np.zeros(model["n_hinges"])
    for k in range(1, model["n_edges"]):
        h = model["vert_hinge"][k]
        if h >= 0:
            phi[h] += turning_angle_grad_hess(pts[k - 1], pts[k], pts[k + 1])[0]
    return phi


def check_derivatives(model, ei=50.0, seed=0):
    """Compare analytic gradient/Hessian with central finite differences (verification)."""
    q = model["q0"] + 0.02 * np.random.default_rng(seed).standard_normal(model["n_dofs"])
    _, _, g, H = elastic_grad_hess(q, model, ei)
    f = lambda x: sum(elastic_grad_hess(x, model, ei, False)[:2]); eps = 1e-6
    gn = np.zeros_like(g); Hn = np.zeros_like(H)
    for j in range(len(q)):
        s = np.zeros_like(q); s[j] = eps
        gn[j] = (f(q + s) - f(q - s)) / (2 * eps)
        Hn[:, j] = (elastic_grad_hess(q + s, model, ei)[2] - elastic_grad_hess(q - s, model, ei)[2]) / (2 * eps)
    return np.max(np.abs(g - gn)) / np.max(np.abs(g)), np.max(np.abs(H - Hn)) / np.max(np.abs(H))
