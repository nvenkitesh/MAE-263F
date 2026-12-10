from dataclasses import dataclass, field
import numpy as np


@dataclass
class ArrayParams:
    n_panels: int = 3
    l_panel: float = 1.0          # [m]   panel length (rigid edge)
    l_hinge: float = 0.15         # [m]   hinge edge length
    ea_panel: float = 1.0e4       # [N]   panel axial stiffness  (>> ea_hinge -> panel ~ rigid)
    ea_hinge: float = 5.0e2       # [N]   hinge axial stiffness
    rho_lin: float = 0.5          # [kg/m] panel linear density
    hinge_mass_scale: float = 0.05  # hinge density = scale * panel density
    phi_init: list = field(default_factory=lambda: [0.35, -0.25])  # [rad] stowed fold angles
    phi_target: list = field(default_factory=lambda: [0.0, 0.0])   # [rad] deployed (target) angles
    root_bc: str = "clamped"      # "clamped" fixes nodes 0,1 ; "pinned" fixes node 0 only


def build_array_geometry(p: ArrayParams) -> dict:
    n_h = p.n_panels - 1
    edges, l0, ea, m_seg = [], [], [], []
    for k in range(p.n_panels):
        edges.append("panel"); l0.append(p.l_panel); ea.append(p.ea_panel)
        m_seg.append(p.rho_lin * p.l_panel)
        if k < n_h:
            edges.append("hinge"); l0.append(p.l_hinge); ea.append(p.ea_hinge)
            m_seg.append(p.rho_lin * p.hinge_mass_scale * p.l_hinge)
    l0, ea, m_seg = map(np.asarray, (l0, ea, m_seg))
    n_edges = len(edges); n_nodes = n_edges + 1; n_dofs = 2 * n_nodes

    # Voronoi / lumped nodal masses (half of each adjacent edge)
    m_nodes = np.zeros(n_nodes)
    for e in range(n_edges):
        m_nodes[e] += 0.5 * m_seg[e]; m_nodes[e + 1] += 0.5 * m_seg[e]
    M = np.diag(np.repeat(m_nodes, 2))

    fixed_nodes = [0, 1] if p.root_bc == "clamped" else [0]
    const = np.array(sorted({2 * k + d for k in fixed_nodes for d in (0, 1)}))
    free = np.setdiff1d(np.arange(n_dofs), const)

    # Per-vertex natural (target) and stowed turning angles; hinge h bounds vertices 2h+1, 2h+2
    vert_target = np.zeros(n_nodes); vert_init = np.zeros(n_nodes)
    vert_hinge = -np.ones(n_nodes, dtype=int)
    for h in range(n_h):
        for v in (2 * h + 1, 2 * h + 2):
            vert_target[v] = 0.5 * p.phi_target[h]
            vert_init[v] = 0.5 * p.phi_init[h]
            vert_hinge[v] = h

    return dict(params=p, edges=edges, n_edges=n_edges, n_nodes=n_nodes, n_dofs=n_dofs,
                l0=l0, ea=ea, M=M, const=const, free=free,
                l_bar=np.r_[0.0, 0.5 * (l0[:-1] + l0[1:]), 0.0],   # Voronoi length at vertex k
                vert_target=vert_target, vert_init=vert_init, vert_hinge=vert_hinge,
                n_hinges=n_h, phi_target=np.asarray(p.phi_target, float),
                q0=_config_from_turns(l0, vert_init), q_deployed=_config_from_turns(l0, vert_target))


def _config_from_turns(l0, vert_turn):
    """Nodal positions of a rod with given edge lengths and turning angle at each vertex."""
    n_edges = len(l0); q = np.zeros(2 * (n_edges + 1)); theta = 0.0
    q[2], q[3] = l0[0], 0.0
    for e in range(1, n_edges):
        theta += vert_turn[e]
        q[2 * (e + 1)] = q[2 * e] + l0[e] * np.cos(theta)
        q[2 * (e + 1) + 1] = q[2 * e + 1] + l0[e] * np.sin(theta)
    return q
