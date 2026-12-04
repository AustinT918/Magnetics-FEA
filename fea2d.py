"""2D magnetostatic FEA solver (planar, Az formulation, linear triangles).

Solves  div( nu grad Az ) = -Jz   with Az = 0 on the outer boundary.
Test case: gapped EI-core inductor, one winding of N turns carrying current I.

Units: SI (meters, amperes, tesla, henries). Depth is the out-of-plane length.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import gmsh

MU0 = 4e-7 * np.pi # permability of free space


# ----------------------------------------------------------------- geometry
class EICore:
    """Planar EI core. Origin at the center of the gap. All lengths in meters."""

    def __init__(self, center_leg=6.35e-3, outer_leg=3.175e-3, window_w=9.525e-3,
                 window_h=3.2e-3, yoke=3.15e-3, gap=1e-3, depth=20.35e-3,
                 air_margin=35e-3):
        self.c, self.o, self.ww, self.wh = center_leg, outer_leg, window_w, window_h
        self.yoke, self.gap, self.depth = yoke, gap, depth
        self.W = outer_leg * 2 + center_leg + 2 * window_w   # total core width
        self.H = window_h + 2 * yoke                          # total core height
        self.margin = air_margin

    # axis-aligned rectangles as (xmin, xmax, ymin, ymax)
    def rects(self):
        hw, hh = self.W / 2, self.H / 2
        c2, ww, wh = self.c / 2, self.ww, self.wh / 2
        return dict(
            core=(-hw, hw, -hh, hh),
            win_l=(-c2 - ww, -c2, -wh, wh),     # current out of page (+z)
            win_r=(c2, c2 + ww, -wh, wh),       # current into page  (-z)
            gap=(-c2, c2, -self.gap / 2, self.gap / 2),
            air=(-hw - self.margin, hw + self.margin,
                 -hh - self.margin, hh + self.margin),
        )


def inside(pts, r):
    return (pts[:, 0] > r[0]) & (pts[:, 0] < r[1]) & (pts[:, 1] > r[2]) & (pts[:, 1] < r[3])


def make_mesh(core, h_gap=0.3e-3, h_max=6e-3, grow=0.12, show=False):
    """Triangular mesh with refinement toward the gap. Returns nodes, tris."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1 if show else 0)
    gmsh.model.add("ei")
    R = core.rects()

    def add(r):
        return gmsh.model.occ.addRectangle(r[0], r[2], 0, r[1] - r[0], r[3] - r[2])

    air = add(R["air"])
    parts = [add(R[k]) for k in ("core", "win_l", "win_r", "gap")]
    # Core rectangle overlaps the windows and gap; cut them out, then fragment
    # everything so interfaces share nodes (conforming mesh).
    core_cut, _ = gmsh.model.occ.cut([(2, parts[0])], [(2, p) for p in parts[1:]],
                                     removeTool=False)
    gmsh.model.occ.synchronize()
    gmsh.model.occ.fragment([(2, air)], [(2, t) for _, t in core_cut] +
                            [(2, p) for p in parts[1:]])
    gmsh.model.occ.synchronize()

    for _, tag in gmsh.model.getEntities(0):
        x, y, _ = gmsh.model.getValue(0, tag, [])
        d = np.hypot(x, y)
        gmsh.model.mesh.setSize([(0, tag)], min(h_max, h_gap + grow * d))
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 1)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
    gmsh.model.mesh.generate(2)

    tags, coords, _ = gmsh.model.mesh.getNodes()
    tags = np.asarray(tags, dtype=np.int64)
    order = np.argsort(tags)
    tags, coords = tags[order], coords.reshape(-1, 3)[order]
    remap = np.full(tags.max() + 1, -1)
    remap[tags] = np.arange(len(tags))
    tris = []
    for _, ent in gmsh.model.getEntities(2):
        types, _, nodes = gmsh.model.mesh.getElements(2, ent)
        for t, n in zip(types, nodes):
            if t == 2:  # 3-node triangle
                tris.append(remap[np.asarray(n, dtype=np.int64).reshape(-1, 3)])
    tris = np.vstack(tris)
    gmsh.finalize()
    return coords[:, :2], tris


# ------------------------------------------------------------------- solver
def solve(core, N=50, I=1.0, mu_r=2000.0, **mesh_kw):
    nodes, tris = make_mesh(core, **mesh_kw)
    R = core.rects()
    cen = nodes[tris].mean(axis=1)

    # region labels per element from centroid position
    in_wl, in_wr = inside(cen, R["win_l"]), inside(cen, R["win_r"])
    in_gap = inside(cen, R["gap"])
    in_core = inside(cen, R["core"]) & ~in_wl & ~in_wr & ~in_gap

    nu = np.full(len(tris), 1.0 / MU0)
    nu[in_core] = 1.0 / (MU0 * mu_r)

    # geometry of each element
    x, y = nodes[tris, 0], nodes[tris, 1]
    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1)
    c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)
    area = 0.5 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    assert np.all(area > 0), "non-positive element area (check node ordering)"

    # current density: N*I spread uniformly over each window's cross-section
    Jz = np.zeros(len(tris))
    for mask, sgn in ((in_wl, +1.0), (in_wr, -1.0)):
        Jz[mask] = sgn * N * I / area[mask].sum()

    # assemble stiffness and load (vectorized)
    Ke = (nu / (4 * area))[:, None, None] * (b[:, :, None] * b[:, None, :] +
                                              c[:, :, None] * c[:, None, :])
    fe = (Jz * area / 3.0)[:, None] * np.ones(3)
    rows = np.repeat(tris, 3, axis=1).ravel()
    cols = np.tile(tris, (1, 3)).ravel()
    K = sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(len(nodes),) * 2).tocsr()
    f = np.bincount(tris.ravel(), weights=fe.ravel(), minlength=len(nodes))

    # Dirichlet A = 0 on the outer air boundary
    ab = R["air"]
    tol = 1e-9
    bnd = (np.isclose(nodes[:, 0], ab[0], atol=tol) | np.isclose(nodes[:, 0], ab[1], atol=tol) |
           np.isclose(nodes[:, 1], ab[2], atol=tol) | np.isclose(nodes[:, 1], ab[3], atol=tol))
    free = ~bnd
    A = np.zeros(len(nodes))
    A[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])

    # post-processing: B = (dA/dy, -dA/dx), constant per element
    Ae = A[tris]
    dAdx = (b * Ae).sum(1) / (2 * area)
    dAdy = (c * Ae).sum(1) / (2 * area)
    Bx, By = dAdy, -dAdx
    Bmag = np.hypot(Bx, By)

    d = core.depth
    W = 0.5 * d * np.sum(nu * Bmag**2 * area)                     # stored energy
    Abar = lambda m: np.sum(A[tris][m].mean(1) * area[m]) / area[m].sum()
    lam = N * d * (Abar(in_wl) - Abar(in_wr))                     # flux linkage
    return dict(nodes=nodes, tris=tris, A=A, B=Bmag, Bx=Bx, By=By, cen=cen,
                in_core=in_core, in_gap=in_gap, in_wl=in_wl, in_wr=in_wr,
                energy=W, L_energy=2 * W / I**2, L_flux=lam / I,
                n_nodes=len(nodes), n_tris=len(tris), N=N, I=I, mu_r=mu_r)


# --------------------------------------------------------------- reference
def analytical(core, N, mu_r):
    """Reluctance-model inductance. Returns (L_gap_only, L_with_core, L_fringing)."""
    Ac = core.c * core.depth
    lg = core.gap
    # mean magnetic path through the core (center leg + yokes + outer leg)
    le = 2 * (core.wh + core.yoke) - lg + 2 * (core.c / 2 + core.ww + core.o / 2)
    L_gap = MU0 * N**2 * Ac / lg
    L_core = N**2 / (lg / (MU0 * Ac) + le / (MU0 * mu_r * Ac))
    # simple 2D fringing factor: F = 1 + (lg/c) ln(2*G/lg), G = half window height
    F = 1 + (lg / core.c) * np.log(2 * core.wh / 2 / lg)
    return L_gap, L_core, L_core * F


# ------------------------------------------------------------------- plots
def plot(res, core, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri

    n, t = res["nodes"], res["tris"]
    tri = mtri.Triangulation(n[:, 0] * 1e3, n[:, 1] * 1e3, t)
    R = core.rects()
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))

    # |B| on elements, restricted to a zoom around the core
    h = ax[0].tripcolor(tri, facecolors=res["B"] * 1e3, cmap="viridis")
    ax[0].set_title("|B| (mT)")
    fig.colorbar(h, ax=ax[0], shrink=0.8)

    # flux lines = contours of Az
    ax[1].tricontour(tri, res["A"], levels=30, colors="k", linewidths=0.7)
    ax[1].set_title("Flux lines (contours of $A_z$)")

    for a in ax:
        for k, col in (("core", "w"), ("win_l", "r"), ("win_r", "b"), ("gap", "orange")):
            r = R[k]
            a.plot(np.array([r[0], r[1], r[1], r[0], r[0]]) * 1e3,
                   np.array([r[2], r[2], r[3], r[3], r[2]]) * 1e3,
                   color=col if a is ax[0] else {"w": "gray"}.get(col, col), lw=1)
        lim = (core.W / 2 + 15e-3) * 1e3
        a.set_xlim(-lim, lim)
        a.set_ylim(-(core.H / 2 + 15e-3) * 1e3, (core.H / 2 + 15e-3) * 1e3)
        a.set_aspect("equal")
        a.set_xlabel("x (mm)")
        a.set_ylabel("y (mm)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
