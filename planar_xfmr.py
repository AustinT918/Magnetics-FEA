"""2D (x-z cross-section) magnetostatic model of a planar transformer.

Core: TDK/EPCOS ELP 32/6/20 + I 32/3/20 (N87). Windings: PCB copper layers in the window.
Current flows along y (out of plane), depth = core depth. Az formulation, linear triangles,
two windings 'P' and 'S' solved by superposition -> inductance matrix L11, L22, M.

Limits: end-turn (3D) leakage and fringing outside the core depth are not included;
low-frequency (uniform current density in each layer); linear core permeability.
Units: SI.
"""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import gmsh

from fea2d import MU0, inside


# ----------------------------------------------------------------- geometry
@dataclass
class ELP32:
    """ELP 32/6/20 (E) + I 32/3/20 (plate). Window bottom is z = 0, x = 0 at the center leg.

    Dimensions inferred from the datasheet tolerances table (31.75, 25.4, 20.35, 6.35, 3.2)
    and cross-checked: Ae = 6.35 x 20.35 = 129 mm^2 (datasheet 130), mean path = 41.4 mm
    (datasheet 41.4). Verify against the drawing before relying on small differences.
    """
    length: float = 31.75e-3
    depth: float = 20.35e-3
    center: float = 6.35e-3
    window_w: float = 9.525e-3
    window_h: float = 3.2e-3
    base: float = 3.15e-3        # E back thickness (6.35 total - 3.2 legs)
    plate: float = 3.2e-3        # I plate thickness
    gap: float = 0.0             # air gap between the E legs and the I plate (all three legs)
    le: float = 41.4e-3          # datasheet effective path length (E + I)

    @property
    def x_c(self):  return self.center / 2
    @property
    def x_w(self):  return self.center / 2 + self.window_w          # outer edge of window
    @property
    def x_e(self):  return self.length / 2
    @property
    def Ae(self):   return self.center * self.depth


@dataclass
class Layer:
    winding: str       # 'P' or 'S'
    turns: float       # turns carried by this layer (series connection within a winding)
    t_cu: float
    z0: float = 0.0
    z1: float = 0.0
    x0: float = 0.0
    x1: float = 0.0    # conductor block in the right window; left window is the mirror image


def make_stack(core, order, turns_per_layer=1, t_cu=70e-6, t_d=0.2e-3, clearance=0.5e-3):
    """PCB stack from bottom to top. order = e.g. 'PPPPSSSS'. Centered in the window height.
    turns_per_layer: number or dict {'P': n, 'S': n}. t_d: dielectric thickness between layers
    (number, or list of len(order)-1)."""
    n = len(order)
    tds = [t_d] * (n - 1) if np.isscalar(t_d) else list(t_d)
    tpl = turns_per_layer if isinstance(turns_per_layer, dict) else {k: turns_per_layer for k in set(order)}
    height = n * t_cu + sum(tds)
    if height > core.window_h:
        raise ValueError(f"stack height {height*1e3:.2f} mm exceeds window height {core.window_h*1e3:.2f} mm")
    z = (core.window_h - height) / 2
    layers = []
    for i, w in enumerate(order):
        layers.append(Layer(w, tpl[w], t_cu, z, z + t_cu, core.x_c + clearance, core.x_w - clearance))
        z += t_cu + (tds[i] if i < n - 1 else 0.0)
    return layers


def windings(layers):
    return sorted({L.winding for L in layers})


def turns(layers, w):
    return sum(L.turns for L in layers if L.winding == w)


# --------------------------------------------------------------------- mesh
def make_mesh(core, layers, h_cond=0.05e-3, h_far=0.5e-3, margin=15e-3, traces=None):
    """traces: optional list of right-window conductor rectangles (x0, x1, z0, z1); each is
    mirrored into the left window. Default: one rectangle per layer."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("planar")
    occ = gmsh.model.occ

    def rect(x0, x1, z0, z1):
        return occ.addRectangle(x0, z0, 0, x1 - x0, z1 - z0)

    xe, wh = core.x_e, core.window_h
    z_top = wh + core.gap + core.plate                 # top surface of the I plate
    air = rect(-xe - margin, xe + margin, -core.base - margin, z_top + margin)
    E = rect(-xe, xe, -core.base, wh)
    WL = rect(-core.x_w, -core.x_c, 0, wh)
    WR = rect(core.x_c, core.x_w, 0, wh)
    E_cut, _ = occ.cut([(2, E)], [(2, WL), (2, WR)], removeTool=True)
    plate = rect(-xe, xe, wh + core.gap, z_top)        # lifted by the air gap
    cond = []
    rects_r = traces if traces is not None else [(L.x0, L.x1, L.z0, L.z1) for L in layers]
    for (cx0, cx1, cz0, cz1) in rects_r:
        cond.append(rect(cx0, cx1, cz0, cz1))
        cond.append(rect(-cx1, -cx0, cz0, cz1))
    occ.fragment([(2, air)], [(2, t) for _, t in E_cut] + [(2, plate)] + [(2, c) for c in cond])
    occ.synchronize()

    z_lo = min(L.z0 for L in layers) - 0.15e-3
    z_hi = max(L.z1 for L in layers) + 0.15e-3
    f = gmsh.model.mesh.field
    f.add("Box", 1)
    for k, v in dict(VIn=h_cond, VOut=h_far, XMin=-core.x_w, XMax=core.x_w, YMin=z_lo, YMax=z_hi,
                     ZMin=-1, ZMax=1, Thickness=1.0e-3).items():
        f.setNumber(1, k, v)
    fields = [1]
    if core.gap > 0:                                   # fine mesh across the gap above each leg
        h_g = min(h_far, max(core.gap / 3, 3e-6))
        for k, (gx0, gx1) in enumerate([(-core.x_c, core.x_c), (core.x_w, xe), (-xe, -core.x_w)]):
            tag = 2 + k
            f.add("Box", tag)
            for key, v in dict(VIn=h_g, VOut=h_far, XMin=gx0, XMax=gx1, YMin=wh - 0.1e-3,
                               YMax=wh + core.gap + 0.1e-3, ZMin=-1, ZMax=1, Thickness=0.5e-3).items():
                f.setNumber(tag, key, v)
            fields.append(tag)
    f.add("Min", 9)
    f.setNumbers(9, "FieldsList", fields)
    f.setAsBackgroundMesh(9)
    for opt in ("Mesh.MeshSizeFromPoints", "Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromCurvature"):
        gmsh.option.setNumber(opt, 0)
    gmsh.model.mesh.generate(2)

    tags, coords, _ = gmsh.model.mesh.getNodes()
    tags = np.asarray(tags, dtype=np.int64)
    order = np.argsort(tags)
    tags, coords = tags[order], coords.reshape(-1, 3)[order]
    remap = np.full(tags.max() + 1, -1, dtype=np.int64)
    remap[tags] = np.arange(len(tags))
    tris = []
    for _, ent in gmsh.model.getEntities(2):
        types, _, nodes = gmsh.model.mesh.getElements(2, ent)
        for t, n in zip(types, nodes):
            if t == 2:
                tris.append(remap[np.asarray(n, dtype=np.int64).reshape(-1, 3)])
    tris = np.vstack(tris)
    gmsh.finalize()
    return coords[:, :2], tris, (-xe - margin, xe + margin, -core.base - margin, z_top + margin)


# ------------------------------------------------------------------- solver
def solve(core, layers, mu_core=1450.0, **mesh_kw):
    """mu_core = 1450 is the datasheet effective permeability (AL = 5700 nH with the E+I
    mating gap lumped in). Use ~2200 (N87 initial) with an explicit gap if you prefer."""
    nodes, tris, box = make_mesh(core, layers, **mesh_kw)
    cen = nodes[tris].mean(axis=1)
    wh = core.window_h

    win_l = (-core.x_w, -core.x_c, 0, wh)
    win_r = (core.x_c, core.x_w, 0, wh)
    in_E = inside(cen, (-core.x_e, core.x_e, -core.base, wh)) & ~inside(cen, win_l) & ~inside(cen, win_r)
    in_I = inside(cen, (-core.x_e, core.x_e, wh + core.gap, wh + core.gap + core.plate))
    in_core = in_E | in_I

    nu = np.full(len(tris), 1.0 / MU0)
    nu[in_core] = 1.0 / (MU0 * mu_core)

    x, z = nodes[tris, 0], nodes[tris, 1]
    b = np.stack([z[:, 1] - z[:, 2], z[:, 2] - z[:, 0], z[:, 0] - z[:, 1]], 1)
    c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)
    area = 0.5 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    assert np.all(area > 0)

    # element masks for each layer: (right window, left window)
    pad = 1e-9
    masks = []
    for L in layers:
        mr = inside(cen, (L.x0 - pad, L.x1 + pad, L.z0 - pad, L.z1 + pad))
        ml = inside(cen, (-L.x1 - pad, -L.x0 + pad, L.z0 - pad, L.z1 + pad))
        masks.append((ml, mr))

    Ke = (nu / (4 * area))[:, None, None] * (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :])
    rows = np.repeat(tris, 3, axis=1).ravel()
    cols = np.tile(tris, (1, 3)).ravel()
    K = sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(len(nodes),) * 2).tocsr()

    names = windings(layers)
    F = np.zeros((len(nodes), len(names)))
    for j, w in enumerate(names):
        for L, (ml, mr) in zip(layers, masks):
            if L.winding != w:
                continue
            for m, sgn in ((ml, +1.0), (mr, -1.0)):          # +y current in left, -y in right
                Jm = sgn * L.turns / area[m].sum()             # A/m^2 per ampere
                F[:, j] += np.bincount(tris[m].ravel(), weights=np.repeat(Jm * area[m] / 3.0, 3),
                                       minlength=len(nodes))

    tol = 1e-9
    bnd = (np.isclose(nodes[:, 0], box[0], atol=tol) | np.isclose(nodes[:, 0], box[1], atol=tol) |
           np.isclose(nodes[:, 1], box[2], atol=tol) | np.isclose(nodes[:, 1], box[3], atol=tol))
    free = ~bnd
    lu = spla.splu(K[free][:, free].tocsc())
    A = np.zeros((len(nodes), len(names)))
    A[free] = lu.solve(F[free])

    # inductance matrix: lambda_ab = sum over layers of winding a of  n * d * (A_left - A_right)
    d = core.depth
    Lmat = np.zeros((len(names), len(names)))
    for a, wa in enumerate(names):
        for bcol in range(len(names)):
            Ae_ = A[tris, bcol].mean(axis=1)
            lam = 0.0
            for L, (ml, mr) in zip(layers, masks):
                if L.winding == wa:
                    lam += L.turns * d * (np.sum(Ae_[ml] * area[ml]) / area[ml].sum() -
                                          np.sum(Ae_[mr] * area[mr]) / area[mr].sum())
            Lmat[a, bcol] = lam
    return dict(nodes=nodes, tris=tris, A=A, area=area, b=b, c=c, nu=nu, cen=cen, names=names,
                Lmat=Lmat, in_core=in_core, layers=layers, core=core, box=box,
                n_nodes=len(nodes), n_tris=len(tris), mu_core=mu_core)


def field_magnitude(res, currents):
    """|B| per element for winding currents, e.g. {'P': 1.0, 'S': -1.0}."""
    Acomb = sum(res["A"][:, j] * currents.get(w, 0.0) for j, w in enumerate(res["names"]))
    Ae = Acomb[res["tris"]]
    dAdx = (res["b"] * Ae).sum(1) / (2 * res["area"])
    dAdz = (res["c"] * Ae).sum(1) / (2 * res["area"])
    return np.hypot(dAdx, dAdz)


def summarize(res):
    """Primary = 'P', secondary = 'S'. Returns inductances referred to the primary."""
    Lm = res["Lmat"]
    layers = res["layers"]
    Np, Ns = turns(layers, "P"), turns(layers, "S")
    n = Np / Ns
    L11, L22, M = Lm[0, 0], Lm[1, 1], 0.5 * (Lm[0, 1] + Lm[1, 0])
    out = dict(Np=Np, Ns=Ns, n=n, L11=L11, L22=L22, M=M, k=M / np.sqrt(L11 * L22),
               L_m=n * M,                                   # magnetizing, primary side
               L_sc=L11 - M**2 / L22,                       # leakage: short-circuit inductance, primary side
               L_lk1=L11 - n * M, L_lk2_ref=n**2 * L22 - n * M,
               asym=abs(Lm[0, 1] - Lm[1, 0]) / abs(M))
    # leakage by energy with ampere-turn balance: I_p = 1, I_s = -n
    lam_p = Lm[0, 0] * 1 + Lm[0, 1] * (-n)
    lam_s = Lm[1, 0] * 1 + Lm[1, 1] * (-n)
    out["L_lk_energy"] = lam_p * 1 + lam_s * (-n)
    return out


# --------------------------------------------------------------- references
def analytic_leakage_1d(core, layers, t_d_list, width=None):
    """Leakage referred to the primary from the 1D MMF integral (layers fill the window width,
    ideal core, ampere-turn balance): L = 2 mu0 d / b * integral(F^2) dz, with F in A-turns per
    primary ampere. t_d_list: dielectric thicknesses between layers."""
    Np, Ns = turns(layers, "P"), turns(layers, "S")
    b = width if width else core.window_w
    F, integral = 0.0, 0.0
    for i, L in enumerate(layers):
        dF = L.turns if L.winding == "P" else -L.turns * Np / Ns
        F1 = F + dF
        integral += L.t_cu * (F * F + F * F1 + F1 * F1) / 3.0
        if i < len(layers) - 1:
            integral += F1 * F1 * t_d_list[i]
        F = F1
    return 2 * MU0 * core.depth / b * integral


def analytic_magnetizing(core, mu_core, Np):
    """Reluctance model: core path le plus the gap crossed twice (center leg, then outer legs),
    no fringing. FEA includes fringing and gives a higher L for larger gaps."""
    R = core.le / (MU0 * mu_core * core.Ae) + 2 * core.gap / (MU0 * core.Ae)
    return Np**2 / R


def calibrate_mu(core, layers, AL, mu_ref=1450.0, **mesh_kw):
    """Core permeability that reproduces the datasheet AL (L = AL*N^2) in this 2D model.
    L_m is proportional to mu for a linear core, so one solve is enough. The result lumps the
    E/I mating gap into the permeability. It differs from the datasheet mu_e because the real
    flux path hugs the inner corners and is shorter than the IEC effective length le."""
    res = solve(core, layers, mu_core=mu_ref, **mesh_kw)
    s = summarize(res)
    return mu_ref * AL * s["Np"] ** 2 / s["L_m"]


# -------------------------------------------------------------------- plots
def plot(res, path, currents, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri

    core, layers = res["core"], res["layers"]
    n, t = res["nodes"], res["tris"]
    tri = mtri.Triangulation(n[:, 0] * 1e3, n[:, 1] * 1e3, t)
    B = field_magnitude(res, currents) * 1e3

    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw=dict(width_ratios=[1.3, 1]))
    wh = core.window_h
    h0 = ax[0].tripcolor(tri, facecolors=B, cmap="viridis", vmin=0, vmax=np.percentile(B, 99.5))
    ax[0].set_xlim(-(core.x_e + 3e-3) * 1e3, (core.x_e + 3e-3) * 1e3)
    ax[0].set_ylim(-(core.base + 2e-3) * 1e3, (wh + core.gap + core.plate + 2e-3) * 1e3)
    ax[0].set_title(f"|B| (mT) {title}")
    fig.colorbar(h0, ax=ax[0], shrink=0.8)

    h1 = ax[1].tripcolor(tri, facecolors=B, cmap="viridis", vmin=0, vmax=np.percentile(B, 99.5))
    ax[1].set_xlim((core.x_c - 0.3e-3) * 1e3, (core.x_w + 0.3e-3) * 1e3)
    ax[1].set_ylim(-0.3, (wh + 0.3e-3) * 1e3)
    ax[1].set_title("Right window (P red, S blue)")
    for L in layers:
        col = "r" if L.winding == "P" else "b"
        ax[1].plot(np.array([L.x0, L.x1, L.x1, L.x0, L.x0]) * 1e3,
                   np.array([L.z0, L.z0, L.z1, L.z1, L.z0]) * 1e3, color=col, lw=0.8)
    for a in ax:
        a.set_aspect("equal")
        a.set_xlabel("x (mm)")
        a.set_ylabel("z (mm)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)