"""Frequency-domain (eddy-current) extension of the planar transformer model.

Phasor Az (e^{j w t}) in the x-z cross-section, current along y:
    div( nu grad A ) = -J,    J = sigma * ( e_c - j w A )   inside conductor c
e_c = -dV/dy is the (uniform) electric-potential field of conductor c, an extra unknown fixed by
the constraint  integral(J dA) = I_c  (each trace carries its winding's current; left window +y,
right window -y). Every turn is its own trace, so skin and proximity effects appear in the
current density of the traces. Output: impedance matrix Z(f) of the windings (in-window
conductor sections only), L(f), R(f), and winding loss.

Not included: end turns (3D), capacitance, core eddy currents. The core permeability is a fixed
complex number mu' - j mu'' (use the datasheet value at your frequency), not a B-H curve.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fea2d import inside
from planar_xfmr import ELP32, Layer, make_stack, make_mesh, windings, turns, MU0

SIGMA_CU = 5.8e7          # S/m at 20 C. About 4.4e7 at 100 C.


def skin_depth(f, sigma=SIGMA_CU):
    return 1.0 / np.sqrt(np.pi * f * MU0 * sigma)


def make_traces(layers, spacing=0.2e-3):
    """One rectangle per turn. A layer with n turns is split into n traces of equal width
    separated by `spacing`. Each trace carries the winding current."""
    traces = []
    for i, L in enumerate(layers):
        n = int(round(L.turns))
        if abs(n - L.turns) > 1e-9:
            raise ValueError("AC model needs an integer number of turns per layer")
        w = ((L.x1 - L.x0) - (n - 1) * spacing) / n
        for k in range(n):
            x0 = L.x0 + k * (w + spacing)
            traces.append(dict(layer=i, winding=L.winding, x0=x0, x1=x0 + w, z0=L.z0, z1=L.z1))
    return traces


def build(core, layers, mu_core=1145.0, sigma=SIGMA_CU, spacing=0.2e-3, **mesh_kw):
    """Mesh the cross-section and assemble all frequency-independent matrices."""
    traces = make_traces(layers, spacing)
    nodes, tris, box = make_mesh(core, layers, traces=[(t["x0"], t["x1"], t["z0"], t["z1"]) for t in traces],
                                 **mesh_kw)
    cen = nodes[tris].mean(axis=1)
    wh = core.window_h
    win_l = (-core.x_w, -core.x_c, 0, wh)
    win_r = (core.x_c, core.x_w, 0, wh)
    in_E = inside(cen, (-core.x_e, core.x_e, -core.base, wh)) & ~inside(cen, win_l) & ~inside(cen, win_r)
    in_I = inside(cen, (-core.x_e, core.x_e, wh + core.gap, wh + core.gap + core.plate))
    in_core = in_E | in_I

    nu = np.full(len(tris), 1.0 / MU0, dtype=complex)
    nu[in_core] = 1.0 / (MU0 * mu_core)

    x, z = nodes[tris, 0], nodes[tris, 1]
    b = np.stack([z[:, 1] - z[:, 2], z[:, 2] - z[:, 0], z[:, 0] - z[:, 1]], 1)
    c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)
    area = 0.5 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    assert np.all(area > 0)

    # conductors: left window carries +y current, right window -y
    pad = 1e-9
    conds = []
    for t in traces:
        ml = inside(cen, (-t["x1"] - pad, -t["x0"] + pad, t["z0"] - pad, t["z1"] + pad))
        mr = inside(cen, (t["x0"] - pad, t["x1"] + pad, t["z0"] - pad, t["z1"] + pad))
        conds.append(dict(mask=ml, winding=t["winding"], sign=+1.0, trace=t))
        conds.append(dict(mask=mr, winding=t["winding"], sign=-1.0, trace=t))
    nN, nC = len(nodes), len(conds)

    Ke = (nu / (4 * area))[:, None, None] * (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :])
    rows = np.repeat(tris, 3, axis=1).ravel()
    cols = np.tile(tris, (1, 3)).ravel()
    K = sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(nN, nN)).tocsr()

    any_c = np.zeros(len(tris), dtype=bool)
    for cd in conds:
        any_c |= cd["mask"]
    Me = (sigma * area[any_c] / 12.0)[:, None, None] * (np.ones((3, 3)) + np.eye(3))[None]
    tc = tris[any_c]
    Ms = sp.coo_matrix((Me.ravel(), (np.repeat(tc, 3, axis=1).ravel(), np.tile(tc, (1, 3)).ravel())),
                       shape=(nN, nN)).tocsr()

    qr, qc, qd = [], [], []
    area_c = np.zeros(nC)
    for j, cd in enumerate(conds):
        m = cd["mask"]
        qr.append(tris[m].ravel())
        qc.append(np.full(3 * m.sum(), j))
        qd.append(np.repeat(area[m] / 3.0, 3))
        area_c[j] = area[m].sum()
    Q = sp.coo_matrix((np.concatenate(qd), (np.concatenate(qr), np.concatenate(qc))), shape=(nN, nC)).tocsr()

    tol = 1e-9
    bnd = (np.isclose(nodes[:, 0], box[0], atol=tol) | np.isclose(nodes[:, 0], box[1], atol=tol) |
           np.isclose(nodes[:, 1], box[2], atol=tol) | np.isclose(nodes[:, 1], box[3], atol=tol))
    free = ~bnd
    names = windings(layers)
    # DC resistance of the in-window sections (each turn: one left and one right trace of length depth)
    R_dc = {w: sum(core.depth / (sigma * (cd["trace"]["x1"] - cd["trace"]["x0"]) *
                                 (cd["trace"]["z1"] - cd["trace"]["z0"]))
                   for cd in conds if cd["winding"] == w) for w in names}
    return dict(core=core, layers=layers, nodes=nodes, tris=tris, area=area, conds=conds, K=K, Ms=Ms,
                Q=Q, area_c=area_c, free=free, names=names, sigma=sigma, R_dc=R_dc,
                n_nodes=nN, n_tris=len(tris), mu_core=mu_core, in_core=in_core, b=b, c=c, cen=cen)


def solve_freq(model, f):
    """Solve at frequency f for unit current in each winding. Returns Z (nw x nw) and fields."""
    m = model
    w = 2 * np.pi * f
    sig, fr = m["sigma"], m["free"]
    Qf = m["Q"][fr]
    Kc = (m["K"] + 1j * w * m["Ms"]).tocsr()[fr][:, fr]
    top = sp.hstack([Kc, -sig * Qf])
    bot = sp.hstack([-1j * w * sig * Qf.T, sp.diags(sig * m["area_c"])])
    lu = spla.splu(sp.vstack([top, bot]).tocsc())

    nf, nC, nw = int(fr.sum()), len(m["conds"]), len(m["names"])
    rhs = np.zeros((nf + nC, nw), dtype=complex)
    for j, cd in enumerate(m["conds"]):
        rhs[nf + j, m["names"].index(cd["winding"])] = cd["sign"]
    x = lu.solve(rhs)
    A = np.zeros((m["n_nodes"], nw), dtype=complex)
    A[fr] = x[:nf]
    e = x[nf:]
    Z = np.zeros((nw, nw), dtype=complex)
    d = m["core"].depth
    for j, cd in enumerate(m["conds"]):
        Z[m["names"].index(cd["winding"])] += d * cd["sign"] * e[j]
    return dict(f=f, Z=Z, A=A, e=e)


def sweep(model, freqs, keep=()):
    out = []
    for f in freqs:
        s = solve_freq(model, f)
        if f not in keep:
            s["A"], s["e"] = None, None
        out.append(s)
    return out


def winding_loss(model, sol, currents):
    """Copper loss per winding (W, peak-phasor convention P = 1/2 int |J|^2/sigma) for the given
    complex winding currents, e.g. {'P': 1, 'S': -1}. Needs a solution that kept its fields."""
    m = model
    w = 2 * np.pi * sol["f"]
    names = m["names"]
    A = sum(sol["A"][:, j] * currents.get(n, 0.0) for j, n in enumerate(names))
    e = sum(sol["e"][:, j] * currents.get(n, 0.0) for j, n in enumerate(names))
    P = {n: 0.0 for n in names}
    d, sig = m["core"].depth, m["sigma"]
    for j, cd in enumerate(m["conds"]):
        mask = cd["mask"]
        Ji = sig * (e[j] - 1j * w * A[m["tris"][mask]])
        integ = m["area"][mask] / 12.0 * (np.sum(np.abs(Ji) ** 2, axis=1) + np.abs(Ji.sum(axis=1)) ** 2)
        P[cd["winding"]] += 0.5 * d * integ.sum() / sig
    return P


def current_density(model, sol, currents):
    """|J| per element (A/m^2, zero outside conductors) for given winding currents."""
    m = model
    w = 2 * np.pi * sol["f"]
    A = sum(sol["A"][:, j] * currents.get(n, 0.0) for j, n in enumerate(m["names"]))
    e = sum(sol["e"][:, j] * currents.get(n, 0.0) for j, n in enumerate(m["names"]))
    J = np.zeros(len(m["tris"]))
    for j, cd in enumerate(m["conds"]):
        mask = cd["mask"]
        J[mask] = np.abs(m["sigma"] * (e[j] - 1j * w * A[m["tris"][mask]].mean(axis=1)))
    return J


def nodal_current_density(model, sol, currents):
    """Complex J (A/m^2) at the mesh nodes of every conductor element, NaN elsewhere, plus the
    boolean mask of conductor elements. For plotting with smooth shading."""
    m = model
    w = 2 * np.pi * sol["f"]
    A = sum(sol["A"][:, j] * currents.get(n, 0.0) for j, n in enumerate(m["names"]))
    e = sum(sol["e"][:, j] * currents.get(n, 0.0) for j, n in enumerate(m["names"]))
    J = np.full(m["n_nodes"], np.nan, dtype=complex)
    in_cond = np.zeros(len(m["tris"]), dtype=bool)
    for j, cd in enumerate(m["conds"]):
        idx = np.unique(m["tris"][cd["mask"]])
        J[idx] = m["sigma"] * (e[j] - 1j * w * A[idx])
        in_cond |= cd["mask"]
    return J, in_cond


def summarize(model, sol):
    """Impedance-derived quantities at one frequency (primary = 'P', secondary = 'S')."""
    Z = sol["Z"]
    w = 2 * np.pi * sol["f"]
    Np, Ns = turns(model["layers"], "P"), turns(model["layers"], "S")
    n = Np / Ns
    Z11, Z22, Z12 = Z[0, 0], Z[1, 1], 0.5 * (Z[0, 1] + Z[1, 0])
    Zsc = Z11 - Z12**2 / Z22
    return dict(f=sol["f"], n=n, L11=Z11.imag / w, L22=Z22.imag / w, M=Z12.imag / w,
                L_m=n * Z12.imag / w, L_sc=Zsc.imag / w, R_sc=Zsc.real, Z11=Z11, Z22=Z22, Z12=Z12,
                k=(Z12.imag / w) / np.sqrt((Z11.imag / w) * (Z22.imag / w)),
                asym=abs(Z[0, 1] - Z[1, 0]) / abs(Z12))


def balanced_resistance_factor(model, sol, n):
    """AC/DC resistance ratio of each winding with ampere-turn-balanced currents (I_p = 1,
    I_s = -n): the loaded-transformer condition."""
    cur = {"P": 1.0, "S": -n}
    P = winding_loss(model, sol, cur)
    out = {}
    for name in model["names"]:
        I2 = abs(cur[name]) ** 2
        out[name] = (2 * P[name] / I2) / model["R_dc"][name]
    return out


def dowell_FR(m, h, delta):
    """Dowell AC/DC resistance factor of a winding portion of m layers (foil thickness h) in a
    window the layers fill, with the outside field of the portion zero."""
    D = h / delta
    return D * ((np.sinh(2 * D) + np.sin(2 * D)) / (np.cosh(2 * D) - np.cos(2 * D)) +
                (2.0 / 3.0) * (m**2 - 1) * (np.sinh(D) - np.sin(D)) / (np.cosh(D) + np.cos(D)))