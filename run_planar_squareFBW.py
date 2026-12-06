"""1 MHz, +-50 V square wave on the primary, resistive load equal to 1 kW (R_L = V^2/P = 2.5 ohm),
gapped planar transformer (ELP 32/6/20 + I 32/3/20, gap 0.5 mm, 4:4 turns, PPPPSSSS).
Linear model: the square wave is split into odd harmonics, each solved with the AC solver and summed.
Focus: check B_pk = V / (4 f N Ae) against the FEA core flux density."""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from planar_xfmr import ELP32, make_stack
import planar_ac as ac

F0, V, P_LOAD = 1e6, 50.0, 1000.0
RL = V**2 / P_LOAD                       # 2.5 ohm: 50 V rms square wave into 1 kW
HARM = [1, 3, 5, 7, 9, 11, 13, 15]
GAP, T_CU, T_D, CLR, MU, NP = 0.5e-3, 70e-6, 0.2e-3, 0.5e-3, 1145.0, 4
NT = 400

core = ELP32(gap=GAP)
# Stack, bottom to top: P (1 full-width turn), S (2 half-width turns), P (2 half-width turns),
# S (2 half-width turns), P (1 full-width turn). A layer with 2 turns is split into 2 traces of half
# the width, connected in series. 4 primary turns, 4 secondary turns.
lay = make_stack(core, "PSPSP", 1, T_CU, T_D, CLR)
for L_, n_t in zip(lay, (1, 2, 2, 2, 1)):
    L_.turns = n_t
t0 = time.time()
mod = ac.build(core, lay, mu_core=MU, h_cond=0.02e-3, h_far=0.4e-3)
print(f"mesh: {mod['n_nodes']} nodes, {mod['n_tris']} elements ({time.time()-t0:.0f} s)")
sols = []
for k in HARM:
    sols.append(ac.solve_freq(mod, k * F0))
    print(f"  solved harmonic {k:2d} ({k*F0/1e6:.0f} MHz), skin depth {ac.skin_depth(k*F0)*1e6:.0f} um")

Ae_geo, Ae_ds = core.center * core.depth, 130e-6
K = len(HARM)
wk = 2 * np.pi * F0 * np.array(HARM, dtype=float)
Vk = 4 * V / (np.pi * np.array(HARM, dtype=float))       # Fourier amplitudes of the +-V square wave

# phase factor so that x(t) = Re sum( (-j) X_k e^{j k w t} ): a real phasor V_k is a sine, as in a square wave
wt = 2 * np.pi * np.arange(NT) / NT
Ph = (-1j) * np.exp(1j * np.outer(np.array(HARM, dtype=float), wt))      # (K, NT)
t_us = wt / (2 * np.pi) / F0 * 1e6

# ---------------------------------------------------------------- circuit-level solution per harmonic
IPL, ISL, VSL, IPO = (np.zeros(K, dtype=complex) for _ in range(4))
Z11 = np.zeros(K, dtype=complex); Z22 = Z11.copy(); Z12 = Z11.copy()
for i, s in enumerate(sols):
    Z = s["Z"]
    Z11[i], Z22[i], Z12[i] = Z[0, 0], Z[1, 1], 0.5 * (Z[0, 1] + Z[1, 0])
    IPL[i] = Vk[i] / (Z11[i] - Z12[i] ** 2 / (Z22[i] + RL))
    ISL[i] = -Z12[i] * IPL[i] / (Z22[i] + RL)
    VSL[i] = -RL * ISL[i]
    IPO[i] = Vk[i] / Z11[i]

ts = lambda ph: (ph @ Ph).real                           # time series from harmonic phasors
vP_t = ts(Vk.astype(complex))
iP_t, iS_t, vS_t, iP0_t = ts(IPL), ts(ISL), ts(VSL), ts(IPO)

L11, L22, Mu = Z11.imag / wk, Z22.imag / wk, Z12.imag / wk       # self and mutual inductance per harmonic
Lsc = L11 - Mu**2 / L22                                          # short-circuit leakage, primary-referred
print("\nInductances from the impedance matrix (4:4, n = 1, in-window conductors):")
print(f"{'k':>3}{'f (MHz)':>9}{'L11 (uH)':>10}{'L22 (uH)':>10}{'Lm=M (uH)':>11}{'Llk_sc (nH)':>12}{'Llk_p (nH)':>11}{'Llk_s (nH)':>11}{'k_c':>8}")
for i, k in enumerate(HARM):
    print(f"{k:3d}{k*F0/1e6:9.0f}{L11[i]*1e6:10.4f}{L22[i]*1e6:10.4f}{Mu[i]*1e6:11.4f}{Lsc[i]*1e9:12.1f}"
          f"{(L11[i]-Mu[i])*1e9:11.1f}{(L22[i]-Mu[i])*1e9:11.1f}{Mu[i]/np.sqrt(L11[i]*L22[i]):8.5f}")
print("Lm = M (n = 1); Llk_sc = L11 - M^2/L22 (secondary shorted); Llk_p, Llk_s = T-model split (L11-M, L22-M).")

print(f"\nLoad R_L = {RL:.2f} ohm (1 kW at 50 V rms). Harmonics 1..{HARM[-1]} of a +-{V:.0f} V square wave.")
print(f"{'k':>3}{'V_k (V)':>9}{'|I_P| (A)':>10}{'|I_S| (A)':>10}{'|V_S| (V)':>10}{'|Im| (A)':>9}")
for i, k in enumerate(HARM):
    print(f"{k:3d}{Vk[i]:9.2f}{abs(IPL[i]):10.2f}{abs(ISL[i]):10.2f}{abs(VSL[i]):10.2f}{abs(IPL[i]+ISL[i]):9.3f}")
rms = lambda x: np.sqrt(np.mean(x**2))
P_in = 0.5 * np.sum((Vk * np.conj(IPL)).real)
P_out = 0.5 * np.sum(np.abs(VSL) ** 2) / RL
print(f"\nLoaded: I_P peak {np.abs(iP_t).max():.1f} A, rms {rms(iP_t):.1f} A;  I_S peak {np.abs(iS_t).max():.1f} A, rms {rms(iS_t):.1f} A")
print(f"        V_out peak {np.abs(vS_t).max():.1f} V, rms {rms(vS_t):.1f} V ;  P_out = {P_out:.0f} W, P_in = {P_in:.0f} W")
print(f"        magnetizing current (I_P + I_S) peak {np.abs(ts(IPL+ISL)).max():.2f} A")

loss = {"P": 0.0, "S": 0.0}
for i, s in enumerate(sols):
    L = ac.winding_loss(mod, s, {"P": IPL[i], "S": ISL[i]})
    loss["P"] += L["P"]; loss["S"] += L["S"]
print(f"        in-window copper loss through harmonic {HARM[-1]}: P {loss['P']:.1f} W, S {loss['S']:.1f} W, total "
      f"{loss['P']+loss['S']:.1f} W (lower bound: the mesh does not resolve the skin depth above ~5 MHz)")
print(f"        efficiency, in-window copper only: {100*P_out/(P_out+loss['P']+loss['S']):.1f} %")

# ---------------------------------------------------------------- field in the core
tris, area, cen, b, c = mod["tris"], mod["area"], mod["cen"], mod["b"], mod["c"]
inc = mod["in_core"]


def fields(IP, IS):
    Bx = np.zeros((len(area), K), dtype=complex); Bz = np.zeros_like(Bx)
    for i, s in enumerate(sols):
        A = s["A"][:, 0] * IP[i] + s["A"][:, 1] * IS[i]
        Ae_ = A[tris]
        Bz[:, i] = (b * Ae_).sum(1) / (2 * area)
        Bx[:, i] = -(c * Ae_).sum(1) / (2 * area)
    return Bx, Bz


BxL, BzL = fields(IPL, ISL)
BxO, BzO = fields(IPO, np.zeros(K, dtype=complex))


def slab_mean(comp, mask):
    return (comp[mask] * area[mask, None]).sum(0) / area[mask].sum()


x, z = cen[:, 0], cen[:, 1]
leg = inc & (np.abs(x) < core.x_c) & (z > 1e-3) & (z < 2.2e-3)
outer = inc & (x > core.x_w) & (z > 1e-3) & (z < 2.2e-3)
base = inc & (x > 7e-3) & (x < 9e-3) & (z < 0)
plate = inc & (x > 7e-3) & (x < 9e-3) & (z > core.window_h + core.gap)

# circuit-predicted core flux: V_m = V_P - (Z11 - Z12) I_P is the voltage on the mutual branch
Vm = Vk - (Z11 - Z12) * IPL
Bpred = Vm / (1j * wk * NP * Ae_geo)
Bideal = Vk / (1j * wk * NP * Ae_geo)                    # ideal terminal voltage, no drop (truncated series)
Bleg_L, Bleg_O = slab_mean(BzL, leg), slab_mean(BzO, leg)
sgn = np.sign((Bleg_L[0] / Bpred[0]).real)               # global field orientation convention only
Bleg_L, Bleg_O = sgn * Bleg_L, sgn * Bleg_O
BxL, BzL, BxO, BzO = sgn * BxL, sgn * BzL, sgn * BxO, sgn * BzO
Bpk = lambda ph: np.abs(ts(ph)).max()

B_formula = V / (4 * F0 * NP * Ae_geo)
B_formula_ds = V / (4 * F0 * NP * Ae_ds)
print("\n=== B_pk = V / (4 f N Ae), V = 50 V, f = 1 MHz, N = 4 ===")
print(f"formula, Ae = {Ae_geo*1e6:.1f} mm2 (geometry): {B_formula*1e3:.3f} mT      Ae = 130 mm2 (datasheet): {B_formula_ds*1e3:.3f} mT")
print(f"same ideal waveform truncated at harmonic {HARM[-1]}      : {Bpk(Bideal)*1e3:.3f} mT")
print(f"{'':<46}{'B_pk (mT)':>10}{'/ formula':>11}{'/ truncated':>12}")
rows = [("FEA center leg, secondary open", Bpk(Bleg_O)),
        ("FEA center leg, 1 kW load", Bpk(Bleg_L)),
        ("circuit: V_m = V_P - (Z11-Z12) I_P, 1 kW load", Bpk(Bpred)),
        ("FEA base (x = 8 mm), 1 kW load", Bpk(slab_mean(BxL, base))),
        ("FEA I plate (x = 8 mm), 1 kW load", Bpk(slab_mean(BxL, plate))),
        ("FEA outer leg, 1 kW load", Bpk(slab_mean(BzL, outer)))]
for name, val in rows:
    print(f"{name:<46}{val*1e3:10.3f}{val/B_formula:11.3f}{val/Bpk(Bideal):12.3f}")
print(f"\nVolt-seconds seen by the core: V_eff = 4 f N Ae B_pk  ->  open {4*F0*NP*Ae_geo*Bpk(Bleg_O):.1f} V, "
      f"1 kW load {4*F0*NP*Ae_geo*Bpk(Bleg_L):.1f} V  (terminal voltage 50 V)")
print("\nPer-harmonic check, FEA center-leg B vs V_m/(j w N Ae), 1 kW load:")
print(f"{'k':>3}{'|B_FEA| (mT)':>14}{'|B_pred| (mT)':>15}{'ratio':>8}{'phase diff (deg)':>18}")
for i, k in enumerate(HARM):
    r = Bleg_L[i] / Bpred[i]
    print(f"{k:3d}{abs(Bleg_L[i])*1e3:14.4f}{abs(Bpred[i])*1e3:15.4f}{abs(r):8.3f}{np.degrees(np.angle(r)):18.2f}")

# local peaks over one period, core elements
def element_peaks(Bx, Bz, mask):
    idx = np.where(mask)[0]
    out = np.zeros(len(area))
    for s in range(0, len(idx), 30000):
        ii = idx[s:s + 30000]
        bx = (Bx[ii] @ Ph).real; bz = (Bz[ii] @ Ph).real
        out[ii] = np.hypot(bx, bz).max(axis=1)
    return out


allm = np.ones(len(area), dtype=bool)
pkL, pkO = element_peaks(BxL, BzL, allm), element_peaks(BxO, BzO, allm)
for name, pk in (("1 kW load", pkL), ("open", pkO)):
    a = pk[inc]; o = np.argsort(a); cw = np.cumsum(area[inc][o]) / area[inc].sum()
    print(f"local peak |B(t)| in the core, {name:<9}: median {a[o][np.searchsorted(cw,0.5)]*1e3:5.1f} mT, "
          f"p99 {a[o][np.searchsorted(cw,0.99)]*1e3:5.1f} mT, p99.9 {a[o][np.searchsorted(cw,0.999)]*1e3:5.1f} mT, "
          f"max {a.max()*1e3:5.1f} mT")

# ---------------------------------------------------------------- charts
SURF, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF})
tri_ideal = np.where(t_us < 0.5, -B_formula + 2 * B_formula * t_us / 0.5, B_formula - 2 * B_formula * (t_us - 0.5) / 0.5)

fig, axs = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw=dict(height_ratios=[1, 2]))
axs[0].plot(t_us, vP_t, color=INK2, lw=2, label="primary voltage (harmonics 1 to 15)")
axs[0].set_ylabel("Primary voltage (V)")
axs[0].legend(frameon=False, loc="upper right", fontsize=9)
axs[1].plot(t_us, tri_ideal * 1e3, color=INK2, lw=2, ls="--", label=f"V/(4fNAe): peak {B_formula*1e3:.1f} mT")
axs[1].plot(t_us, ts(Bleg_O) * 1e3, color=BLUE, lw=2, label=f"FEA, secondary open: peak {Bpk(Bleg_O)*1e3:.1f} mT")
axs[1].plot(t_us, ts(Bleg_L) * 1e3, color=ORANGE, lw=2, label=f"FEA, 1 kW load: peak {Bpk(Bleg_L)*1e3:.1f} mT")
axs[1].set_ylabel("Center-leg B (mT)")
axs[1].set_xlabel("Time (us), one 1 MHz period")
axs[1].legend(frameon=False, loc="lower right", fontsize=9)
for a in axs:
    a.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)
    for sp_ in ("top", "right"):
        a.spines[sp_].set_visible(False)
axs[0].set_title("+-50 V square wave at 1 MHz: core flux density against the volt-second formula", loc="left", fontsize=11)
fig.tight_layout()
fig.savefig("planar_square_B_FBWwaveform.png", dpi=150)
plt.close(fig)

# peak |J(t)| at the conductor nodes over one period
def peak_J(IP, IS):
    Jk = np.full((mod["n_nodes"], K), np.nan, dtype=complex)
    for i, s_ in enumerate(sols):
        Jk[:, i], in_c = ac.nodal_current_density(mod, s_, {"P": IP[i], "S": IS[i]})
    idx = np.where(~np.isnan(Jk[:, 0]))[0]
    out = np.full(mod["n_nodes"], np.nan)
    for s0 in range(0, len(idx), 20000):
        ii = idx[s0:s0 + 20000]
        out[ii] = np.abs((Jk[ii] @ Ph).real).max(axis=1)
    return out, in_c


JL, in_cond = peak_J(IPL, ISL)
JO, _ = peak_J(IPO, np.zeros(K, dtype=complex))
print(f"peak |J(t)| in the traces: open {np.nanmax(JO)*1e-6:.0f} A/mm2, 1 kW load {np.nanmax(JL)*1e-6:.0f} A/mm2 "
      f"(DC-equivalent at the load peak primary current {np.abs(iP_t).max()/((lay[0].x1-lay[0].x0)*T_CU)*1e-6:.0f} A/mm2)")

from fea2d import MU0
n_ = mod["nodes"]
tri = mtri.Triangulation(n_[:, 0] * 1e3, n_[:, 1] * 1e3, mod["tris"])
x0w, x1w = core.x_c * 1e3, core.x_w * 1e3
zlo, zhi = -0.3, (core.window_h + core.gap) * 1e3 + 0.3
inw = (cen[:, 0] * 1e3 > x0w) & (cen[:, 0] * 1e3 < x1w) & (cen[:, 1] * 1e3 > zlo) & (cen[:, 1] * 1e3 < zhi)
vmax_full = np.percentile(pkL[inc] * 1e3, 99.5)
inw_air = inw & ~inc
vmax_win = max(np.percentile(pkL[inw_air] * 1e3, 99.5), np.percentile(pkO[inw_air] * 1e3, 99.5))
vmax_J = max(np.nanmax(JO), np.nanmax(JL)) * 1e-6
zs = [L.z0 * 1e3 for L in lay] + [L.z1 * 1e3 for L in lay]

fig, axs = plt.subplots(2, 3, figsize=(19, 9), gridspec_kw=dict(width_ratios=[1.5, 1.1, 1.0]), layout="constrained")
for r, (pk, Jn, ttl) in enumerate(((pkO, JO, "secondary open"), (pkL, JL, "1 kW load"))):
    a = axs[r, 0]
    h0 = a.tripcolor(tri, facecolors=pk * 1e3, cmap="Blues", vmin=0, vmax=vmax_full)
    a.set_aspect("equal")
    a.set_xlim(-(core.x_e + 2e-3) * 1e3, (core.x_e + 2e-3) * 1e3)
    a.set_ylim(-(core.base + 1.5e-3) * 1e3, (core.window_h + core.gap + core.plate + 1.5e-3) * 1e3)
    a.add_patch(plt.Rectangle((x0w, zlo), x1w - x0w, zhi - zlo, fill=False, ec=ORANGE, lw=1.5))
    a.set_title(f"Peak |B| over one period, {ttl}", loc="left", fontsize=11)
    a.set_ylabel("z (mm)")
    a = axs[r, 1]
    h1 = a.tripcolor(tri, facecolors=pk * 1e3, cmap="Blues", vmin=0, vmax=vmax_win)
    a.set_aspect("equal"); a.set_xlim(x0w, x1w); a.set_ylim(zlo, zhi)
    a.set_title(f"Window: peak |B|, {ttl}", loc="left", fontsize=11)
    a = axs[r, 2]
    trj = mtri.Triangulation(n_[:, 0] * 1e3, n_[:, 1] * 1e3, mod["tris"][in_cond])
    h2 = a.tripcolor(trj, np.nan_to_num(Jn) * 1e-6, shading="gouraud", cmap="Blues", vmin=0, vmax=vmax_J)
    a.set_xlim(lay[0].x0 * 1e3 - 0.1, lay[0].x1 * 1e3 + 0.6); a.set_ylim(min(zs) - 0.08, max(zs) + 0.08)
    for L in lay:
        a.text(lay[0].x1 * 1e3 + 0.15, 0.5 * (L.z0 + L.z1) * 1e3, L.winding, ha="left", va="center", fontsize=9, color=INK2)
    a.set_title(f"Traces: peak |J|, {ttl}", loc="left", fontsize=11)
    for c_ in range(3):
        axs[r, c_].set_xlabel("x (mm)" if r == 1 else "")
        for sp_ in ("top", "right"):
            axs[r, c_].spines[sp_].set_visible(False)
axs[1, 2].set_xlabel("x across the window (mm), z stretched")
fig.colorbar(h0, ax=axs[:, 0], shrink=0.8).set_label("peak |B| (mT)")
cb = fig.colorbar(h1, ax=axs[:, 1], shrink=0.8, extend="max")
cb.set_label("peak |B| (mT)")
cb.ax.yaxis.set_ticks_position("left"); cb.ax.yaxis.set_label_position("left")
cb.ax.secondary_yaxis("right", functions=(lambda v: v * 1e-3 / MU0, lambda v: v * MU0 * 1e3)).set_ylabel("peak |H| (A/m)")
fig.colorbar(h2, ax=axs[:, 2], shrink=0.8).set_label("peak |J| (A/mm2)")
fig.savefig("planar_square_B_FBWmap.png", dpi=150)
plt.close(fig)
print("\nsaved planar_square_B_FBWwaveform.png, planar_square_B_FBWmap.png")
