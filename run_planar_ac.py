"""Frequency-domain results for the ELP 32/6/20 + I 32/3/20 planar transformer (1:1, 4+4 layers)."""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from planar_xfmr import ELP32, make_stack, solve as solve_static, summarize as summarize_static
import planar_ac as ac

core = ELP32()
T_CU, T_D = 70e-6, 0.2e-3
MU_CAL = 1145.0           # permeability that reproduces datasheet AL = 5700 nH (see run_planar_example.py)

# ------------------------------------------------------------------ 1. low-frequency limit
print("1. Low-frequency limit against the static solver (PPPPSSSS, 0.5 mm clearance)")
layers = make_stack(core, "PPPPSSSS", 1, T_CU, T_D, clearance=0.5e-3)
st = summarize_static(solve_static(core, layers, mu_core=MU_CAL, h_cond=0.05e-3))
model = ac.build(core, layers, mu_core=MU_CAL, h_cond=0.05e-3)
s = ac.summarize(model, ac.solve_freq(model, 1e4))
print(f"   10 kHz AC : Lm {s['L_m']*1e6:.3f} uH   Lsc {s['L_sc']*1e9:.2f} nH   L11 {s['L11']*1e6:.3f} uH")
print(f"   static    : Lm {st['L_m']*1e6:.3f} uH   Lsc {st['L_sc']*1e9:.2f} nH   L11 {st['L11']*1e6:.3f} uH")
print("   (L_sc from Z needs omega*Lm >> R2; at 1 kHz the shunt of the magnetizing branch adds 6 nH.)")

# ------------------------------------------------------------------ 2. Dowell check
print("\n2. Winding AC/DC resistance factor against Dowell (layers fill the window, mu_r = 1e5, balanced currents)")
for order, m in (("PPPPSSSS", 4), ("PSPSPSPS", 1)):
    lay = make_stack(core, order, 1, T_CU, T_D, clearance=0.0)
    mod = ac.build(core, lay, mu_core=1e5, h_cond=0.03e-3)
    print(f"   {order} (m = {m} layers per portion)")
    for f in (1e5, 3e5, 1e6):
        sol = ac.solve_freq(mod, f)
        fr = ac.balanced_resistance_factor(mod, sol, 1.0)
        dw = ac.dowell_FR(m, T_CU, ac.skin_depth(f))
        print(f"     {f/1e3:6.0f} kHz  FEA {fr['P']:.4f}   Dowell {dw:.4f}   diff {100*(fr['P']/dw-1):+.2f} %")

# ------------------------------------------------------------------ 3. frequency sweep
FREQS = [1e4, 3e4, 1e5, 2e5, 3e5, 5e5, 1e6]
STACKS = ["PPPPSSSS", "PSSPPSSP", "PSPSPSPS"]
print("\n3. Frequency sweep, calibrated core (mu = %.0f), 0.5 mm clearance to the core" % MU_CAL)
print(f"   {'stack':<9}{'f (kHz)':>8}{'Lm (uH)':>9}{'Lsc (nH)':>10}{'F_R P':>8}{'F_R S':>8}{'R_P in-window (mOhm)':>22}")
data, profile = {}, None
for order in STACKS:
    lay = make_stack(core, order, 1, T_CU, T_D, clearance=0.5e-3)
    mod = ac.build(core, lay, mu_core=MU_CAL, h_cond=0.03e-3)
    rows = []
    for f in FREQS:
        sol = ac.solve_freq(mod, f)
        sm = ac.summarize(mod, sol)
        fr = ac.balanced_resistance_factor(mod, sol, sm["n"])
        rows.append((f, sm["L_m"], sm["L_sc"], fr["P"], fr["S"]))
        print(f"   {order:<9}{f/1e3:8.0f}{sm['L_m']*1e6:9.3f}{sm['L_sc']*1e9:10.2f}{fr['P']:8.3f}{fr['S']:8.3f}"
              f"{fr['P']*mod['R_dc']['P']*1e3:22.2f}")
        if order == "PPPPSSSS" and f == 1e6:
            J = ac.current_density(mod, sol, {"P": 1.0, "S": -sm["n"]})
            sel = np.zeros(len(J), dtype=bool)
            wind = np.full(len(J), "", dtype=object)
            for cd in mod["conds"]:
                if cd["sign"] < 0:
                    sel |= cd["mask"]
                    wind[cd["mask"]] = cd["winding"]
            cen = mod["cen"]
            sel &= (np.abs(cen[:, 0] - 7.9e-3) < 0.5e-3)
            Jdc = 1.0 / (( lay[0].x1 - lay[0].x0) * T_CU)
            profile = (cen[sel, 1] * 1e3, J[sel] / Jdc, wind[sel])
    data[order] = np.array(rows)

# ------------------------------------------------------------------ charts
SURF, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
COL = {"PPPPSSSS": "#257de0", "PSSPPSSP": "#f47230", "PSPSPSPS": "#00b894"}
MK = {"PPPPSSSS": "o", "PSSPPSSP": "s", "PSPSPSPS": "^"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF})


def style(ax, xlabel, ylabel, title):
    ax.set_xscale("log")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11, color=INK)


fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
for order in STACKS:
    d = data[order]
    axs[0].plot(d[:, 0] / 1e3, d[:, 2] * 1e9, color=COL[order], lw=2, marker=MK[order], ms=8,
                markeredgecolor=SURF, markeredgewidth=1.5, label=order)
    axs[1].plot(d[:, 0] / 1e3, d[:, 3], color=COL[order], lw=2, marker=MK[order], ms=8,
                markeredgecolor=SURF, markeredgewidth=1.5, label=order)
style(axs[0], "Frequency (kHz)", "Total leakage L_sc, primary-referred (nH)", "Leakage inductance vs frequency")
style(axs[1], "Frequency (kHz)", "AC/DC resistance factor, primary winding", "Winding resistance vs frequency (loaded)")
axs[0].set_yscale("log")
axs[1].set_yscale("log")
for ax in axs:
    ax.legend(frameon=False, loc="best", fontsize=9)
from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
for ax in axs:
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
axs[0].yaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100]))
axs[1].yaxis.set_major_locator(FixedLocator([1, 1.5, 2, 3]))
for ax in axs:
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
fig.tight_layout()
fig.savefig("planar_ac_sweep.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.6))
z, j, w = profile
for name, col, mk in (("P", COL["PPPPSSSS"], "o"), ("S", COL["PSSPPSSP"], "s")):
    m = w == name
    ax.scatter(z[m], j[m], s=14, color=col, marker=mk, label=f"{name} layers", edgecolors="none")
ax.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for sp_ in ("top", "right"):
    ax.spines[sp_].set_visible(False)
ax.set_xlabel("Height in the window, z (mm)")
ax.set_ylabel("|J| / DC current density")
ax.set_title("Current crowding at 1 MHz, PPPPSSSS, 1 A balanced", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig("planar_ac_current_density.png", dpi=150)
plt.close(fig)
print("\nsaved planar_ac_sweep.png, planar_ac_current_density.png")
