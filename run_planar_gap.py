"""Air gap between the E core and the I plate: effect on Lm, leakage and coupling."""
import numpy as np
from planar_xfmr import ELP32, make_stack, solve, summarize, calibrate_mu, plot, MU0

AL = 5700e-9
T_CU, T_D, CLR = 70e-6, 0.2e-3, 0.5e-3
ORDER = "PPPPSSSS"

# Permeability calibrated on the ungapped core (datasheet AL refers to the ungapped E+I set).
core0 = ELP32(gap=0.0)
layers0 = make_stack(core0, ORDER, 1, T_CU, T_D, CLR)
MU = calibrate_mu(core0, layers0, AL)
print(f"Calibrated mu (gap = 0): {MU:.0f}\n")

res0 = solve(core0, layers0, mu_core=MU)
s0 = summarize(res0)
Np = s0["Np"]
R0 = Np**2 / s0["L_m"]                      # core reluctance of the ungapped model (A-turn/Wb per unit)

print(f"{'gap (um)':>9} {'nodes':>7} {'Lm (uH)':>9} {'Lm model (uH)':>14} {'Lsc (nH)':>9} {'L11 (uH)':>9} {'k':>9}")
for gap in (0.0, 0.05e-3, 0.1e-3, 0.2e-3, 0.5e-3, 1.0e-3):
    core = ELP32(gap=gap)
    layers = make_stack(core, ORDER, 1, T_CU, T_D, CLR)
    res = solve(core, layers, mu_core=MU)
    s = summarize(res)
    # reluctance model: ungapped core + gap crossed twice (no fringing)
    Lm_model = Np**2 / (R0 + 2 * gap / (MU0 * core.Ae))
    print(f"{gap*1e6:9.0f} {res['n_nodes']:7d} {s['L_m']*1e6:9.2f} {Lm_model*1e6:14.2f} "
          f"{s['L_sc']*1e9:9.1f} {s['L11']*1e6:9.2f} {s['k']:9.5f}")
    if gap == 0.5e-3:
        plot(res, "planar_gap_0p5mm_open_circuit.png", {"P": 1.0}, "gap 0.5 mm, open circuit")
        plot(res, "planar_gap_0p5mm_short_circuit.png", {"P": 1.0, "S": -s["n"]}, "gap 0.5 mm, short circuit")
print("\nsaved planar_gap_0p5mm_*.png")
