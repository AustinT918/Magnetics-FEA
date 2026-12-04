"""ELP 32/6/20 + I 32/3/20 planar transformer: magnetizing and leakage inductance."""
import time
import numpy as np
from planar_xfmr import (ELP32, make_stack, solve, summarize, analytic_leakage_1d,
                         analytic_magnetizing, calibrate_mu, plot)

core = ELP32()
T_CU, T_D = 70e-6, 0.2e-3          # 2 oz copper, 0.2 mm dielectric between layers
AL = 5700e-9                       # datasheet nominal, ungapped E+I (+/-25 %)
MU_E = 1450.0                      # datasheet effective permeability


def run(order, label, clearance=0.5e-3, mu=MU_E, verbose=True, **mesh_kw):
    layers = make_stack(core, order, turns_per_layer=1, t_cu=T_CU, t_d=T_D, clearance=clearance)
    t0 = time.time()
    res = solve(core, layers, mu_core=mu, **mesh_kw)
    s = summarize(res)
    if verbose:
        print(f"{label:<26} nodes {res['n_nodes']:6d}  Np:Ns {s['Np']:.0f}:{s['Ns']:.0f}  "
              f"Lm {s['L_m']*1e6:8.2f} uH  Llk {s['L_sc']*1e9:7.1f} nH  "
              f"k {s['k']:.5f}  ({time.time()-t0:.0f} s)")
    return res, s, layers


print("Stack: 8 layers, 70 um copper, 0.2 mm dielectric, 1 turn per layer\n")

# 1. magnetizing inductance against the datasheet
res, s, layers = run("PPPPSSSS", "mu = 1450 (datasheet mu_e)")
print(f"\nFEA with mu_e = 1450 : Lm = {s['L_m']*1e6:.2f} uH")
print(f"Datasheet AL*N^2     : {AL*s['Np']**2*1e6:.2f} uH   (reluctance model mu0*mu_e*Ae/le*N^2 = "
      f"{analytic_magnetizing(core, MU_E, s['Np'])*1e6:.2f} uH)")
print(f"FEA / datasheet      : {s['L_m']/(AL*s['Np']**2):.3f}")
MU_CAL = calibrate_mu(core, layers, AL)
print(f"Permeability that reproduces AL = 5700 nH in the 2D model: {MU_CAL:.0f}\n")

# 2. mesh convergence, core mesh (h_far) and conductor mesh (h_cond)
print("Core mesh convergence (mu = 1450, h_cond 0.1 mm):")
for hf in (0.8e-3, 0.5e-3, 0.3e-3, 0.2e-3):
    run("PPPPSSSS", f"h_far {hf*1e3:.2f} mm", h_far=hf, h_cond=0.1e-3)
print("\nConductor mesh convergence (mu = calibrated):")
for hc in (0.10e-3, 0.07e-3, 0.05e-3, 0.035e-3):
    run("PPPPSSSS", f"h_cond {hc*1e3:.3f} mm", mu=MU_CAL, h_cond=hc)

# 3. leakage against the 1D MMF formula (layers fill the window width, ideal core)
print("\nLeakage vs 1D formula (clearance 0, mu_r = 1e5):")
for order in ("PPPPSSSS", "PSSPPSSP", "PSPSPSPS"):
    layers = make_stack(core, order, 1, T_CU, T_D, clearance=0.0)
    r = solve(core, layers, mu_core=1e5, h_cond=0.05e-3)
    sm = summarize(r)
    ref = analytic_leakage_1d(core, layers, [T_D] * (len(order) - 1))
    print(f"  {order}  FEA {sm['L_sc']*1e9:7.1f} nH  1D {ref*1e9:7.1f} nH  "
          f"diff {100*(sm['L_sc']/ref-1):+.2f} %")

# 4. results for the datasheet-calibrated core, 0.5 mm clearance to the core
print(f"\nCalibrated core (mu = {MU_CAL:.0f}), 0.5 mm clearance:")
results = {}
for order in ("PPPPSSSS", "PSSPPSSP", "PSPSPSPS"):
    results[order] = run(order, order, mu=MU_CAL)

# 5. leakage field plots (secondary shorted: I_p = 1 A, I_s = -n A)
for order in ("PPPPSSSS", "PSSPPSSP", "PSPSPSPS"):
    r, s, _ = results[order]
    plot(r, f"planar_leakage_{order}.png", {"P": 1.0, "S": -s["n"]}, f"{order}, short-circuit")
print("\nsaved planar_leakage_*.png")

# 6. 1:1 transformer (Np = Ns = 4): inductance matrix and derived quantities
print("\n1:1 transformer, inductance matrix and derived values (primary side):")
print(f"{'stack':<10} {'L11 (uH)':>10} {'L22 (uH)':>10} {'M (uH)':>10} {'Lm=nM (uH)':>11} "
      f"{'Lsc (nH)':>9} {'Llk1 (nH)':>10} {'Llk2 (nH)':>10} {'k':>8}")
for order, (r, s, _) in results.items():
    print(f"{order:<10} {s['L11']*1e6:10.3f} {s['L22']*1e6:10.3f} {s['M']*1e6:10.3f} "
          f"{s['L_m']*1e6:11.3f} {s['L_sc']*1e9:9.2f} {s['L_lk1']*1e9:10.2f} "
          f"{s['L_lk2_ref']*1e9:10.2f} {s['k']:8.5f}")

r, s, _ = results["PPPPSSSS"]
plot(r, "planar_1to1_open_circuit.png", {"P": 1.0}, "PPPPSSSS, open circuit (1 A primary)")
plot(r, "planar_1to1_short_circuit.png", {"P": 1.0, "S": -s["n"]}, "PPPPSSSS, short circuit")
print("saved planar_1to1_open_circuit.png, planar_1to1_short_circuit.png")