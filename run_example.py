"""Gapped EI-core inductor: solve, validate, convergence study, plot."""
import sys
from fea2d import EICore, solve, analytical, plot

core = EICore(gap=1e-3)
N, I, MU_R = 50, 1.0, 2000.0

Lg, Lc, Lf = analytical(core, N, MU_R)
print(f"Analytical, gap only          : {Lg*1e6:8.2f} uH")
print(f"Analytical, gap + core path   : {Lc*1e6:8.2f} uH")
print()

print(f"{'h_gap(mm)':>9} {'nodes':>8} {'tris':>8} {'L_energy(uH)':>13} {'L_flux(uH)':>11}")
res = None
for hg in (0.4e-3, 0.2e-3, 0.1e-3, 0.05e-3):
    res = solve(core, N=N, I=I, mu_r=MU_R, h_gap=hg)
    print(f"{hg*1e3:9.2f} {res['n_nodes']:8d} {res['n_tris']:8d} "
          f"{res['L_energy']*1e6:13.2f} {res['L_flux']*1e6:11.2f}")

# gap flux density vs. hand calculation
g = res["in_gap"]
Bgap_fea = res["B"][g].mean()
Bgap_calc = Lc * I / (N * core.c * core.depth)
print(f"\nMean |B| in gap: FEA {Bgap_fea*1e3:.2f} mT, reluctance model {Bgap_calc*1e3:.2f} mT")
print(f"Peak |B| in core: {res['B'][res['in_core']].max()*1e3:.2f} mT")

plot(res, core, "gapped_inductor.png")
print("saved gapped_inductor.png")
