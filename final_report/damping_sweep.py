from dataclasses import replace
import numpy as np
import matplotlib.pyplot as plt
from model import ArrayParams, build_array_geometry
from simulation import SimParams, simulate_deployment
from optimization import modal_damping_ratio

model = build_array_geometry(ArrayParams())
EI = 547.68
c_values = [0.5, 7.5, 15.0, 25.0]

fig, ax = plt.subplots(figsize=(8, 4.5))
for c in c_values:
    zeta = modal_damping_ratio(model, EI, c)["zeta"]
    sim_sweep = SimParams(dt=1e-3, t_end=3.0, c_damp=c, integrator="newmark", stop_at_lockout=False)
    r = simulate_deployment(model, EI, sim_sweep)
    ax.plot(r["t"], r["tip"], lw=1.8, label=f"c = {c:g} N·s/m (ζ = {zeta:.2f})")

ax.set(xlabel="Time, t [s]", ylabel="Tip speed, |v_tip| [m/s]",
       title="Tip Speed Across Damping Values (Newmark, dt = 1 ms)")
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig("damping_sweep_tip_speed.png", dpi=300)
plt.close(fig)
