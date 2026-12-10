from dataclasses import replace
import numpy as np
import matplotlib.pyplot as plt
from model import ArrayParams, build_array_geometry
from simulation import SimParams, simulate_deployment

model = build_array_geometry(ArrayParams())
EI = 547.68
base = SimParams(t_end=1.0, c_damp=15.0, stop_at_lockout=True)

SCHEMES = {
    "Newmark-beta": "newmark",
    "Implicit Euler": "euler",
}
DTS = [2e-2, 1e-2, 5e-3, 2.5e-3, 1e-3, 5e-4]

# Fine Newmark reference
ref = simulate_deployment(model, EI, replace(base, integrator="newmark", dt=2.5e-4))
print(f"Reference (Newmark, dt=2.5e-4 s): t_lock={ref['t_lock']:.5f} s, v_lock={ref['v_lock']:.5f} m/s, v_max={ref['v_max']:.4f} m/s\n")

print(f"{'Scheme':16s}{'dt [s]':>10s}{'t_lock [s]':>12s}{'err t_lock':>12s}{'v_max [m/s]':>13s}{'E_tot/E0':>11s}")
results = {k: [] for k in SCHEMES}

for name, integ in SCHEMES.items():
    for dt in DTS:
        r = simulate_deployment(model, EI, replace(base, integrator=integ, dt=dt))
        err_t = abs(r["t_lock"] - ref["t_lock"]) / ref["t_lock"]
        E0 = (r["Es"] + r["Eb"])[0]
        E_end_bal = (r["Es"] + r["Eb"] + r["Ek"] + r["Ed"])[-1] / E0
        results[name].append((dt, r["t_lock"], err_t, r["v_max"], E_end_bal, r))
        print(f"{name:16s}{dt:10.2e}{r['t_lock']:12.5f}{err_t:12.2e}{r['v_max']:13.4f}{E_end_bal:11.4f}")

# Undamped energy conservation check (c = 0, dt = 0.5 ms)
E_undamped = {}
print("\nUndamped energy conservation test (c = 0, dt = 0.5 ms):")
for name, integ in SCHEMES.items():
    r_u = simulate_deployment(
        model, EI,
        replace(base, integrator=integ, dt=5e-4, c_damp=0.0, t_end=0.5, stop_at_lockout=False)
    )
    E_mech = r_u["Es"] + r_u["Eb"] + r_u["Ek"]
    E_undamped[name] = (r_u["t"], E_mech / E_mech[0])
    print(f"  {name:16s} E(0.5 s)/E0 = {E_mech[-1]/E_mech[0]:.5f}")

# Plot verification results (2 schemes only)
fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.3))
markers = {"Newmark-beta": "s", "Implicit Euler": "o"}

# 1. Convergence of lock-out time vs dt
for name, rows in results.items():
    dts_arr = np.array([row[0] for row in rows])
    err_arr = np.array([row[2] for row in rows])
    ax[0].loglog(dts_arr, err_arr, "-" + markers[name], label=name)
ax[0].loglog(DTS, 0.5 * np.array(DTS), "k:", label="1st-order slope")
ax[0].set(xlabel="Time step, Δt [s]", ylabel="Rel. error in t_lock [-]",
          title="Time-Step Convergence")
ax[0].legend()

# 2. Undamped mechanical energy conservation
for name, (t, E_norm) in E_undamped.items():
    ax[1].plot(t, E_norm, lw=1.8, label=name)
ax[1].axhline(1.0, ls=":", c="k")
ax[1].set(xlabel="Time, t [s]", ylabel="E(t) / E₀ [-]",
          title="Undamped Energy Check (c = 0, dt = 0.5 ms)")
ax[1].legend()

# 3. Tip speed convergence across dt for Newmark-beta
for dt, _, _, _, _, r in results["Newmark-beta"]:
    if dt in (1e-2, 5e-3, 1e-3, 5e-4):
        ax[2].plot(r["t"], r["tip"], lw=1.5, label=f"Newmark dt={dt:g} s")
ax[2].plot(ref["t"], ref["tip"], "k--", lw=1.2, label="Reference (0.25 ms)")
ax[2].set(xlabel="Time, t [s]", ylabel="Tip speed, |v_tip| [m/s]",
          title="Tip Speed Across Time Steps")
ax[2].legend()

for a in ax:
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("timestep_verification.png", dpi=300)
plt.close(fig)
