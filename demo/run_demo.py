"""End-to-end demo: identify dynamics, then MPC vs rule control, with chart.

Run:  python demo/run_demo.py   (writes demo/demo.png, prints summary)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from open_env_control import GreenhouseSim, MPCController, RuleController
from open_env_control.dynamics import fit_dynamics, one_step_rmse
from open_env_control.simulate import make_dataset, weather_profile


def run(controller, n=96 * 2, seed=12):
    sim = GreenhouseSim(seed=seed)
    t_out, solar = weather_profile(n, seed=seed, cold_snap=True)
    temp, temps, heaters = 20.0, [], []
    for i in range(n):
        fc = (np.pad(t_out[i:i + 12], (0, max(0, 12 - len(t_out[i:i + 12]))), mode="edge"),
              np.pad(solar[i:i + 12], (0, max(0, 12 - len(solar[i:i + 12]))), mode="edge"))
        heater, vent = controller.act(temp, t_out[i], solar[i], forecast=fc)
        temp = sim.step(temp, heater, vent, t_out[i], solar[i])
        temps.append(temp)
        heaters.append(heater)
    return np.array(temps), np.array(heaters), t_out


def main():
    train = make_dataset(seed=7)
    model = fit_dynamics(train)
    print(f"identified weights: {np.round(model.weights, 3)}")
    print(f"one-step RMSE (cold-snap test): "
          f"{one_step_rmse(model, make_dataset(seed=8, cold_snap=True)):.4f} C")
    mpc_t, mpc_h, t_out = run(MPCController(model))
    rule_t, rule_h, _ = run(RuleController())
    for name, temps, heaters in [("MPC", mpc_t, mpc_h), ("rule", rule_t, rule_h)]:
        rmse = float(np.sqrt(np.mean((temps - 22.0) ** 2)))
        print(f"{name}: tracking RMSE {rmse:.2f} C, heater energy {heaters.sum():.1f} units")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        hours = np.arange(len(mpc_t)) / 4.0
        fig, ax = plt.subplots(figsize=(10, 4.2))
        ax.plot(hours, t_out, color="#9aa4b2", lw=1.2, label="outdoor")
        ax.plot(hours, rule_t, color="#c0564b", lw=1.6, label="rule thermostat")
        ax.plot(hours, mpc_t, color="#1f6f5b", lw=1.8, label="MPC (learned dynamics)")
        ax.axhline(22.0, color="#333333", lw=0.9, ls="--", label="setpoint 22 C")
        ax.set_xlabel("hours (cold-snap regime, synthetic)")
        ax.set_ylabel("greenhouse temperature (C)")
        ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14))
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        out = Path(__file__).with_name("demo.png")
        fig.savefig(out, dpi=160)
        print(f"chart written: {out}")
    except ImportError:
        print("matplotlib not installed; skipping chart")


if __name__ == "__main__":
    main()
