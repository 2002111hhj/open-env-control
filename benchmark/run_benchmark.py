"""Fixed-seed benchmark: identification accuracy + closed-loop control.

Run:  python benchmark/run_benchmark.py
Writes benchmark/results.json and prints the table used in the README.
Train regime: normal weather. Test regime: cold snap (held out, -7 C),
so the numbers show regime shift, not just interpolation.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from open_env_control import GreenhouseSim, MPCController, RuleController
from open_env_control.dynamics import fit_dynamics, one_step_rmse, persistence_rmse
from open_env_control.simulate import make_dataset, weather_profile

SEED = 7
SETPOINT = 22.0


def closed_loop(controller, days=3, seed=SEED, cold_snap=True):
    n = 96 * days
    sim = GreenhouseSim(seed=seed + 5)
    t_out, solar = weather_profile(n, seed=seed + 5, cold_snap=cold_snap)
    temp, temps, energy, violations = 20.0, [], 0.0, 0
    latencies = []
    for i in range(n):
        horizon = 12
        fc = (t_out[i:i + horizon], solar[i:i + horizon])
        if len(fc[0]) < horizon:
            fc = (np.pad(fc[0], (0, horizon - len(fc[0])), mode="edge"),
                  np.pad(fc[1], (0, horizon - len(fc[1])), mode="edge"))
        start = time.perf_counter()
        heater, vent = controller.act(temp, t_out[i], solar[i], forecast=fc)
        latencies.append(time.perf_counter() - start)
        assert 0.0 <= heater <= 1.0 and 0.0 <= vent <= 1.0
        temp = sim.step(temp, heater, vent, t_out[i], solar[i])
        temps.append(temp)
        energy += heater
        if temp < 18.0 or temp > 27.0:
            violations += 1
    temps = np.array(temps)
    return {
        "tracking_rmse_c": round(float(np.sqrt(np.mean((temps - SETPOINT) ** 2))), 3),
        "mean_temp_c": round(float(temps.mean()), 2),
        "heater_energy_units": round(float(energy), 1),
        "band_violations_steps": int(violations),
        "decision_latency_ms_mean": round(float(np.mean(latencies)) * 1000, 3),
    }


def main():
    train = make_dataset(seed=SEED)
    test = make_dataset(seed=SEED + 1, cold_snap=True)
    model = fit_dynamics(train)
    results = {
        "seed": SEED,
        "identification_one_step_rmse_c": {
            "persistence_baseline_cold_snap": round(persistence_rmse(test), 4),
            "linear_arx_cold_snap": round(one_step_rmse(model, test), 4),
        },
        "closed_loop_cold_snap_3_days": {
            "rule_thermostat": closed_loop(RuleController()),
            "mpc": closed_loop(MPCController(model)),
        },
        "note": "Synthetic surrogate data; see docs/data-provenance.md. "
                "Local simulation only, not field or leaderboard results.",
    }
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
