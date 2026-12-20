# Open Env Control

Small local models and model-predictive control (MPC) for environmental
systems — greenhouses, water systems, field stations — that run entirely
on hardware you already own. No cloud account, no API key, no GPU.

**Author:** AZU — ML modeling and control optimization; environmental modeling.

![MPC vs rule thermostat in a cold-snap regime](demo/demo.png)

## What this prototype proves

One honest loop, end to end: learn a system's dynamics from time-series
data, predict with the learned model, and control against it under hard
action limits — with a rule-based fallback when every candidate action
looks unsafe.

Measured on this code, fixed seed, synthetic surrogate data
(see `docs/data-provenance.md` — local simulation, not field results):

| Metric (cold-snap test regime, never seen in training) | Persistence / rule baseline | This prototype |
|---|---|---|
| One-step prediction RMSE | 0.747 C | **0.055 C** |
| Closed-loop tracking RMSE to 22 C setpoint (3 days) | 2.19 C | **1.42 C** |
| Mean temperature held | 19.9 C | **21.9 C** |
| Heater energy (units) | 170 | 199 |
| Decision latency per step (laptop CPU) | — | **0.36 ms** |

Read the energy row honestly: the rule thermostat uses less energy
because it under-heats — it holds 19.9 C against a 22 C setpoint. The
MPC spends about 17% more energy to actually hold the setpoint. Making
that trade-off explicit and tunable is part of the point.

## Quickstart (under 5 minutes)

```bash
pip install numpy matplotlib
python demo/run_demo.py          # identify + control + chart
python benchmark/run_benchmark.py  # fixed-seed numbers above
python -m unittest discover -s tests -v
```

## Layout

- `src/open_env_control/simulate.py` — documented synthetic greenhouse
- `src/open_env_control/dynamics.py` — ridge ARX system identification
- `src/open_env_control/mpc.py` — receding-horizon MPC + rule fallback
- `benchmark/` — fixed-seed evaluation, baselines included
- `docs/data-provenance.md` — where the data comes from, and its limits
- `docs/limitations.md` — failure modes, stated plainly

## Where this goes

Generalize from one synthetic problem to several environmental domains
with a stable API, measured efficiency budgets per model (latency,
memory, size on stated hardware), constraint-safe control with decision
audit logs, and benchmarks other people can rerun on their own data.
Bring-your-own-CSV is the adoption path: clone, point it at your sensor
data, and find out whether a learned controller beats your current
rules — including when the answer is no.

## License

Apache-2.0. Documentation and benchmarks CC-BY-4.0.
