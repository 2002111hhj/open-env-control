# Data provenance card

- **What ships in this repo:** no dataset files. The demo and benchmark
  generate data at runtime from `src/open_env_control/simulate.py`.
- **Source:** a documented synthetic surrogate (single-zone greenhouse
  thermal model, 15-minute steps), written for this prototype.
- **Why synthetic:** the author's prior dynamics/MPC work was done in a
  competition setting whose data cannot be redistributed here. Rather
  than ship data without a clear right to ship it, this prototype uses
  a labeled surrogate with the same interface (temperature, heater,
  vent, outdoor temperature, solar).
- **License:** the generator code is Apache-2.0, same as the rest of
  the repo. Generated data is unrestricted.
- **Splits:** training uses normal-weather trajectories; evaluation
  uses a held-out cold-snap regime (outdoor temperature shifted -7 C)
  that the identification step never sees. Seeds are fixed in
  `benchmark/run_benchmark.py`.
- **Known limits:** one zone, linear heat exchange, no humidity, no
  crop model, Gaussian noise. Results prove the identify -> predict ->
  control loop runs and reproduces; they are not field performance.
