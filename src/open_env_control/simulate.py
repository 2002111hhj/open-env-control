"""Documented synthetic greenhouse simulator.

This is a synthetic surrogate, not field data. It exists so the prototype
can be cloned and run by anyone without redistributing competition data.
See docs/data-provenance.md for the full provenance card.
"""
from __future__ import annotations

import numpy as np


class GreenhouseSim:
    """Single-zone greenhouse temperature dynamics, 15-minute steps.

    T_next = T + a*(T_out - T) + b*heater - c*vent + d*solar + noise
    heater, vent in [0, 1]; solar in [0, 1] (normalized irradiance).
    """

    def __init__(self, a=0.08, b=1.6, c=1.1, d=0.9, noise=0.05, seed=0):
        self.a, self.b, self.c, self.d, self.noise = a, b, c, d, noise
        self.rng = np.random.default_rng(seed)

    def step(self, temp, heater, vent, t_out, solar):
        heater = float(np.clip(heater, 0.0, 1.0))
        vent = float(np.clip(vent, 0.0, 1.0))
        nxt = (
            temp
            + self.a * (t_out - temp)
            + self.b * heater
            - self.c * vent
            + self.d * solar
            + self.rng.normal(0.0, self.noise)
        )
        return float(nxt)


def weather_profile(n_steps, seed=0, cold_snap=False):
    """Diurnal outdoor temperature (deg C) and normalized solar."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)
    phase = 2 * np.pi * (t % 96) / 96.0  # 96 x 15 min = 1 day
    t_out = 12.0 + 6.0 * np.sin(phase - 1.2) + rng.normal(0, 0.4, n_steps)
    if cold_snap:
        t_out = t_out - 7.0  # held-out regime: colder than training
    solar = np.clip(np.sin(phase - 0.6), 0, None) ** 1.5
    solar = solar * (0.85 + 0.3 * rng.random(n_steps))
    return t_out, np.clip(solar, 0, 1)


def make_dataset(n_steps=96 * 14, seed=0, cold_snap=False):
    """Random-excitation trajectory for system identification.

    Returns dict of arrays: temp, heater, vent, t_out, solar (length n),
    where temp[i+1] is the result of applying heater[i], vent[i] at step i.
    """
    rng = np.random.default_rng(seed + 1000)
    sim = GreenhouseSim(seed=seed)
    t_out, solar = weather_profile(n_steps, seed=seed, cold_snap=cold_snap)
    heater = (rng.random(n_steps) > 0.5) * rng.random(n_steps)
    vent = (rng.random(n_steps) > 0.7) * rng.random(n_steps)
    temp = np.empty(n_steps + 1)
    temp[0] = 20.0
    for i in range(n_steps):
        temp[i + 1] = sim.step(temp[i], heater[i], vent[i], t_out[i], solar[i])
    return {
        "temp": temp,
        "heater": heater,
        "vent": vent,
        "t_out": t_out,
        "solar": solar,
    }
