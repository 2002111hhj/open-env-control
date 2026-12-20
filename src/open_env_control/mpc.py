"""Model-predictive control with hard action limits and a rule fallback."""
from __future__ import annotations

import numpy as np


class RuleController:
    """Hand-tuned thermostat baseline: heat below band, vent above band."""

    def __init__(self, low=20.0, high=24.0):
        self.low, self.high = low, high

    def act(self, temp, t_out, solar, forecast=None):
        if temp < self.low:
            return 1.0, 0.0
        if temp > self.high:
            return 0.0, 1.0
        return 0.0, 0.0


class MPCController:
    """Receding-horizon MPC over a small candidate set of action sequences.

    Candidates: constant (heater, vent) levels held over the horizon, plus
    the rule controller's action. Cost = tracking error to setpoint band
    + energy weight * heater use. Every candidate respects [0, 1] limits
    by construction; if the model predicts a safety-bound violation for
    all candidates, the rule fallback engages and is logged.
    """

    LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)

    def __init__(self, model, setpoint=22.0, horizon=12, energy_weight=0.35,
                 safety_low=15.0, safety_high=32.0):
        self.model = model
        self.setpoint = setpoint
        self.horizon = horizon
        self.energy_weight = energy_weight
        self.safety_low, self.safety_high = safety_low, safety_high
        self.rule = RuleController()
        self.log = []

    def act(self, temp, t_out, solar, forecast=None):
        if forecast is None:
            t_out_seq = np.full(self.horizon, t_out)
            solar_seq = np.full(self.horizon, solar)
        else:
            t_out_seq, solar_seq = forecast
        best, best_cost = None, np.inf
        for heater in self.LEVELS:
            for vent in self.LEVELS:
                if heater > 0 and vent > 0:
                    continue  # never heat and vent at once
                actions = [(heater, vent)] * self.horizon
                temps = self.model.rollout(temp, actions, t_out_seq, solar_seq)[1:]
                if temps.min() < self.safety_low or temps.max() > self.safety_high:
                    continue
                cost = float(np.mean((temps - self.setpoint) ** 2)) \
                    + self.energy_weight * heater
                if cost < best_cost:
                    best, best_cost = (heater, vent), cost
        if best is None:
            action = self.rule.act(temp, t_out, solar)
            self.log.append({"temp": temp, "action": action, "fallback": True})
            return action
        self.log.append({"temp": temp, "action": best, "fallback": False,
                         "cost": best_cost})
        return best
