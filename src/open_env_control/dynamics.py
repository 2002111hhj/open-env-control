"""Dynamics identification: ridge-regression ARX model, CPU-only."""
from __future__ import annotations

import numpy as np


def _features(temp, heater, vent, t_out, solar):
    return np.array([1.0, temp, heater, vent, t_out, solar], dtype=float)


class LinearDynamics:
    """One-step model: T_next = w . [1, T, heater, vent, T_out, solar]."""

    def __init__(self, weights):
        self.weights = np.asarray(weights, dtype=float)

    def predict(self, temp, heater, vent, t_out, solar):
        return float(self.weights @ _features(temp, heater, vent, t_out, solar))

    def rollout(self, temp0, actions, t_out_seq, solar_seq):
        temps = [float(temp0)]
        for (heater, vent), t_out, solar in zip(actions, t_out_seq, solar_seq):
            temps.append(self.predict(temps[-1], heater, vent, t_out, solar))
        return np.array(temps)


def fit_dynamics(data, ridge=1e-3):
    """Fit on a make_dataset() dict. Time order is preserved by caller splits."""
    temp, heater, vent = data["temp"], data["heater"], data["vent"]
    t_out, solar = data["t_out"], data["solar"]
    X = np.stack(
        [_features(temp[i], heater[i], vent[i], t_out[i], solar[i])
         for i in range(len(heater))]
    )
    y = temp[1:]
    A = X.T @ X + ridge * np.eye(X.shape[1])
    weights = np.linalg.solve(A, X.T @ y)
    return LinearDynamics(weights)


def one_step_rmse(model, data):
    pred = np.array([
        model.predict(data["temp"][i], data["heater"][i], data["vent"][i],
                      data["t_out"][i], data["solar"][i])
        for i in range(len(data["heater"]))
    ])
    return float(np.sqrt(np.mean((pred - data["temp"][1:]) ** 2)))


def persistence_rmse(data):
    return float(np.sqrt(np.mean((data["temp"][:-1] - data["temp"][1:]) ** 2)))
