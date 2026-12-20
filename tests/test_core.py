import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from open_env_control import GreenhouseSim, MPCController, RuleController
from open_env_control.dynamics import fit_dynamics, one_step_rmse, persistence_rmse
from open_env_control.simulate import make_dataset


class TestIdentification(unittest.TestCase):
    def test_arx_beats_persistence_on_held_out_regime(self):
        model = fit_dynamics(make_dataset(seed=7))
        test = make_dataset(seed=8, cold_snap=True)
        self.assertLess(one_step_rmse(model, test), persistence_rmse(test))

    def test_empty_and_malformed_input(self):
        with self.assertRaises(Exception):
            fit_dynamics({"temp": np.array([20.0]), "heater": np.array([]),
                          "vent": np.array([]), "t_out": np.array([]),
                          "solar": np.array([])})


class TestControl(unittest.TestCase):
    def setUp(self):
        self.model = fit_dynamics(make_dataset(seed=7))

    def test_actions_within_limits_extreme_states(self):
        mpc = MPCController(self.model)
        for temp in (-10.0, 0.0, 22.0, 40.0, 60.0):
            heater, vent = mpc.act(temp, t_out=-5.0, solar=0.0)
            self.assertTrue(0.0 <= heater <= 1.0)
            self.assertTrue(0.0 <= vent <= 1.0)
            self.assertFalse(heater > 0 and vent > 0)

    def test_fallback_engages_when_all_candidates_unsafe(self):
        mpc = MPCController(self.model, safety_low=21.9, safety_high=22.1)
        mpc.act(10.0, t_out=-10.0, solar=0.0)
        self.assertTrue(mpc.log[-1]["fallback"])

    def test_rule_baseline_bands(self):
        rule = RuleController()
        self.assertEqual(rule.act(19.0, 0, 0), (1.0, 0.0))
        self.assertEqual(rule.act(25.0, 0, 0), (0.0, 1.0))
        self.assertEqual(rule.act(22.0, 0, 0), (0.0, 0.0))

    def test_sim_clips_actions(self):
        sim = GreenhouseSim(seed=1)
        t1 = sim.step(20.0, heater=5.0, vent=-3.0, t_out=10.0, solar=0.0)
        self.assertTrue(np.isfinite(t1))


if __name__ == "__main__":
    unittest.main()
