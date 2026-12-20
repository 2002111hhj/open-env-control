# Limitations and failure modes

1. **Regime shift.** The model is identified on normal weather and
   tested in a cold snap. One-step error grows under shift; the
   benchmark reports the shifted number, not the easy one. Mitigation
   in the grant year: online re-identification and uncertainty-aware
   fallback.
2. **Linear dynamics.** Real greenhouses are nonlinear (humidity,
   thermal mass, actuator lag). The linear ARX model is a baseline
   that must be beaten, not the end state.
3. **Candidate-set MPC.** Actions are constant levels over the
   horizon. This is fast and constraint-safe but suboptimal versus a
   full trajectory optimizer.
4. **Safety fallback.** If every candidate predicts a safety-bound
   violation, control falls back to the rule thermostat and the event
   is logged (`MPCController.log`). Covered by a unit test.
5. **Synthetic data.** See `data-provenance.md`. No claim in this repo
   is a field result.
