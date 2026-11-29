[![u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/trtglhdry-commits/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/trtglhdry-commits/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

`main.py` (Python 3.13, stdlib only) reads one JSON line
`{"timestamps": [...], "values": [...]}` from a `.in` file in
`MAKEFUN_INPUT_DIR` and writes one JSON line
`{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

## How it works

1. **Inactive floor readings** are excluded with two detectors: a
   global largest-ratio-gap cut in the sorted values (with a temporal
   guard so a step's early level is never mistaken for floor, and a
   rescue for a genuine rise's early values) and a local detector
   (a reading far below the active level around it in time).
2. **Rules A/B**: fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data` regardless of shape.
3. **Glitches** (isolated readings far from both temporal neighbours)
   are dropped from trend fitting only.
4. The remaining series is **median-smoothed in 96 log-space bins**
   (±3.5-day windows; bins inside a data gap are dropped, never
   interpolated). Episodes are runs above a low detection baseline
   (25th percentile of the first 30% of bins) with hysteresis.
5. The baseline is **re-estimated** as the median of all pre-onset
   readings, and recovery is judged against the pre-onset readings'
   own spread, so a start transient or a level drift across a long
   gap cannot hide or fake a change.
6. **Spike vs persistent**: recovery to near baseline and clearly
   below the peak means a spike (onset by walking back from the peak
   reading to the last near-baseline pair); otherwise persistent.
   **Step vs rise**: the time for the clean readings to climb from
   10% to 70% of the total change — days for a step, weeks for a
   rise. Rise onsets combine back-extrapolation of the early limb
   with a grid search over flat-then-curve models (linear, quadratic,
   square-root, log-linear), preferring the linear model unless a
   curved one fits clearly better.
7. **Rule C**: a tail-only departure of 2–5 elevated readings too
   short to confirm is `insufficient_data`, unless it decays (a
   restart transient) or returns to an earlier high regime.
8. Every candidate is checked against the confirmation counts (≥6
   pre-onset readings spanning ≥10 days, ≥7 post-onset readings
   spanning ≥14 days) and, for steps, that the new level was not
   already present before the change.

Deterministic (identical bytes on repeated runs) and fast: ~60 ms
per dev case, ~0.35 s on a dense 30,000-reading case (cap 1.2 s).

## Practice score

- Dev set (kit `examples/reference`): **8/8** with the real house
  checker.
- Synthetic stress suite (199 cases mimicking the brief: floor
  stretches/singles, glitches, restart transients, operating levels,
  daily/weekly cycles, heavy-tail + AR(1) noise, gaps, dense final
  burst; rises linear/accel/exp/two-stage/decel, steps
  abrupt/ramp/overshoot/gap, spikes, no-change drift/levels,
  insufficient A/B/C): **119/199** (seed 0), 120/199 (seed 1),
  124/199 (seed 2). Insufficient A/B 13/13, C 8–12/13.
