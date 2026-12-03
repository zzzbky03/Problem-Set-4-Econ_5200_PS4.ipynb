# Problem Set 4: Three Designs, One Question

## What this is

A nonprofit wants to know if its job-placement programme raises earnings. The raw data says participants earn less, but the programme targets low earners, so that comparison is unfair.

I simulated the situation with a known true effect (20,000 workers, 60 offices) and tried three ways to estimate it:

- **Selection on observables**: control for education, age and prior earnings
- **IV**: use distance to the nearest office as the instrument
- **Fuzzy RD**: compare workers just below and just above the 25k eligibility cutoff

## Files

- `Econ_5200_PS4.ipynb`: the full problem set (run top to bottom)
- `src/identification.py`: the three estimators with one shared interface, plus tests on worlds where each design should work (`python src/identification.py`)
- `ai-appendix.md`: the AI transcript for Phase 4

## Main results

| Design | Estimate | True target |
|---|---|---|
| Naive gap | -0.84 | 2.51 (average effect) |
| Selection on observables | 4.51 | 2.51 (average effect) |
| IV (distance) | 2.71 | 2.72 (complier effect) |
| Fuzzy RD | 2.06 | 2.81 (effect at the cutoff) |

I chose the fuzzy RD. Its checks pass (no bunching at the cutoff, education and age don't jump), and the cutoff is the rule the board controls. With office-clustered standard errors the 95% CI is -0.42 to 3.84, so the programme most likely helps, but we can't rule out zero.

## How to run

Open the notebook in Colab and run *Runtime › Restart and run all*. The first Phase 1 cell installs `linearmodels`, `rdrobust` and `rddensity`.
