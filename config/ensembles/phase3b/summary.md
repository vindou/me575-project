# Scenario ensembles (config/ensembles/phase3b.yaml)

Derived quantities of every scenario (true plant and force): minimum time T* of the maneuver, duty cycle of the hold thrust, and the distance needed to stop from the initial velocity as a fraction of the displacement. T* is over the scenarios in which the mass can stop within the step; the last column counts the others.

| split | scenarios | duration [s] | T* min [s] | T* median [s] | T* max [s] | hold duty min | hold duty max | stop distance / step, max | unavoidable overshoot |
|---|---|---|---|---|---|---|---|---|---|
| envelope | 128 | 300 | 31.0 | 56.3 | 89.8 | 0.046 | 0.160 | 0.118 | 0 |
| expanded | 256 | 900 | 18.8 | 71.4 | 225.9 | 0.018 | 0.333 | 1.455 | 1 |
