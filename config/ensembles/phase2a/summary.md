# Scenario ensembles (config/ensembles/phase2a.yaml)

Derived quantities of every scenario (true plant and force): minimum time T* of the maneuver, duty cycle of the hold thrust, and the distance needed to stop from the initial velocity as a fraction of the displacement.

| split | scenarios | duration [s] | T* min [s] | T* median [s] | T* max [s] | hold duty min | hold duty max | stop distance / step, max |
|---|---|---|---|---|---|---|---|---|
| train | 32 | 300 | 31.7 | 55.8 | 92.7 | 0.052 | 0.163 | 0.047 |
| validation | 32 | 300 | 34.7 | 54.9 | 83.9 | 0.050 | 0.159 | 0.054 |
| regulation | 8 | 3000 | 37.8 | 55.5 | 79.6 | 0.066 | 0.131 | 0.019 |
| test | 64 | 300 | 32.5 | 56.5 | 87.3 | 0.048 | 0.158 | 0.063 |
| regulation_test | 8 | 6000 | 35.9 | 48.8 | 68.8 | 0.053 | 0.143 | 0.024 |
