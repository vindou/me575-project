# Scenario ensembles (config/integrated/ensembles/nominal.yaml)

Derived quantities of every scenario (true plant and force): the time T_char = T_slew + T_trans of the strategy 'slew at the rate limit, then translate in minimum time' (cubesat_sim/integrated/objective.py), the initial attitude error and the largest initial wheel momentum.

| split | scenarios | duration [s] | T_char min [s] | T_char median [s] | T_char max [s] | attitude error max [deg] | wheel momentum max [h_max] |
|---|---|---|---|---|---|---|---|
| train | 1 | 300 | 110.9 | 110.9 | 110.9 | 20.0 | 0.13 |
| validation | 1 | 300 | 110.9 | 110.9 | 110.9 | 20.0 | 0.13 |
| regulation | 1 | 1500 | 110.9 | 110.9 | 110.9 | 20.0 | 0.13 |
