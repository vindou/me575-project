# Scenario ensembles (config/integrated/ensembles/recovery.yaml)

Derived quantities of every scenario (true plant and force): the time T_char = T_slew + T_trans of the strategy 'slew at the rate limit, then translate in minimum time' (cubesat_sim/integrated/objective.py), the initial attitude error and the largest initial wheel momentum.

| split | scenarios | duration [s] | T_char min [s] | T_char median [s] | T_char max [s] | attitude error max [deg] | wheel momentum max [h_max] |
|---|---|---|---|---|---|---|---|
| train | 16 | 400 | 44.5 | 104.0 | 155.3 | 28.2 | 0.29 |
| validation | 16 | 400 | 50.5 | 95.4 | 158.0 | 29.3 | 0.28 |
| regulation | 4 | 1500 | 47.6 | 83.5 | 110.9 | 20.0 | 0.23 |
| test | 32 | 400 | 53.7 | 98.6 | 148.4 | 29.8 | 0.29 |
| regulation_test | 4 | 3000 | 58.3 | 118.3 | 140.6 | 23.5 | 0.23 |
