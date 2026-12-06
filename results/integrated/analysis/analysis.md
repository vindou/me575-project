# Supporting analysis of the integrated model (experiments/integrated_analysis.py)

Local, linear statements about the nominal model at an aligned rest state. Not a proof of stability of the simulated closed loop.

## Actuator structure

- rank of the wheel matrix: 3; null vector [0.5, -0.5, 0.5, -0.5]
- torque authority: `{"torque_Nm": {"x": 0.009237603130822194, "y": 0.009237603130822194, "z": 0.0092376066594572}, "worst_direction_torque_Nm": 0.006532707795804578, "angular_acceleration_rad_s2": {"x": 0.07749667056058887, "y": 0.10073722061965315, "z": 0.20169446854710044}}`
- momentum capacity: `{"x": 0.034641011740583226, "y": 0.034641011740583226, "z": 0.0346410249729645}`
- time for a constant torque to fill the wheels from empty: `{"1e-06 N m about body x": 34641.01174058323, "2e-06 N m about body x": 17320.505870291614, "1e-05 N m about body x": 3464.101174058322}`

## Local controllability (rank of the controllability matrix)

- attitude (6 states, 3 torques): rank 6
- integrated, 12 states [r, v, theta, w], without thrust: rank 8
- integrated, with a constant 10 mN thrust: rank 12

Without thrust only the axial position and velocity and the attitude are controllable (2 + 6); the four lateral states are not. With thrust on, tilting the thrust axis reaches the lateral states, at an acceleration of F sin(theta) / m. The rank test ignores that the thrust is one-sided and bounded.

## Sampled-data loops of the frozen PID and LQR designs

| design | loop | spectral radius | gain factor range (stable) | largest stable update interval [s] | radius at 0.8 h_max | worst radius, inertia and wheel effectiveness +/-10 % | +/-30 % |
|---|---|---|---|---|---|---|---|
| nominal/pid | attitude | 0.9742 | 0.07943282347242814 to 6.839116472814287 | 3.4353395179144663 | 0.9761 | 0.9748 | 0.9753 |
| nominal/pid | axial | 0.9997 | <0.001 to 3.589219346450052 | 1.7951200216246583 | | | |
| nominal/lqr | attitude | 0.8881 | <0.001 to 8.912509381337454 | 4.4477961803756765 | 0.8893 | 0.9425 | 0.9625 |
| nominal/lqr | axial | 0.9845 | <0.001 to 1.9724227361148534 | 0.9890713369100255 | | | |
