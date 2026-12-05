"""Integrated attitude-and-translation model (the primary model of the project).

    plant.py      rigid body, four reaction wheels, one body-fixed thruster (17 states)
    wrench.py     external force and torque models
    sensors.py    measurement model (position, velocity, attitude, rate, wheel momentum)
    scenario.py   scenario files with `model: cubesat`
    sim.py        multi-rate closed-loop simulation
    metrics.py    attitude, translation and actuator metrics
    controllers/  PID, LQR, MPC and MPPI families commanding all five actuators
"""
