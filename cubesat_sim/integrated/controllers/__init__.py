"""Controllers of the integrated plant. Every one commands the four wheel torques and the
thrust from the measured 17-element state:

    u_cmd (5,), next_state, diag = update(spec, params, t, y, state)

    pid    quaternion-error PID attitude loop + axial PID, thrust gated by pointing
    lqr    feedback-linearization LQR attitude loop (Navabi & Hosseini; Albert's
           implementation in cubesat_sim/attitude/controller.py) + discrete axial LQR
    mpc    one nonlinear shooting problem over the integrated nominal model (L-BFGS)
    mppi   one annealed sampling problem over the same model and cost

They are built by cubesat_sim.controllers.build_controller when the nominal model is a
SpacecraftParams.
"""
from . import lqr, mpc, mppi, pid

CONTROLLERS = {"pid": pid.build, "lqr": lqr.build, "mpc": mpc.build, "mppi": mppi.build}
