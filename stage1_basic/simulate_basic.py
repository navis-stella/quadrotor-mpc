"""
simulate_basic.py — Stage 1 Closed-Loop Simulation (W_e = Q)
============================================================
Stage 1:  Simple Terminal Cost (W_e = Q)

3D Quadrotor NMPC simulation with motor dynamics: the controller sends
thrust COMMANDS, the rotors follow through the ESC speed loop.

    MPC model  [x (13); Ω (4)]     same speed loop, input Ω_cmd; seen through
                                  core.rotor_mpc as [x; f], f_cmd (ocp_config_basic)
    Plant      [x (13); Ω (4)]     Ω̇ = (√(f_cmd/k_f) − Ω)/τ_m,  f = k_f Ω²

Full state feedback: the rotor speeds Ω are measured (ESC rpm telemetry)
and handed to the MPC as thrusts f = k_f Ω².

Imports:
    quadrotor_model.py      → rotor_plant_hover_state(), rotor_to_thrust_state(),
                              thrust_from_rotor()
    plant.py                → RotorPlant (create_rotor_plant, p = 0 → no disturbance)
    ocp_config_basic.py     → create_solver()
    plot_utils.py           → plot_states(), plot_inputs(), plot_3d_trajectory()
"""

import os
os.environ.setdefault('OMP_NUM_THREADS', '1')    # before the solver libraries load

import numpy as np

from core.quadrotor_model          import (rotor_plant_hover_state,
                                           rotor_to_thrust_state, thrust_from_rotor,
                                           F_MIN, F_MAX, NX, NXM, NU)
from core.plant                    import RotorPlant
from stage1_basic.ocp_config_basic import create_solver as create_basic_solver
from core.plot_utils               import plot_states, plot_inputs, plot_3d_trajectory

RESULTS_DIR = os.path.join('results', 'stage1_basic')
N_SUB       = 5      # plant substeps per control sample — logs the rotor thrust every 10 ms

# Scenario (shared with Stage 2): hover at the origin → hover at (1.0, 0.5, 1.5),
# level attitude, zero velocity
X_REF = np.array([
    1.0, 0.5, 1.5,        # px, py, pz
    0.0, 0.0, 0.0,        # vx, vy, vz
    1.0, 0.0, 0.0, 0.0,   # qw, qx, qy, qz   (identity = level)
    0.0, 0.0, 0.0         # p, q, r
])


# ─────────────────────────────────────────────────────────────────
# Closed-Loop Simulation
# ─────────────────────────────────────────────────────────────────
def simulate(x0:        np.ndarray,
             x_ref:     np.ndarray,
             N:         int   = 20,
             T_horizon: float = 1.0,
             T_sim:     float = 5.0,
             create_solver = create_basic_solver,
             plant = None):
    """
    Closed-loop NMPC simulation on the rotor-speed plant.

    At each timestep:
        1. Measure the plant state [x; Ω] → MPC state [x; f = k_f Ω²]
        2. Fix it as initial condition, solve OCP → command sequence
        3. Hold f_cmd*[0] for one sample (ZOH) on the rotor-speed plant
        4. Advance to next step (receding horizon)

    Args:
        x0:         initial plant state (17,)  [x (13); Ω (4)]
        x_ref:      reference body state (13,)
        N:          prediction horizon steps
        T_horizon:  prediction horizon duration [s]
        T_sim:      total simulation time [s]
        create_solver: solver factory (x_ref, N, T_horizon) → AcadosOcpSolver;
                    default the Stage 1 solver, Stage 2 passes its own — the
                    closed loop is the same for all three terminal treatments
        plant:      core.plant interface (reset / step / close, n_sub); default
                    RotorPlant(Ts, N_SUB), the Python rotor-speed plant. The
                    co-simulation passes cosim.simscape_link.SimscapePlant.

    Returns:
        X:      MPC-state trajectory [x; f]   (n_sim+1, 17)
        U:      thrust commands f_cmd          (n_sim,   4)
        F_act:  rotor thrust k_f Ω² every Ts/n_sub  (n_sim·n_sub+1, 4)
        X_N:    predicted terminal state x_N of every solve  (n_sim, 17)
        Ts:     sample time [s]
    """
    Ts    = T_horizon / N
    n_sim = int(T_sim / Ts)

    print('Compiling acados solver — takes ~30s on first run...')
    solver = create_solver(x_ref, N, T_horizon)
    print('Solver ready.')

    print('Creating plant simulator...')
    if plant is None:
        plant = RotorPlant(Ts, N_SUB)               # p = 0: no disturbance in Stage 1
    n_sub = plant.n_sub
    x_plant = plant.reset(x0)
    print('Plant ready.\n')

    X     = np.zeros((n_sim + 1, NXM))
    U     = np.zeros((n_sim,     NU))
    X_N   = np.zeros((n_sim,     NXM))
    F_act = np.zeros((n_sim * n_sub + 1, NU))
    X[0]     = rotor_to_thrust_state(x_plant)
    F_act[0] = X[0, NX:]

    try:
        X, U, X_N, F_act = _run(solver, plant, X, U, X_N, F_act, N, n_sim, n_sub)
    finally:
        plant.close()

    print('\nSimulation complete.')
    return X, U, F_act, X_N, Ts


def _run(solver, plant, X, U, X_N, F_act, N, n_sim, n_sub):
    """The receding-horizon loop of simulate(); returns the logs, cut at a solver failure."""
    for k in range(n_sim):
        # set current state as initial condition
        solver.set(0, 'lbx', X[k])
        solver.set(0, 'ubx', X[k])

        # solve OCP
        status = solver.solve()
        if status not in [0, 2]:
            print(f'  [step {k:3d}] solver status {status} — stopping.')
            return X[:k+1], U[:k], X_N[:k], F_act[:k * n_sub + 1]

        # extract first optimal command and the predicted terminal state
        U[k]   = solver.get(0, 'u')
        X_N[k] = solver.get(N, 'x')

        # simulate plant one sample (n_sub substeps, command held)
        X_sub  = plant.step(U[k])
        F_act[k * n_sub + 1:(k + 1) * n_sub + 1] = thrust_from_rotor(X_sub[:, NX:])
        X[k+1] = rotor_to_thrust_state(X_sub[-1])

        if k % 20 == 0:
            print(f'  step {k:3d}/{n_sim}  |  '
                  f'px={X[k,0]:+.3f}  py={X[k,1]:+.3f}  pz={X[k,2]:+.3f}  |  '
                  f'qw={X[k,6]:+.4f}  qx={X[k,7]:+.4f}  qy={X[k,8]:+.4f}  qz={X[k,9]:+.4f}')
    return X, U, X_N, F_act


# ─────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────
if __name__ == '__main__':

    x_ref = X_REF
    # initial state: hovering at the origin — level, stationary, rotors at hover speed
    x0 = rotor_plant_hover_state()

    X, U, F_act, _, Ts = simulate(x0, x_ref, N=20, T_horizon=1.0, T_sim=5.0)

    plot_states(X, Ts, x_ref,
                title='Stage 1 — State Trajectory (Simple Terminal Cost)',
                save_path=os.path.join(RESULTS_DIR, 'states.png'))
    plot_inputs(U, Ts,
                title='Stage 1 — Thrust Commands and Rotor Thrust (Simple Terminal Cost)',
                save_path=os.path.join(RESULTS_DIR, 'inputs.png'),
                F_act=F_act, Ts_act=Ts / N_SUB, f_bounds=(F_MIN, F_MAX))
    plot_3d_trajectory(X, x_ref,
                       title='Stage 1 — 3D Flight Path (Simple Terminal Cost)',
                       save_path=os.path.join(RESULTS_DIR, 'trajectory_3d.png'))
