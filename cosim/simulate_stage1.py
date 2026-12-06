"""
simulate_stage1.py — Stage 1 NMPC on the Simscape Plant (Co-Simulation)
=======================================================================
The Stage 1 closed loop (simulate_basic.simulate, same solver, scenario and
full state feedback) with simscape_plant/quadrotor.slx as the plant instead
of the Python rotor-speed plant. Integration check of the lock-step link:

    Python (WSL)   Stage 1 NMPC, x̂ = [x; k_f Ω²] from x_true
    MATLAB (Win)   quadrotor.slx, input from block cosim_io (COSIM = 1)
    exchange       every Ts / N_SUB = 10 ms (cosim.simscape_link)

The measurement y_meas also arrives but is not used here (full state feedback).

Run:  QUAD_PLOTS=none ./run.sh cosim/simulate_stage1.py  → results/cosim/stage1/
      MATLAB is started by the script (matlab.exe on the PATH, or $QUAD_MATLAB).
"""

import os
os.environ.setdefault('OMP_NUM_THREADS', '1')    # before the solver libraries load

from core.quadrotor_model      import rotor_plant_hover_state, F_MIN, F_MAX
from stage1_basic.simulate_basic import simulate, X_REF, N_SUB
from cosim.simscape_link       import SimscapePlant
from core.plot_utils           import plot_states, plot_inputs, plot_3d_trajectory

RESULTS_DIR = os.path.join('results', 'cosim', 'stage1')
N, T_HORIZON, T_SIM = 20, 1.0, 5.0


if __name__ == '__main__':
    Ts    = T_HORIZON / N
    n_sim = int(T_SIM / Ts)
    plant = SimscapePlant(Ts, N_SUB, t_end=n_sim * Ts)

    X, U, F_act, _, Ts = simulate(rotor_plant_hover_state(), X_REF, N=N,
                                  T_horizon=T_HORIZON, T_sim=T_SIM, plant=plant)

    title = 'Stage 1 on the Simscape plant'
    plot_states(X, Ts, X_REF, title=f'{title} — State Trajectory',
                save_path=os.path.join(RESULTS_DIR, 'states.png'))
    plot_inputs(U, Ts, title=f'{title} — Thrust Commands and Rotor Thrust',
                save_path=os.path.join(RESULTS_DIR, 'inputs.png'),
                F_act=F_act, Ts_act=Ts / N_SUB, f_bounds=(F_MIN, F_MAX))
    plot_3d_trajectory(X, X_REF, title=f'{title} — 3D Flight Path',
                       save_path=os.path.join(RESULTS_DIR, 'trajectory_3d.png'))
