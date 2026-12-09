"""
simulate_stage7.py — Stage 7b (DCBF Obstacle Avoidance) on the Simscape Plant
=============================================================================
The Stage 7 closed loop (stage7_obstacle.closed_loop.simulate: Stage 6 helix
through three pillars, full state feedback, tracking NMPC with the DCBF rows
hⱼ(x_{i+1}) ≥ (1 − γ)·hⱼ(x_i)) with simscape_plant/quadrotor.slx as the plant:

    Python (WSL)   x̂ = [x; k_f Ω²] from Simscape's x_true (full state, as in
                   Stage 7), flatness reference + NMPC with pillar rows
    MATLAB (Win)   quadrotor.slx, input from block cosim_io (COSIM = 1), d = 0
    exchange       every Ts / N_SUB = 10 ms (cosim.simscape_link)

The question: the barrier condition is enforced on the OCP's prediction model
(the Python motor model, RK4 with 2 substeps). On the Simscape plant the
prediction is wrong by the model mismatch, so the gap to a pillar can drop
below the margin δ that the soft constraint keeps on the model. The pillars
exist only in the controller; the plant is unchanged.

Full state feedback as in Stage 7: an estimator would add its own error,
and a near miss could no longer be put down to the plant alone.

The script runs the loop on the Python rotor plant, then on Simscape, and
compares the gaps, the tracking error and the body rates.

Results:  results/cosim/stage7b/   figures of the Simscape run + python_vs_simscape.png

Run:  QUAD_PLOTS=none ./run.sh cosim/simulate_stage7.py [γ]   (default GAMMA = 0.2)
"""

import os
os.environ.setdefault('OMP_NUM_THREADS', '1')    # before the solver libraries load

import sys
import numpy as np

import stage7_obstacle.closed_loop         as cl
import stage7_obstacle.ocp_config_obstacle as obs
from stage7_obstacle.closed_loop           import PILLARS, TS, N_SIM, MARGIN
from stage7_obstacle.simulate_obst_dcbf    import GAMMA, sweep_row, print_sweep
from stage4_estimation.closed_loop         import OMEGA_MPC_MOTOR
from stage1_basic.simulate_basic           import N_SUB
from cosim.simscape_link                   import SimscapePlant
from core.plot_utils                       import plot_plant_comparison

RESULTS_DIR = os.path.join('results', 'cosim', 'stage7b')


def compare(r_py: dict, r_sim: dict, gamma: float) -> None:
    t    = np.arange(N_SIM) * TS
    runs = (('Python plant', r_py), ('Simscape plant', r_sim))
    gap  = {l: obs.clearance(r['X'][:-1, :3], PILLARS).min(axis=1) for l, r in runs}
    e_p  = {l: np.linalg.norm(r['X'][:-1, :3] - r['X_r'][:, :3], axis=1) for l, r in runs}
    w    = {l: np.abs(r['X'][:-1, 10:13]).max(axis=1) for l, r in runs}
    dp   = np.linalg.norm(r_sim['X'][:-1, :3] - r_py['X'][:-1, :3], axis=1)
    marks = [(k * TS, f'P{j + 1}') for k, j in cl.encounters(r_py['X_r'])]

    print('\n' + '═' * 70)
    print(f'  Stage 7b (γ = {gamma:g}) — Python plant vs Simscape plant')
    print('═' * 70)
    print(f'    max ‖p_sim − p_py‖ : {1e3 * dp.max():.1f} mm (t = {t[dp.argmax()]:.2f} s)')
    print_sweep([sweep_row(r_py), sweep_row(r_sim)])
    print('    (first row: Python plant, second: Simscape plant)')

    plot_plant_comparison([
        ('min gap to a pillar [m]', False, [(l, t, gap[l]) for l, _ in runs],
         (MARGIN, f'margin δ = {MARGIN:g} m')),
        ('‖p − p_r‖ [m]', False, [(l, t, e_p[l]) for l, _ in runs], None),
        ('max |ωᵢ| [rad/s]', False, [(l, t, w[l]) for l, _ in runs],
         (OMEGA_MPC_MOTOR, f'soft bound {OMEGA_MPC_MOTOR:.2f}')),
    ], f'Stage 7b (DCBF, γ = {gamma:g}) — Python plant vs Simscape plant',
        os.path.join(RESULTS_DIR, 'python_vs_simscape.png'), t_marks=marks)


if __name__ == '__main__':
    gamma = float(sys.argv[1]) if len(sys.argv) > 1 else GAMMA

    print('── Python rotor plant ──')
    r_py = cl.simulate(gamma=gamma, verbose=False)

    print('\n── Simscape plant ──')
    plant = SimscapePlant(TS, N_SUB, t_end=N_SIM * TS)
    r_sim = cl.simulate(gamma=gamma, plant=plant)
    title = f'Stage 7b on the Simscape plant (DCBF, γ = {gamma:g})'
    cl.summarize(r_sim, title + ', full state')
    cl.make_figures(r_sim, RESULTS_DIR, title)

    compare(r_py, r_sim, gamma)
    keys = ('X', 'X_r', 'U', 'U_r', 'F_act', 'status', 'T_mpc', 'slack', 'P_pred')
    np.savez(os.path.join(RESULTS_DIR, 'sim_data.npz'),
             **{f'py_{k}': r_py[k] for k in keys}, **{f'sim_{k}': r_sim[k] for k in keys})
