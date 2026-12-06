"""
simulate_stage6.py — Stage 6 (Trajectory Tracking + MHE) on the Simscape Plant
==============================================================================
The Stage 6 closed loop (stage6_trajectory.simulate_trajectory.simulate: helix,
flatness reference with the motor feedforward, certified MHE on y = [p; q; ω],
tracking NMPC) with simscape_plant/quadrotor.slx as the plant:

    Python (WSL)   MHE on Simscape's y_meas → ẑ = [x̂; f̂; d̂],
                   flatness reference under d̂ + tracking NMPC
    MATLAB (Win)   quadrotor.slx, input from block cosim_io (COSIM = 1), d = 0
    exchange       every Ts / N_SUB = 10 ms (cosim.simscape_link)

Unlike Stages 1 and 4 (mostly near hover) the helix changes the rotor speeds
all the time (2 m/s on a 2 m radius, climbing), so the parts where the two plants
differ — the shape of the Simscape speed loop, the rotor reaction and
gyroscopic torques — act during the whole flight, and the flatness
feedforward U_r = k_f (Ω_r + τ_m Ω̇_r)² is built from the Python motor model.

The script first runs the same loop on the Python rotor plant (sensor seed 42),
then on Simscape (its own noise realization), and compares them.

Results:  results/cosim/stage6/   figures of the Simscape run + python_vs_simscape.png

Run:  QUAD_PLOTS=none ./run.sh cosim/simulate_stage6.py
      MATLAB is started by the script (matlab.exe on the PATH, or $QUAD_MATLAB),
      ~80 s to connect; the 23 s flight then takes a few minutes in lock step.
"""

import os
os.environ.setdefault('OMP_NUM_THREADS', '1')    # before the solver libraries load

import numpy as np

import stage6_trajectory.simulate_trajectory as s6
from stage6_trajectory.simulate_trajectory import TS, N_SIM, PHASES, T_CRUISE
from stage4_estimation.closed_loop         import OMEGA_MPC_MOTOR
from stage1_basic.simulate_basic           import N_SUB
from cosim.simscape_link                   import SimscapePlant
from core.quadrotor_model                  import OMEGA_MAX, NX, F_MIN, F_MAX
from core.plot_utils                       import (plot_states, plot_inputs, plot_3d_trajectory,
                                                   plot_tracking_error, plot_disturbance,
                                                   plot_solve_times, plot_plant_comparison)

RESULTS_DIR = os.path.join('results', 'cosim', 'stage6')
TITLE       = 'Stage 6 on the Simscape plant'


def figures(res: dict) -> None:
    out = RESULTS_DIR
    plot_tracking_error(res['X'], res['X_r'], TS, f'{TITLE}: tracking error',
                        os.path.join(out, 'tracking_error.png'), t_marks=PHASES)
    plot_states(res['X'], TS, res['X_r'], f'{TITLE}: states vs reference x_r',
                os.path.join(out, 'states.png'), Y=res['Y'])
    plot_inputs(res['U'], TS, f'{TITLE}: thrust commands, rotor thrust (dashed: u_r)',
                os.path.join(out, 'inputs.png'), U_ref=res['U_r'],
                F_act=res['F_act'], Ts_act=TS / N_SUB, f_bounds=(F_MIN, F_MAX))
    plot_3d_trajectory(res['X'], res['X_r'], f'{TITLE}: 3D flight path',
                       os.path.join(out, 'trajectory_3d.png'), P_meas=res['Y'][:, :3])
    plot_disturbance(res['D_hat'], res['D_true'], TS, f'{TITLE}: disturbance estimate',
                     os.path.join(out, 'disturbance.png'))
    plot_solve_times(res['T_est'], res['T_mpc'], TS, TS, 'MHE',
                     f'{TITLE}: computation time per call', os.path.join(out, 'solve_time.png'))


def compare(r_py: dict, r_sim: dict) -> None:
    t   = np.arange(N_SIM) * TS
    e   = {k: s6.tracking_errors(r)[0] for k, r in (('py', r_py), ('sim', r_sim))}
    dp  = np.linalg.norm(r_sim['X'][:-1, :3] - r_py['X'][:-1, :3], axis=1)
    w   = {k: np.abs(r['X'][:-1, 10:13]).max(axis=1) for k, r in (('py', r_py), ('sim', r_sim))}
    fhe = {k: np.abs(r['X_hat'][:, NX:] - r['X'][:-1, NX:]).max(axis=1)
           for k, r in (('py', r_py), ('sim', r_sim))}
    dfh = {k: np.linalg.norm(r['D_hat'][:, :3], axis=1) for k, r in (('py', r_py), ('sim', r_sim))}
    cruise = t >= T_CRUISE + 2.0

    print('\n' + '═' * 66)
    print('  Stage 6 — Python plant vs Simscape plant')
    print('═' * 66)
    print(f'    max ‖p_sim − p_py‖          : {1e3 * dp.max():.1f} mm (t = {t[dp.argmax()]:.2f} s),'
          f' t ≥ {T_CRUISE + 2:.0f} s: {1e3 * dp[cruise].max():.1f} mm')
    for k, lab in (('py', 'Python  '), ('sim', 'Simscape')):
        print(f'    {lab} ‖p − p_r‖ RMS (t ≥ {T_CRUISE + 2:.0f} s): '
              f'{1e3 * np.sqrt(np.mean(e[k][cruise] ** 2)):.1f} mm,'
              f'  max |ω| {w[k].max():.2f} rad/s,  max ‖d̂_f‖ (t ≥ {T_CRUISE + 2:.0f} s)'
              f' {dfh[k][cruise].max():.3f} N')

    lab = (('Python plant', 'py'), ('Simscape plant', 'sim'))
    c   = lambda y: [(l, t[1:], y[k][1:]) for l, k in lab]    # k = 0: start, all errors 0
    plot_plant_comparison([
        ('‖p − p_r‖ [m]', True, c(e), None),
        ('max |ωᵢ| [rad/s]', False, c(w), (OMEGA_MAX, f'MHE envelope {OMEGA_MAX:g}')),
        ('max |f̂ᵢ − fᵢ| [N]', True, c(fhe), None),
        ('‖d̂_f‖ [N] (true d = 0)', True, c(dfh), None),
    ], 'Stage 6 — Python plant vs Simscape plant', os.path.join(RESULTS_DIR,
                                                               'python_vs_simscape.png'),
        t_marks=PHASES)


if __name__ == '__main__':
    print('── Python rotor plant ──')
    r_py = s6.simulate()
    s6.summarize(r_py, 'MHE, Python plant')

    print('\n── Simscape plant ──')
    plant = SimscapePlant(TS, N_SUB, t_end=N_SIM * TS)
    r_sim = s6.simulate(plant=plant)
    s6.summarize(r_sim, 'MHE, Simscape plant')
    print(f'    (soft rate bound {OMEGA_MPC_MOTOR:.2f} rad/s)')

    figures(r_sim)
    compare(r_py, r_sim)
    np.savez(os.path.join(RESULTS_DIR, 'sim_data.npz'),
             **{f'py_{k}': v for k, v in r_py.items() if isinstance(v, np.ndarray)},
             **{f'sim_{k}': v for k, v in r_sim.items() if isinstance(v, np.ndarray)})
