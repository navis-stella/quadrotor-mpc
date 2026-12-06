"""
simulate_stage4.py — Stage 4 (Offset-Free NMPC + EKF / MHE) on the Simscape Plant
================================================================================
The Stage 4 closed loop (stage4_estimation.closed_loop.simulate: same solvers,
scenario, disturbance and output feedback) with simscape_plant/quadrotor.slx as
the plant:

    Python (WSL)   EKF or MHE on y = [p; q; ω] → ẑ = [x̂; f̂; d̂],
                   Stage 3 offset-free NMPC + ss_target on ẑ
    MATLAB (Win)   quadrotor.slx, input from block cosim_io (COSIM = 1),
                   constant disturbance d in block 'disturbance' (cosim_run d)
    exchange       every Ts / N_SUB = 10 ms (cosim.simscape_link)

Unlike Stage 1, the loop closes through the measurement: y_k is Simscape's
y_meas (quadrotor/sensors: ZOH at Ts, same σ as MOCAP_NOISE_STD, its own noise
realization), not SensorSimulator. x_true is only logged (ground truth).

The disturbance enters the plant, not the controller: the estimators see it
only through y, exactly as in the Python run (force in the World frame on the
'body' frame, which sits at the CoM — checked: 1 N gives Δv = 0.2 m/s in
0.2 s and no rotation).

Per estimator:
    results/cosim/stage4/<ekf|mhe>/   figures + sim_data.npz (closed_loop.run)
    results/cosim/stage4/<ekf|mhe>_python_vs_simscape.png
    table: the Python run (results/stage4a_ekf | stage4b_mhe) vs Simscape

Run:  QUAD_PLOTS=none ./run.sh cosim/simulate_stage4.py [ekf|mhe]   (default: both)
      MATLAB is started by the script (matlab.exe on the PATH, or $QUAD_MATLAB),
      once per estimator (~80 s to connect).
"""

import os
os.environ.setdefault('OMP_NUM_THREADS', '1')    # before the solver libraries load

import sys
import numpy as np

from stage4_estimation.closed_loop     import (run, get_disturbance, load_result,
                                               results_dir, ESTIMATORS, STAGE_LABEL)
from stage4_estimation.simulate_compare import print_comparison
from stage1_basic.simulate_basic       import N_SUB
from cosim.simscape_link               import SimscapePlant
from core.plot_utils                   import plot_estimator_comparison

RESULTS_DIR = os.path.join('results', 'cosim', 'stage4')
TS, T_SIM   = 0.05, 10.0          # = closed_loop.simulate defaults


def compare(kind: str, r_sim: dict):
    """Python run of the same estimator (saved by stage4_estimation) vs Simscape."""
    r_py = load_result(results_dir(kind))
    name = r_py['name']
    runs = {f'Python {name}': r_py, f'Simscape {name}': r_sim}
    plot_estimator_comparison(runs, r_py['x_ref'],
                              title=f'{STAGE_LABEL[kind]} — Python plant vs Simscape plant',
                              save_path=os.path.join(RESULTS_DIR,
                                                     f'{kind}_python_vs_simscape.png'))
    print_comparison(runs)
    dp = np.linalg.norm(r_sim['X'][:, :3] - r_py['X'][:, :3], axis=1)
    dd = np.abs(r_sim['D_hat'][-2, :3] - r_py['D_hat'][-2, :3])
    print(f'  max ‖p_sim − p_py‖ = {1e3 * dp.max():.1f} mm (t = {dp.argmax() * TS:.2f} s), '
          f'final {1e3 * dp[-1]:.1f} mm')
    print(f'  final |d̂_f,sim − d̂_f,py| = {np.array2string(dd, precision=4)} N')


if __name__ == '__main__':
    kinds = sys.argv[1:] or list(ESTIMATORS)
    n_sim = int(round(T_SIM / TS))
    for kind in kinds:
        plant = SimscapePlant(TS, N_SUB, t_end=n_sim * TS, d=get_disturbance(0.0))
        r = run(kind, plant=plant, out=os.path.join(RESULTS_DIR, kind),
                label=f'{STAGE_LABEL[kind]} on Simscape')
        compare(kind, r)
