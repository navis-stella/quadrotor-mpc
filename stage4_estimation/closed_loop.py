"""
closed_loop.py — Stage 4 Shared Closed Loop (EKF / MHE)
=======================================================
Extends Stage 3 (offset-free NMPC under full state feedback) to the
realistic case: the velocity is not measured, every channel is noisy, and
the augmented state must be estimated. This module is the ONE closed loop
both estimators run in; the entry scripts only pick the estimator:

    simulate_ekf.py      Stage 4a  state_est_ekf.ExtendedKalmanFilter
    simulate_mhe.py      Stage 4b  state_est_mhe.MovingHorizonEstimator
    simulate_compare.py  loads both saved runs → comparison figure + table

Shared by both runs — the estimator is the only difference:
    model               motor dynamics: plant core.plant.RotorPlant ([x; Ω]),
                        MPC (speed coordinates, core.rotor_mpc) and EKF ([x; f],
                        ḟ = 2 k_f Ω Ω̇) with the exact speed loop,
                        the MHE with its hover linearization (f_cmd − f)/τ_m
                        (cosim/simulate_stage4.py: the Simscape plant instead)
    augmented state     z = [x; f; d] (23), f and d unmeasured
    measurement         sensor_simulator     (y = [p; q; ω], MOCAP_NOISE_STD, seed)
    controller          Stage 3 offset-free NMPC + ss_target  (d̂ in the prediction,
                                                                target under d̂)
    disturbance         get_disturbance()    (constant from t = 0)
    reference, x0       X_REF, hover at the origin (rotors at hover speed)
    initial prior       z̄₀ = project_thrust_lag_measurement(y₀)
                        (v = 0, f = f_hover, d = 0)
    rates               see below

Scenario (inherited from Stage 3 for direct comparability):
    d_fx = +0.5 N     (wind, world x)
    d_fy = -0.3 N     (wind, world y)
    d_fz = -2.943 N   (30% mass error)

Loop (multi-rate capable; currently single-rate, r = 1):
    Ts     = 0.05 s    plant, sensor, estimator       (base rate, index k)
    Ts_mpc = 0.05 s    NMPC, every r = Ts_mpc / Ts samples; thrust held (ZOH)
    The two horizons are independent: MPC 1 s (N = 20); MHE N = ⌈1.5·T_min/Ts⌉
    from the certificate (state_est_mhe) — it may well exceed the MPC's.

    y_k   = sensor(x_k)                                ← partial measurement
    ẑ_k   = estimator.step(y_k, u_{k-1})               ← EKF or MHE
    if k mod r = 0:
        (x_s, f_s) = ss_target(x_ref, d̂_k)            ← equilibrium under d̂
        u_k = MPC(x̂_k, x_s, f_s, d̂_k)                 ← MPC uses the ESTIMATE
    else u_k = u_{k-1}
    x_{k+1} = plant(x_k, u_k, d_true)                  ← ground truth, 5 substeps of Ts/5

    Information timing: the EKF is a filter (ẑ_k uses y_k); the MHE is in
    prediction form as in the paper (ẑ_k uses y up to k-1).

Body-rate limit:
    The MHE certificate holds on |ωᵢ| ≤ OMEGA_MAX. The MPC keeps the plant
    inside it with a soft |ωᵢ| ≤ 0.85·OMEGA_MAX (both runs, same controller;
    0.9 sufficed without motor lag, see OMEGA_MPC_MOTOR);
    the MHE additionally imposes the hard |ω̂ᵢ| ≤ OMEGA_MAX of the paper
    (and F_MIN ≤ f̂ᵢ ≤ F_MAX, the certified thrust range).

Computation time:
    Wall-clock time of every estimator call and every controller call
    (target calculator + MPC solve), compared with the real-time budgets
    Ts and Ts_mpc. OMP_NUM_THREADS = 1: acados is built with OpenMP, and on
    problems this small thread start-up costs more than it saves.

Results of each run:
    results/stage4a_ekf/, results/stage4b_mhe/   figures + sim_data.npz (all arrays,
                                                 reloaded by simulate_compare.py)
"""

import os
os.environ.setdefault('OMP_NUM_THREADS', '1')    # before the solver libraries load

import time
import numpy as np

from core.quadrotor_model                    import (
    rotor_plant_hover_state,
    rotor_to_thrust_state, thrust_from_rotor, quat_normalize,
    project_thrust_lag_measurement,
    OMEGA_MAX, F_MIN, F_MAX, NX, NXM, NU, ND,
)
from stage3_offsetfree.ocp_config_offsetfree import (create_solver, set_reference,
                                                     set_disturbance_param)
from stage1_basic.simulate_basic             import N_SUB
from core.plant                              import RotorPlant
from core.ss_target                          import compute_ss_target, print_ss_target
from core.sensor_simulator                   import SensorSimulator, MOCAP_NOISE_STD
from stage4_estimation.state_est_ekf         import ExtendedKalmanFilter, default_ekf_R
from stage4_estimation.state_est_mhe         import MovingHorizonEstimator
from core.plot_utils                         import (
    plot_states, plot_inputs, plot_3d_trajectory, plot_disturbance,
    plot_velocity_estimation, plot_thrust_estimation, plot_solve_times,
)

# MPC soft rate limit — margin to the certified envelope (also used by
# Stages 6–7). The thrust lag delays the braking torque, so the true rate
# overshoots a soft box: 0.9·OMEGA_MAX (enough on the 13-state model) let
# it reach 2.03 rad/s, outside the envelope; 0.85 keeps it inside.
OMEGA_MPC_MOTOR = 0.85 * OMEGA_MAX  # [rad/s]
ESTIMATORS  = ('ekf', 'mhe')
STAGE_LABEL = {'ekf': 'Stage 4a — EKF', 'mhe': 'Stage 4b — MHE'}
STAGE_DIR   = {'ekf': 'stage4a_ekf',    'mhe': 'stage4b_mhe'}     # results/<dir>, docs/<dir>.md
SS_WINDOW   = 5.0                   # [s] steady-state window for metrics (last 5 s, t = 5–10 s)

# Reference: hover at (2, 1, 3); initial state: hover at the origin, level, at rest
X_REF = np.array([
    2.0, 1.0, 3.0,           # px, py, pz
    0.0, 0.0, 0.0,           # vx, vy, vz
    1.0, 0.0, 0.0, 0.0,      # qw, qx, qy, qz
    0.0, 0.0, 0.0,           # p, q, r
])


# ─────────────────────────────────────────────────────────────────
# Disturbance scenario  (same values as Stage 3)
# ─────────────────────────────────────────────────────────────────
def get_disturbance(t: float) -> np.ndarray:
    """Constant disturbance active from t = 0."""
    d = np.zeros(ND)
    d[0] =  0.5             # d_fx =  0.5 N   (wind in world x)
    d[1] = -0.3             # d_fy = -0.3 N   (wind in world y)
    d[2] = -0.981 * 3       # d_fz = -2.943 N (30% mass error, Δm·g)
    return d


# ─────────────────────────────────────────────────────────────────
# Estimator factory
# ─────────────────────────────────────────────────────────────────
def make_estimator(kind: str, Ts: float, z0: np.ndarray, sensor_noise: dict):
    """Both estimators start from the same prior z̄₀; the EKF's R is matched to the sensor."""
    if kind == 'ekf':
        return ExtendedKalmanFilter(Ts=Ts, z0=z0, R=default_ekf_R(sensor_noise))
    if kind == 'mhe':
        return MovingHorizonEstimator(Ts=Ts, z0=z0)
    raise ValueError(f'unknown estimator {kind!r}, choose from {ESTIMATORS}')


# ─────────────────────────────────────────────────────────────────
# Closed-loop simulation
# ─────────────────────────────────────────────────────────────────
def simulate(estimator:    str,
             x_ref:        np.ndarray = X_REF,
             N_mpc:        int   = 20,
             T_horizon:    float = 1.0,
             Ts:           float = 0.05,
             T_sim:        float = 10.0,
             sensor_noise: dict  = MOCAP_NOISE_STD,
             sensor_seed:  int   = 42,
             plant                = None) -> dict:
    """
    Closed-loop offset-free NMPC with the chosen estimator.

    Args:
        estimator:        'ekf' or 'mhe'
        N_mpc, T_horizon: MPC horizon; Ts_mpc = T_horizon / N_mpc
        Ts:               base rate of plant, sensor and estimator;
                          Ts_mpc must be an integer multiple of it
        sensor_noise:     σ dict for SensorSimulator (None = noise-free);
                          also sets the EKF's R
        plant:            core.plant interface (reset / step / close, n_sub);
                          default RotorPlant(Ts, N_SUB, d = get_disturbance(0)).
                          A plant with its own sensors (attribute y, e.g.
                          cosim.simscape_link.SimscapePlant) supplies y_k; the
                          disturbance must then be set in the plant itself.

    Returns:
        result dict with X, X_hat, D_hat, U, D_true, X_s, F_act, T_est, T_mpc,
        x_ref, Ts, Ts_mpc, name, info
        X is the model-side true state [x; f = k_f Ω²] (17), X_hat its estimate.
    """
    Ts_mpc = T_horizon / N_mpc
    r_mpc  = int(round(Ts_mpc / Ts))
    assert r_mpc >= 1 and np.isclose(r_mpc * Ts, Ts_mpc), \
        f'Ts_mpc = {Ts_mpc} s must be an integer multiple of Ts = {Ts} s'
    n_sim = int(round(T_sim / Ts))
    nx = NXM

    # ── Controller, plant, sensor ──────────────────────────────
    print('Compiling acados NMPC solver (offset-free, motor model) and the plant...')
    mpc    = create_solver(x_ref, N=N_mpc, T_horizon=T_horizon, omega_max=OMEGA_MPC_MOTOR)
    if plant is None:
        plant = RotorPlant(Ts, N_SUB, d=get_disturbance(0.0))   # d is constant
    n_sub  = plant.n_sub
    sensor = SensorSimulator(noise_std=sensor_noise, seed=sensor_seed)
    own_y  = hasattr(plant, 'y')       # plant with its own sensors (Simscape)

    # ── Storage (all on the base grid Ts) ──────────────────────
    X      = np.zeros((n_sim + 1, nx))       # true state [x; f] (ground truth)
    Z_hat  = np.zeros((n_sim + 1, nx + ND))  # estimate ẑ = [x̂; f̂; d̂]
    U      = np.zeros((n_sim,     NU))       # applied (held) thrust commands
    D_true = np.zeros((n_sim,     ND))
    X_s    = np.zeros((n_sim,     NX))       # steady-state target (body)
    T_est  = np.full (n_sim, np.nan)         # wall-clock [s]
    T_mpc  = np.full (n_sim, np.nan)         # wall-clock [s], NaN = held input
    F_act  = np.zeros((n_sim * n_sub + 1, NU))   # rotor thrust every Ts/n_sub
    def measure(k):
        return plant.y.copy() if own_y else sensor.measure(X[k])

    try:
        x_plant  = plant.reset(rotor_plant_hover_state())   # [x; Ω], rotors at hover speed
        X[0]     = rotor_to_thrust_state(x_plant)
        F_act[0] = X[0, NX:]

        # ── Estimator: same prior z̄₀ from the first measurement ──
        # (built after reset; the Simscape link waits up to 120 s per reply,
        #  the MHE build takes ~12 s)
        y = measure(0)
        print(f'Building {estimator.upper()}...')
        est = make_estimator(estimator, Ts, project_thrust_lag_measurement(y), sensor_noise)
        print(f'Ready — {est.name} at Ts = {Ts} s, MPC at Ts_mpc = {Ts_mpc} s '
              f'(every {r_mpc} samples), |ω| ≤ {OMEGA_MPC_MOTOR:.2f} rad/s in the MPC, '
              f'y from {"the plant" if own_y else "SensorSimulator"}.\n')

        X, Z_hat, U, D_true, X_s, T_est, T_mpc, F_act, x_s, u_s = _loop(
            est, mpc, plant, measure, y, x_ref, X, Z_hat, U, D_true, X_s,
            T_est, T_mpc, F_act, n_sim, n_sub, r_mpc, N_mpc, Ts)
    finally:
        plant.close()

    # Pad the last estimate slot for shape alignment with X in plots
    Z_hat[-1] = Z_hat[-2]

    if np.any(Z_hat[-1, nx:] != 0):
        print_ss_target(x_ref, X_s[-1], u_s, Z_hat[-1, nx:])

    print('\nSimulation complete.')
    return {
        'X': X, 'X_hat': Z_hat[:, :nx], 'D_hat': Z_hat[:, nx:],
        'U': U, 'D_true': D_true, 'X_s': X_s, 'F_act': F_act,
        'T_est': T_est, 'T_mpc': T_mpc, 'x_ref': x_ref,
        'Ts': Ts, 'Ts_mpc': Ts_mpc,
        'name': est.name, 'info': est.info(),
    }


def _loop(est, mpc, plant, measure, y, x_ref, X, Z_hat, U, D_true, X_s,
          T_est, T_mpc, F_act, n_sim, n_sub, r_mpc, N_mpc, Ts):
    nx = NXM
    for k in range(n_sim):
        t = k * Ts

        # 1. Measure (y₀ was taken above to build the prior)
        if k > 0:
            y = measure(k)

        # 2. Estimate ẑ_k = [x̂_k; d̂_k]
        t0 = time.perf_counter()
        z_hat = est.step(y, U[k-1] if k > 0 else None)
        T_est[k] = time.perf_counter() - t0
        Z_hat[k] = z_hat
        d_hat    = z_hat[nx:]

        # 3. Offset-free NMPC every r_mpc base steps
        if k % r_mpc == 0:
            t0 = time.perf_counter()
            x_hat    = quat_normalize(z_hat[:nx].copy())   # MPC wants unit q
            x_s, u_s = compute_ss_target(x_ref, d_hat, f_min=F_MIN)
            set_disturbance_param(mpc, d_hat, N_mpc)
            set_reference        (mpc, x_s,   u_s, N_mpc)
            mpc.set(0, 'lbx', x_hat)
            mpc.set(0, 'ubx', x_hat)
            status   = mpc.solve()
            T_mpc[k] = time.perf_counter() - t0
            if status not in [0, 2]:
                print(f'  [step {k:3d}] MPC solver status {status} — stopping.')
                X, Z_hat, U, D_true, X_s, T_est, T_mpc, F_act = (
                    X[:k+1], Z_hat[:k+1], U[:k], D_true[:k], X_s[:k],
                    T_est[:k], T_mpc[:k], F_act[:k * n_sub + 1])
                break
            u_k = mpc.get(0, 'u')
        U[k]   = u_k                             # ZOH between MPC updates
        X_s[k] = x_s

        # 4. Plant step with the TRUE disturbance (set in the plant; logged
        #    here), n_sub substeps, input held
        d_true    = get_disturbance(t)
        D_true[k] = d_true
        X_sub     = plant.step(U[k])
        F_act[k * n_sub + 1:(k + 1) * n_sub + 1] = thrust_from_rotor(X_sub[:, NX:])
        X[k+1]    = rotor_to_thrust_state(X_sub[-1])

        # Progress log (once per second)
        if k % int(round(1.0 / Ts)) == 0:
            print(f'  step {k:3d}/{n_sim}  t={t:5.2f}s  |  '
                  f'px={X[k,0]:+.3f}(x_s={x_s[0]:+.3f})  |  '
                  f'v̂x={z_hat[3]:+.3f}(true:{X[k,3]:+.3f})  |  '
                  f'd̂_fz={d_hat[2]:+.3f}(true:{d_true[2]:+.3f})', flush=True)

    return X, Z_hat, U, D_true, X_s, T_est, T_mpc, F_act, x_s, u_s


# ─────────────────────────────────────────────────────────────────
# Result I/O  (sim_data.npz next to the figures of each run)
# ─────────────────────────────────────────────────────────────────
def results_dir(kind: str) -> str:
    return f'results/{STAGE_DIR[kind]}'


def save_result(result: dict, out_dir: str) -> str:
    path = os.path.join(out_dir, 'sim_data.npz')
    os.makedirs(out_dir, exist_ok=True)
    np.savez(path, **result)
    print(f'Data saved: {path}')
    return path


def load_result(out_dir: str) -> dict:
    path = os.path.join(out_dir, 'sim_data.npz')
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} not found — run the corresponding '
                                f'simulate_<ekf|mhe>.py first.')
    with np.load(path) as f:
        r = {k: f[k] for k in f.files}
    for k in ('Ts', 'Ts_mpc'):
        r[k] = float(r[k])
    for k in ('name', 'info'):
        r[k] = str(r[k])
    return r


# ─────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────
def metrics(result: dict) -> dict:
    """Steady-state errors over the last SS_WINDOW seconds, envelope, computation time [ms]."""
    X, X_hat, D_hat, D_true, Ts, x_ref = (result['X'], result['X_hat'], result['D_hat'],
                                          result['D_true'], result['Ts'], result['x_ref'])
    n = int(round(SS_WINDOW / Ts))
    ms = lambda T: T[~np.isnan(T)] * 1e3
    return {
        'pos_err':   np.mean(np.abs(X[-n:, :3] - x_ref[:3]), axis=0),
        'v_err':     np.mean(np.abs(X_hat[-n:, 3:6] - X[-n:, 3:6]), axis=0),
        'd_err':     np.mean(np.abs(D_hat[-n-1:-1] - D_true[-n:]), axis=0),
        'omega_max': np.abs(X[:, 10:13]).max(),
        'T_est':     ms(result['T_est']),
        'T_mpc':     ms(result['T_mpc']),
    }


def _time_line(name: str, T_ms: np.ndarray, budget_s: float) -> str:
    return (f'    {name}:  mean {T_ms.mean():6.2f}  median {np.median(T_ms):6.2f}  '
            f'p99 {np.percentile(T_ms, 99):6.2f}  max {T_ms.max():6.2f} ms   '
            f'budget {budget_s * 1e3:.0f} ms, over {np.mean(T_ms > budget_s * 1e3):5.1%}')


def print_summary(result: dict):
    m = metrics(result)
    name = result['name']
    win  = f'last {SS_WINDOW:.0f} s'

    print('\n' + '=' * 72)
    print(f'STAGE 4 — {name} + OFFSET-FREE NMPC — CLOSED-LOOP SUMMARY')
    print('=' * 72)
    print(f'  Steady-state position error ({win}):')
    for i, ax in enumerate('xyz'):
        print(f'    Δp{ax} = {m["pos_err"][i]:.4f} m')
    print(f'\n  Velocity estimation error ({win}):')
    for i, ax in enumerate('xyz'):
        print(f'    Δv{ax} = {m["v_err"][i]:.4f} m/s')
    if result['X'].shape[1] == NXM:                     # motor model: f is estimated
        n = int(round(SS_WINDOW / result['Ts']))
        f_err = np.mean(np.abs(result['X_hat'][-n:, NX:] - result['X'][-n:, NX:]), axis=0)
        print(f'\n  Thrust estimation error ({win}, f not measured):')
        print('    ' + '  '.join(f'Δf{i+1} = {e:.4f} N' for i, e in enumerate(f_err)))
    print(f'\n  Disturbance estimation error ({win}):')
    for i, nm in enumerate(['d_fx', 'd_fy', 'd_fz']):
        print(f'    Δ{nm} = {m["d_err"][i]:.4f} N')
    for i, nm in enumerate(['d_τx', 'd_τy', 'd_τz']):
        print(f'    Δ{nm} = {m["d_err"][3+i]:.6f} N·m')
    ok = '✓' if m['omega_max'] <= OMEGA_MAX else '✗'
    print(f'\n  max |ω| (true) = {m["omega_max"]:.3f} rad/s   '
          f'≤ {OMEGA_MAX} (certified envelope)  {ok}')
    print( '\n  Computation time (wall clock):')
    print(_time_line(f'{name:3s}', m['T_est'], result['Ts']))
    print(_time_line('MPC', m['T_mpc'], result['Ts_mpc']))
    print(f'    {result["info"]}')
    print('=' * 72)


# ─────────────────────────────────────────────────────────────────
# Entry point shared by simulate_ekf.py / simulate_mhe.py
# ─────────────────────────────────────────────────────────────────
def run(kind: str, plant=None, out: str | None = None, label: str | None = None) -> dict:
    """Simulate one estimator, save data + figures, print summary.
    plant / out / label: see simulate(); default results_dir(kind), STAGE_LABEL[kind]."""
    r     = simulate(kind, plant=plant)
    out   = out or results_dir(kind)
    label = label or STAGE_LABEL[kind]
    x_ref = r['x_ref']

    save_result(r, out)
    plot_states             (r['X'], r['Ts'], x_ref,
                             title=f'{label} — Plant State',
                             save_path=f'{out}/states.png')
    plot_velocity_estimation(r['X'], r['X_hat'], r['Ts'],
                             title=f'{label} — Velocity Estimate vs Truth',
                             save_path=f'{out}/velocity_estimation.png')
    plot_disturbance        (r['D_hat'][:-1], r['D_true'], r['Ts'],
                             title=f'{label} — Disturbance Estimate',
                             save_path=f'{out}/disturbance.png')
    if 'F_act' in r:
        plot_thrust_estimation(r['X'], r['X_hat'], r['U'], r['Ts'],
                               title=f'{label} — Thrust Estimate vs Truth (f not measured)',
                               save_path=f'{out}/thrust_estimation.png',
                               F_act=r['F_act'], Ts_act=r['Ts'] / N_SUB)
        plot_inputs         (r['U'], r['Ts'],
                             title=f'{label} — Thrust Commands and Rotor Thrust',
                             save_path=f'{out}/inputs.png',
                             F_act=r['F_act'], Ts_act=r['Ts'] / N_SUB, f_bounds=(F_MIN, F_MAX))
    else:
        plot_inputs         (r['U'], r['Ts'],
                             title=f'{label} — Motor Thrusts',
                             save_path=f'{out}/inputs.png')
    plot_3d_trajectory      (r['X'], x_ref,
                             title=f'{label} — 3D Flight Path',
                             save_path=f'{out}/trajectory_3d.png')
    plot_solve_times        (r['T_est'], r['T_mpc'], r['Ts'], r['Ts_mpc'], r['name'],
                             title=f'{label} — Computation Time per Call',
                             save_path=f'{out}/solve_time.png')
    print_summary(r)
    return r
