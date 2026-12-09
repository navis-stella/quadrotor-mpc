"""
export_replay.py — Stage 7b Co-Simulation Run → Replay Data for quadrotor_viz.slx
=================================================================================
Turns the logged Simscape run of cosim/simulate_stage7.py
(results/cosim/stage7b/sim_data.npz, keys sim_*) into the signals the
kinematic replay model simscape_plant/quadrotor_viz.slx plays back:

    pose   [t, p (3), a, b, c]       every Ts = 50 ms. Attitude as the Bushing
                                     Joint's rotation sequence R = Rx(a)·Ry(b)·Rz(c)
                                     (body → World), unwrapped
    prop   [t, θ₁ … θ₄]             every Ts/N_SUB = 10 ms. θᵢ = ∫Ωᵢ dt [rad],
                                     Ωᵢ = √(fᵢ/k_f) from the rotor thrust;
                                     sign and visual slow-down are applied in the
                                     model (motor_spin, VIZ_PROP_SCALE)
    ref    [t, p_r (3)]             the reference point handed to the MPC at t_k
    path   (n, 3)                   the reference helix as Spline points
    pillars (3, 3)                  [cx, cy, ρ] per pillar;  z_top: pillar height

For the chase-camera video (simscape_plant/video_stage7b.m) also:
    quat   [t, q (4)]               attitude quaternion [w x y z] every Ts
    pred   (n, N+1, 3)              the MPC's predicted positions of every solve
                                    (only if the run saved P_pred)
    hud    [t, ‖p − p_r‖, gap, speed, max |ωᵢ|, predicted gap]   per sample, for the
                                    info panel (gap = drone ball to nearest pillar surface;
                                    predicted gap = its minimum over the MPC horizon)
    r_safe (3,)                     ρ + r_drone + δ per pillar (the constraint circle)

Nothing is re-simulated: the replay shows the logged run. Between samples the
model interpolates linearly (chord error of the 2 m/s helix at 50 ms: < 1 mm).

Run:  ./run.sh cosim/export_replay.py   → results/cosim/stage7b/replay.mat
      then in MATLAB (simscape_plant/):  replay_stage7b
"""

import os

import numpy as np
from scipy.io import savemat

from core.quadrotor_model             import K_F, NX
from stage7_obstacle.closed_loop       import PILLARS, TS
import stage7_obstacle.ocp_config_obstacle as obs
from stage1_basic.simulate_basic       import N_SUB

RUN_DIR = os.path.join('results', 'cosim', 'stage7b')


def quat_to_bushing_angles(q: np.ndarray) -> np.ndarray:
    """(n, 4) unit quaternions [w, x, y, z] (body → World) → (n, 3) angles (a, b, c)
    with R = Rx(a)·Ry(b)·Rz(c), unwrapped in time."""
    w, x, y, z = q.T
    R00 = 1 - 2 * (y * y + z * z)
    R01 = 2 * (x * y - w * z)
    R02 = 2 * (x * z + w * y)
    R12 = 2 * (y * z - w * x)
    R22 = 1 - 2 * (x * x + y * y)
    a = np.arctan2(-R12, R22)
    b = np.arcsin(np.clip(R02, -1.0, 1.0))
    c = np.arctan2(-R01, R00)
    return np.unwrap(np.column_stack([a, b, c]), axis=0)


def bushing_matrix(abc: np.ndarray) -> np.ndarray:
    """Rx(a)·Ry(b)·Rz(c) for one angle triple (self-check)."""
    a, b, c = abc
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def quat_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


if __name__ == '__main__':
    d   = np.load(os.path.join(RUN_DIR, 'sim_data.npz'))
    X   = d['sim_X']                                     # (n+1, 17) [p v q ω f]
    X_r = d['sim_X_r']                                   # (n, 17)
    F   = d['sim_F_act']                                 # (n·N_SUB+1, 4) rotor thrust

    q   = X[:, 6:10] / np.linalg.norm(X[:, 6:10], axis=1, keepdims=True)
    abc = quat_to_bushing_angles(q)
    err = max(np.abs(bushing_matrix(abc[k]) - quat_matrix(q[k])).max() for k in range(len(q)))
    assert err < 1e-12, f'angle conversion off by {err:.1e}'

    t_x  = np.arange(len(X)) * TS
    h    = TS / N_SUB
    t_f  = np.arange(len(F)) * h
    Om   = np.sqrt(np.maximum(F, 0.0) / K_F)            # rotor speeds [rad/s]
    theta = np.vstack([np.zeros((1, 4)),
                       np.cumsum(0.5 * (Om[1:] + Om[:-1]) * h, axis=0)])   # trapezoid

    t_r  = np.arange(len(X_r)) * TS
    path = X_r[::2, :3]
    pill = np.array([[o.cx, o.cy, o.radius] for o in PILLARS])
    z_top = float(np.ceil(max(X[:, 2].max(), X_r[:, 2].max()) + 0.5))

    n     = len(X_r)
    hud   = np.column_stack([t_r,
                             np.linalg.norm(X[:n, :3] - X_r[:, :3], axis=1),
                             obs.clearance(X[:n, :3], PILLARS).min(axis=1),
                             np.linalg.norm(X[:n, 3:6], axis=1),
                             np.abs(X[:n, 10:13]).max(axis=1)])
    extra = {}
    if 'sim_P_pred' in d.files:
        P_pred = d['sim_P_pred']                         # (n, N+1, 3)
        extra['viz_pred'] = P_pred
        g_pred = np.array([obs.clearance(P_pred[k], PILLARS).min() for k in range(n)])
    else:
        print('  note: sim_data.npz has no P_pred (rerun cosim/simulate_stage7.py) — no predictions')
        g_pred = np.full(n, np.nan)
    hud = np.column_stack([hud, g_pred])

    out = os.path.join(RUN_DIR, 'replay.mat')
    savemat(out, dict(
        viz_pose=np.column_stack([t_x, X[:, :3], abc]),
        viz_quat=np.column_stack([t_x, q]),
        viz_prop=np.column_stack([t_f, theta]),
        viz_ref=np.column_stack([t_r, X_r[:, :3]]),
        viz_path=path, viz_path_full=X_r[:, :3], viz_pillars=pill, viz_z_top=z_top,
        viz_r_safe=np.array([o.r_safe() for o in PILLARS]),
        viz_hud=hud, viz_t_end=float(t_r[-1]), **extra))
    print(f'{out}: {len(t_x)} poses, {len(t_f)} prop samples, {len(path)} path points, '
          f'pillars z_top = {z_top:.1f} m, t_end = {t_r[-1]:.2f} s')
    print(f'  max tilt angle |a|, |b| = {np.degrees(np.abs(abc[:, :2]).max()):.1f}°, '
          f'yaw c in [{np.degrees(abc[:, 2].min()):.1f}, {np.degrees(abc[:, 2].max()):.1f}]°, '
          f'rotor speed {Om.min():.0f}–{Om.max():.0f} rad/s')
