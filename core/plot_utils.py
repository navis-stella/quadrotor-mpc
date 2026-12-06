"""
plot_utils.py — All Stages Shared Plotting Functions
====================================================
Every figure of the project is drawn here; simulation scripts only choose
titles and paths.

    plot_states, plot_inputs, plot_3d_trajectory     all stages
    plot_terminal_constraint                         V_N vs α       (Stage 2a)
    plot_disturbance                                 d̂ vs d        (Stage 3+)
    plot_velocity_estimation                         v̂ vs v        (Stage 4)
    plot_solve_times                                 estimator vs MPC compute time
    plot_estimator_comparison                        EKF vs MHE     (Stage 4)
    plot_artificial_reference                        p, p_a*, r     (Stage 5)
    plot_tracking_error                              ‖p − p_r‖, ∠(q, q_r)  (Stage 6)
    plot_obstacle_topview, plot_obstacle_clearance   pillars, gap   (Stage 7a)
    plot_dcbf_sweep                                  DCBF γ sweep   (Stage 7b)
    plot_tube_states, plot_tube_inputs,              x in z ⊕ S, ν in Mv ⊕ MKS,
    plot_tube_certificate                            e/h_S, w/w̄   (Stage 8)
    plot_smpc_chance, plot_smpc_prediction           realizations vs chance
                                                     constraints, κσ_k  (Stage 9)
    plot_motor_steps                                 thrust step responses, plant
                                                     vs MPC lag model   (motor dynamics)

All functions require explicit title and save_path — no stage-specific
defaults here, so each simulation script controls its own labeling.
Stage-specific extras are optional keyword arguments that default to None
(e.g. Stage 3's X_s / t_switch), so callers that omit them are unaffected.

Display (env var QUAD_PLOTS, read at each plot):
    show  (default)  every figure is saved at once and stays open WITHOUT
                     blocking; one plt.show() at interpreter exit opens all
                     windows together — the run is never held up by a window
    none             save only, each figure is closed (batch runs); also the
                     behavior on a non-interactive backend such as Agg
"""

import os
import atexit
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from core.quadrotor_model import quat_to_euler, f_hover, NU


def _ensure_dir(save_path: str) -> None:
    """Create the parent directory of save_path if it doesn't exist."""
    d = os.path.dirname(save_path)
    if d:
        os.makedirs(d, exist_ok=True)


_NON_INTERACTIVE = {'agg', 'pdf', 'ps', 'svg', 'cairo', 'pgf', 'template'}
_show_at_exit    = False


def _show() -> None:
    """
    Hand the just-saved current figure to the display policy (QUAD_PLOTS).
    A blocking plt.show() per figure would stall the run until each window
    is closed; instead the figure stays open and _show_all, registered once
    with atexit, shows every open figure in a single blocking call.
    """
    global _show_at_exit
    mode = os.environ.get('QUAD_PLOTS', 'show').lower()
    if mode == 'none' or matplotlib.get_backend().lower() in _NON_INTERACTIVE:
        plt.close(plt.gcf())
        return
    if not _show_at_exit:
        # registered after pyplot's own atexit cleanup → runs before it (LIFO)
        atexit.register(_show_all)
        _show_at_exit = True


def _show_all() -> None:
    """Open all figures together; returns when the last window is closed."""
    if plt.get_fignums():
        print(f'\n{len(plt.get_fignums())} figure window(s) open — '
              'close them to exit (QUAD_PLOTS=none: save only).')
        plt.show()


def _mark_switch(ax, t_switch: float, label: str) -> None:
    """Shade t ≥ t_switch and draw the switching instant (no-op for None)."""
    if t_switch is None:
        return
    xlim = ax.get_xlim()
    ax.axvspan(t_switch, xlim[1], alpha=0.05, color='green')
    ax.axvline(t_switch, color='green', ls='-.', lw=1, alpha=0.8, label=label)
    ax.set_xlim(xlim)                   # the span must not widen the axis


# ─────────────────────────────────────────────────────────────────
# State Trajectories
# ─────────────────────────────────────────────────────────────────
def plot_states(X:            np.ndarray,
                Ts:           float,
                x_ref:        np.ndarray,
                title:        str,
                save_path:    str,
                X_s:          np.ndarray = None,
                t_switch:     float      = None,
                switch_label: str        = 'switch',
                Y:            np.ndarray = None):
    """
    Plot state trajectories (4 rows × 3 columns).

    The internal state uses quaternions, but the attitude row is plotted as
    Euler angles (roll/pitch/yaw in degrees) for human readability.

    x_ref is a constant set point (13,) — or, Stage 6, a time-varying
    reference (m, 13) on the same grid Ts, drawn as a dashed curve.

    Optional (Stage 3):
        X_s       (n, 13) equilibrium targets from ss_target — drawn on the
                  attitude row, the only one where they differ from x_ref
                  (p_s = p_ref, v_s = ω_s = 0)
        t_switch  [s] instant to mark (offset-free activation)

    Optional (Stage 6):
        Y         (n, 10) noisy measurements y = [p; q; ω] on the grid Ts —
                  dots on the position, attitude and rate rows (v is not
                  measured)

    Layout:
        Row 0:  px, py, pz             (position)
        Row 1:  vx, vy, vz             (velocity)
        Row 2:  φ,  θ,  ψ              (attitude — converted from quaternion)
        Row 3:  p,  q,  r              (angular rates)
    """
    t_x = np.arange(X.shape[0]) * Ts

    X_ref      = np.atleast_2d(x_ref)              # (1, 13) set point or (m, 13)
    t_r        = np.arange(X_ref.shape[0]) * Ts
    euler_traj = np.rad2deg(quat_to_euler(X[:, 6:10]))
    euler_ref  = np.rad2deg(quat_to_euler(X_ref[:, 6:10]))

    def ref_line(ax, r):
        if len(r) == 1:
            ax.axhline(r[0], color='r', linestyle='--', linewidth=1, label='ref')
        else:
            ax.plot(t_r, r, 'r--', linewidth=1, label='ref')
    if X_s is not None:
        t_s     = np.arange(X_s.shape[0]) * Ts
        euler_s = np.rad2deg(quat_to_euler(X_s[:, 6:10]))
    if Y is not None:
        t_y     = np.arange(Y.shape[0]) * Ts
        euler_y = np.rad2deg(quat_to_euler(Y[:, 3:7]))

    def meas_dots(ax, y):
        if Y is not None:
            ax.plot(t_y, y, '.', color='darkgoldenrod', ms=2.5, alpha=0.6, label='measured', zorder=1)

    fig, axes = plt.subplots(4, 3, figsize=(14, 12))
    fig.suptitle(title, fontsize=14)

    # ── Row 0: position ────────────────────────────────────────
    pos_labels = ['px [m]', 'py [m]', 'pz [m]']
    for i in range(3):
        ax = axes[0][i]
        meas_dots(ax, None if Y is None else Y[:, i])
        ax.plot(t_x, X[:, i], 'b', linewidth=1.2, label='state')
        ref_line(ax, X_ref[:, i])
        _mark_switch(ax, t_switch, switch_label)
        ax.set_ylabel(pos_labels[i])
        ax.set_xlabel('t [s]')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    # ── Row 1: velocity ────────────────────────────────────────
    vel_labels = ['vx [m/s]', 'vy [m/s]', 'vz [m/s]']
    for i in range(3):
        ax = axes[1][i]
        ax.plot(t_x, X[:, 3 + i], 'b', linewidth=1.2, label='state')
        ref_line(ax, X_ref[:, 3 + i])
        _mark_switch(ax, t_switch, switch_label)
        ax.set_ylabel(vel_labels[i])
        ax.set_xlabel('t [s]')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    # ── Row 2: attitude (Euler angles from quaternion) ─────────
    att_labels = ['roll φ [°]', 'pitch θ [°]', 'yaw ψ [°]']
    for i in range(3):
        ax = axes[2][i]
        meas_dots(ax, None if Y is None else euler_y[:, i])
        ax.plot(t_x, euler_traj[:, i], 'b', linewidth=1.2, label='state')
        ref_line(ax, euler_ref[:, i])
        if X_s is not None:
            ax.plot(t_s, euler_s[:, i], 'g--', linewidth=1, alpha=0.8, label='eq. target')
        _mark_switch(ax, t_switch, switch_label)
        ax.set_ylabel(att_labels[i])
        ax.set_xlabel('t [s]')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    # ── Row 3: angular rates ───────────────────────────────────
    rate_labels = ['p [rad/s]', 'q [rad/s]', 'r [rad/s]']
    for i in range(3):
        ax = axes[3][i]
        meas_dots(ax, None if Y is None else Y[:, 7 + i])
        ax.plot(t_x, X[:, 10 + i], 'b', linewidth=1.2, label='state')
        ref_line(ax, X_ref[:, 10 + i])
        _mark_switch(ax, t_switch, switch_label)
        ax.set_ylabel(rate_labels[i])
        ax.set_xlabel('t [s]')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


# ─────────────────────────────────────────────────────────────────
# Input Trajectories
# ─────────────────────────────────────────────────────────────────
def plot_inputs(U:            np.ndarray,
                Ts:           float,
                title:        str,
                save_path:    str,
                t_switch:     float = None,
                switch_label: str   = 'switch',
                U_ref:        np.ndarray = None,
                F_act:        np.ndarray = None,
                Ts_act:       float      = None,
                f_bounds:     tuple      = None):
    """
    Plot input (motor thrust) trajectories.

    Layout (1 row × 2 columns):
        Left:   individual motor thrusts f1-f4 overlaid
        Right:  total thrust T = f1+f2+f3+f4  vs  mg

    Optional (Stage 3): t_switch [s] instant to mark (offset-free activation).
    Optional (Stage 6): U_ref (n, 4) feedforward u_r — dashed, same colors.
    Optional (motor dynamics):
        F_act     (m, 4) thrust the rotors actually produce, k_f Ω², sampled
                  every Ts_act (default Ts) — solid lines; U (the command)
                  is then drawn as thin steps
        f_bounds  (f_min, f_max) input bounds, dotted red lines
    """
    t_u = np.arange(U.shape[0]) * Ts
    if F_act is not None:
        t_f = np.arange(F_act.shape[0]) * (Ts if Ts_act is None else Ts_act)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    fig.suptitle(title, fontsize=14)

    # ── Left: individual motor thrusts ─────────────────────────
    input_labels = ['f1', 'f2', 'f3', 'f4']
    colors       = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    ax = axes[0]
    for i in range(NU):
        if F_act is None:
            ax.step(t_u, U[:, i], where='post', color=colors[i],
                    linewidth=1.2, label=input_labels[i])
        else:
            ax.plot(t_f, F_act[:, i], color=colors[i], linewidth=1.4,
                    label=f'{input_labels[i]} (rotor k_f Ω²)')
            ax.step(t_u, U[:, i], where='post', color=colors[i],
                    linewidth=0.7, alpha=0.6,
                    label='commands f_cmd' if i == 0 else None)
        if U_ref is not None:
            ax.step(t_u, U_ref[:, i], where='post', color=colors[i],
                    linestyle='--', linewidth=0.9, alpha=0.8)
    if f_bounds is not None:
        for lim in f_bounds:
            ax.axhline(lim, color='r', linestyle=':', linewidth=0.9)
    ax.axhline(f_hover, color='k', linestyle='--', linewidth=1, alpha=0.5, label='f_hover')
    _mark_switch(ax, t_switch, switch_label)
    ax.set_ylabel('thrust [N]')
    ax.set_xlabel('t [s]')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # ── Right: total thrust ────────────────────────────────────
    ax = axes[1]
    T_total = U.sum(axis=1)
    if F_act is None:
        ax.step(t_u, T_total, where='post', color='purple', linewidth=1.2, label='T_total')
    else:
        ax.plot(t_f, F_act.sum(axis=1), color='purple', linewidth=1.4, label='T_total (rotors)')
        ax.step(t_u, T_total, where='post', color='purple', linewidth=0.7, alpha=0.6,
                label='Σ f_cmd')
    if U_ref is not None:
        ax.step(t_u, U_ref.sum(axis=1), where='post', color='purple',
                linestyle='--', linewidth=0.9, alpha=0.8, label='T_ref (u_r)')
    ax.axhline(4 * f_hover, color='k', linestyle='--', linewidth=1, alpha=0.5, label='mg')
    _mark_switch(ax, t_switch, switch_label)
    ax.set_ylabel('total thrust [N]')
    ax.set_xlabel('t [s]')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


# ─────────────────────────────────────────────────────────────────
# 3D Trajectory
# ─────────────────────────────────────────────────────────────────
def plot_3d_trajectory(X:         np.ndarray,
                       x_ref:     np.ndarray,
                       title:     str,
                       save_path: str,
                       P_meas:    np.ndarray = None,
                       cylinders: np.ndarray = None):
    """
    Plot the 3D flight path of the quadrotor.

    x_ref: target set point (≥3,) — or, Stage 6, a reference path (m, ≥3),
    drawn as a dashed curve with its end point as the target.
    Optional (Stage 6): P_meas (n, 3) noisy position measurements (dark-yellow dots).
    Optional (Stage 7): cylinders (n_c, 3) rows [cx, cy, ρ] — vertical pillars,
    drawn over the z-range of the flight.
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    if cylinders is not None:
        z_lo, z_hi = min(X[:, 2].min(), 0.0), X[:, 2].max() + 0.5
        th, zz = np.meshgrid(np.linspace(0, 2 * np.pi, 40), [z_lo, z_hi])
        for cx, cy, rho in np.atleast_2d(cylinders):
            ax.plot_surface(cx + rho * np.cos(th), cy + rho * np.sin(th), zz,
                            color='gray', alpha=0.35, linewidth=0)

    if P_meas is not None:
        ax.scatter(P_meas[:, 0], P_meas[:, 1], P_meas[:, 2], s=2, c='darkgoldenrod',
                   alpha=0.5, depthshade=False, label='measured p')

    ax.plot(X[:, 0], X[:, 1], X[:, 2], 'b-', linewidth=1.5, label='trajectory')
    if np.ndim(x_ref) == 2:
        ax.plot(x_ref[:, 0], x_ref[:, 1], x_ref[:, 2], 'r--', linewidth=1, label='reference')
        x_ref = x_ref[-1]
    ax.scatter(*X[0, :3],  color='green', s=100, marker='o', label='start')
    ax.scatter(*x_ref[:3], color='red',   s=100, marker='*', label='target')

    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_zlabel('z [m]')
    ax.set_title(title)
    ax.legend()

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


# ─────────────────────────────────────────────────────────────────
# Terminal Constraint Diagnostic  (Stage 2a — QIH)
# ─────────────────────────────────────────────────────────────────
def plot_terminal_constraint(X_N:       np.ndarray,
                             x_ref:     np.ndarray,
                             P:         np.ndarray,
                             alpha:     float,
                             Ts:        float,
                             title:     str,
                             save_path: str):
    """
    Plot V_N(k) = (x_N(k) - x_ref)^T P (x_N(k) - x_ref) over time,
    compared to the terminal set radius alpha.

    This is the key QIH diagnostic:
        V_N <= alpha  →  terminal constraint satisfied
        V_N >  alpha  →  slack variable is nonzero
    """
    n_sim = X_N.shape[0]
    t = np.arange(n_sim) * Ts

    dX  = X_N - x_ref
    V_N = np.einsum('ki,ij,kj->k', dX, P, dX)

    fig, axes = plt.subplots(2, 1, figsize=(14, 7))
    fig.suptitle(title, fontsize=14)

    # ── Top: V_N vs alpha (log scale) ──────────────────────────
    ax = axes[0]
    ax.semilogy(t, V_N, 'b', linewidth=1.2,
                label=r'$V_N = \Delta x_N^\top P \, \Delta x_N$')
    ax.axhline(alpha, color='r', linestyle='--', linewidth=1.5,
               label=rf'$\alpha = {alpha:.2e}$')
    ax.set_ylabel(r'$V_N$  (log scale)')
    ax.set_xlabel('t [s]')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_title('Terminal cost V_N vs. allowed region α')

    # ── Bottom: V_N / alpha ratio ──────────────────────────────
    ax = axes[1]
    ratio = V_N / alpha
    ax.semilogy(t, ratio, 'b', linewidth=1.2)
    ax.axhline(1.0, color='r', linestyle='--', linewidth=1.5,
               label='boundary (ratio = 1)')
    y_lo, y_hi = ax.get_ylim()
    ax.axhspan(y_lo, 1.0, alpha=0.1, color='green', label='inside Ω_α (slack = 0)')
    ax.set_ylim(y_lo, y_hi)
    ax.set_ylabel(r'$V_N / \alpha$  (log scale)')
    ax.set_xlabel('t [s]')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_title('Constraint violation ratio (>1 means slack is active)')

    n_violated = np.sum(V_N > alpha)
    print(f'\n  Terminal constraint summary:')
    print(f'    alpha               = {alpha:.6f}')
    print(f'    V_N range           = [{V_N.min():.4f},  {V_N.max():.4f}]')
    print(f'    max V_N / alpha     = {ratio.max():.1f}x')
    print(f'    steps violated      = {n_violated}/{n_sim}  '
          f'({100*n_violated/n_sim:.0f}%)')
    print(f'    steps feasible      = {n_sim - n_violated}/{n_sim}  '
          f'({100*(n_sim - n_violated)/n_sim:.0f}%)')

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


# ─────────────────────────────────────────────────────────────────
# Disturbance Estimation  (Stage 3+)
# ─────────────────────────────────────────────────────────────────
def plot_disturbance(D_hat:        np.ndarray,
                     D_true:       np.ndarray,
                     Ts:           float,
                     title:        str,
                     save_path:    str,
                     t_switch:     float = None,
                     switch_label: str   = 'switch'):
    """
    Plot estimated vs true disturbance over time (2 rows × 3 columns).

    Layout:
        Row 0:  d_fx, d_fy, d_fz   (force disturbances)
        Row 1:  d_τx, d_τy, d_τz   (torque disturbances)

    Used by any stage with disturbance estimation (EKF or MHE).
    Optional (Stage 3): t_switch [s] instant to mark (offset-free activation).
    """
    n = D_hat.shape[0]
    t = np.arange(n) * Ts

    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    fig.suptitle(title, fontsize=14)

    force_labels  = ['d_fx [N]', 'd_fy [N]', 'd_fz [N]']
    torque_labels = ['d_τx [N·m]', 'd_τy [N·m]', 'd_τz [N·m]']

    for i in range(3):
        ax = axes[0][i]
        ax.plot(t, D_true[:, i], 'r--', lw=1.5, label='true')
        ax.plot(t, D_hat[:, i],  'b',   lw=1.2, label='estimated')
        _mark_switch(ax, t_switch, switch_label)
        ax.set_ylabel(force_labels[i])
        ax.set_xlabel('t [s]')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

        ax = axes[1][i]
        ax.plot(t, D_true[:, 3+i], 'r--', lw=1.5, label='true')
        ax.plot(t, D_hat[:, 3+i],  'b',   lw=1.2, label='estimated')
        _mark_switch(ax, t_switch, switch_label)
        ax.set_ylabel(torque_labels[i])
        ax.set_xlabel('t [s]')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


# ─────────────────────────────────────────────────────────────────
# Velocity Estimation  (Stage 4 — the unmeasured physical state)
# ─────────────────────────────────────────────────────────────────
def plot_velocity_estimation(X:         np.ndarray,
                             X_hat:     np.ndarray,
                             Ts:        float,
                             title:     str,
                             save_path: str):
    """
    Compare true vs estimated linear velocity — the key unmeasured state.

    Position, quaternion, and angular rate are measured directly, so their
    estimates track truth closely (uninteresting). Velocity is the state
    that must be inferred through the model coupling ṗ = v, and its
    convergence is the estimator's actual test.
    """
    t = np.arange(X.shape[0]) * Ts

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(title, fontsize=14)

    labels = ['vx [m/s]', 'vy [m/s]', 'vz [m/s]']
    for i in range(3):
        ax = axes[i]
        ax.plot(t, X[:, 3+i],     'r--', lw=1.5, label='true')
        ax.plot(t, X_hat[:, 3+i], 'b',   lw=1.2, label='estimate')
        ax.set_ylabel(labels[i])
        ax.set_xlabel('t [s]')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


# ─────────────────────────────────────────────────────────────────
# Thrust Estimation  (Stage 4 motor model — f is not measured)
# ─────────────────────────────────────────────────────────────────
def plot_thrust_estimation(X:         np.ndarray,
                           X_hat:     np.ndarray,
                           U:         np.ndarray,
                           Ts:        float,
                           title:     str,
                           save_path: str,
                           F_act:     np.ndarray = None,
                           Ts_act:    float      = None):
    """
    True rotor thrust vs the estimate f̂ for each motor, with the command.

    X, X_hat: (n+1, 17) [x; f] true / estimated, sampled every Ts
    U:        (n, 4) thrust commands (held over each Ts)
    F_act:    optional rotor thrust on a finer grid Ts_act (plant substeps)
    """
    t = np.arange(X.shape[0]) * Ts
    fig, axes = plt.subplots(2, 2, figsize=(15, 7), sharex=True)
    fig.suptitle(title, fontsize=14)

    for i, ax in enumerate(axes.ravel()):
        ax.step(np.arange(U.shape[0]) * Ts, U[:, i], where='post',
                color='0.6', lw=0.8, label='command f_cmd')
        if F_act is not None:
            ax.plot(np.arange(F_act.shape[0]) * Ts_act, F_act[:, i], 'r--', lw=1.2,
                    label='true k_f Ω²')
        else:
            ax.plot(t, X[:, 13+i], 'r--', lw=1.2, label='true k_f Ω²')
        ax.plot(t, X_hat[:, 13+i], 'b', lw=1.2, label='estimate f̂')
        ax.set_ylabel(f'f{i+1} [N]')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc='upper right')
    for ax in axes[1]:
        ax.set_xlabel('t [s]')

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


# ─────────────────────────────────────────────────────────────────
# Computation Time  (estimator vs MPC)
# ─────────────────────────────────────────────────────────────────
_C_MPC, _C_EST = '#1f77b4', '#d62728'


def plot_solve_times(T_est:     np.ndarray,
                     T_mpc:     np.ndarray,
                     Ts_est:    float,
                     Ts_mpc:    float,
                     est_name:  str,
                     title:     str,
                     save_path: str):
    """
    Per-call computation time of the estimator and the MPC against their
    real-time budgets (the sample time each one must finish within).

    T_est, T_mpc: wall-clock times [s] on the base grid Ts_est; NaN where
    that component did not run (the MPC runs every Ts_mpc / Ts_est steps).

    Left : time series — shows start-up transients and spikes
    Right: distribution (box plot, whiskers 1–99 %)
    """
    T_est, T_mpc = T_est * 1e3, T_mpc * 1e3
    t      = np.arange(len(T_est)) * Ts_est
    ok_est = ~np.isnan(T_est)
    ok_mpc = ~np.isnan(T_mpc)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4.5),
                                   gridspec_kw={'width_ratios': [3, 1]})
    fig.suptitle(title, fontsize=14)

    ax1.plot(t[ok_est], T_est[ok_est], '.', ms=3, color=_C_EST, label=est_name)
    ax1.plot(t[ok_mpc], T_mpc[ok_mpc], '.', ms=3, color=_C_MPC, label='MPC')
    ax1.axhline(Ts_est * 1e3, color=_C_EST, ls='--', lw=1,
                label=f'budget {est_name}  {Ts_est * 1e3:.0f} ms')
    ax1.axhline(Ts_mpc * 1e3, color=_C_MPC, ls='--', lw=1,
                label=f'budget MPC  {Ts_mpc * 1e3:.0f} ms')
    ax1.set_yscale('log')
    ax1.set_xlabel('t [s]')
    ax1.set_ylabel('computation time [ms]')
    ax1.legend(fontsize=8, loc='upper right')
    ax1.grid(True, which='both', alpha=0.3)

    ax2.boxplot([T_mpc[ok_mpc], T_est[ok_est]], whis=(1, 99),
                showfliers=True, flierprops={'markersize': 2})
    ax2.set_xticks([1, 2], ['MPC', est_name])
    ax2.set_yscale('log')
    ax2.set_ylabel('computation time [ms]')
    ax2.grid(True, which='both', alpha=0.3)

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


# ─────────────────────────────────────────────────────────────────
# Estimator Comparison  (Stage 4 — EKF vs MHE, same closed loop)
# ─────────────────────────────────────────────────────────────────
def plot_estimator_comparison(results:   dict,
                              x_ref:     np.ndarray,
                              title:     str,
                              save_path: str):
    """
    Overlay the runs of several estimators on the identical closed loop.

    results: {name: result dict from closed_loop.simulate (or load_result)}
    Panels:  tracking error ‖p − p_ref‖, velocity estimation error ‖v̂ − v‖,
             force-disturbance estimation error ‖d̂_f − d_f‖,
             estimator computation time — all on log scales
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 8), sharex=True)
    fig.suptitle(title, fontsize=14)
    ax_p, ax_v, ax_d, ax_t = axes.ravel()

    for name, r in results.items():
        X, X_hat, D_hat, D_true, Ts = (r['X'], r['X_hat'], r['D_hat'],
                                       r['D_true'], r['Ts'])
        t   = np.arange(X.shape[0]) * Ts
        t_k = np.arange(D_true.shape[0]) * Ts
        ax_p.plot(t,   np.linalg.norm(X[:, :3] - x_ref[:3], axis=1),           lw=1.2, label=name)
        ax_v.plot(t,   np.linalg.norm(X_hat[:, 3:6] - X[:, 3:6], axis=1),      lw=1.0, label=name)
        ax_d.plot(t_k, np.linalg.norm(D_hat[:-1, :3] - D_true[:, :3], axis=1), lw=1.0, label=name)
        ax_t.plot(t_k, r['T_est'] * 1e3, '.', ms=2, label=name)

    Ts = next(iter(results.values()))['Ts']
    ax_t.axhline(Ts * 1e3, color='k', ls='--', lw=1, label=f'budget {Ts * 1e3:.0f} ms')
    for ax, lab in ((ax_p, '‖p − p_ref‖ [m]'), (ax_v, '‖v̂ − v‖ [m/s]'),
                    (ax_d, '‖d̂_f − d_f‖ [N]'), (ax_t, 'estimator time [ms]')):
        ax.set_ylabel(lab)
        ax.set_yscale('log')
        ax.grid(True, which='both', alpha=0.3)
        ax.legend(fontsize=8)
    ax_d.set_xlabel('t [s]')
    ax_t.set_xlabel('t [s]')

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


def plot_plant_comparison(panels:    list,
                          title:     str,
                          save_path: str,
                          t_marks:   list = None):
    """
    The same closed loop on two plants (co-simulation: Python vs Simscape),
    one quantity per panel.

    panels:  [(ylabel, log, [(label, t, y), ...], hline), ...]
             log: log y-axis;  hline: (value, label) drawn dashed, or None
    t_marks: optional [(t, label), ...] events marked in every panel
    """
    n = len(panels)
    fig, axes = plt.subplots(n, 1, figsize=(15, 2.8 * n), sharex=True, squeeze=False)
    fig.suptitle(title, fontsize=14)
    for ax, (ylabel, log, curves, hline) in zip(axes[:, 0], panels):
        for label, t, y in curves:
            ax.plot(t, y, lw=1.1, label=label)
        if hline is not None:
            ax.axhline(hline[0], color='k', ls='--', lw=1, label=hline[1])
        for t_m, lab in (t_marks or []):
            ax.axvline(t_m, color='k', ls=':', lw=0.8)
            ax.text(t_m, 1.0, f' {lab}', transform=ax.get_xaxis_transform(),
                    fontsize=7, va='top')
        if log:
            ax.set_yscale('log')
        ax.set_ylabel(ylabel)
        ax.grid(True, which='both', alpha=0.3)
        ax.legend(fontsize=8, loc='upper right')
    axes[-1, 0].set_xlabel('t [s]')

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


# ─────────────────────────────────────────────────────────────────
# Artificial Reference  (Stage 5 — tracking MPC)
# ─────────────────────────────────────────────────────────────────
def plot_artificial_reference(X:         np.ndarray,
                              P_a:       np.ndarray,
                              R:         np.ndarray,
                              R_star:    np.ndarray,
                              Ts:        float,
                              y_lb:      np.ndarray,
                              y_ub:      np.ndarray,
                              title:     str,
                              save_path: str):
    """
    The key Stage 5 figure: how the artificial reference p_a* moves.

    X       (n+1, ≥13)  closed-loop states (position = X[:, :3])
    P_a     (n, 3)      optimal artificial reference p_a*(t) per MPC call
    R       (n, 3)      external reference r(t)
    R_star  (n, 3)      optimal reachable reference y_r*(t) = argmin_{Y_s} V_o
    y_lb/ub (3,)        bounds of Y_s (shaded outside)

    Expected (convergence to the optimal reachable steady state, Limon et
    al., IEEE TAC 2018): p_a* slides from p toward r and settles at y_r*;
    p follows p_a*. If r ∉ Y_s, p_a* stops at the boundary of Y_s.
    """
    t_x = np.arange(X.shape[0]) * Ts
    t_k = np.arange(P_a.shape[0]) * Ts

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    fig.suptitle(title, fontsize=14)
    labels = ['x [m]', 'y [m]', 'z [m]']

    for i in range(3):
        ax = axes[i]
        ax.step(t_k, R[:, i],      'r--', where='post', lw=1.3, label='r (reference)')
        ax.step(t_k, R_star[:, i], 'k:',  where='post', lw=1.5, label='y_r* (best reachable)')
        ax.plot(t_k, P_a[:, i],    'g',   lw=1.5, label='p_a* (artificial)')
        ax.plot(t_x, X[:, i],      'b',   lw=1.2, label='p (state)')
        lo, hi = ax.get_ylim()
        if y_ub[i] < hi:                          # shade only bounds in view
            ax.axhspan(y_ub[i], hi, color='gray', alpha=0.12, label='outside Y_s')
        if y_lb[i] > lo:
            ax.axhspan(lo, y_lb[i], color='gray', alpha=0.12)
        ax.set_ylim(lo, hi)
        ax.set_ylabel(labels[i])
        ax.set_xlabel('t [s]')
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=7, loc='lower right')

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


# ─────────────────────────────────────────────────────────────────
# Tracking Error  (Stage 6 — time-varying reference)
# ─────────────────────────────────────────────────────────────────
def plot_tracking_error(X:         np.ndarray,
                        X_r:       np.ndarray,
                        Ts:        float,
                        title:     str,
                        save_path: str,
                        t_marks:   list = None):
    """
    Position and attitude tracking error against a time-varying reference.

    X    (n+1, ≥13)  closed-loop states;  X_r (n, 13) reference at the same
                     instants (rows 0..n−1 are compared)
    t_marks          optional [(t, label), ...] phase boundaries to mark

    Left : ‖p − p_r‖ [m]                (log scale — shows the transient
                                          and the residual level together)
    Right: attitude error angle [°] = 2·arccos|⟨q, q_r⟩|  (double-cover safe)
    """
    n   = X_r.shape[0]
    t   = np.arange(n) * Ts
    e_p = np.linalg.norm(X[:n, :3] - X_r[:, :3], axis=1)
    q   = X[:n, 6:10] / np.linalg.norm(X[:n, 6:10], axis=1, keepdims=True)
    dot = np.abs(np.sum(q * X_r[:, 6:10], axis=1))
    e_q = np.rad2deg(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))

    fig, axes = plt.subplots(1, 2, figsize=(15, 4))
    fig.suptitle(title, fontsize=14)
    for ax, e, lab in ((axes[0], e_p, '‖p − p_r‖ [m]'),
                       (axes[1], e_q, 'attitude error [°]')):
        ax.plot(t, e, 'b', lw=1.2)
        for t_m, label in (t_marks or []):
            ax.axvline(t_m, color='k', ls=':', lw=1)
            ax.text(t_m, 1.0, f' {label}', transform=ax.get_xaxis_transform(),
                    fontsize=8, va='top')
        ax.set_ylabel(lab)
        ax.set_xlabel('t [s]')
        ax.grid(True, which='both', alpha=0.3)
    axes[0].set_yscale('log')

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


# ─────────────────────────────────────────────────────────────────
# Obstacles  (Stage 7 — pillar avoidance)
# ─────────────────────────────────────────────────────────────────
def plot_obstacle_topview(X:         np.ndarray,
                          X_r:       np.ndarray,
                          pillars:   np.ndarray,
                          r_drone:   float,
                          margin:    float,
                          title:     str,
                          save_path: str,
                          P_pred:    list = None):
    """
    Top view (x–y) of the flight around vertical pillars.

    X       (n+1, ≥2)  closed-loop path;  X_r (n, ≥2) reference path
    pillars (n_p, 3)   rows [cx, cy, ρ]
    P_pred             optional [(t, (N+1, ≥2) predicted path), ...] — MPC
                       predictions at a few instants (thin green, ● = node 0)

    Per pillar: filled disk = the pillar (radius ρ); dashed = ρ + r_drone,
    where the drone centre would touch it; dotted = ρ + r_drone + δ, the
    circle the constraint keeps every predicted node out of.
    """
    fig, ax = plt.subplots(figsize=(8.5, 8))
    ax.plot(X_r[:, 0], X_r[:, 1], 'r--', lw=1, label='reference')
    ax.plot(X[:, 0],   X[:, 1],   'b-',  lw=1.3, label='trajectory')
    for j, (t_p, P) in enumerate(P_pred or []):
        ax.plot(P[:, 0], P[:, 1], 'g.-', lw=0.8, ms=3,
                label='MPC prediction' if j == 0 else None)
        ax.plot(P[0, 0], P[0, 1], 'go', ms=5)
    th = np.linspace(0, 2 * np.pi, 200)
    for j, (cx, cy, rho) in enumerate(np.atleast_2d(pillars)):
        ax.fill(cx + rho * np.cos(th), cy + rho * np.sin(th), color='gray', alpha=0.5,
                label='pillar' if j == 0 else None)
        for r, ls, lab in ((rho + r_drone, '--', 'ρ + r_drone (contact)'),
                           (rho + r_drone + margin, ':', 'ρ + r_drone + δ (constraint)')):
            ax.plot(cx + r * np.cos(th), cy + r * np.sin(th), 'k', ls=ls, lw=0.8,
                    label=lab if j == 0 else None)
        ax.text(cx, cy, f'P{j + 1}', ha='center', va='center', fontsize=9, color='white')
    ax.plot(*X[0, :2], 'go', ms=8, label='start')
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc='upper right')

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


def plot_obstacle_clearance(C:         np.ndarray,
                            C_between: np.ndarray,
                            slack:     np.ndarray,
                            Ts:        float,
                            margin:    float,
                            title:     str,
                            save_path: str):
    """
    Gap between drone ball and pillar surfaces over time.

    C          (n+1, n_p)  gap at the samples  ‖p_xy − c‖ − ρ − r_drone  [m]
    C_between  (n, n_p)    smallest gap on the segment p_k → p_{k+1}
    slack      (n,)        largest pillar slack of each MPC solve [m²]

    Left : min over pillars of the gap (one curve per pillar, clipped to the
           region near contact); 0 = touching, δ = the constraint level.
    Right: the slack — 0 means the soft constraint acted as the hard one.
    """
    t_x = np.arange(C.shape[0]) * Ts
    t_s = np.arange(C_between.shape[0]) * Ts
    fig, axes = plt.subplots(1, 2, figsize=(15, 4), gridspec_kw={'width_ratios': [2, 1]})
    fig.suptitle(title, fontsize=14)

    ax = axes[0]
    for j in range(C.shape[1]):
        line, = ax.plot(t_x, C[:, j], lw=1.2, label=f'P{j + 1}')
        ax.plot(t_s, C_between[:, j], ':', lw=0.8, color=line.get_color())
    ax.axhline(0.0,    color='r', lw=1, label='contact')
    ax.axhline(margin, color='k', lw=1, ls='--', label='δ (constraint)')
    ax.set_ylim(-0.05, 1.0)
    ax.set_xlabel('t [s]')
    ax.set_ylabel('gap to pillar [m]')
    ax.set_title('solid: at samples, dotted: between samples', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc='upper right', ncol=2)

    ax = axes[1]
    ax.plot(np.arange(len(slack)) * Ts, slack, 'm', lw=1.2)
    ax.set_xlabel('t [s]')
    ax.set_ylabel('max pillar slack [m²]')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


def plot_dcbf_sweep(curves:    list,
                    t_window:  tuple,
                    margin:    float,
                    omega_max: float,
                    title:     str,
                    save_path: str):
    """
    Stage 7b: closed-loop runs for several DCBF decay rates γ, side by side.

    curves  [(label, t (n,), gap (n,), e_p (n,), w (n,)), ...] — gap = min over
            pillars of the gap to the pillar surface [m], e_p = ‖p − p_r‖ [m],
            w = max |ωᵢ| [rad/s]
    t_window  (t0, t1) time range shown

    Left : gap — a small γ bends away earlier and approaches δ gently
    Middle: ‖p − p_r‖ — when the avoidance starts and what it costs
    Right: max |ωᵢ| against the soft rate bound — how hard the swerve is
    """
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    fig.suptitle(title, fontsize=14)
    cmap = plt.get_cmap('viridis')
    for c, (label, t, gap, e_p, w) in enumerate(curves):
        m   = (t >= t_window[0]) & (t <= t_window[1])
        col = cmap(c / max(len(curves) - 1, 1))
        axes[0].plot(t[m], gap[m], color=col, lw=1.3, label=label)
        axes[1].plot(t[m], e_p[m], color=col, lw=1.3, label=label)
        axes[2].plot(t[m], w[m],   color=col, lw=1.3, label=label)
    axes[0].axhline(margin, color='k', ls='--', lw=1, label='δ (constraint)')
    axes[0].axhline(0.0, color='r', lw=1, label='contact')
    axes[0].set_ylim(-0.05, 1.5)
    axes[0].set_ylabel('gap to nearest pillar [m]')
    axes[1].set_ylabel('‖p − p_r‖ [m]')
    axes[2].axhline(omega_max, color='k', ls='--', lw=1, label='soft rate bound')
    axes[2].set_ylabel('max |ωᵢ| [rad/s]')
    for ax in axes:
        ax.set_xlabel('t [s]')
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc='upper right')

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


# ─────────────────────────────────────────────────────────────────
# Tube MPC  (Stage 8 — robust tube around the nominal trajectory)
# ─────────────────────────────────────────────────────────────────
_TUBE_NAMES = ['px − p_ref [m]', 'py − p_ref [m]', 'pz − p_ref [m]',
               'vx [m/s]', 'vy [m/s]', 'vz [m/s]',
               'qx [-]', 'qy [-]', 'qz [-]',
               'p [rad/s]', 'q [rad/s]', 'r [rad/s]']


def plot_tube_states(X_e:       np.ndarray,
                     Z:         np.ndarray,
                     h_x:       np.ndarray,
                     Ts:        float,
                     idx_x:     np.ndarray,
                     x_bound:   np.ndarray,
                     x_bar:     np.ndarray,
                     title:     str,
                     save_path: str):
    """
    Stage 8: true state x against the nominal z with the tube z ± h_S (4 × 3).

    X_e     (n+1, ≥12) plant state in deviation coordinates [p − p_ref, v, qv, ω, (δf)] — first 12 plotted
    Z       (n+1, ≥12) nominal state
    h_x     (≥12,)     support of the tube S along each axis (cross-section)
    idx_x, x_bound, x_bar   constrained coordinates, X and X̄ = X ⊖ S

    The tube guarantee is that the blue curve never leaves the green band;
    the nominal (green) stays inside X̄ (orange), so x stays inside X (red).
    """
    t = np.arange(X_e.shape[0]) * Ts
    fig, axes = plt.subplots(4, 3, figsize=(14, 12))
    fig.suptitle(title, fontsize=14)
    for j, ax in enumerate(axes.flat):
        ax.fill_between(t, Z[:, j] - h_x[j], Z[:, j] + h_x[j], color='green', alpha=0.15,
                        lw=0, label='tube z ± h_S')
        ax.plot(t, Z[:, j],   'g--', lw=1.0, label='nominal z')
        ax.plot(t, X_e[:, j], 'b',   lw=1.2, label='state x')
        k = np.where(np.asarray(idx_x) == j)[0]
        if len(k):
            for sgn in (-1, 1):
                ax.axhline(sgn * x_bound[k[0]], color='r', lw=1,
                           label='X' if sgn > 0 else None)
                ax.axhline(sgn * x_bar[k[0]], color='darkorange', ls='--', lw=1,
                           label='X̄ = X ⊖ S' if sgn > 0 else None)
        else:
            ax.axhline(0.0, color='r', ls='--', lw=1, label='target')
        ax.set_ylabel(_TUBE_NAMES[j])
        ax.set_xlabel('t [s]')
        ax.grid(True, alpha=0.3)
        if j % 3 == 0:
            ax.legend(fontsize=7, loc='upper right')

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


def plot_tube_inputs(Nu:        np.ndarray,
                     Nu_nom:    np.ndarray,
                     h_nu:      np.ndarray,
                     Ts:        float,
                     nu_bound:  np.ndarray,
                     nu_bar:    np.ndarray,
                     title:     str,
                     save_path: str):
    """
    Stage 8: applied wrench deviation ν = MIXER (u − f_hover) against the
    nominal MIXER v with the band ± h_KS (1 × 4: δT, τx, τy, τz).
    """
    t = np.arange(Nu.shape[0]) * Ts
    labels = ['δT [N]', 'τx [N·m]', 'τy [N·m]', 'τz [N·m]']
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    fig.suptitle(title, fontsize=14)
    for i, ax in enumerate(axes):
        ax.fill_between(t, Nu_nom[:, i] - h_nu[i], Nu_nom[:, i] + h_nu[i], step='post',
                        color='green', alpha=0.15, lw=0, label='M v ± h_KS')
        ax.step(t, Nu_nom[:, i], 'g--', where='post', lw=1.0, label='nominal M v')
        ax.step(t, Nu[:, i],     'b',   where='post', lw=1.1, label='applied ν')
        for sgn in (-1, 1):
            ax.axhline(sgn * nu_bound[i], color='r', lw=1, label='U' if sgn > 0 else None)
            ax.axhline(sgn * nu_bar[i], color='darkorange', ls='--', lw=1,
                       label='Ū = U ⊖ KS' if sgn > 0 else None)
        ax.set_ylabel(labels[i])
        ax.set_xlabel('t [s]')
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=7, loc='upper right')

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


def plot_tube_certificate(E_share:   np.ndarray,
                          W_share:   np.ndarray,
                          D_share:   np.ndarray,
                          Ts:        float,
                          title:     str,
                          save_path: str,
                          gauge:     tuple = None):
    """
    Stage 8: the three inequalities the guarantee rests on, per sample.

    E_share (n+1, n_e) |e_j| / h_S(e_j)   — error against the tube along the axes
    W_share (n, n_e)   |w_j| / w̄_j        — realized w inside the sampled box W
                       (n_e = 12, or 16 with the thrust states f of the motor model)
    D_share (n, 6)     d_j / d̄_j          — the disturbance the plant received
    gauge              optional (t (m,), γ (m,)) — exact membership e ∈ S ⇔ γ ≤ 1
                       (black dots, left panel)

    Every curve of the left two panels must stay ≤ 1 (red line).
    """
    t_x = np.arange(E_share.shape[0]) * Ts
    t_u = np.arange(W_share.shape[0]) * Ts
    groups = [('p', slice(0, 3)), ('v', slice(3, 6)), ('q_v', slice(6, 9)), ('ω', slice(9, 12))]
    if E_share.shape[1] > 12:
        groups.append(('f', slice(12, 16)))
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    fig.suptitle(title, fontsize=14)

    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:purple', 'tab:brown']   # red = the bound
    for (name, sl), col in zip(groups, colors):
        axes[0].plot(t_x, E_share[:, sl].max(axis=1), color=col, lw=1.2, label=name)
        axes[1].plot(t_u, W_share[:, sl].max(axis=1), color=col, lw=1.0, label=name)
    if gauge is not None:
        axes[0].plot(gauge[0], gauge[1], 'k.', ms=4, label='gauge γ(e)')
    for ax, lab in ((axes[0], 'max |e_j| / h_S(e_j),  γ(e)'), (axes[1], 'max |w_j| / w̄_j')):
        ax.axhline(1.0, color='r', lw=1, label='bound')
        ax.set_ylim(0, 1.15)
        ax.set_ylabel(lab)
        ax.set_xlabel('t [s]')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc='upper right', ncol=6)
    axes[0].set_title('error e = x − z inside the tube S', fontsize=9)
    axes[1].set_title('one-step model error w inside W', fontsize=9)

    # d is (nearly) always at a vertex of D → a sign map reads better than 6 steps
    d_names = ['d_fx', 'd_fy', 'd_fz', 'd_τx', 'd_τy', 'd_τz']
    im = axes[2].imshow(D_share.T, aspect='auto', cmap='coolwarm', vmin=-1, vmax=1,
                        interpolation='nearest',
                        extent=(0, D_share.shape[0] * Ts, D_share.shape[1] - 0.5, -0.5))
    axes[2].set_yticks(range(len(d_names)), d_names)
    axes[2].set_xlabel('t [s]')
    axes[2].set_title('disturbance d_j / d̄_j (inside D)', fontsize=9)
    fig.colorbar(im, ax=axes[2], fraction=0.05, pad=0.02)

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


# ─────────────────────────────────────────────────────────────────
# Stage 9: Stochastic MPC
# ─────────────────────────────────────────────────────────────────
def plot_smpc_chance(series:    list,
                     Ts:        float,
                     title:     str,
                     save_path: str):
    """
    Stage 9: Monte Carlo realizations of the constrained outputs (2 × len(series)).

    series   list of dicts, one column each:
        Y          (n_mc, n+1)  y = G_j x of every closed-loop realization
        g          float        constraint y ≤ g
        beta       float        allowed violation probability
        freq       (n+1,)       share of realizations with y > g at each sample
        label      str          axis label of y
        theta_inf  float        optional: stationary tightened bound g − κσ_∞
        ylim       (lo, hi)     optional: zoom of the top panel onto the constraint

    Top: every realization (thin), their mean and the 1 − β quantile — the
    chance constraint says that the QUANTILE, not every curve, stays below g.
    Bottom: the violation frequency against β with the 3σ band of a
    frequency estimated from n_mc samples.
    """
    fig, axes = plt.subplots(2, len(series), figsize=(6.0 * len(series), 7.5),
                             sharex='col', squeeze=False,
                             gridspec_kw={'height_ratios': [2.2, 1.0]})
    fig.suptitle(title, fontsize=14)
    for c, s in enumerate(series):
        Y, g, beta = s['Y'], s['g'], s['beta']
        n_mc = Y.shape[0]
        t    = np.arange(Y.shape[1]) * Ts
        ax   = axes[0, c]
        ax.plot(t, Y.T, color='tab:blue', lw=0.4, alpha=0.12)
        ax.plot([], [], color='tab:blue', lw=0.8, alpha=0.6, label=f'{n_mc} realizations')
        ax.plot(t, Y.mean(axis=0), 'k', lw=1.3, label='mean')
        ax.plot(t, np.quantile(Y, 1.0 - beta, axis=0), color='tab:purple', lw=1.3,
                label=f'{1.0 - beta:.2f} quantile')
        ax.axhline(g, color='r', lw=1.3, label='constraint g')
        if s.get('theta_inf') is not None:
            ax.axhline(s['theta_inf'], color='darkorange', ls='--', lw=1.1,
                       label='g − κσ_∞')
        if s.get('ylim') is not None:
            ax.set_ylim(*s['ylim'])
        ax.set_ylabel(s['label'])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc='lower right')

        ax   = axes[1, c]
        band = 3.0 * np.sqrt(beta * (1.0 - beta) / n_mc)
        ax.axhspan(beta, beta + band, color='r', alpha=0.08, lw=0, label='3σ band of the estimate')
        ax.axhline(beta, color='r', lw=1.3, label=f'β = {beta}')
        ax.step(t, s['freq'], where='mid', color='tab:blue', lw=1.1, label='violation frequency')
        ax.set_ylim(0.0, max(1.6 * (beta + band), 1.1 * s['freq'].max()))
        ax.set_ylabel('share of runs with y > g')
        ax.set_xlabel('t [s]')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc='upper right')

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


def plot_smpc_prediction(y:         np.ndarray,
                         preds:     list,
                         sigma:     np.ndarray,
                         g:         float,
                         Ts:        float,
                         kappas:    dict,
                         method:    str,
                         title:     str,
                         save_path: str):
    """
    Stage 9: how the tightening acts inside one prediction (1 × 2).

    y        (n+1,)   closed-loop output y = G_j x of one realization
    preds    list of (t0, z (N+1,)) — predicted mean G_j z(k|t0) of the OCP at t0
    sigma    (N+1,)   predicted std σ_k = √(G_j Σ_e(k) G_jᵀ)
    g        float    constraint y ≤ g
    kappas   dict     {name: κ} back-off factors to compare (right panel)
    method   str      the key of kappas the controller uses

    Left: each prediction with its band z + κσ_k — the OCP constraint
    G_j z_k ≤ θ_k = g − κσ_k is 'the upper edge of the band stays below g'.
    Right: the back-off κσ_k over the prediction time for every κ.
    """
    t   = np.arange(len(y)) * Ts
    tau = np.arange(len(sigma)) * Ts
    kap = kappas[method]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={'width_ratios': [2.0, 1.0]})
    fig.suptitle(title, fontsize=14)

    ax = axes[0]
    ax.plot(t, y, color='0.45', lw=1.0, label='closed loop (one realization)')
    colors = plt.cm.viridis(np.linspace(0.0, 0.85, max(len(preds), 1)))
    for (t0, z), col in zip(preds, colors):
        ax.fill_between(t0 + tau, z, z + kap * sigma, color=col, alpha=0.25, lw=0)
        ax.plot(t0 + tau, z, color=col, lw=1.4, label=f'mean z(k|t = {t0:g} s)')
        ax.plot(t0 + tau, z + kap * sigma, color=col, lw=0.9, ls='--')
        ax.plot(t0, z[0], 'o', color=col, ms=4)
    ax.plot([], [], color='k', lw=0.9, ls='--', label=f'z + κσ_k  (κ = {kap:.3f})')
    ax.axhline(g, color='r', lw=1.3, label='constraint g')
    ax.set_xlabel('t [s]')
    ax.set_ylabel('p_x − p_ref,x [m]')
    ax.set_ylim(top=g + 0.15)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc='lower right')

    ax = axes[1]
    for name, k_val in kappas.items():
        ax.plot(tau, k_val * sigma, lw=1.5 if name == method else 1.0,
                ls='-' if name == method else ':',
                label=f'{name}: κ = {k_val:.3f}' + ('  (used)' if name == method else ''))
    ax.set_xlabel('prediction time k·Ts [s]')
    ax.set_ylabel('back-off g − θ_k = κσ_k [m]')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc='upper left')

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')


def plot_motor_steps(t:         np.ndarray,
                     cases:     list,
                     tau:       float,
                     f_min:     float,
                     f_max:     float,
                     title:     str,
                     save_path: str):
    """
    Motor dynamics: thrust step responses of the plant vs the MPC lag model (1 × 2).

    t      (n,)   time after the step [s]
    cases  list of dicts {label, f_cmd, f_plant (n,), f_model (n,)[, f_lin (n,)]}
    tau    speed-loop time constant τ_m [s] (marked on both panels)

    Left: thrust f(t) — plant k_f Ω² (solid), MPC model ḟ = 2 k_f Ω Ω̇ (dashed)
    and, if given, the hover-linearized lag ḟ = (f_cmd − f)/τ_m of the MHE
    (dotted), with the envelope [f_min, f_max]. Right: normalized response
    (f − f₀)/(f_∞ − f₀), where 1 − e⁻¹ ≈ 0.632 at t = τ for the linear lag.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14)
    colors = plt.cm.tab10(np.arange(len(cases)))

    ax = axes[0]
    for c, col in zip(cases, colors):
        ax.plot(t * 1e3, c['f_plant'], color=col, lw=1.6, label=f"{c['label']}: plant k_f Ω²")
        ax.plot(t * 1e3, c['f_model'], color=col, lw=1.2, ls='--', label='MPC model')
        if 'f_lin' in c:
            ax.plot(t * 1e3, c['f_lin'], color=col, lw=1.0, ls=':', label='linear lag (MHE)')
    for lim, name in ((f_min, 'F_MIN (idle)'), (f_max, 'F_MAX')):
        ax.axhline(lim, color='r', lw=0.9, ls=':')
        ax.text(t[-1] * 1e3, lim, f' {name}', va='bottom', ha='right', fontsize=8, color='r')
    ax.axvline(tau * 1e3, color='0.5', lw=0.8, ls=':')
    ax.set_xlabel('t [ms]')
    ax.set_ylabel('thrust per motor f [N]')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc='center right')

    ax = axes[1]
    for c, col in zip(cases, colors):
        for key, ls in (('f_plant', '-'), ('f_model', '--'), ('f_lin', ':')):
            if key not in c:
                continue
            f = c[key]
            ax.plot(t * 1e3, (f - f[0]) / (f[-1] - f[0]), color=col, ls=ls,
                    lw=1.6 if ls == '-' else 1.2)
    ax.axhline(1.0 - np.exp(-1.0), color='0.5', lw=0.8, ls=':')
    ax.axvline(tau * 1e3, color='0.5', lw=0.8, ls=':')
    ax.text(tau * 1e3, 0.05, ' t = τ_m', fontsize=8, color='0.4')
    ax.set_xlabel('t [ms]')
    ax.set_ylabel('(f − f₀) / (f_∞ − f₀)')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150)
    _show()
    print(f'Plot saved: {save_path}')
