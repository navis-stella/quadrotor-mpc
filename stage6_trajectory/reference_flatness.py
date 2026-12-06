"""
reference_flatness.py — Stage 6 Differential-Flatness Map
=========================================================
(p, v, a, jerk, snap, psi, dpsi, ddpsi)  ->  (x_r, u_r), after
D. Mellinger, V. Kumar, "Minimum snap trajectory generation and control for
quadrotors," ICRA 2011, https://doi.org/10.1109/ICRA.2011.5980409
(here with the ZYX yaw convention of quat_to_euler and a disturbance term).

Turns the planner output (a RefSample from reference_generate.py) into everything the
tracking OCP needs at each stage:

    x_r = [p_r, v_r, q_r, w_r]      13   same ordering as quadrotor_model (q scalar-first, w body frame)
    u_r = [f1 f2 f3 f4]_r            4   per-rotor thrusts [N], "+" layout (MIXER)

Everything is taken from quadrotor_model (m, g, I, MIXER, F_MAX, OMEGA_MAX), so the
map can never disagree with the prediction model.

Model convention being inverted (z-up, world-frame force disturbance, body-frame torque
disturbance, both constant over the horizon):

    m a      = T R e3 - m g e3 + d_f                ->  f := T z_B = m (a + g e3) - d_f
    I w_dot  = tau - w x I w + d_tau                ->  tau = I alpha + w x I w - d_tau
    [T, tau] = MIXER @ u                            ->  u = MIXER^-1 [T, tau]

Steps (all derivatives analytic, up to snap):
    1. f, f_dot, f_ddot            from a, jerk, snap  (d_hat treated as constant: d_dot = 0)
    2. T, z_B and derivatives      by differentiating the normalisation f / |f|
    3. x_B, y_B and derivatives    yaw convention ZYX (same as quat_to_euler in the model):
                                   y_C = [-sin psi, cos psi, 0],  x_B = y_C x z_B / |.|,  y_B = z_B x x_B
    4. w_r, alpha_r                from  R^T R_dot = [w]x  and  R^T R_ddot = [w]x^2 + [alpha]x
    5. u_r                         from the wrench through the inverse mixer

A disturbance estimate d_hat = [d_fx d_fy d_fz d_tx d_ty d_tz] (EKF / MHE) enters steps 1 and
5, which keeps the reference consistent with the MPC prediction model f(x, u, d_hat).

Usage:
    from stage6_trajectory.reference_generate import HelixReference
    from stage6_trajectory.reference_flatness import flat_to_state_input, horizon_xu
    out = flat_to_state_input(ref.horizon(t, N, dt), d_hat)     # out.x_r (N+1,13), out.u_r (N+1,4)
    x_r, u_r = horizon_xu(ref, t, N, dt, d_hat)

    python -m stage6_trajectory.reference_flatness  # self-test: open-loop flight of u_r through the model reproduces x_r

Singularities (not reached by the helix): free fall |f| = 0 (z_B undefined) and
z_B parallel to y_C (90 deg pitch, x_B undefined).
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

import core.quadrotor_model as qm

_I = np.array([qm.Ixx, qm.Iyy, qm.Izz])


class FlatOut(NamedTuple):
    """Arrays are (K, .) ; for a scalar-time RefSample the leading axis is dropped."""
    x_r: np.ndarray      # (13,)  [p, v, q, w]
    u_r: np.ndarray      # (4,)   per-rotor thrusts
    T: np.ndarray        # ()     collective thrust [N]
    tau: np.ndarray      # (3,)   body torque [N m]
    R: np.ndarray        # (3,3)  body-to-world rotation
    alpha: np.ndarray    # (3,)   body angular acceleration [rad/s^2]


# ─────────────────────────────────────────────────────────────────
# helpers (all on arrays of shape (K, 3))
# ─────────────────────────────────────────────────────────────────
def _dot(a, b):
    return np.sum(a * b, axis=-1, keepdims=True)


def _unit_derivs(a, ad, add):
    """n = |a|, u = a/n and their first two time derivatives."""
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    u = a / n
    nd = _dot(u, ad)
    ud = (ad - nd * u) / n
    ndd = _dot(u, add) + n * _dot(ud, ud)
    udd = (add - ndd * u - 2.0 * nd * ud) / n
    return n, nd, ndd, u, ud, udd


def _skew_vec(M):
    """Axis vector of the skew-symmetric part of M (K,3,3):  [M32-M23, M13-M31, M21-M12] / 2."""
    return 0.5 * np.stack([M[:, 2, 1] - M[:, 1, 2],
                           M[:, 0, 2] - M[:, 2, 0],
                           M[:, 1, 0] - M[:, 0, 1]], axis=-1)


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """(K,3,3) -> (K,4) scalar-first unit quaternions with qw >= 0 (Shepperd, branch-free selection)."""
    r = R
    t = np.stack([1 + r[:, 0, 0] + r[:, 1, 1] + r[:, 2, 2],
                  1 + r[:, 0, 0] - r[:, 1, 1] - r[:, 2, 2],
                  1 - r[:, 0, 0] + r[:, 1, 1] - r[:, 2, 2],
                  1 - r[:, 0, 0] - r[:, 1, 1] + r[:, 2, 2]], axis=-1)
    cand = np.stack([
        np.stack([t[:, 0], r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]], -1),
        np.stack([r[:, 2, 1] - r[:, 1, 2], t[:, 1], r[:, 0, 1] + r[:, 1, 0], r[:, 0, 2] + r[:, 2, 0]], -1),
        np.stack([r[:, 0, 2] - r[:, 2, 0], r[:, 0, 1] + r[:, 1, 0], t[:, 2], r[:, 1, 2] + r[:, 2, 1]], -1),
        np.stack([r[:, 1, 0] - r[:, 0, 1], r[:, 0, 2] + r[:, 2, 0], r[:, 1, 2] + r[:, 2, 1], t[:, 3]], -1),
    ], axis=1)                                                    # (K, 4 candidates, 4)
    k = np.argmax(t, axis=-1)
    q = cand[np.arange(len(k)), k]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return q * np.where(q[:, :1] < 0, -1.0, 1.0)                  # qw >= 0, like quat_normalize


def make_quat_continuous(q: np.ndarray, q_prev: np.ndarray | None = None) -> np.ndarray:
    """Flip signs along a (K,4) sequence so that consecutive quaternions have positive dot product.
    q and -q are the same rotation; a sign flip inside the horizon would look like a 2*pi error to the cost."""
    q = q.copy()
    prev = q_prev
    for i in range(len(q)):
        if prev is not None and np.dot(q[i], prev) < 0:
            q[i] = -q[i]
        prev = q[i]
    return q


# ─────────────────────────────────────────────────────────────────
def flat_to_state_input(ref, d_hat=None) -> FlatOut:
    """
    ref   : RefSample (reference_generate.py) - scalar time (arrays (3,)) or K times (arrays (K,3))
    d_hat : disturbance estimate [d_fx d_fy d_fz d_tx d_ty d_tz], shape (6,) or (K,6); default 0.
            Treated as constant in time (matches the d_dot = 0 assumption of EKF / MHE).
    """
    scalar = np.asarray(ref.p).ndim == 1
    g3 = lambda x: np.atleast_2d(np.asarray(x, float))
    a, j, s = g3(ref.a), g3(ref.j), g3(ref.s)
    K = a.shape[0]
    psi, dpsi, ddpsi = (np.broadcast_to(np.asarray(x, float), (K,)) for x in (ref.psi, ref.dpsi, ref.ddpsi))
    d = np.zeros((K, qm.ND)) if d_hat is None else np.broadcast_to(np.asarray(d_hat, float), (K, qm.ND))
    d_f, d_tau = d[:, :3], d[:, 3:]

    # 1) required thrust vector f = T z_B   (world frame) and its derivatives
    e3 = np.array([0.0, 0.0, 1.0])
    f = qm.m * (a + qm.g * e3) - d_f
    fd = qm.m * j
    fdd = qm.m * s

    # 2) T, z_B
    T, _, _, zB, zBd, zBdd = _unit_derivs(f, fd, fdd)

    # 3) yaw-dependent axes (ZYX convention: x_B is orthogonal to y_C)
    c, sn, zero = np.cos(psi), np.sin(psi), np.zeros(K)
    yC = np.stack([-sn, c, zero], -1)
    yCd = dpsi[:, None] * np.stack([-c, -sn, zero], -1)
    yCdd = ddpsi[:, None] * np.stack([-c, -sn, zero], -1) + (dpsi ** 2)[:, None] * np.stack([sn, -c, zero], -1)

    cr = np.cross(yC, zB)
    crd = np.cross(yCd, zB) + np.cross(yC, zBd)
    crdd = np.cross(yCdd, zB) + 2.0 * np.cross(yCd, zBd) + np.cross(yC, zBdd)
    _, _, _, xB, xBd, xBdd = _unit_derivs(cr, crd, crdd)

    yB = np.cross(zB, xB)
    yBd = np.cross(zBd, xB) + np.cross(zB, xBd)
    yBdd = np.cross(zBdd, xB) + 2.0 * np.cross(zBd, xBd) + np.cross(zB, xBdd)

    R = np.stack([xB, yB, zB], axis=-1)       # columns = body axes in world frame
    Rd = np.stack([xBd, yBd, zBd], axis=-1)
    Rdd = np.stack([xBdd, yBdd, zBdd], axis=-1)

    # 4) body rates / accelerations:  R^T Rd = [w]x,  R^T Rdd = [w]x^2 + [alpha]x   (skew part)
    Rt = np.swapaxes(R, 1, 2)
    w = _skew_vec(Rt @ Rd)
    alpha = _skew_vec(Rt @ Rdd)

    # 5) wrench and rotor thrusts
    tau = _I * alpha + np.cross(w, _I * w) - d_tau
    wrench = np.concatenate([T, tau], axis=-1)                    # (K,4)
    u = np.linalg.solve(qm.MIXER, wrench.T).T                     # MIXER @ u = [T, tau]

    q = make_quat_continuous(rot_to_quat(R))
    x = np.concatenate([g3(ref.p), g3(ref.v), q, w], axis=-1)

    out = FlatOut(x, u, T[:, 0], tau, R, alpha)
    return FlatOut(*(o[0] for o in out)) if scalar else out


def horizon_xu(ref_gen, t0: float, N: int, dt: float, d_hat=None):
    """Reference states (N+1,13) and inputs (N+1,4) at the OCP stages t0 + k dt. The last input is only
    needed if you track u_r on the terminal node (usually you do not)."""
    out = flat_to_state_input(ref_gen.horizon(t0, N, dt), d_hat)
    return out.x_r, out.u_r


# ─────────────────────────────────────────────────────────────────
# Motor-dynamics extension (Stage 6 on the thrust-lag model)
# ─────────────────────────────────────────────────────────────────
H_DIFF   = 1e-4    # [s] step of the central difference for the thrust rate
N_GYRO   = 3       # fixed-point iterations for the gyroscopic torque (contracts by ~1e-3)
N_NEWTON = 4       # Newton steps for the yaw-differential rate ċ (quadratic from a close start)
EPS_C    = 1e-6    # [N] step of the central difference for ∂f/∂c
_M_INV   = np.linalg.inv(qm.MIXER)


def _rotor_speed(f):
    return np.sqrt(np.maximum(f, qm.F_SQRT_FLOOR) / qm.K_F)


def _thrusts(wrench, w, c):
    """Rotor thrusts f (…, 4) for the required wrench [T, τ] (…, 4), body rates w (…, 3)
    and yaw differential c = Σ sᵢfᵢ (…): the T, τx, τy rows of
        MIXER f = [T; τx − J_R H q; τy + J_R H p; ·],   H = Σ sᵢ√(fᵢ/k_f),
    with the yaw row replaced by Σ sᵢfᵢ = c (the yaw channel has its own dynamics,
    see motor_horizon). The gyroscopic term is iterated (|J_R H ω| ≪ |τ|)."""
    c   = np.asarray(c, float)
    rhs = np.array(wrench, float, copy=True)
    rhs[..., 3] = qm.c_tau * c                     # MIXER row 4 = c_tau·sᵀ
    f = rhs @ _M_INV.T
    for _ in range(N_GYRO):
        H = qm.J_ROTOR * (_rotor_speed(f) @ qm.SPIN)
        rhs[..., 1] = wrench[..., 1] - H * w[..., 1]
        rhs[..., 2] = wrench[..., 2] + H * w[..., 0]
        f = rhs @ _M_INV.T
    return f


def _yaw_rate_eq(f, f_dot0, df_dc, c, tau_z):
    """ċ from the yaw row of the MPC model on the reference,
        c_tau·c + J_R Σ sᵢ Ω̇ᵢ = τ_z,   Ω̇ᵢ = (√((fᵢ + τ_m ḟᵢ)/k_f) − √(fᵢ/k_f)) / τ_m,
    where ḟ = ḟ⁰ + (∂f/∂c)·ċ (ḟ⁰: thrust rate at fixed c; ∂f/∂c ≈ s/4, since
    MIXER⁻¹ e₄ c_tau = s/4, up to the gyroscopic term). Monotone in ċ → Newton.
    Batched: f, f_dot0, df_dc (…, 4); c, tau_z (…)."""
    om  = _rotor_speed(f)
    rhs = (tau_z - qm.c_tau * c) * qm.TAU_MOTOR / qm.J_ROTOR       # Σ sᵢ(Ω_cmd,i − Ωᵢ)
    cd  = rhs * 2.0 * np.sqrt(qm.K_F * np.maximum(f.mean(-1), qm.F_SQRT_FLOOR)) / qm.TAU_MOTOR
    for _ in range(N_NEWTON):
        arg = f + qm.TAU_MOTOR * (f_dot0 + df_dc * cd[..., None])
        g   = (_rotor_speed(arg) - om) @ qm.SPIN - rhs
        dg  = np.sum(qm.SPIN * df_dc * qm.TAU_MOTOR
                     / (2.0 * np.sqrt(qm.K_F * np.maximum(arg, qm.F_SQRT_FLOOR))), axis=-1)
        cd  = cd - g / dg
    return cd


def _f_and_rate(W, W_p, W_m, w, w_p, w_m, c):
    """Thrusts f, thrust rate ḟ and ċ at wrench W (…, 4), body rate w (…, 3) and yaw
    differential c (…); W_p/W_m, w_p/w_m are the same at t ± H_DIFF. The five thrust
    maps (t, t ± H_DIFF at fixed c, c ± EPS_C) go through ONE batched _thrusts call."""
    c   = np.asarray(c, float)
    cs  = np.stack([c, c, c, c + EPS_C, c - EPS_C])
    Fs  = _thrusts(np.stack([W, W_p, W_m, W, W]), np.stack([w, w_p, w_m, w, w]), cs)
    f   = Fs[0]
    fd0 = (Fs[1] - Fs[2]) / (2.0 * H_DIFF)
    dfdc = (Fs[3] - Fs[4]) / (2.0 * EPS_C)
    cd  = _yaw_rate_eq(f, fd0, dfdc, c, W[..., 3])
    return f, fd0 + dfdc * cd[..., None], cd


def motor_horizon(ref_gen, t0: float, N: int, dt: float, d_hat=None,
                  c0: float | None = None, return_c: bool = False):
    """
    Reference of the thrust-lag model at the OCP stages t0 + k·dt, k = 0..N:

        X_r (N+1, 17) = [x_r; f_r]          f_r = the rotor THRUSTS
        U_r (N+1, 4)  = f_cmd,r = f_r + τ_m·ḟ_r

    The thrust states lag the command, ḟ = (f_cmd − f)/τ_m, so the command
    that makes the rotors produce f_r(t) leads it by τ_m·ḟ_r.

    Rotor torque (quadrotor_model.rotor_torque). The MPC model adds
    τ_rot = J_R [H q, −H p, Σ sᵢΩ̇ᵢ] to the mixer torques. The x, y rows are
    algebraic in f (gyroscopic, _thrusts). The z row is not: with
    c = Σ sᵢfᵢ the yaw differential,
        c_tau·c + J_R Σ sᵢ Ω̇ᵢ(f, ḟ) = τ_z,r(t)            (≈ c_tau c + J_R k_h ċ)
    — a stable first-order ODE in c (time constant J_R k_h / c_tau ≈ 0.39 s):
    with rotor inertia the yaw differential is no longer fixed by the flat
    outputs, it is an internal state of the reference. It is integrated with
    RK4 over the horizon (stage values on the dt/2 grid) from c0: a float
    c(t0), or an array with c at the first m nodes, which are kept, and only
    nodes m..N are integrated (MotorReference passes the overlap with the
    previous horizon, so the reference is one trajectory along the timeline
    and each call integrates one new interval). c0 = None starts from the
    rigid-body value (exact at rest, e.g. t0 = 0 in hover). With it, (X_r, U_r)
    is an exact trajectory of the MPC's model and the stage cost vanishes on
    the reference. f_r and ḟ_r are evaluated at all nodes in one batch.

    ḟ_r needs one derivative beyond snap (through the body angular
    acceleration), which the generator does not provide; it is taken as a
    central difference of the map at fixed c with step H_DIFF (times before 0
    clamp to rest, so t0 = 0 works). Truncation error O(H_DIFF²).

    return_c: also return c (N+1,) at the nodes.
    """
    tg  = t0 + 0.5 * dt * np.arange(2 * N + 1)                    # nodes and RK midpoints
    out = flat_to_state_input(ref_gen.sample(tg), d_hat)
    o_p = flat_to_state_input(ref_gen.sample(tg + H_DIFF), d_hat)
    o_m = flat_to_state_input(ref_gen.sample(tg - H_DIFF), d_hat)
    wr  = lambda o: np.concatenate([np.atleast_2d(o.T).T, o.tau], axis=-1)
    W, W_p, W_m = wr(out), wr(o_p), wr(o_m)
    w, w_p, w_m = out.x_r[:, 10:13], o_p.x_r[:, 10:13], o_m.x_r[:, 10:13]

    cdot = lambda i, c: _f_and_rate(W[i], W_p[i], W_m[i], w[i], w_p[i], w_m[i], c)[2]

    C = np.zeros(N + 1)
    c_init = np.atleast_1d(qm.SPIN @ out.u_r[0] if c0 is None else np.asarray(c0, float))
    m = min(len(c_init), N + 1)
    C[:m] = c_init[:m]
    for k in range(m - 1, N):                                     # RK4 only over the new nodes
        i, c = 2 * k, C[k]
        k1 = cdot(i, c)
        k2 = cdot(i + 1, c + 0.5 * dt * k1)
        k3 = cdot(i + 1, c + 0.5 * dt * k2)
        k4 = cdot(i + 2, c + dt * k3)
        C[k + 1] = c + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    F, Fd, _ = _f_and_rate(W[::2], W_p[::2], W_m[::2], w[::2], w_p[::2], w_m[::2], C)
    X_r = np.concatenate([out.x_r[::2], F], axis=-1)
    U_r = F + qm.TAU_MOTOR * Fd
    return (X_r, U_r, C) if return_c else (X_r, U_r)


class MotorReference:
    """motor_horizon along the timeline: keeps the yaw differential c of the last
    horizon and starts the next one (t0 + dt) from it, so successive horizons are
    pieces of ONE reference trajectory (c is an internal state, see motor_horizon).
    The nodes shared with the previous horizon keep their c, so each call integrates
    one new interval. With a time-varying d̂ (Stage 6) a node's c was integrated
    under the estimate of the call that added it; f_r, ḟ_r use the current d̂.

        mref = MotorReference(ref_gen)
        X_r, U_r = mref(t0, N, dt, d_hat)
    """

    def __init__(self, ref_gen):
        self.ref_gen = ref_gen
        self._c = {}

    @staticmethod
    def _key(t):
        return int(round(t * 1e6))

    def __call__(self, t0: float, N: int, dt: float, d_hat=None):
        known = []
        for k in range(N + 1):                       # overlap with the previous horizon
            c = self._c.get(self._key(t0 + k * dt))
            if c is None:
                break
            known.append(c)
        c0 = np.array(known) if known else None
        X_r, U_r, C = motor_horizon(self.ref_gen, t0, N, dt, d_hat, c0=c0, return_c=True)
        self._c = {self._key(t0 + k * dt): C[k] for k in range(N + 1)}
        return X_r, U_r


# ─────────────────────────────────────────────────────────────────
# self-test
# ─────────────────────────────────────────────────────────────────
def _quat_angle(q1, q2):
    """Rotation angle between two quaternion sequences (inputs normalised first: RK4 does not keep |q| = 1)."""
    q1 = q1 / np.linalg.norm(q1, axis=-1, keepdims=True)
    q2 = q2 / np.linalg.norm(q2, axis=-1, keepdims=True)
    return 2.0 * np.arccos(np.clip(np.abs(np.sum(q1 * q2, axis=-1)), 0.0, 1.0))


def _open_loop(ref_gen, d_hat, d_true, h=2e-3):
    """RK4 flight of the model with u_r(t) fed in continuously (u_r sampled at the RK stage times)."""
    import casadi as ca
    s = qm._build_core_symbols()
    dsym = ca.SX.sym("d", qm.ND)
    f = ca.Function("f", [s["x"], s["u"], dsym], [qm._build_f_expl(s, dsym)])

    n = int(np.floor(ref_gen.duration / h))
    tt = h * 0.5 * np.arange(2 * n + 1)                           # t_k, t_k + h/2, t_k + h, ...
    out = flat_to_state_input(ref_gen.sample(tt), d_hat)
    x = out.x_r[0].copy()
    X = np.zeros((n + 1, qm.NX)); X[0] = x
    d_true = np.zeros(qm.ND) if d_true is None else np.asarray(d_true, float)
    for k in range(n):
        u0, um, u1 = out.u_r[2 * k], out.u_r[2 * k + 1], out.u_r[2 * k + 2]
        k1 = f(x, u0, d_true).full().ravel()
        k2 = f(x + 0.5 * h * k1, um, d_true).full().ravel()
        k3 = f(x + 0.5 * h * k2, um, d_true).full().ravel()
        k4 = f(x + h * k3, u1, d_true).full().ravel()
        x = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        X[k + 1] = x
    ref_x = out.x_r[::2]
    return tt[::2], X, ref_x, out


def _open_loop_motor(ref_gen, h=2e-3):
    """RK4 flight of the MPC model (create_thrust_lag_model: thrust lag + rotor torque)
    with the command U_r of motor_horizon fed in continuously."""
    import casadi as ca
    mdl = qm.create_thrust_lag_model()
    f = ca.Function("f", [mdl.x, mdl.u], [mdl.f_expl_expr])
    n = int(np.floor(ref_gen.duration / h))
    X_r, U_r = motor_horizon(ref_gen, 0.0, 2 * n, 0.5 * h)       # at t_k, t_k + h/2, ...
    x = X_r[0].copy()
    X = np.zeros((n + 1, qm.NXM)); X[0] = x
    for k in range(n):
        u0, um, u1 = U_r[2 * k], U_r[2 * k + 1], U_r[2 * k + 2]
        k1 = f(x, u0).full().ravel()
        k2 = f(x + 0.5 * h * k1, um).full().ravel()
        k3 = f(x + 0.5 * h * k2, um).full().ravel()
        k4 = f(x + h * k3, u1).full().ravel()
        x = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        X[k + 1] = x
    return X, X_r[::2], U_r[::2]


def self_test(ref_gen=None, verbose: bool = True) -> dict:
    from stage6_trajectory.reference_generate import HelixReference
    ref_gen = ref_gen or HelixReference()

    # 1) hover: at t = 0 the reference is at rest -> level attitude, f_hover per rotor, w = 0
    o0 = flat_to_state_input(ref_gen.sample(0.0))
    assert np.allclose(o0.u_r, qm.f_hover, atol=1e-9), o0.u_r
    assert np.allclose(o0.x_r[6:10], [1, 0, 0, 0], atol=1e-9)
    assert np.allclose(o0.x_r[10:], 0.0, atol=1e-9)

    # 2) geometry: R orthonormal, R e3 * T = m (a + g e3)
    t_grid = np.linspace(0.0, ref_gen.duration, 2000)
    rs = ref_gen.sample(t_grid)
    o = flat_to_state_input(rs)
    RtR = np.swapaxes(o.R, 1, 2) @ o.R
    assert np.allclose(RtR, np.eye(3), atol=1e-12) and np.allclose(np.linalg.det(o.R), 1.0, atol=1e-12)
    f_chk = o.T[:, None] * o.R[:, :, 2]
    assert np.allclose(f_chk, qm.m * (rs.a + qm.g * np.array([0, 0, 1.0])), atol=1e-10)

    # 3) yaw in the model's own (ZYX) convention equals the commanded yaw
    eul = qm.quat_to_euler(o.x_r[:, 6:10])
    assert np.allclose(eul[:, 2], rs.psi, atol=1e-9), "yaw mismatch with quat_to_euler"

    # 4) the decisive check: fly u_r open loop through the model, with and without disturbance
    res = {}
    d_test = np.array([0.30, -0.20, 0.50, 0.010, -0.020, 0.005])  # wind + mass error + parasitic torques
    for label, d_hat, d_true in (("nominal", None, None),
                                 ("with d (d_hat = d_true)", d_test, d_test),
                                 ("with d, d_hat = 0 [control, must fail]", None, d_test)):
        t, X, Xr, _ = _open_loop(ref_gen, d_hat, d_true)
        pe = np.max(np.linalg.norm(X[:, :3] - Xr[:, :3], axis=1))
        ve = np.max(np.linalg.norm(X[:, 3:6] - Xr[:, 3:6], axis=1))
        qe = np.degrees(np.max(_quat_angle(X[:, 6:10], Xr[:, 6:10])))
        we = np.max(np.linalg.norm(X[:, 10:] - Xr[:, 10:], axis=1))
        res[label] = (pe, ve, qe, we)
        if verbose:
            print(f"  open-loop {label:40s} max |dp| {pe:9.2e} m   |dv| {ve:9.2e} m/s   "
                  f"dq {qe:9.2e} deg   |dw| {we:9.2e} rad/s")
    for key in ("nominal", "with d (d_hat = d_true)"):
        pe, ve, qe, we = res[key]
        assert max(pe, ve, we) < 1e-6 and qe < 1e-3, f"open-loop flight ({key}) does not reproduce the reference"
    assert res["with d, d_hat = 0 [control, must fail]"][0] > 1e-2, "test is not sensitive to d"

    # 4b) motor model: fly f_cmd,r = U_r of motor_horizon through the thrust-lag model WITH the
    #     rotor torque — reproduces [x_r; f_r] only if the rotor torque was taken off the wrench
    X, Xr, Ur = _open_loop_motor(ref_gen)
    pe = np.max(np.linalg.norm(X[:, :3] - Xr[:, :3], axis=1))
    qe = np.degrees(np.max(_quat_angle(X[:, 6:10], Xr[:, 6:10])))
    we = np.max(np.linalg.norm(X[:, 10:13] - Xr[:, 10:13], axis=1))
    fe = np.max(np.abs(X[:, 13:] - Xr[:, 13:]))
    f_rigid = flat_to_state_input(ref_gen.sample(np.linspace(0.0, ref_gen.duration, len(Xr)))).u_r
    d_rot = np.max(np.abs(Xr[:, 13:] - f_rigid))
    if verbose:
        print(f"  open-loop {'motor model + rotor torque':40s} max |dp| {pe:9.2e} m   "
              f"dq {qe:9.2e} deg   |dw| {we:9.2e} rad/s   |df| {fe:9.2e} N")
        print(f"  rotor-torque correction of f_r : max {d_rot:.2e} N")
    assert pe < 1e-4 and qe < 1e-2 and we < 1e-4 and fe < 1e-4, \
        "motor_horizon is not a trajectory of the motor model (rotor torque)"

    # 5) envelope
    om = np.max(np.abs(o.x_r[:, 10:]), axis=0)
    info = dict(w_max=om, u_min=float(o.u_r.min()), u_max=float(o.u_r.max()),
                tau_max=np.max(np.abs(o.tau), axis=0), alpha_max=np.max(np.abs(o.alpha), axis=0))
    if verbose:
        print("flatness self-test passed")
        print(f"  |w_r| max        : {np.round(om, 3)} rad/s   (MPC keeps |w| <= {0.9 * qm.OMEGA_MAX:.2f})")
        print(f"  |alpha_r| max    : {np.round(info['alpha_max'], 3)} rad/s^2")
        print(f"  |tau_r| max      : {np.round(info['tau_max'], 4)} N m")
        print(f"  rotor thrust u_r : [{info['u_min']:.3f}, {info['u_max']:.3f}] N   (limits [0, {qm.F_MAX:.3f}])")
    return info


if __name__ == "__main__":
    self_test()
