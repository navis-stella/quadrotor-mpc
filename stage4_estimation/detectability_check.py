"""
detectability_check.py — Stage 4b δ-IOSS Detectability Certificate (LMI)
========================================================================
Verifies exponential detectability (Assumption 1) of the exact system the
MHE optimizes over by constructing a quadratic i-iIOSS Lyapunov function

    U(x1, x2) = ‖x1 − x2‖²_P

through the LMI condition of Theorem 2 in

    J. D. Schiller, M. A. Müller,
    "Robust stability of moving horizon estimation for continuous-time
    systems", arXiv:2305.06614v2, 2024.

System — the augmented thrust-lag model of the MHE, taken from
quadrotor_model (no local copy of the dynamics):
    ż = f(z, u, w) = [f(x, f, d); (u − f)/τ_m; 0] + w    create_thrust_lag_mhe_model()
    y = h(z)       = [p; q; ω]                            measurement_expr()

    z  (NZM = 23) [px py pz, vx vy vz, qw qx qy qz, p q r, f(4), d_f(3), d_τ(3)]
    u  (NU = 4)   thrust commands — known input (acados model.p)
    w  (23)       process noise, additive on every derivative (model.u)
    y  (NY = 10)  — the rotor thrusts f are NOT measured

    The body dynamics include the rotor torque (reaction + gyroscopic,
    quadrotor_model.rotor_torque) linearized at hover, k_h = 1/(2√(k_f f_hover)):
        ṙ ∋ J_R k_h Σ sᵢ(uᵢ − fᵢ)/(τ_m Izz),   [ṗ; q̇] ∋ J_R k_h c·[q/Ixx; −p/Iyy],
        c = Σ sᵢfᵢ
    (the EKF and the MPC use the exact √f form, whose 1/√fᵢ would make A
    depend on every thrust separately).
    d enters f linearly with constant coefficients, the command u enters ḟ
    and ṙ linearly with constant coefficients, and the thrust states act
    through the wrench and the rotor momentum: A = ∂f/∂z depends only on
    (q, ω, T_total = Σfᵢ, c = Σsᵢfᵢ) and the finite reduction below applies.
    The question the certificate answers:
    can f and d — never measured — be reconstructed at rate κ? Only through
    their effect on the motion: Σf, d_f → v̇ → ṗ → y and differential f,
    d_τ → ω̇ → y; f and d differ in their dynamics (−1/τ_m vs. 0).

LMI (31), with D = ∂h/∂w = 0:

    [ PA + AᵀP + κP − CᵀRC    PB ]
    [ BᵀP                     −Q ]  ⪯ 0          ∀ (x, u, w) ∈ X × U × W

    A = ∂f/∂z (q, ω, T_total, c),   B = ∂f/∂w = I₂₃,   C = ∂h/∂z (selection)

    ⇒ Assumption 1 with P1 = P2 = P and λ = e^{−κ}  (λ per SECOND).

Assumption 2 — why the sets look the way they do:
    f is C¹ ✓, h is affine (a selection) ✓, X and W must be CONVEX: the
    proof (App. A.3) integrates along the straight line between two states,
    so the LMI has to hold on every point of that line.

      p, v, d  unbounded            A does not depend on them   (asserted)
      q        ball ‖q‖ ≤ r_max     S³ itself is not convex; the ball is its
                                    convex hull (r_max > 1 covers small
                                    norm drift of the estimated quaternion)
      ω        box |ωᵢ| ≤ ω_max
      f        box fᵢ ∈ [F_MIN, F_MAX]  A is affine in f and depends on it only
                                    via (T_total, c) = (Σfᵢ, Σsᵢfᵢ) (asserted);
                                    the box maps onto a rhombus in (T, c)
      u        ℝ⁴                   A does not depend on the command (asserted)
      w        ℝ²³                  A, B do not depend on w      (asserted)

Finite reduction (paper, footnote 4 — "solve at the vertices, convexity
does the rest"):
    With the thrusts as STATES, A contains ∂v̇/∂f = r(q)/m · 1ᵀ, the thrust
    direction r(q) = R(q)e₃ = [2(qx qz + qw qy), 2(qy qz − qw qx), 1 − 2(qx² + qy²)],
    QUADRATIC in q. (On the 13-state model the thrusts were the input and A
    was affine in q.) Lifting fixes the argument: with r treated as its own
    variable, A is affine in (q, ω, r) jointly for fixed thrusts and affine in
    the thrusts f for fixed (q, ω, r) (all asserted) — bi-affine: the products
    T·q (∂v̇/∂q) and c·ω (gyroscopic) are the only couplings. A bi-affine map
    sends a product of two convex hulls into the convex hull of the images of
    the vertex pairs (expand both convex combinations), and the LMI is affine
    in A. The relevant points are the
    lifted ones (q, r(q)), and every one with ‖q‖ < ρ is the MIDPOINT of two
    lifted points with ‖q‖ = ρ: split q = (a, b), a = (qw, qz), b = (qx, qy);
    r is bilinear in (a, b) plus −2‖b‖². The two sphere points (a ± α·u, b),
    u ⊥ a unit, α² = ρ² − ‖q‖², average to q, keep ‖b‖, and their r average
    to r(q) because the bilinear part is linear in a. So the lifted ball lies
    in the convex hull of the lifted sphere. Evaluating A at a pool
    quaternion gives r(q) exactly, so the algorithm is unchanged: the LMI on

        {attitude points on ‖q‖ = r_max, both hemispheres}
      × {8 vertices of the ω box} × {4 thrust points}

    implies it on the (lifted) convex hull of those points. The thrust points
    are the vertices of the image of the box [F_MIN, F_MAX]⁴ in (T, c) — a
    rhombus: all at F_MIN (T min, c = 0), all at F_MAX (T max, c = 0), and
    the two yaw-extreme splits (F_MIN, F_MAX, F_MIN, F_MAX) and its mirror
    (c = ±2(F_MAX − F_MIN)); every other box vertex maps onto an edge
    between them. Only q needs
    genuine gridding. The attitude set is refined by a cutting-plane loop:
        solve on an active set → check the whole attitude pool → add the
        worst violators → repeat until no violations.
    Residual gap: the hull of a finite pool is a polytope inscribed in the
    lifted sphere set. Random off-pool spot checks guard it — on the sphere
    and in the interior ‖q‖ < r_max (the latter tests the lifting argument).

Downstream — what the MHE must match for Theorem 1 to apply
(equidistant sampling, T = N·Ts ⇒ Remark 5: δ̄ = 0):
    horizon   (17):  T > ln(4)/κ        (λ_max(P2, P1) = 1 since P1 = P2)
    cost      (9) :  prior  2‖χ̄ − x̂(t_i − T)‖²_P · λ^T
                     stage  (2‖w‖²_Q + ‖Δy‖²_R) · λ^{T−τ}
    prior         :  x̂(t_i − T) is the estimate produced N iterations ago
    state bounds  :  |ω| ≤ ω_max and F_MIN ≤ fᵢ ≤ F_MAX in the MHE — the
                     estimated trajectory must stay in X, constraint (8c)
    Choosing N and discretizing the cost integral on the acados grid is
    done in ocp_config_mhe (load_mhe_params, export_drone_mhe_solver); this
    script is purely CT and depends on the decay rate only through κ.

Design order (check_detectability) — purely continuous time, no Ts:
    1. choose the decay λ ∈ (0, 1)      (per second, Theorem 2: λ = e^{−κ})
           κ = −ln λ   [1/s]
    2. solve LMI (31) at this κ              →  P, Q, R
    3. minimum horizon, (17) with δ̄ = 0      →  T_min = ln4/κ
    4. horizon T = c·T_min, c = 1.5 — rounded up to whole samples in
       load_mhe_params (N = ⌈c·T_min/Ts⌉), where the acados grid is known.
       Guaranteed rate (18): ρ = 4^{1/T}·λ ≈ λ^{1−1/c}. The MHE horizon is
       independent of the MPC horizon — it fixes the CT window length.
    If LMI (31) is infeasible at this κ: raise λ toward 1 (lower κ, longer
    T_min) or tighten the envelope.

Output:
    data/mhe_params.npz with the CT quantities
    (P, Q, R, kappa, lam, T_hor_min, envelope, margins).

Ported from the MATLAB IOSS verification (YALMIP + MOSEK) to
CVXPY + MOSEK / CLARABEL / SCS.
"""

import time

import numpy as np
import casadi as ca
import cvxpy as cp

from core.quadrotor_model import (
    create_thrust_lag_mhe_model, measurement_expr,
    m, f_hover, F_MIN, F_MAX, OMEGA_MAX, NU, NX, NXM, SPIN,
)
from stage4_estimation.ocp_config_mhe import MHE_PARAMS_PATH, HORIZON_FACTOR, save_mhe_params

STATE_NAMES  = ['px', 'py', 'pz', 'vx', 'vy', 'vz',
                'qw', 'qx', 'qy', 'qz', 'p', 'q', 'r',
                'f1', 'f2', 'f3', 'f4',
                'dfx', 'dfy', 'dfz', 'dtx', 'dty', 'dtz']
OUTPUT_NAMES = ['px', 'py', 'pz', 'qw', 'qx', 'qy', 'qz', 'p', 'q', 'r']

IDX_P            = slice(0, 3)
IDX_Q, IDX_OMEGA = slice(6, 10), slice(10, 13)
IDX_F            = slice(NX, NXM)

N_F_VERT = 4                    # thrust points: vertices of the (T, c) rhombus
N_VERT   = 8 * N_F_VERT         # 8 ω-box vertices × 4 thrust points


def thrust_vertices(f_lo: float, f_hi: float) -> np.ndarray:
    """The 4 thrust vectors whose (T, c) = (Σf, Σsᵢfᵢ) span the image of the box
    [f_lo, f_hi]⁴: all low, all high, and the two yaw-extreme splits. (4, 4)"""
    lo_hi = np.where(SPIN > 0, f_hi, f_lo)              # c = +2(f_hi − f_lo)
    hi_lo = np.where(SPIN > 0, f_lo, f_hi)              # c = −2(f_hi − f_lo)
    return np.array([np.full(NU, f_lo), np.full(NU, f_hi), lo_hi, hi_lo])


# ─────────────────────────────────────────────────────────────────
# Linearization of the MHE model + structural checks
# ─────────────────────────────────────────────────────────────────
def build_jacobians(n_probe=20, seed=0):
    """
    Differentiate the MHE model symbolically and assert every structural
    property the finite reduction relies on.

    Returns
    -------
    jac_A_fun : ca.Function  x(nx) → A (nx×nx)
    B         : ndarray (nx×nx)  = I
    C         : ndarray (10×nx)  constant selection y = [p; q; ω]
    """
    model = create_thrust_lag_mhe_model()
    x, w, u = model.x, model.u, model.p
    nx = x.rows()
    f = model.f_expl_expr
    h = measurement_expr(x)

    A_expr = ca.jacobian(f, x)
    B_expr = ca.jacobian(f, w)
    jac_A_fun = ca.Function('A_mhe', [x], [A_expr], ['x'], ['A'])

    # ── Grid validity (exact, symbolic) ──
    #    everything except (q, ω, f) — p, v and d — must drop out, and the
    #    command u enters ḟ with constant coefficients only
    x_ungridded = ca.vertcat(x[0:6], x[NXM:])
    assert not ca.depends_on(A_expr, x_ungridded), \
        'A depends on p, v or d — they would have to be gridded'
    assert not ca.depends_on(A_expr, u), \
        'A depends on the command — U would have to be gridded'
    assert not ca.depends_on(A_expr, w), \
        'A depends on w — W would have to be gridded'
    assert not ca.depends_on(B_expr, ca.vertcat(x, u, w)), 'B is not constant'

    # Vertex argument (lifted, see the header):
    #   A is affine in (q, ω, r) with r = R(q)e₃ — the only part of A that is
    #   not affine in (q, ω) is the block ∂v̇/∂f = R(q)e₃/m · 1ᵀ (thrust states
    #   push along the body z-axis), and A is affine in the thrusts f.
    z  = x[6:13]
    fs = x[IDX_F]
    qw, qx, qy, qz = x[6], x[7], x[8], x[9]
    r_q = ca.vertcat(2 * (qx * qz + qw * qy),
                     2 * (qy * qz - qw * qx),
                     1 - 2 * (qx**2 + qy**2))       # R(q)e₃ as written in the model
    A_vf = A_expr[3:6, IDX_F]
    vf_gap = ca.Function('vf_gap', [x], [A_vf - ca.repmat(r_q / m, 1, NU)])
    rng_vf = np.random.default_rng(seed + 1)
    for _ in range(n_probe):
        assert np.allclose(vf_gap(rng_vf.normal(size=nx)).full(), 0.0, atol=1e-12), \
            '∂v̇/∂f is not R(q)e₃/m — lifted vertex argument invalid'
    A_rest = ca.vertcat(ca.vec(A_expr[0:3, :]), ca.vec(A_expr[3:6, 0:NX]),
                        ca.vec(A_expr[3:6, NXM:]), ca.vec(A_expr[6:, :]))
    assert not ca.depends_on(ca.jacobian(A_rest, z), z), \
        'A outside ∂v̇/∂f is not affine in (q, ω) — vertex reduction invalid'
    assert not ca.depends_on(ca.jacobian(ca.vec(A_expr), fs), fs), \
        'A is not affine in the thrusts — the (T, c) rhombus vertices do not suffice'

    # ── Constant matrices ──
    B = ca.evalf(B_expr).full()
    C = ca.evalf(ca.jacobian(h, x)).full()
    D = ca.evalf(ca.jacobian(h, w)).full()
    assert np.allclose(D, 0.0), 'LMI below assumes D = 0'
    assert np.allclose(B, np.eye(nx)), 'B must be I for the additive-w model'
    ny = C.shape[0]
    assert C.shape[1] == nx and np.allclose(C @ C.T, np.eye(ny)), \
        'C must be a selection matrix (h affine, Assumption 2)'

    # ── A depends on the thrust states only through (T_total, c) = (Σfᵢ, Σsᵢfᵢ) ──
    #    moving f along the null space of [1ᵀ; sᵀ] must leave A unchanged
    null_dirs = np.array([[1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, -1.0]])
    assert np.allclose(null_dirs @ np.ones(NU), 0.0) and np.allclose(null_dirs @ SPIN, 0.0)
    rng = np.random.default_rng(seed)
    for _ in range(n_probe):
        xp = np.zeros(nx)
        qp = rng.normal(size=4)
        xp[IDX_Q]     = qp / np.linalg.norm(qp)
        xp[IDX_OMEGA] = rng.uniform(-3.0, 3.0, 3)
        xp[IDX_F]     = rng.dirichlet(np.ones(NU)) * NU * f_hover
        xe = xp.copy()
        xe[IDX_F]    += rng.normal(size=2) @ null_dirs
        assert np.allclose(jac_A_fun(xp).full(), jac_A_fun(xe).full(), atol=1e-10), \
            'A depends on the thrusts beyond (Σf, Σsf) — grid over all 4'

    return jac_A_fun, B, C


def eval_A_batch(jac_A_fun, quats, omegas, thrusts):
    """
    A at M points (q, ω, f), vectorized with CasADi map.
    quats (M, 4), omegas (M, 3), thrusts (M, 4)  →  A (M, nx, nx)
    Position, velocity (and d) do not enter A.
    """
    M  = len(quats)
    nx = jac_A_fun.size1_in(0)
    X  = np.zeros((nx, M))
    X[IDX_Q]     = quats.T
    X[IDX_OMEGA] = omegas.T
    X[IDX_F]     = np.asarray(thrusts).T
    out = jac_A_fun.map(M)(X).full()                    # nx × nx·M, hcat of blocks
    return out.reshape(nx, M, nx).transpose(1, 0, 2)


# ─────────────────────────────────────────────────────────────────
# Grids
# ─────────────────────────────────────────────────────────────────
def quat_grid_hypersp(n1, n2, n3, mode='Line'):
    """
    Unit quaternions on the upper hemisphere of S³ (qw ≥ 0), hyperspherical
    coordinates: t1 = half rotation angle, (t2, t3) = rotation axis on S².
    Returns (n1*n2*n3, 4), scalar-first, each row ‖q‖ = 1.
    """
    if mode == 'Line':
        t1 = np.linspace(0.0, np.pi / 2, n1)
        t2 = np.linspace(0.0, np.pi,     n2)
        t3 = np.linspace(0.0, 2 * np.pi, n3, endpoint=False)
    else:
        rng = np.random.default_rng()
        t1 = rng.uniform(0.0, np.pi / 2, n1)
        t2 = rng.uniform(0.0, np.pi,     n2)
        t3 = rng.uniform(0.0, 2 * np.pi, n3)
    T1, T2, T3 = np.meshgrid(t1, t2, t3, indexing='ij')
    T1, T2, T3 = T1.ravel(), T2.ravel(), T3.ravel()
    return np.column_stack([
        np.cos(T1),
        np.sin(T1) * np.cos(T2),
        np.sin(T1) * np.sin(T2) * np.cos(T3),
        np.sin(T1) * np.sin(T2) * np.sin(T3),
    ])


def attitude_pool(n1, n2, n3, r_max):
    """
    Attitude points whose convex hull approximates the ball ‖q‖ ≤ r_max.
    Both hemispheres (q and −q give different A, and the hull must contain
    the interior of the ball), duplicates removed (the hyperspherical grid
    collapses at t1 = 0 and t2 ∈ {0, π}).
    """
    Qs = quat_grid_hypersp(n1, n2, n3, 'Line')
    Qs = np.unique(np.round(Qs, 12), axis=0)
    return r_max * np.vstack([Qs, -Qs])


def vertex_points(quats, omega_max, f_verts):
    """
    Expand each attitude to its N_VERT = 8 × 4 (ω, f) vertex combinations
    (f_verts: the 4 thrust points of thrust_vertices).
    Returns (quats, omegas, thrusts) with N_VERT·len(quats) rows,
    grouped per attitude (rows N_VERT·k … N_VERT·(k+1)−1 belong to quats[k]).
    """
    verts = np.array(np.meshgrid(*[[-omega_max, omega_max]] * 3,
                                 indexing='ij')).reshape(3, -1).T      # (8, 3)
    f_verts = np.asarray(f_verts, dtype=float)
    n_q = len(quats)
    Qp = np.repeat(quats, N_VERT, axis=0)
    Wp = np.tile(np.repeat(verts, N_F_VERT, axis=0), (n_q, 1))
    Fp = np.tile(f_verts, (8 * n_q, 1))
    return Qp, Wp, Fp


# ─────────────────────────────────────────────────────────────────
# LMI (31): numerical evaluation
# ─────────────────────────────────────────────────────────────────
def lmi_max_eig(A, P, Q, R, kappa, B, C):
    """Largest eigenvalue of the LMI (31) block for a batch A (M, nx, nx)."""
    M       = A.shape[0]
    nx, nw  = B.shape
    TL = P @ A + A.transpose(0, 2, 1) @ P + kappa * P - C.T @ R @ C
    TR = np.broadcast_to(P @ B, (M, nx, nw))
    BR = np.broadcast_to(-Q,    (M, nw, nw))
    L  = np.concatenate([np.concatenate([TL, TR], axis=2),
                         np.concatenate([TR.transpose(0, 2, 1), BR], axis=2)],
                        axis=1)
    L  = 0.5 * (L + L.transpose(0, 2, 1))
    return np.linalg.eigvalsh(L)[:, -1]


def worst_eig_per_quat(jac_A_fun, B, C, P, Q, R, kappa,
                       quats, omega_max, f_verts, chunk=1000):
    """Worst LMI eigenvalue for each attitude over its N_VERT (ω, f) vertices."""
    worst = np.empty(len(quats))
    for s in range(0, len(quats), chunk):
        qs = quats[s:s + chunk]
        A  = eval_A_batch(jac_A_fun, *vertex_points(qs, omega_max, f_verts))
        worst[s:s + len(qs)] = lmi_max_eig(A, P, Q, R, kappa, B, C) \
                                   .reshape(len(qs), N_VERT).max(axis=1)
    return worst


# ─────────────────────────────────────────────────────────────────
# LMI (31): SDP on an active attitude set
# ─────────────────────────────────────────────────────────────────
def solve_ioss_lmi(jac_A_fun, B, C, quats, omega_max, f_verts, kappa,
                   q_floor, r_floor,
                   p_min       = 1e-2,
                   eps         = 1e-5,
                   solver_pref = ('MOSEK', 'CLARABEL', 'SCS')):
    """
    Impose LMI (31) at every (attitude × ω-vertex × thrust-point) point and
    minimize trace(Q) + trace(R).

    Scaling: (31) is homogeneous in (P, Q, R); P ⪰ p_min·I fixes the scale
    and eps is the strict margin relative to that normalization.
    q_floor / r_floor: per-channel lower bounds on diag(Q), diag(R). The LMI
    only yields LOWER bounds on Q, R (raising them keeps feasibility), so
    floors cost no feasibility — use them to keep the exact kinematic
    channels (w_p, w_q) expensive in the MHE.

    Returns (status, solver_used, P, Q, R) — P, Q, R are None on failure.
    """
    nx, nw = B.shape
    ny     = C.shape[0]
    P      = cp.Variable((nx, nx), symmetric=True)
    q_diag = cp.Variable(nw)
    r_diag = cp.Variable(ny)
    Q_sdp  = cp.diag(q_diag)
    R_sdp  = cp.diag(r_diag)

    constraints = [P >> p_min * np.eye(nx),
                   q_diag >= q_floor,
                   r_diag >= r_floor]

    A_all = eval_A_batch(jac_A_fun, *vertex_points(quats, omega_max, f_verts))
    CRC   = C.T @ R_sdp @ C
    PB    = P @ B
    I_blk = np.eye(nx + nw)
    for A in A_all:
        TL  = P @ A + A.T @ P + kappa * P - CRC
        LMI = cp.bmat([[TL, PB], [PB.T, -Q_sdp]])
        # symmetric by construction, but CVXPY cannot always detect it
        constraints.append(0.5 * (LMI + LMI.T) << -eps * I_blk)

    prob = cp.Problem(cp.Minimize(cp.trace(Q_sdp) + cp.trace(R_sdp)),
                      constraints)

    status    = 'no solver installed'
    installed = cp.installed_solvers()
    for solver in solver_pref:
        if solver not in installed:
            continue
        try:
            prob.solve(solver=solver, verbose=False)
        except cp.SolverError as e:
            print(f'      {solver} failed: {e}')
            continue
        status = prob.status
        if status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            if status == cp.OPTIMAL_INACCURATE:
                print(f'      {solver}: optimal_inaccurate — '
                      f'the independent eigenvalue check decides')
            return (status, solver, P.value,
                    np.diag(q_diag.value), np.diag(r_diag.value))
        print(f'      {solver}: {status}')

    return status, None, None, None, None


# ─────────────────────────────────────────────────────────────────
# Cutting-plane certification over the attitude pool
# ─────────────────────────────────────────────────────────────────
def certify(jac_A_fun, B, C, kappa, pool, omega_max, f_verts,
            q_floor, r_floor,
            n_init       = 8,
            add_per_iter = 8,
            max_iter     = 15,
            seed         = 42,
            **solve_kw):
    """
    Solve on an active attitude set, check the WHOLE pool at the (ω, T)
    vertices with an independent eigenvalue computation, add the worst
    violators, repeat. The certificate is the eigenvalue check, not the
    solver status.

    Returns a dict with P, Q, R and diagnostics, or None.
    """
    rng    = np.random.default_rng(seed)
    active = [int(i) for i in rng.choice(len(pool), n_init, replace=False)]

    for it in range(1, max_iter + 1):
        t_sdp = time.perf_counter()
        status, solver, P, Q, R = solve_ioss_lmi(
            jac_A_fun, B, C, pool[active], omega_max, f_verts, kappa,
            q_floor, r_floor, **solve_kw)
        t_sdp = time.perf_counter() - t_sdp
        if P is None:
            print(f'    iter {it:2d}: SDP failed ({status}) with '
                  f'{len(active)} active attitudes')
            return None

        t_chk = time.perf_counter()
        worst = worst_eig_per_quat(jac_A_fun, B, C, P, Q, R, kappa,
                                   pool, omega_max, f_verts)
        t_chk = time.perf_counter() - t_chk
        viol  = np.flatnonzero(worst > 0.0)
        print(f'    iter {it:2d}: {len(active):4d} active attitudes '
              f'({N_VERT * len(active)} LMIs), solver {solver}, '
              f'violators {viol.size:5d}/{len(pool)}, '
              f'max λ = {worst.max():+.3e}   '
              f'[SDP {t_sdp:6.1f} s, pool check {t_chk:5.1f} s]', flush=True)

        if viol.size == 0:
            return dict(P=P, Q=Q, R=R, solver=solver, status=status,
                        n_active=len(active), iterations=it,
                        pool_max_eig=float(worst.max()),
                        active_quats=pool[active])

        in_active = set(active)
        ranked    = viol[np.argsort(worst[viol])[::-1]]
        new       = [int(i) for i in ranked if i not in in_active][:add_per_iter]
        if not new:
            print('    violations only at already-active attitudes → solver '
                  'accuracy, not grid density. Increase eps or use MOSEK/CLARABEL.')
            return None
        active += new

    print(f'    no certificate after {max_iter} iterations')
    return None


def spot_check(jac_A_fun, B, C, P, Q, R, kappa, r_max, omega_max, f_verts,
               n=20000, seed=7, chunk=5000, interior=False):
    """
    Off-pool random samples: attitude uniform on the sphere ‖q‖ = r_max
    (interior=True: radius uniform in [0, r_max]), ω and every thrust fᵢ
    uniform in the INTERIOR of their boxes (f_verts[0] / [1] = all low / high).
    - interior ω, f are implied by bi-affinity → sanity check of that argument
      (and of the (T, c) rhombus)
    - off-pool attitudes probe the gap between the pool's hull and the ball
    - interior attitudes test the lifting argument for ∂v̇/∂f = R(q)e₃/m
    Returns the worst eigenvalue (must be ≤ 0).
    """
    rng   = np.random.default_rng(seed)
    worst = -np.inf
    for s in range(0, n, chunk):
        k  = min(chunk, n - s)
        qs = rng.normal(size=(k, 4))
        rad = rng.uniform(0.0, r_max, (k, 1)) if interior else r_max
        qs = rad * qs / np.linalg.norm(qs, axis=1, keepdims=True)
        om = rng.uniform(-omega_max, omega_max, (k, 3))
        fv = rng.uniform(f_verts[0][0], f_verts[1][0], (k, NU))
        A  = eval_A_batch(jac_A_fun, qs, om, fv)
        worst = max(worst, lmi_max_eig(A, P, Q, R, kappa, B, C).max())
    return float(worst)


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
def check_detectability():
    # ── Configuration ──────────────────────────────────────────
    #    Design order: λ → κ → LMI (P, Q, R) → T_min. The MHE horizon is NOT
    #    chosen here: load_mhe_params picks N = ⌈c·T_min/Ts⌉ afterwards.
    lam       = 0.5                     # [-]     decay per second (the design input)
    assert 0.0 < lam < 1.0, 'need 0 < λ < 1'
    kappa     = -np.log(lam)            # [1/s]   decay rate in LMI (31), λ = e^{−κ}
    omega_max = OMEGA_MAX               # [rad/s] per axis — MHE box, MPC keeps 0.9·ω_max
    T_range   = (NU * F_MIN, NU * F_MAX)  # [N]   T_total = Σfᵢ, thrust states in [F_MIN, F_MAX]
    f_verts   = thrust_vertices(F_MIN, F_MAX)   # 4 points spanning (Σf, Σsf) of the box
    r_max     = 1.02                    # [-]     quaternion ball radius (norm drift margin)

    # ── Step 1: Jacobians and structural checks ──
    print('═' * 72)
    print('  Stage 4b — i-iIOSS Detectability Certificate for Continuous-time Systems')
    print('  Schiller & Müller (2024), Theorem 2 / LMI (31)')
    print('  model:  ż = [f(x, f, d); (u − f)/τ_m; 0] + w   '
          '(create_thrust_lag_mhe_model, z = [x; f; d],')
    print('                                                  rotor torque linearized at hover)')
    print('          y = [p; q; ω]                          (measurement_expr, f unmeasured)')
    print('═' * 72)

    print('\n[1] Linearizing the MHE model ...')
    jac_A_fun, B, C = build_jacobians()
    nx, nw = B.shape
    ny     = C.shape[0]
    print(f'    A: {nx}×{nx}, affine in (q, ω) and in f (only via Σf, Σsf), '
          f'independent of p, v, d, u, w  ✓')
    print(f'    B = I{nx}  ✓    C: {C.shape} selection  ✓    D = 0  ✓')

    # per-channel floors: exact kinematics (ṗ = v, q̇ = ½ q⊗ω) stay expensive
    q_floor = np.full(nw, 1e-4)
    q_floor[IDX_P] = 1.0
    q_floor[IDX_Q] = 1.0
    r_floor = np.full(ny, 1e-4)

    # Minimum MHE horizon, (17) with δ̄ = 0 (Remark 5) and P1 = P2:  T > ln4/κ
    T_hor_min = np.log(4.0) / kappa     # [s]

    # ── Step 2: Sets X × U × W and decay rate ──
    pool = attitude_pool(20, 20, 20, r_max)
    print('\n[2] Sets (Assumption 2, convex):')
    print(f'    q      : ‖q‖ ≤ {r_max}   ({len(pool)} pool attitudes, both hemispheres)')
    print(f'    ω      : |ωᵢ| ≤ {omega_max} rad/s   (8 vertices)')
    print(f'    f      : fᵢ ∈ [{F_MIN:.3f}, {F_MAX:.3f}] N, A via (Σf, Σsf) — rhombus with '
          f'T ∈ [{T_range[0]:.2f}, {T_range[1]:.2f}] N, '
          f'|c| ≤ {2 * (F_MAX - F_MIN):.2f} N  ({N_F_VERT} vertices)')
    print(f'    p, v, d, u, w: unbounded   (A independent)')
    print(f'    decay:  λ = {lam} per s   ⇒   κ = −ln λ = {kappa:.4f} 1/s')
    print(f'            T_min = ln4/κ = {T_hor_min:.3f} s   (MHE horizon must exceed it)')

    # ── Step 3: Cutting-plane certification ──
    print('\n[3] Solving LMI (31) — cutting plane over the attitude pool ...')
    cert = certify(jac_A_fun, B, C, kappa, pool, omega_max, f_verts,
                   q_floor, r_floor)

    print('\n' + '═' * 72)
    if cert is None:
        print('  ✗ NO CERTIFICATE — raise λ toward 1 (lower κ, longer T_min), '
              'tighten the envelope, or try another solver.')
        print('═' * 72)
        return

    P_val, Q_val, R_val = cert['P'], cert['Q'], cert['R']

    # ── Step 4: Off-pool spot checks ──
    print('\n[4] Off-pool spot checks (random attitudes, interior ω and T) ...')
    spot_sph = spot_check(jac_A_fun, B, C, P_val, Q_val, R_val, kappa,
                          r_max, omega_max, f_verts)
    spot_int = spot_check(jac_A_fun, B, C, P_val, Q_val, R_val, kappa,
                          r_max, omega_max, f_verts, interior=True, seed=8)
    spot_max = max(spot_sph, spot_int)
    print(f'    on the sphere ‖q‖ = {r_max}:   max λ = {spot_sph:+.3e}')
    print(f'    inside the ball ‖q‖ < {r_max}: max λ = {spot_int:+.3e}   (lifting argument)')
    if spot_max > 0.0:
        print('  ✗ Spot check FAILED — the pool is too coarse. '
              'Refine attitude_pool() and re-run.')
        print('═' * 72)
        return

    # ── Step 5: Report and save ──
    P_eigs = np.linalg.eigvalsh(P_val)
    print('\n  ✓ i-iIOSS LYAPUNOV FUNCTION FOUND  (Assumption 1 holds on X × U × W)')
    print(f'    solver {cert["solver"]} ({cert["status"]}), '
          f'{cert["iterations"]} iterations, {cert["n_active"]} active attitudes')
    print(f'    max λ(LMI): pool {cert["pool_max_eig"]:+.3e},  spot {spot_max:+.3e}')
    print(f'\n    P: eig ∈ [{P_eigs.min():.3e}, {P_eigs.max():.3e}],  '
          f'cond = {P_eigs.max() / P_eigs.min():.1f}')

    print('\n    diag(Q) — process-noise supply rates:')
    for i, nm in enumerate(STATE_NAMES[:nw]):
        print(f'      w_{nm:5s}  {Q_val[i, i]:.4e}')
    print('\n    diag(R) — output supply rates:')
    for i, nm in enumerate(OUTPUT_NAMES):
        print(f'      {nm:5s}  {R_val[i, i]:.4e}')

    c     = HORIZON_FACTOR
    T_c   = c * T_hor_min
    print('\n    MHE requirements (Theorem 1, Remark 5):')
    print(f'      horizon   T > T_min = ln4/κ = {T_hor_min:.3f} s;  T ≈ {c}·T_min = {T_c:.3f} s '
          f'(N = ⌈T/Ts⌉ in load_mhe_params)')
    print(f'      rate      ρ = 4^(1/T)·λ ≈ λ^(1−1/c) = {4.0 ** (1.0 / T_c) * lam:.3f} per s  '
          f'(Theorem 1, (18))')
    print('      prior     2·‖χ̄ − x̂(t_i − T)‖²_P · λ^T      (x̂ from time t_i − T)')
    print('      stage     (2·‖w‖²_Q + ‖Δy‖²_R) · λ^(T−τ)   (discretized in ocp_config_mhe)')
    print(f'      bounds    |ω| ≤ {omega_max} rad/s, F_MIN ≤ fᵢ ≤ F_MAX on the estimated trajectory')

    save_mhe_params(
        MHE_PARAMS_PATH,
        P=P_val, Q=Q_val, R=R_val,
        kappa=kappa, lam=lam, T_hor_min=T_hor_min,
        omega_max=omega_max, T_range=np.asarray(T_range), r_max=r_max,
        pool_max_eig=cert['pool_max_eig'], spot_max_eig=spot_max,
        active_quats=cert['active_quats'],
    )
    print(f'\n    Saved to {MHE_PARAMS_PATH}')
    print('═' * 72)


if __name__ == '__main__':
    check_detectability()
