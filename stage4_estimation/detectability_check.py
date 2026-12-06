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

System — the augmented MHE model in rotor-speed coordinates, taken from
quadrotor_model (no local copy of the dynamics):
    ż = f(z, ν, w) = [f(x, Ω, d); (ν − Ω)/τ_m; 0] + w    create_rotor_mhe_model()
    y = h(z)       = [p; q; ω]                            measurement_expr()

    z  (NZM = 23) [px py pz, vx vy vz, qw qx qy qz, p q r, Ω(4), d_f(3), d_τ(3)]
    ν  (NU = 4)   rotor-speed commands √(f_cmd/k_f) — known input (acados model.p)
    w  (23)       process noise, additive on every derivative (model.u)
    y  (NY = 10)  — the rotor speeds Ω are NOT measured

    The plant's speed loop exactly (as the EKF, which writes it in f): the
    lag Ω̇ = (ν − Ω)/τ_m is linear, the rotors act through f = k_f Ω² in the
    wrench, and the rotor torque (quadrotor_model.rotor_torque) is
        ṙ ∋ J_R Σ sᵢ(νᵢ − Ωᵢ)/(τ_m Izz),   [ṗ; q̇] ∋ J_R H·[q/Ixx; −p/Iyy],
        H = Σ sᵢΩᵢ.
    d enters linearly with constant coefficients, the command ν enters with
    constant coefficients (Ω̇ and ṙ), so A = ∂f/∂z depends only on (q, ω, Ω).
    The question the certificate answers: can Ω and d — never measured — be
    reconstructed at rate κ? Only through their effect on the motion:
    T(Ω), d_f → v̇ → ṗ → y and the differential speeds, d_τ → ω̇ → y; Ω and d
    differ in their dynamics (−1/τ_m vs. 0).

LMI (31), with D = ∂h/∂w = 0:

    [ PA + AᵀP + κP − CᵀRC    PB ]
    [ BᵀP                     −Q ]  ⪯ 0          ∀ (x, u, w) ∈ X × U × W

    A = ∂f/∂z (q, ω, Ω),   B = ∂f/∂w = I₂₃,   C = ∂h/∂z (selection)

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
      Ω        box Ωᵢ ∈ [Ω_MIN, Ω_MAX] (= F_MIN … F_MAX)
      u = ν    ℝ⁴                   A does not depend on the command (asserted)
      w        ℝ²³                  A, B do not depend on w      (asserted)

Finite reduction (paper, footnote 4 — "solve at the vertices, convexity
does the rest"):
    Two products in v̇ = r(q)·T(Ω)/m + … are not affine: the thrust direction
    r(q) = R(q)e₃ = [2(qx qz + qw qy), 2(qy qz − qw qx), 1 − 2(qx² + qy²)] is
    QUADRATIC in q, the total thrust T(Ω) = k_f ΣΩᵢ² is QUADRATIC in Ω. They
    give the blocks
        ∂v̇/∂q = (T/m) ∂r/∂q          ∂v̇/∂Ω = r (2 k_f Ω)ᵀ / m.
    Lifting r and T to variables of their own, A_lift(q, ω, r; Ω, T) is
    affine in (q, ω, r) for fixed (Ω, T) and affine in (Ω, T) for fixed
    (q, ω, r) (all asserted) — bi-affine: the products T·q, r·Ω and the
    gyroscopic H·ω are the only couplings. A bi-affine map sends a product
    of two convex hulls into the convex hull of the images of the vertex
    pairs (expand both convex combinations), and the LMI is affine in A.
      attitude: the relevant points are the lifted ones (q, r(q)), and every
        one with ‖q‖ < ρ is the MIDPOINT of two lifted points with ‖q‖ = ρ:
        split q = (a, b), a = (qw, qz), b = (qx, qy); r is bilinear in (a, b)
        plus −2‖b‖². The two sphere points (a ± α·u, b), u ⊥ a unit,
        α² = ρ² − ‖q‖², average to q, keep ‖b‖, and their r average to r(q)
        because the bilinear part is linear in a. So the lifted ball lies in
        the convex hull of the lifted sphere; A evaluated at a pool
        quaternion gives r(q) exactly.
      rotors: the lifted points (Ω, k_f ΣΩ²) lie in the box
        [Ω_MIN, Ω_MAX]⁴ × [4 k_f Ω_MIN², 4 k_f Ω_MAX²], whose 32 vertices are
        the 16 corners of the Ω box, each with T at both ends — a superset
        (T and Ω decoupled), so conservative, but convex. Every Ωᵢ has its
        own column in ∂v̇/∂Ω and ∂ω̇/∂Ω, so all 16 corners are needed.
    So the LMI on

        {attitude points on ‖q‖ = r_max, both hemispheres}
      × {8 vertices of the ω box} × {32 rotor points (Ω, T)}

    implies it on the lifted convex hull of those points, which contains
    every physical state of X. Only q needs genuine gridding. The SDP is
    refined by a cutting-plane loop over POINTS (attitude, ω vertex, rotor
    point) — 256 vertices per attitude would put ~10⁴ LMIs into one SDP:
        solve on an active set → check every vertex of 1500 random pool
        attitudes by eigenvalues (the whole pool once they are clean) → add
        the worst vertex of the worst attitudes → repeat until the whole
        pool has no violations. The check uses the 23×23 Schur complement
        of the LMI block (lmi_max_eig), same sign, ~8× cheaper.
    Residual gap: the hull of a finite pool is a polytope inscribed in the
    lifted sphere set. Random off-pool spot checks guard it — on the sphere
    and in the interior ‖q‖ < r_max (the latter tests the attitude lift),
    with interior Ω and the physical T = k_f ΣΩ² (tests the rotor lift).

Downstream — what the MHE must match for Theorem 1 to apply
(equidistant sampling, T = N·Ts ⇒ Remark 5: δ̄ = 0):
    horizon   (17):  T > ln(4)/κ        (λ_max(P2, P1) = 1 since P1 = P2)
    cost      (9) :  prior  2‖χ̄ − x̂(t_i − T)‖²_P · λ^T
                     stage  (2‖w‖²_Q + ‖Δy‖²_R) · λ^{T−τ}
    prior         :  x̂(t_i − T) is the estimate produced N iterations ago
    state bounds  :  |ω| ≤ ω_max and Ω_MIN ≤ Ωᵢ ≤ Ω_MAX in the MHE — the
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
import itertools

import numpy as np
import casadi as ca
import cvxpy as cp

from core.quadrotor_model import (
    create_rotor_mhe_model, measurement_expr,
    m, K_F, F_MIN, F_MAX, OMEGA_MAX, OMEGA_ROTOR_MIN, OMEGA_ROTOR_MAX, NU, NX, NXM,
)
from stage4_estimation.ocp_config_mhe import MHE_PARAMS_PATH, HORIZON_FACTOR, save_mhe_params

STATE_NAMES  = ['px', 'py', 'pz', 'vx', 'vy', 'vz',
                'qw', 'qx', 'qy', 'qz', 'p', 'q', 'r',
                'W1', 'W2', 'W3', 'W4',
                'dfx', 'dfy', 'dfz', 'dtx', 'dty', 'dtz']
OUTPUT_NAMES = ['px', 'py', 'pz', 'qw', 'qx', 'qy', 'qz', 'p', 'q', 'r']

IDX_P            = slice(0, 3)
IDX_Q, IDX_OMEGA = slice(6, 10), slice(10, 13)
IDX_W            = slice(NX, NXM)          # rotor speeds Ω

N_R_VERT = 2**NU * 2            # rotor points: 16 corners of the Ω box × 2 values of T
N_VERT   = 8 * N_R_VERT         # 8 ω-box vertices × 32 rotor points


def rotor_vertices(om_lo: float, om_hi: float) -> np.ndarray:
    """The 32 rotor points (Ω (4), T): every corner of the box [om_lo, om_hi]⁴,
    each with T at both ends of its range [4 k_f om_lo², 4 k_f om_hi²]. (32, 5)"""
    corners = np.array(list(itertools.product([om_lo, om_hi], repeat=NU)))
    T_ends  = NU * K_F * np.array([om_lo, om_hi])**2
    return np.array([np.append(c, T) for c in corners for T in T_ends])


# ─────────────────────────────────────────────────────────────────
# Linearization of the MHE model + structural checks
# ─────────────────────────────────────────────────────────────────
def build_jacobians(n_probe=20, seed=0):
    """
    Differentiate the MHE model symbolically, lift T = k_f ΣΩ² in ∂v̇/∂q to
    its own variable and assert every structural property the finite
    reduction relies on.

    Returns
    -------
    jac_A_fun : ca.Function  (z (nx), T) → A (nx×nx); A(z, k_f ΣΩ²) = ∂f/∂z
    B         : ndarray (nx×nx)  = I
    C         : ndarray (10×nx)  constant selection y = [p; q; ω]
    """
    model = create_rotor_mhe_model()
    x, w, u = model.x, model.u, model.p
    nx = x.rows()
    f = model.f_expl_expr
    h = measurement_expr(x)

    A_expr = ca.jacobian(f, x)
    B_expr = ca.jacobian(f, w)

    # ── Grid validity (exact, symbolic) ──
    #    everything except (q, ω, Ω) — p, v and d — must drop out, and the
    #    command ν enters with constant coefficients only
    x_ungridded = ca.vertcat(x[0:6], x[NXM:])
    assert not ca.depends_on(A_expr, x_ungridded), \
        'A depends on p, v or d — they would have to be gridded'
    assert not ca.depends_on(A_expr, u), \
        'A depends on the command — U would have to be gridded'
    assert not ca.depends_on(A_expr, w), \
        'A depends on w — W would have to be gridded'
    assert not ca.depends_on(B_expr, ca.vertcat(x, u, w)), 'B is not constant'

    # ── Lifting: r = R(q)e₃ and T = k_f ΣΩ² as their own variables ──
    #    thrust direction r(q) — quadratic in q — and total thrust T(Ω) —
    #    quadratic in Ω — enter v̇ = r T/m + …; A then has the blocks
    #        ∂v̇/∂q = (T/m) ∂r/∂q          (T times linear in q)
    #        ∂v̇/∂Ω = r (2 k_f Ω)ᵀ / m      (r times linear in Ω)
    #    Replacing T(Ω) in the first block by a free T gives A_lift(z, T).
    qw, qx, qy, qz = x[6], x[7], x[8], x[9]
    Om  = x[IDX_W]
    r_q = ca.vertcat(2 * (qx * qz + qw * qy),
                     2 * (qy * qz - qw * qx),
                     1 - 2 * (qx**2 + qy**2))       # R(q)e₃ as written in the model
    T_Om = K_F * ca.sumsqr(Om)
    T    = ca.SX.sym('T')
    vq_gap = A_expr[3:6, IDX_Q] - T_Om / m * ca.jacobian(r_q, x[IDX_Q])
    vW_gap = A_expr[3:6, IDX_W] - ca.mtimes(r_q, 2 * K_F * Om.T) / m
    gaps = ca.Function('gaps', [x], [vq_gap, vW_gap])
    rng_g = np.random.default_rng(seed + 1)
    for _ in range(n_probe):
        g1, g2 = gaps(rng_g.normal(size=nx))
        assert np.allclose(g1.full(), 0.0, atol=1e-10), '∂v̇/∂q is not (T/m) ∂r/∂q'
        assert np.allclose(g2.full(), 0.0, atol=1e-10), '∂v̇/∂Ω is not r (2 k_f Ω)ᵀ/m'
    A_lift = ca.SX(A_expr)
    A_lift[3:6, IDX_Q] = T / m * ca.jacobian(r_q, x[IDX_Q])
    jac_A_fun = ca.Function('A_mhe', [x, T], [A_lift], ['x', 'T'], ['A'])

    # Vertex argument (lifted, see the header): A_lift is affine in (q, ω, r)
    # for fixed (Ω, T) and affine in (Ω, T) for fixed (q, ω, r).
    zq = x[6:13]
    A_rest = ca.vertcat(ca.vec(A_lift[0:3, :]), ca.vec(A_lift[3:6, 0:6]),
                        ca.vec(A_lift[3:6, 10:13]), ca.vec(A_lift[3:6, NXM:]),
                        ca.vec(A_lift[6:, :]))
    assert not ca.depends_on(ca.jacobian(A_rest, zq), zq), \
        'A outside ∂v̇/∂(q, Ω) is not affine in (q, ω) — vertex reduction invalid'
    assert not ca.depends_on(ca.jacobian(ca.vec(A_lift[3:6, IDX_Q]), zq), zq) and \
        not ca.depends_on(A_lift[3:6, IDX_Q], Om), \
        '∂v̇/∂q must be linear in q times T'
    rw = ca.vertcat(Om, T)
    assert not ca.depends_on(ca.jacobian(ca.vec(A_lift), rw), rw), \
        'A_lift is not affine in (Ω, T) — the rotor vertices do not suffice'

    # ── Constant matrices ──
    B = ca.evalf(B_expr).full()
    C = ca.evalf(ca.jacobian(h, x)).full()
    D = ca.evalf(ca.jacobian(h, w)).full()
    assert np.allclose(D, 0.0), 'LMI below assumes D = 0'
    assert np.allclose(B, np.eye(nx)), 'B must be I for the additive-w model'
    ny = C.shape[0]
    assert C.shape[1] == nx and np.allclose(C @ C.T, np.eye(ny)), \
        'C must be a selection matrix (h affine, Assumption 2)'

    # ── The lift is exact on the physical set: A_lift(z, k_f ΣΩ²) = ∂f/∂z ──
    A_true = ca.Function('A_true', [x], [A_expr])
    rng = np.random.default_rng(seed)
    for _ in range(n_probe):
        xp = np.zeros(nx)
        qp = rng.normal(size=4)
        xp[IDX_Q]     = qp / np.linalg.norm(qp)
        xp[IDX_OMEGA] = rng.uniform(-3.0, 3.0, 3)
        xp[IDX_W]     = rng.uniform(OMEGA_ROTOR_MIN, OMEGA_ROTOR_MAX, NU)
        T_p = K_F * np.sum(xp[IDX_W]**2)
        assert np.allclose(jac_A_fun(xp, T_p).full(), A_true(xp).full(), atol=1e-9), \
            'lifted A differs from ∂f/∂z at T = k_f ΣΩ²'

    return jac_A_fun, B, C


def eval_A_batch(jac_A_fun, quats, omegas, rotors):
    """
    A at M points (q, ω, Ω, T), vectorized with CasADi map.
    quats (M, 4), omegas (M, 3), rotors (M, 5) = [Ω (4), T]  →  A (M, nx, nx)
    Position, velocity (and d) do not enter A.
    """
    M  = len(quats)
    nx = jac_A_fun.size1_in(0)
    rotors = np.asarray(rotors)
    X  = np.zeros((nx, M))
    X[IDX_Q]     = quats.T
    X[IDX_OMEGA] = omegas.T
    X[IDX_W]     = rotors[:, :NU].T
    out = jac_A_fun.map(M)(X, rotors[:, NU][None, :]).full()   # nx × nx·M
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


def vertex_points(quats, omega_max, r_verts):
    """
    Expand each attitude to its N_VERT = 8 × 32 (ω, rotor) vertex combinations
    (r_verts: the 32 rotor points [Ω; T] of rotor_vertices).
    Returns (quats, omegas, rotors) with N_VERT·len(quats) rows,
    grouped per attitude (rows N_VERT·k … N_VERT·(k+1)−1 belong to quats[k]).
    """
    verts = np.array(np.meshgrid(*[[-omega_max, omega_max]] * 3,
                                 indexing='ij')).reshape(3, -1).T      # (8, 3)
    r_verts = np.asarray(r_verts, dtype=float)
    n_q = len(quats)
    Qp = np.repeat(quats, N_VERT, axis=0)
    Wp = np.tile(np.repeat(verts, N_R_VERT, axis=0), (n_q, 1))
    Fp = np.tile(r_verts, (8 * n_q, 1))
    return Qp, Wp, Fp


# ─────────────────────────────────────────────────────────────────
# LMI (31): numerical evaluation
# ─────────────────────────────────────────────────────────────────
def lmi_max_eig(A, P, Q, R, kappa, B, C):
    """
    Feasibility measure of LMI (31) for a batch A (M, nx, nx): the largest
    eigenvalue of its Schur complement

        [[TL, PB], [BᵀP, −Q]] ≺ 0   ⇔   S = TL + P B Q⁻¹ Bᵀ P ≺ 0   (Q ≻ 0),
        TL = PA + AᵀP + κP − CᵀRC,

    so λ_max(S) < 0 exactly when the LMI holds. S is nx × nx instead of
    (nx + nw) × (nx + nw): 23 instead of 46, ~8× fewer flops per point.
    """
    S0 = kappa * P - C.T @ R @ C + P @ B @ np.linalg.solve(Q, B.T @ P)
    PA = P @ A
    S  = PA + PA.transpose(0, 2, 1) + S0
    S  = 0.5 * (S + S.transpose(0, 2, 1))
    return np.linalg.eigvalsh(S)[:, -1]


def worst_eig_per_quat(jac_A_fun, B, C, P, Q, R, kappa,
                       quats, omega_max, r_verts, chunk=100):
    """Worst λ_max(S) (lmi_max_eig) for each attitude over its N_VERT (ω, rotor)
    vertices, and the index of that vertex (0 … N_VERT−1)."""
    worst = np.empty(len(quats))
    arg   = np.empty(len(quats), dtype=int)
    for s in range(0, len(quats), chunk):
        qs = quats[s:s + chunk]
        A  = eval_A_batch(jac_A_fun, *vertex_points(qs, omega_max, r_verts))
        e  = lmi_max_eig(A, P, Q, R, kappa, B, C).reshape(len(qs), N_VERT)
        worst[s:s + len(qs)] = e.max(axis=1)
        arg[s:s + len(qs)]   = e.argmax(axis=1)
    return worst, arg


def pair_points(pool, pairs, omega_max, r_verts):
    """(quats, omegas, rotors) of the (attitude index, vertex index) pairs."""
    ia = np.array([p[0] for p in pairs])
    iv = np.array([p[1] for p in pairs])
    Q1, W1, R1 = vertex_points(pool[:1], omega_max, r_verts)     # the N_VERT vertex rows
    return pool[ia], W1[iv], R1[iv]


# ─────────────────────────────────────────────────────────────────
# LMI (31): SDP on an active set of points
# ─────────────────────────────────────────────────────────────────
def solve_ioss_lmi(jac_A_fun, B, C, points, kappa,
                   q_floor, r_floor,
                   p_min       = 1e-2,
                   eps         = 1e-5,
                   solver_pref = ('MOSEK', 'CLARABEL', 'SCS')):
    """
    Impose LMI (31) at every point (q, ω, Ω, T) of `points` = (quats,
    omegas, rotors) and minimize trace(Q) + trace(R).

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

    A_all = eval_A_batch(jac_A_fun, *points)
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
def certify(jac_A_fun, B, C, kappa, pool, omega_max, r_verts,
            q_floor, r_floor,
            n_init       = 4,
            add_per_iter = 64,
            n_subset     = 1500,
            max_iter     = 60,
            seed         = 42,
            **solve_kw):
    """
    Cutting plane over POINTS (attitude, vertex): solve on an active set of
    (attitude, ω-vertex, rotor-point) combinations, check EVERY vertex of
    EVERY pool attitude with an independent eigenvalue computation, add the
    worst vertex of each of the add_per_iter worst attitudes, repeat. Each
    iteration first checks n_subset random pool attitudes and adds their
    violators; only a clean subset triggers the check of the whole pool. The
    certificate is the eigenvalue check over pool × all N_VERT vertices, not
    the solver status or the active set. (With 256 vertices per attitude a
    whole-attitude active set would need ~10⁴ LMIs in one SDP.)

    Returns a dict with P, Q, R and diagnostics, or None.
    """
    rng    = np.random.default_rng(seed)
    active = [(int(i), v) for i in rng.choice(len(pool), n_init, replace=False)
              for v in range(N_VERT)]

    for it in range(1, max_iter + 1):
        t_sdp = time.perf_counter()
        status, solver, P, Q, R = solve_ioss_lmi(
            jac_A_fun, B, C, pair_points(pool, active, omega_max, r_verts), kappa,
            q_floor, r_floor, **solve_kw)
        t_sdp = time.perf_counter() - t_sdp
        if P is None:
            print(f'    iter {it:2d}: SDP failed ({status}) with '
                  f'{len(active)} active points')
            return None

        # check a random subset first; the whole pool only when it is clean
        n_att = len({a for a, _ in active})
        for full in ((False, True) if n_subset < len(pool) else (True,)):
            idx = (np.arange(len(pool)) if full else
                   np.sort(rng.choice(len(pool), n_subset, replace=False)))
            t_chk = time.perf_counter()
            worst, arg = worst_eig_per_quat(jac_A_fun, B, C, P, Q, R, kappa,
                                            pool[idx], omega_max, r_verts)
            t_chk = time.perf_counter() - t_chk
            viol  = np.flatnonzero(worst > 0.0)
            print(f'    iter {it:2d}: {len(active):5d} active points ({n_att} attitudes), '
                  f'solver {solver}, violators {viol.size:5d}/{len(idx)} '
                  f'({"pool" if full else "subset"}), max λ = {worst.max():+.3e}   '
                  f'[SDP {t_sdp:6.1f} s, check {t_chk:5.1f} s]', flush=True)
            if viol.size:
                break

        if viol.size == 0:                       # full pool clean
            return dict(P=P, Q=Q, R=R, solver=solver, status=status,
                        n_active=len(active), n_active_att=n_att, iterations=it,
                        pool_max_eig=float(worst.max()),
                        active_quats=pool[sorted({a for a, _ in active})])

        in_active = set(active)
        ranked    = viol[np.argsort(worst[viol])[::-1]]
        new       = [(int(idx[i]), int(arg[i])) for i in ranked
                     if (int(idx[i]), int(arg[i])) not in in_active][:add_per_iter]
        if not new:
            print('    violations only at already-active points → solver '
                  'accuracy, not grid density. Increase eps or use MOSEK/CLARABEL.')
            return None
        active += new

    print(f'    no certificate after {max_iter} iterations')
    return None


def spot_check(jac_A_fun, B, C, P, Q, R, kappa, r_max, omega_max, r_verts,
               n=20000, seed=7, chunk=5000, interior=False):
    """
    Off-pool random samples: attitude uniform on the sphere ‖q‖ = r_max
    (interior=True: radius uniform in [0, r_max]), ω and every rotor speed Ωᵢ
    uniform in the INTERIOR of their boxes, T = k_f ΣΩ² (the physical value).
    - interior ω, Ω are implied by bi-affinity → sanity check of that argument
    - T = k_f ΣΩ² lies inside [T_lo, T_hi] → checks the T lift
    - off-pool attitudes probe the gap between the pool's hull and the ball
    - interior attitudes test the lifting argument for r = R(q)e₃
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
        Wv = rng.uniform(r_verts[:, :NU].min(), r_verts[:, :NU].max(), (k, NU))
        rv = np.column_stack([Wv, K_F * np.sum(Wv**2, axis=1)])
        A  = eval_A_batch(jac_A_fun, qs, om, rv)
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
    omega_max = OMEGA_MAX               # [rad/s] per axis — MHE box, MPC keeps 0.85·ω_max
    rotor_range = (OMEGA_ROTOR_MIN, OMEGA_ROTOR_MAX)   # [rad/s] Ω box (= F_MIN … F_MAX)
    T_range   = (NU * F_MIN, NU * F_MAX)  # [N]   T = k_f ΣΩ² over that box
    r_verts   = rotor_vertices(*rotor_range)   # 32 points: 16 Ω corners × 2 T
    r_max     = 1.02                    # [-]     quaternion ball radius (norm drift margin)

    # ── Step 1: Jacobians and structural checks ──
    print('═' * 72)
    print('  Stage 4b — i-iIOSS Detectability Certificate for Continuous-time Systems')
    print('  Schiller & Müller (2024), Theorem 2 / LMI (31)')
    print('  model:  ż = [f(x, Ω, d); (ν − Ω)/τ_m; 0] + w   '
          '(create_rotor_mhe_model, z = [x; Ω; d],')
    print('                                                  the plant\x27s exact speed loop)')
    print('          y = [p; q; ω]                          (measurement_expr, Ω unmeasured)')
    print('═' * 72)

    print('\n[1] Linearizing the MHE model ...')
    jac_A_fun, B, C = build_jacobians()
    nx, nw = B.shape
    ny     = C.shape[0]
    print(f'    A: {nx}×{nx}, bi-affine in (q, ω, r = R(q)e₃) and (Ω, T = k_f ΣΩ²), '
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
    print(f'    Ω      : Ωᵢ ∈ [{rotor_range[0]:.1f}, {rotor_range[1]:.1f}] rad/s (16 corners), '
          f'lifted T ∈ [{T_range[0]:.2f}, {T_range[1]:.2f}] N (2 ends) → {N_R_VERT} rotor points')
    print(f'    p, v, d, u, w: unbounded   (A independent)')
    print(f'    decay:  λ = {lam} per s   ⇒   κ = −ln λ = {kappa:.4f} 1/s')
    print(f'            T_min = ln4/κ = {T_hor_min:.3f} s   (MHE horizon must exceed it)')

    # ── Step 3: Cutting-plane certification ──
    print('\n[3] Solving LMI (31) — cutting plane over the attitude pool ...')
    cert = certify(jac_A_fun, B, C, kappa, pool, omega_max, r_verts,
                   q_floor, r_floor)

    print('\n' + '═' * 72)
    if cert is None:
        print('  ✗ NO CERTIFICATE — raise λ toward 1 (lower κ, longer T_min), '
              'tighten the envelope, or try another solver.')
        print('═' * 72)
        return

    P_val, Q_val, R_val = cert['P'], cert['Q'], cert['R']

    # ── Step 4: Off-pool spot checks ──
    print('\n[4] Off-pool spot checks (random attitudes, interior ω and Ω, T = k_f ΣΩ²) ...')
    spot_sph = spot_check(jac_A_fun, B, C, P_val, Q_val, R_val, kappa,
                          r_max, omega_max, r_verts)
    spot_int = spot_check(jac_A_fun, B, C, P_val, Q_val, R_val, kappa,
                          r_max, omega_max, r_verts, interior=True, seed=8)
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
          f'{cert["iterations"]} iterations, {cert["n_active"]} active points '
          f'({cert["n_active_att"]} attitudes)')
    print(f'    max λ(S), Schur complement of LMI (31): pool {cert["pool_max_eig"]:+.3e},  spot {spot_max:+.3e}')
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
    print(f'      bounds    |ω| ≤ {omega_max} rad/s, Ω_MIN ≤ Ω̂ᵢ ≤ Ω_MAX on the estimated trajectory')

    save_mhe_params(
        MHE_PARAMS_PATH,
        P=P_val, Q=Q_val, R=R_val,
        kappa=kappa, lam=lam, T_hor_min=T_hor_min,
        omega_max=omega_max, rotor_range=np.asarray(rotor_range),
        T_range=np.asarray(T_range), r_max=r_max,
        pool_max_eig=cert['pool_max_eig'], spot_max_eig=spot_max,
        active_quats=cert['active_quats'],
    )
    print(f'\n    Saved to {MHE_PARAMS_PATH}')
    print('═' * 72)


if __name__ == '__main__':
    check_detectability()
