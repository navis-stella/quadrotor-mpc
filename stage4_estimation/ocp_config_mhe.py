"""
ocp_config_mhe.py — Stage 4b Lyapunov MHE: OCP + δ-IOSS Certificate I/O
=======================================================================
acados OCP of the Moving Horizon Estimator for the augmented state. The
physics are those of the Stage 4a EKF (the plant's exact speed loop), but in
rotor-speed coordinates z = [x; Ω; d] like the MPC (core/rotor_mpc): the lag
is linear there, and the certificate can bound the rest. The runtime wrapper
(buffers, growing horizon, warm start, f ↔ Ω at the interface) is
state_est_mhe.py.

Conventions (motor-dynamics model)
──────────────────────────────────
Estimated state (NZM = 23):         z = [ p(3), v(3), q(4), ω(3), Ω(4), d(6) ]
Process noise (NZM = 23):           w — additive on every derivative of z,
                                    the decision variable (acados model.u)
Known input (NU = 4):               ν = Ω_cmd = √(f_cmd / k_f)  rotor-speed commands
                                    → acados PARAMETER (model.p), because
                                      model.u is taken by w
Measurement (NY = 10):              y = [ p(3), q(4), ω(3) ]   (Ω not measured)
Model:                              quadrotor_model.create_rotor_mhe_model()


Design order (Theorem 1/2 of Schiller & Müller, 2024) — one decay symbol, λ
    λ (per second) → κ = −ln λ → LMI → P, Q, R, T_min = ln4/κ   detectability_check.py
    → N = ⌈c·T_min/Ts⌉, c = HORIZON_FACTOR = 1.5                load_mhe_params
    The MHE horizon N·Ts is independent of the MPC horizon — it sets the
    length of the CT estimation window.

Cost — the CT cost (9) of Schiller & Müller (2024) on the acados grid
    2‖χ̄ − ẑ(t−T)‖²_P · λ^T  +  ∫_{t−T}^{t} λ^{t−τ} (2‖w‖²_Q + ‖Δy‖²_R) dτ
    λ per SECOND, (P, Q, R) from the δ-IOSS certificate.

    Every node i carries its AGE  τ_i = t − t_i  [s] as a parameter (set by
    state_est_mhe from the grid), and the paper's discount λ^{t−τ} is
    evaluated at the node's own time:
    stage i = 0..N-1, one expression for all stages — the INTEGRAND:
          a_i · 2·λ^{τ_i} · ‖e_z‖²_P / Ts                          (arrival)
        +       2·λ^{τ_i} · ‖w_i‖²_Q
        + m_i ·   λ^{τ_i} · ‖e_y,i‖²_R
    acados multiplies every stage cost by its time step (default
    cost_scaling = time_steps, terminal 1), which turns the integrand into
    the Riemann sum Σ Ts·λ^{τ_i}(…) of the integral. The arrival term is a
    point cost, not an integral — the / Ts cancels acados' scaling so it
    carries exactly 2·λ^T·P. (Uniform grid; the terminal node has no cost.)
    Node-time rule: y_i is sampled at t_i, so its discount λ^{τ_i} is exact;
    for w (constant on [t_i, t_{i+1})) it is the left end of the interval.
    a_i, m_i ∈ {0, 1} are per-node flags set by the outer loop:
        full horizon (t ≥ T):  a = [1, 0, …, 0],  m = 1 everywhere
        growing horizon (t = k·Ts < T, paper: T_i = min(t_i, T)):
            the window [0, t] occupies nodes N-k..N; the prior z̄₀ sits at
            node N-k (a = 1 there, discount λ^{τ} = λ^t). Nodes 0..N-k-1 are
            padding: no data, no arrival, z₀ free, w penalized — so the
            optimum is w = 0 there and they do not bias the estimate.

State constraint (8c): the estimated trajectory must stay in the set X on
which the certificate holds → hard box |ω| ≤ ω_max on every node, and
Ω_MIN ≤ Ω̂ᵢ ≤ Ω_MAX (= F_MIN ≤ f̂ᵢ ≤ F_MAX). Only sensible when the TRUE
state stays inside too — the MPC keeps |ω| ≤ 0.85·ω_max
(ocp_config_offsetfree.add_soft_omega_box), the rotors stay in
[Ω_MIN, Ω_MAX] physically.
(‖q‖ ≤ r_max is covered in practice by the soft ‖q‖² = 1 constraint.)

Integrator: ERK4 with 2 steps per interval on the motor model (τ_m < Ts),
as the MPC and the EKF.

Quaternion trick
────────────────
For unit q and q_ref,  q_err = q ⊗ q_ref⁻¹  points to ±[1,0,0,0] when the
two rotations are aligned (double cover of SO(3)). We use
    e_q = |q_err| − [1, 0, 0, 0]
so the cost term vanishes for both signs and stays smooth.
"""

import os
import numpy as np
from casadi import SX, vertcat, mtimes, power, fabs, sumsqr
from acados_template import AcadosOcp, AcadosOcpSolver

from core.quadrotor_model import (
    create_rotor_mhe_model,
    measurement_expr,
    quat_error_casadi,
    OMEGA_ROTOR_MIN, OMEGA_ROTOR_MAX, NX, NXM, NU, NY, NZM,
)
from core.codegen import build_path

N_RK4 = 2                        # RK4 steps per Ts (τ_m < Ts), as the MPC and the EKF


# =============================================================================
#  δ-IOSS certificate  (written by detectability_check.py, read by the MHE)
# =============================================================================
#  The MHE weights come from an LMI that is slow, needs an SDP solver and must
#  pass a-posteriori verification — so it is solved once and stored. Writer
#  and reader both go through this pair so the keys are defined in one place.
#
#  Stored keys (all continuous-time — independent of the MHE sample time):
#    P            (nz, nz)  δ-IOSS Lyapunov weight        → MHE arrival cost
#    Q, R         (nz, nz), (NY, NY)  CT supply rates      → MHE stage cost
#                 nz = NZM = 23
#    lam          decay per SECOND, λ = e^{−κ}   (the design input)
#    kappa        decay rate [1/s],  κ = −ln λ
#    T_hor_min    minimum horizon (17):  T > ln4/κ
#    omega_max, rotor_range, r_max   certified envelope X (rotor-speed box)
#    pool_max_eig, spot_max_eig, active_quats                  (provenance)
#
#  The horizon and the grid quantities (N, T_hor, N_min, ρ) are derived for
#  the actual MHE sample time in load_mhe_params — changing Ts_mhe or the
#  horizon factor needs no new SDP solve.
#
#  Only certificates that PASSED verification are written.

MHE_PARAMS_PATH = 'data/mhe_params.npz'   # written by detectability_check.py
HORIZON_FACTOR  = 1.5                     # T_hor ≥ c·T_min   (c > 1 required by (17))


def save_mhe_params(path: str = MHE_PARAMS_PATH, **fields):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    np.savez(path, **fields)


def load_mhe_params(path:           str   = MHE_PARAMS_PATH,
                    Ts:             float = 0.05,
                    horizon_factor: float = HORIZON_FACTOR) -> dict:
    """
    Load a verified δ-IOSS certificate, choose the horizon and discretize
    it for the MHE grid.

    Ts is the MHE sample time. Added keys:
        Ts              MHE sample time [s]
        N               horizon in stages, N = ⌈c·T_min/Ts⌉ (c = horizon_factor)
        T_hor           horizon time N·Ts [s]  (> T_min, independent of the MPC)
        N_min           smallest N with N·Ts > ln4/κ   (17), i.e. 4·λ^T < 1
        rho             guaranteed convergence rate per second (18),
                        ρ = 4^{1/T}·λ ≈ λ^{1−1/c}
    Q and R stay CT; acados' stage-cost scaling supplies the Ts weighting.
    """
    assert horizon_factor > 1.0, 'horizon_factor must exceed 1 — (17) is strict'

    if not os.path.exists(path):
        raise FileNotFoundError(
            f'{path} not found — run detectability_check.py first '
            f'(it only writes the file once verification passes).')

    with np.load(path) as f:
        cert = {k: f[k] for k in f.files}
    for k in ('lam', 'kappa', 'T_hor_min',
              'omega_max', 'r_max', 'pool_max_eig', 'spot_max_eig'):
        cert[k] = float(cert[k])

    # Guards against a stale file from a different model
    assert 'rotor_range' in cert, \
        f'{path} is a thrust-coordinate certificate — rerun detectability_check.py'
    assert cert['P'].shape == (NZM, NZM), \
        f"P shape {cert['P'].shape} — not a motor-model certificate (stale file?)"
    assert cert['Q'].shape == (NZM, NZM), f"Q shape {cert['Q'].shape}"
    assert cert['R'].shape == (NY, NY), f"R shape {cert['R'].shape}"
    assert np.isclose(cert['lam'], np.exp(-cert['kappa'])), 'λ ≠ e^{−κ}'

    # ── Horizon: N = ⌈c·T_min/Ts⌉  (the 1e-9 guards against 19.000000001) ──
    N = int(np.ceil(horizon_factor * cert['T_hor_min'] / Ts - 1e-9))

    # ── Grid quantities ──
    cert['Ts']    = float(Ts)
    cert['N']     = N
    cert['T_hor'] = N * Ts
    # strict (17): N·Ts > T_min, i.e. N_min = ⌊ln4/(κ·Ts)⌋ + 1 (the 1e-9 keeps an
    # exact multiple, e.g. T_min = 2 s at Ts = 0.05 s, from rounding down to 39)
    cert['N_min'] = int(np.floor(cert['T_hor_min'] / Ts + 1e-9)) + 1
    cert['rho']   = 4.0 ** (1.0 / cert['T_hor']) * cert['lam']

    assert N >= cert['N_min'], \
        f"N = {N} < N_min = {cert['N_min']} — horizon bound (17) violated"
    return cert


# =============================================================================
#  Per-node parameter layout
# =============================================================================
#    p = [ t_age(1), a_arr(1), m_meas(1), z_prior(nz), y_meas(NY), u(NU) ]
#      = 3 + 23 + 10 + 4 = 40
#    u = ν, the rotor-speed command — the known input.
#  export_drone_mhe_solver builds the symbols in this order, pack_mhe_param
#  fills them — keep the two next to each other.
def n_param(nz: int) -> int:
    return 3 + nz + NY + NU


def pack_mhe_param(t_age:   float,
                   a_arr:   float,
                   m_meas:  float,
                   z_prior: np.ndarray,
                   y_meas:  np.ndarray,
                   u_rotor: np.ndarray) -> np.ndarray:  # u_rotor = ν (4)
    """Numeric per-node parameter vector (N_PARAM,) for mhe_solver.set(i, 'p', …)."""
    return np.concatenate([[float(t_age), float(a_arr), float(m_meas)],
                           z_prior, y_meas, u_rotor])


# =============================================================================
#  MHE solver
# =============================================================================
def export_drone_mhe_solver(ts:        float,
                            lam:       float,
                            N:         int,
                            P:         np.ndarray,
                            R:         np.ndarray,
                            Q:         np.ndarray,
                            omega_max: float = None,
                            hessian_approx: str = 'GAUSS_NEWTON',
                            regularize:     str = 'NO_REGULARIZE') -> AcadosOcpSolver:
    """
    Build the acados MHE OCP for the 3D quadrotor (augmented state).

    Parameters
    ----------
    ts        : MHE sampling time [s]
    lam       : decay per second λ ∈ (0, 1) — discount λ^{τ} with τ the node age [s]
    N         : horizon length (shooting intervals), N·ts = T_hor
    P         : (nz, nz) arrival-cost weight            (certificate, as is)
    R         : (NY, NY) CT measurement supply rate     (as is — acados scales by ts)
    Q         : (nz, nz) CT process-noise supply rate   (as is — acados scales by ts)
    omega_max : certified |ωᵢ| bound → hard box on every node, None = no box
                plus Ω_MIN ≤ Ω̂ᵢ ≤ Ω_MAX, the certified rotor-speed box
    hessian_approx: 'GAUSS_NEWTON' (default). acados always evaluates the EXACT Hessian of an EXTERNAL cost;
                GAUSS_NEWTON only drops the second-order terms of the dynamics.
                On the motor model those contain R(q)·k_f Ω² (rotor
                thrust pushing along the body axis) and make the exact
                Lagrangian Hessian indefinite: with EXACT, HPIPM stopped with
                ACADOS_MINSTEP in 16 of 200 solves of the Stage 4b run, the
                estimate went stale and the loop diverged.
    regularize: acados regularize_method (e.g. 'MIRROR' — also cures the failures
                with EXACT, at about twice the solve time of GAUSS_NEWTON)

    All arguments normally come straight from load_mhe_params(Ts=ts).
    The weighting matrices are baked into the generated C code as
    constants. Promote them to acados parameters if online tuning is needed.
    """
    # ── dynamic + observation model (from quadrotor_model) ───────────
    #    z(nz), u = w(nz), p = known input ν (4)
    nz    = NZM
    model = create_rotor_mhe_model()

    ocp        = AcadosOcp()
    ocp.model  = model
    ocp.dims.N = N

    z       = model.x
    w       = model.u
    u_rotor = model.p                      # rotor-speed commands ν (augmented below)

    y_pred = measurement_expr(z)           # 10-vector expression, y = [p; q; ω]

    # ── per-stage side parameters for the cost ──────────────────────────
    t_age   = SX.sym('t_age',   1)         # node age τ_i = t − t_i [s] → discount λ^{τ_i}
    a_arr   = SX.sym('a_arr',   1)         # 1 → this node carries the arrival cost
    m_meas  = SX.sym('m_meas',  1)         # 1 → this node carries a measurement
    z_prior = SX.sym('z_prior', nz)        # arrival-cost reference
    y_meas  = SX.sym('y_meas',  NY)        # per-stage measurement

    # ── state-error with the quaternion trick ───────────────────────────
    #    p, v, ω, Ω, d   : direct subtraction
    #    q               : |q ⊗ q_prior⁻¹| − [1,0,0,0]
    err_q = fabs(quat_error_casadi(z[6:10], z_prior[6:10])) - vertcat(1, 0, 0, 0)
    state_error = vertcat(z[0:6]  - z_prior[0:6],              # p, v
                          err_q,                                # q
                          z[10:] - z_prior[10:])                # ω, Ω, d   → nz

    # ── measurement-error with the quaternion trick ─────────────────────
    err_yq = fabs(quat_error_casadi(y_pred[3:7], y_meas[3:7])) - vertcat(1, 0, 0, 0)
    meas_error = vertcat(y_pred[0:3]  - y_meas[0:3],           # p
                         err_yq,                                # q
                         y_pred[7:10] - y_meas[7:10])           # ω      → 10

    # ── cost terms (integrand — acados multiplies each stage by ts) ─────
    #    discount λ^{t−τ} at the node's own time; the arrival is a point
    #    cost, so / ts cancels acados' stage scaling → 2·λ^T·P exactly
    discount           = power(lam, t_age)
    arrival_cost       = a_arr  * 2 * discount / ts * mtimes(state_error.T,
                                                            mtimes(P, state_error))
    process_noise_cost =          2 * discount      * mtimes(w.T, mtimes(Q, w))
    measurement_cost   = m_meas *     discount      * mtimes(meas_error.T,
                                                            mtimes(R, meas_error))

    # ── augment model.p — order must match pack_mhe_param ───────────────
    ocp.model.p = vertcat(t_age, a_arr, m_meas, z_prior, y_meas, u_rotor)
    assert ocp.model.p.rows() == n_param(nz)
    ocp.parameter_values = np.zeros(n_param(nz))

    # ── external cost registration (same expression on every stage) ─────
    stage_cost = arrival_cost + process_noise_cost + measurement_cost

    ocp.cost.cost_type_0           = 'EXTERNAL'
    ocp.model.cost_expr_ext_cost_0 = stage_cost
    ocp.cost.cost_type             = 'EXTERNAL'
    ocp.model.cost_expr_ext_cost   = stage_cost

    # ── soft ‖q‖² = 1 constraint at every shooting node ─────────────────
    #    node 0, nodes 1..N-1 and node N (its state is handed to the MPC)
    q_norm_sq = sumsqr(z[6:10])
    one, soft = np.array([1.0]), np.array([1e4])
    zero, idx = np.array([0.0]), np.array([0], dtype=int)

    ocp.model.con_h_expr_0  = q_norm_sq
    ocp.constraints.lh_0    = one;  ocp.constraints.uh_0 = one
    ocp.constraints.idxsh_0 = idx
    ocp.cost.Zl_0 = soft;  ocp.cost.Zu_0 = soft;  ocp.cost.zl_0 = zero;  ocp.cost.zu_0 = zero

    ocp.model.con_h_expr    = q_norm_sq
    ocp.constraints.lh      = one;  ocp.constraints.uh   = one
    ocp.constraints.idxsh   = idx
    ocp.cost.Zl   = soft;  ocp.cost.Zu   = soft;  ocp.cost.zl   = zero;  ocp.cost.zu   = zero

    ocp.model.con_h_expr_e  = q_norm_sq
    ocp.constraints.lh_e    = one;  ocp.constraints.uh_e = one
    ocp.constraints.idxsh_e = idx
    ocp.cost.Zl_e = soft;  ocp.cost.Zu_e = soft;  ocp.cost.zl_e = zero;  ocp.cost.zu_e = zero

    # ── (8c): estimated trajectory inside the certified set ─────────────
    #    |ωᵢ| ≤ ω_max and Ω_MIN ≤ Ω̂ᵢ ≤ Ω_MAX (the certified rotor-speed box).
    #    Always feasible — w_ω, w_Ω can bend any trajectory back into the box.
    if omega_max is not None:
        idx_box = np.arange(10, 13)
        lb_box  = np.full(3, -omega_max)
        ub_box  = np.full(3, +omega_max)
        idx_box = np.concatenate([idx_box, np.arange(NX, NXM)])
        lb_box  = np.concatenate([lb_box, np.full(NU, OMEGA_ROTOR_MIN)])
        ub_box  = np.concatenate([ub_box, np.full(NU, OMEGA_ROTOR_MAX)])

        ocp.constraints.idxbx_0 = idx_box                     # no x0 — node 0 is free
        ocp.constraints.lbx_0   = lb_box
        ocp.constraints.ubx_0   = ub_box
        ocp.constraints.idxbx   = idx_box
        ocp.constraints.lbx     = lb_box
        ocp.constraints.ubx     = ub_box
        ocp.constraints.idxbx_e = idx_box
        ocp.constraints.lbx_e   = lb_box
        ocp.constraints.ubx_e   = ub_box

    # ── solver options ──────────────────────────────────────────────────
    ocp.solver_options.qp_solver           = 'PARTIAL_CONDENSING_HPIPM'
    ocp.solver_options.hessian_approx      = hessian_approx
    ocp.solver_options.regularize_method   = regularize
    ocp.solver_options.integrator_type     = 'ERK'
    ocp.solver_options.sim_method_num_stages = 4
    ocp.solver_options.sim_method_num_steps  = N_RK4      # τ_m < Ts
    ocp.solver_options.N_horizon           = N
    ocp.solver_options.tf                  = N * ts
    ocp.solver_options.nlp_solver_type     = 'SQP_RTI'
    ocp.solver_options.nlp_solver_max_iter = 200
    ocp.solver_options.tol                 = 1e-10
    ocp.solver_options.qp_tol              = 1e-10

    ocp.code_export_directory = build_path('c_generated_code')
    return AcadosOcpSolver(ocp, json_file=build_path(f'{ocp.model.name}_ocp.json'))
