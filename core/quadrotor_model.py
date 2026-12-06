"""
quadrotor_model.py — All Stages Full 3D Quadrotor Model (Quaternion)
====================================================================
Single source of the physics for every stage. Contains:
  - Physical parameters, dimensions, motor mixer, operating envelope
  - Quaternion utilities                (numpy + CasADi)
  - Rigid-body dynamics ẋ = f(x, u, d)   (thrusts u as input — the core that
                                          every model below builds on; also the
                                          flatness reference of Stage 6)
  - Measurement model y = [p; q; ω]     (sensor, EKF, MHE, observability)
  - Rigid-body hover linearization      (block of the thrust-lag linearization,
                                          core/motor_check)
  - Tracking model x̃ = [x; Ω; p_a]       (Stage 5 tracking MPC on the motor
                                          model: artificial reference as
                                          constant extra state)
  - Motor dynamics                      (plant [x; Ω] with the rotor-speed
                                          loop, f = k_f Ω²; MPC model in the
                                          same speed coordinates, input Ω_cmd
                                          (core/rotor_mpc); thrust-coordinate
                                          form [x; f], ḟ = 2 k_f Ω Ω̇ for the
                                          estimators; check: core/motor_check;
                                          all with the rotor torque J_R
                                          (reaction + gyroscopic, J_ROTOR))
  - Augmented model z = [x; f; d]       (EKF: CasADi step + Jacobian,
                                          MHE: acados model with process noise)

Every stage runs on the motor dynamics. The 13-state models with the
thrusts as direct input are in the git tag `rigid-body`.

State (13):
    x = [px, py, pz, vx, vy, vz, qw, qx, qy, qz, p, q, r]

    Position:            px, py, pz        [m]      world frame
    Linear velocity:     vx, vy, vz        [m/s]    world frame
    Quaternion:          qw, qx, qy, qz    [-]      scalar-first, body-to-world
    Angular velocity:    p, q, r           [rad/s]  body frame (roll, pitch, yaw rate)

    Note on naming: 'q' as pitch rate (aerospace standard) is separate from
    'qw, qx, qy, qz' quaternion components. Context makes them unambiguous.

Input (4) of the rigid body:
    u = [f1, f2, f3, f4]   individual motor thrusts [N]
    (the motor models below take the thrust COMMANDS f_cmd instead and carry
     the thrusts f — MPC model — or rotor speeds Ω — plant — as 4 more states)

Motor layout (+ configuration, top view, z-up):

          M1 (front)
           |
    M4 ----+---- M2 (right)
    (left) |
          M3 (back)

    M1 at [ L,  0, 0]   front     spin CW  → reactive tau_z < 0
    M2 at [ 0, -L, 0]   right     spin CCW → reactive tau_z > 0
    M3 at [-L,  0, 0]   back      spin CW  → reactive tau_z < 0
    M4 at [ 0,  L, 0]   left      spin CCW → reactive tau_z > 0

Quaternion convention:
    q = [qw, qx, qy, qz]   scalar-first
    ||q|| = 1              unit norm constraint
    Hover reference: q = [1, 0, 0, 0] (identity rotation)
    q and -q represent the same rotation (double cover)

    Rotation matrix R(q) transforms body → world:
        v_world = R(q) @ v_body

Disturbance (Stage 3 onward):
    d = [d_fx, d_fy, d_fz, d_tx, d_ty, d_tz]

    d_fx, d_fy, d_fz   [N]     constant force disturbance (world frame)
                                 covers: wind, mass error (Δm·g in z)
    d_tx, d_ty, d_tz   [N·m]   constant torque disturbance (body frame)
                                 covers: CoG offset (parasitic torques)

    Where d lives in each component:
        MPC prediction  create_thrust_lag_disturbance_model()   p = d̂        (parameter)
        Plant           create_rotor_plant()                    p = d_true   (parameter)
        EKF             get_thrust_lag_augmented_step()         z = [x; f; d], ḋ = 0
        MHE             create_rotor_mhe_model()                z = [x; Ω; d], ż = f_aug + w

Measurement (Stage 4):
    y = [px, py, pz, qw, qx, qy, qz, p, q, r]   (NY = 10)
    → position, quaternion, angular velocity directly measured
    → velocity v and disturbance d inferred by the estimator
    h(z) is LINEAR ⇒ H = ∂h/∂z is a constant selection matrix (IDX_Y).
"""

import numpy as np
import casadi as ca
from acados_template import AcadosModel, AcadosSim, AcadosSimSolver

from core.codegen import build_path

# ─────────────────────────────────────────────────────────────────
# Physical Parameters
# ─────────────────────────────────────────────────────────────────
m     = 1.0       # [kg]     total mass
g     = 9.81      # [m/s²]   gravity
L     = 0.175     # [m]      arm length (center to motor)
Ixx   = 0.01      # [kg·m²]  moment of inertia about x (roll)
Iyy   = 0.01      # [kg·m²]  moment of inertia about y (pitch)
Izz   = 0.02      # [kg·m²]  moment of inertia about z (yaw)
c_tau = 0.0036    # [m]      thrust-to-reactive-torque coefficient

f_hover = m * g / 4.0    # [N] hover thrust per motor ≈ 2.45 N

# ─────────────────────────────────────────────────────────────────
# Dimensions
# ─────────────────────────────────────────────────────────────────
NX = 13        # 3 pos + 3 vel + 4 quat + 3 angular vel
NU = 4         # motor thrusts
ND = 6         # 3 force (world) + 3 torque (body)
NZ = NX + ND   # 19 — rigid body + disturbance [x; d] (measurement self-check)
NY = 10        # 3 pos + 4 quat + 3 angular vel  —  y = [p; q; ω]
NM = 4         # motor states (thrusts f in the MPC model, rotor speeds Ω in the plant)
NXM = NX + NM  # 17 — motor-dynamics state [x; f]  (plant: [x; Ω])

IDX_Y = np.array([0, 1, 2, 6, 7, 8, 9, 10, 11, 12])   # y = z[IDX_Y]

# ─────────────────────────────────────────────────────────────────
# Motor Mixer and Operating Envelope
# ─────────────────────────────────────────────────────────────────
#   [T_total]     [  1       1       1       1    ] [f1]
#   [tau_x  ]  =  [  0      -L       0       L    ] [f2]
#   [tau_y  ]     [ -L       0       L       0    ] [f3]
#   [tau_z  ]     [-c_tau   c_tau  -c_tau   c_tau ] [f4]
#
#   Used symbolically by the dynamics and inverted by ss_target.
MIXER = np.array([
    [ 1.0,    1.0,     1.0,    1.0   ],
    [ 0.0,   -L,       0.0,    L     ],
    [-L,      0.0,     L,      0.0   ],
    [-c_tau,  c_tau,  -c_tau,  c_tau ],
])

F_MAX     = 3.0 * f_hover   # [N]     motor thrust limit (MPC bound, ss_target clip)
OMEGA_MAX = 2.0             # [rad/s] certified body-rate envelope of the MHE
                            #         (detectability_check); the MPC keeps
                            #         |ωᵢ| ≤ 0.9·OMEGA_MAX so the plant stays in it

# ─────────────────────────────────────────────────────────────────
# Rotor / Motor Parameters  (motor-dynamics models, see the end of the file)
# ─────────────────────────────────────────────────────────────────
#   Chain on a real drone:  f_cmd → ω_cmd = √(f_cmd / k_f) → ESC speed loop → Ω → f = k_f Ω²
#   The speed loop is modeled as a first-order lag Ω̇ = (ω_cmd − Ω) / τ_m.
#   Ω (capital) = rotor speed, to keep it apart from the body rates ω = [p, q, r].
TAU_MOTOR         = 0.03                         # [s]       closed speed-loop time constant
OMEGA_ROTOR_MAX   = 1300.0                       # [rad/s]   full throttle (≈ 12 400 rpm)
OMEGA_ROTOR_MIN   = 0.1 * OMEGA_ROTOR_MAX        # [rad/s]   idle — ESCs never stop the props in flight
K_F               = F_MAX / OMEGA_ROTOR_MAX**2   # [N·s²]    thrust coefficient: k_f Ω_max² = F_MAX
K_Q               = c_tau * K_F                  # [N·m·s²]  drag-torque coefficient: k_q Ω² = c_tau·f
F_MIN             = K_F * OMEGA_ROTOR_MIN**2     # [N]       idle thrust = F_MAX / 100 (input lower bound)
OMEGA_ROTOR_HOVER = np.sqrt(f_hover / K_F)       # [rad/s]   ≈ 751 rad/s (≈ 7 200 rpm)

# Rotor angular momentum. Each rotor (motor rotor + prop) spins about body z;
# its reactive drag torque on the body has the sign SPINᵢ (MIXER row 4), so the
# rotor spins the other way: angular momentum −J_R·SPINᵢ·Ωᵢ·e_z. With the
# rotors as part of the body (Euler's equation of the gyrostat, Ω̇ from the
# speed loop):
#     I ω̇ = τ − ω × (I ω) − ω × h_rot − ḣ_rot,   h_rot = −J_R Σ SPINᵢ Ωᵢ e_z
# ⇒   τ_rot = J_R [ (Σ sᵢΩᵢ)·q,  −(Σ sᵢΩᵢ)·p,  Σ sᵢΩ̇ᵢ ]
# The z row is the reaction of the motors accelerating the rotors — at a
# full-range step (Ω̇ ~ 4·10⁴ rad/s²) ~10× the drag torque c_tau·f. The x, y
# rows are the gyroscopic torque of an unbalanced rotor set (0 at hover).
J_ROTOR = 9.146e-6                     # [kg·m²]  rotor + prop spin inertia, as J_R in
                                       #          simscape_plant/quad_params.m (from τ_m)
SPIN    = MIXER[3] / c_tau             # [-1, 1, -1, 1]
F_SQRT_FLOOR = 0.25 * F_MIN            # [N]  f floor inside √(f/k_f) (estimated f may dip below F_MIN)


# ─────────────────────────────────────────────────────────────────
# Quaternion Utilities  (numpy)
# ─────────────────────────────────────────────────────────────────
def quat_to_euler(q: np.ndarray) -> np.ndarray:
    """
    Convert quaternion(s) to Euler angles (ZYX convention).

    Args:
        q: (4,) or (N, 4) array  [qw, qx, qy, qz]

    Returns:
        euler: (3,) or (N, 3) array  [roll, pitch, yaw] in radians
    """
    if q.ndim == 1:
        q = q.reshape(1, -1)
        squeeze = True
    else:
        squeeze = False

    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    # Roll (φ)
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx**2 + qy**2)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # Pitch (θ)
    sinp = 2.0 * (qw * qy - qz * qx)
    sinp = np.clip(sinp, -1.0, 1.0)
    pitch = np.arcsin(sinp)

    # Yaw (ψ)
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy**2 + qz**2)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    euler = np.column_stack([roll, pitch, yaw])
    return euler.squeeze() if squeeze else euler


def quat_normalize(x: np.ndarray) -> np.ndarray:
    """
    Normalize the quaternion slots x[6:10] of a state (13) or augmented
    state (19) in place and return x. Call after each integration step to
    prevent drift from ||q|| = 1.

    Also enforces qw > 0 convention to avoid the double-cover ambiguity
    (q and -q represent the same rotation — we pick the qw > 0 hemisphere).
    """
    q_norm = np.linalg.norm(x[6:10])
    if q_norm > 1e-12:
        x[6:10] /= q_norm
    if x[6] < 0:
        x[6:10] *= -1
    return x


# ─────────────────────────────────────────────────────────────────
# Quaternion Utilities  (CasADi — used by the MHE cost)
# ─────────────────────────────────────────────────────────────────
def quat_multiply_casadi(q1, q2):
    """
    Hamilton product  q1 ⊗ q2  for scalar-first quaternions (CasADi SX/MX).
    Convention: q = [qw, qx, qy, qz].
    """
    w = q1[0]*q2[0] - q1[1]*q2[1] - q1[2]*q2[2] - q1[3]*q2[3]
    x = q1[0]*q2[1] + q1[1]*q2[0] + q1[2]*q2[3] - q1[3]*q2[2]
    y = q1[0]*q2[2] - q1[1]*q2[3] + q1[2]*q2[0] + q1[3]*q2[1]
    z = q1[0]*q2[3] + q1[1]*q2[2] - q1[2]*q2[1] + q1[3]*q2[0]
    return ca.vertcat(w, x, y, z)


def quat_error_casadi(q_hat, q_ref):
    """
    Error quaternion  q_err = q_hat ⊗ q_ref⁻¹  (CasADi symbolic).

    For unit inputs, q_err → ±[1, 0, 0, 0] when q_hat and q_ref represent
    the same rotation (double cover of SO(3)). The MHE cost combines this
    with  fabs(q_err) − [1, 0, 0, 0]  so the term vanishes for both signs
    and stays smooth.
    """
    q_ref_inv = ca.vertcat(q_ref[0], -q_ref[1], -q_ref[2], -q_ref[3])
    return quat_multiply_casadi(q_hat, q_ref_inv)


# ─────────────────────────────────────────────────────────────────
# Core Symbolic Dynamics  (shared by every model variant)
# ─────────────────────────────────────────────────────────────────
def _build_core_symbols():
    """
    Shared CasADi symbols: state x (13), input u (4) and the thrust /
    torque wrench [T_total, tau_x, tau_y, tau_z] = MIXER @ u.
    """
    x = ca.SX.sym('x', NX)
    u = ca.SX.sym('u', NU)
    wrench = ca.mtimes(ca.DM(MIXER), u)
    return {'x': x, 'u': u, 'T_total': wrench[0], 'tau': wrench[1:4]}


def _build_f_expl(s, d=None):
    """
    Explicit ODE  ẋ = f(x, u, d)  from the core symbols.

    d = None gives the nominal drift (d = 0); otherwise d is a 6-vector
    (symbolic parameter or state) injected as:

        d_fx, d_fy, d_fz  →  translational dynamics (world frame)
            v̇ += d_f / m
        d_tx, d_ty, d_tz  →  rotational dynamics (body frame)
            ω̇ += I⁻¹ d_τ

    s['tau_rot'] (optional, 3) is the rotor torque of rotor_torque(), added
    to tau — present in the motor models, absent on the rigid body.
    """
    x, T_total, tau = s['x'], s['T_total'], s['tau']
    if 'tau_rot' in s:
        tau = tau + s['tau_rot']
    vx, vy, vz     = x[3], x[4], x[5]
    qw, qx, qy, qz = x[6], x[7], x[8], x[9]
    p,  q,  r      = x[10], x[11], x[12]
    if d is None:
        d = ca.SX.zeros(ND)

    # ── Subsystem 1: Translational dynamics (world frame) ──────
    #    Only the third column of R(q) is needed for thrust direction.
    dvx = T_total / m * 2 * (qx*qz + qw*qy)            + d[0] / m
    dvy = T_total / m * 2 * (qy*qz - qw*qx)            + d[1] / m
    dvz = T_total / m * (1 - 2*(qx**2 + qy**2)) - g    + d[2] / m

    # ── Subsystem 2: Quaternion kinematics ─────────────────────
    #    q_dot = 0.5 * q ⊗ [0, p, q, r]    (no disturbance here)
    dqw = 0.5 * (-qx*p - qy*q - qz*r)
    dqx = 0.5 * ( qw*p + qy*r - qz*q)
    dqy = 0.5 * ( qw*q - qx*r + qz*p)
    dqz = 0.5 * ( qw*r + qx*q - qy*p)

    # ── Subsystem 3: Rotational dynamics (Euler's equations) ───
    dp_dt = (Iyy - Izz) / Ixx * q * r + tau[0] / Ixx     + d[3] / Ixx
    dq_dt = (Izz - Ixx) / Iyy * p * r + tau[1] / Iyy     + d[4] / Iyy
    dr_dt = (Ixx - Iyy) / Izz * p * q + tau[2] / Izz     + d[5] / Izz

    return ca.vertcat(
        vx, vy, vz,                   # position kinematics
        dvx, dvy, dvz,                # translational dynamics
        dqw, dqx, dqy, dqz,           # quaternion kinematics
        dp_dt, dq_dt, dr_dt           # rotational dynamics
    )


# ═════════════════════════════════════════════════════════════════
# Measurement Model  (Stage 4)
# ═════════════════════════════════════════════════════════════════
def measurement_expr(z_sym):
    """
    y = h(z) = [p; q; ω] as a CasADi expression — the selection z[IDX_Y].

    Works for any state that starts with x (13): [x; d], [x; f; d] — only the
    first 13 entries are read; f and d are not measured. Used inside the MHE
    cost and the detectability LMI.
    """
    return ca.vertcat(*[z_sym[int(i)] for i in IDX_Y])


def get_measurement_function():
    """
    Measurement function for z = [x; d] (19) — the sensor self-check
    (core/sensor_simulator).

    Stage 4 assumption: position p, quaternion q, and angular velocity ω
    are directly measured (idealized outer pose source, mocap-equivalent).
    Linear velocity v and disturbances d are unmeasured — inferred through
    the model's kinematic and dynamic coupling.

    Returns:
        h_func:  CasADi Function  y = h(z),  z (19,) → y (10,)
        H_z:     (10, 19) constant Jacobian ∂h/∂z  (EKF gain, observability)
    """
    z = ca.SX.sym('z', NZ)
    h_func = ca.Function('h_meas', [z], [measurement_expr(z)], ['z'], ['y'])
    H_z = np.eye(NZ)[IDX_Y]
    return h_func, H_z


# ─────────────────────────────────────────────────────────────────
# Hover Point + Linearization
# ─────────────────────────────────────────────────────────────────
def hover_point():
    """(z_hover (19) = [x; d], u_hover (4)) — rest at the origin, level, d = 0."""
    z_hover = np.zeros(NZ)
    z_hover[6] = 1.0                    # qw = 1 (identity quaternion)
    return z_hover, np.full(NU, f_hover)


def get_hover_linearization():
    """
    Continuous-time linearization of the rigid-body dynamics (thrusts as
    input, d = 0) at hover — the body block of
    get_thrust_lag_hover_linearization (checked in core/motor_check).

    Key couplings at hover (quaternion version):
        qy → acceleration in x    (A[3,8]  =  2g)
        qx → acceleration in -y   (A[4,7]  = -2g)
    The factor 2 (vs g for Euler angles) comes from R(q): small-angle
    φ ≈ 2 qx, θ ≈ 2 qy.

    Returns:
        A_c:  (13×13) state Jacobian at hover
        B_c:  (13×4)  input Jacobian at hover
    """
    s = _build_core_symbols()
    f = _build_f_expl(s)
    jac = ca.Function('jac_hover', [s['x'], s['u']],
                      [ca.jacobian(f, s['x']), ca.jacobian(f, s['u'])])
    z_hover, u_hover = hover_point()
    A_c, B_c = jac(z_hover[:NX], u_hover)
    return A_c.full(), B_c.full()


# ═════════════════════════════════════════════════════════════════
# Tracking Model  (Stage 5 — artificial reference)
# ═════════════════════════════════════════════════════════════════
NA  = 3          # artificial reference y_a = p_a (hover position; yaw fixed at 0)
NXA = NX + NM + NA   # 20 — tracking-MPC state x̃ = [x (13); Ω (4); p_a (3)]  (thrust view: f)

# Terminal equality x_N = x_a(p_a) is imposed on these 16 entries of [x; f].
# qw is left out: the dynamics keep ‖q‖ = 1, so with qx = qy = qz = 0
# fixed, qw = 1 follows. Constraining all 4 quaternion entries would give
# 4 equality rows with only rank 3 → LICQ fails and HPIPM struggles.
# The thrust STATES are included: on the motor model x_N is a steady state
# only if the rotors also sit at the steady thrust (f_N = f_hover).
IDX_TERM_EQ = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])


def steady_state_map(p_a: np.ndarray):
    """
    Steady-state mapping g(y_a) of the tracking MPC (parametrizes the
    steady states by y_a, as in Limon et al., IEEE TAC 2018), nominal d = 0,
    on the motor model:

        y_a = p_a  ↦  x_a = [p_a, v = 0, q = [1,0,0,0], ω = 0, f = f_hover·1],
                      u_a = f_cmd = f_hover·1

    At rest the thrust state equals the command (ḟ = 0). Every hover point
    is a steady state; f_hover lies strictly inside [F_MIN, F_MAX], so
    (x_a, u_a) is a STRICTLY feasible steady state. g is affine in p_a →
    Lipschitz with L_g = 1.

    One definition for both uses: a NumPy p_a gives arrays (simulation,
    plots), a CasADi p_a gives expressions (the tracking-MPC cost), so the
    OCP and the simulation can never disagree on g.

    Returns:
        x_a (17,), u_a (4,)    — ndarray, or ca.SX/MX/DM for a CasADi p_a
    """
    if isinstance(p_a, (ca.SX, ca.MX)):
        x_a = ca.vertcat(p_a, ca.DM.zeros(3), ca.DM([1, 0, 0, 0]), ca.DM.zeros(3),
                         ca.DM(np.full(NM, f_hover)))
        return x_a, ca.DM(np.full(NU, f_hover))
    x_a = np.zeros(NXM)
    x_a[0:3]    = p_a
    x_a[6]      = 1.0
    x_a[NX:NXM] = f_hover
    return x_a, np.full(NU, f_hover)


def create_tracking_model() -> AcadosModel:
    """
    Motor-dynamics model augmented with the artificial reference as a state:

        x̃ = [x (13); Ω (4); p_a (3)],   [ẋ; Ω̇] = rotor-speed MPC model,   ṗ_a = 0

    input ν = Ω_cmd (4), rotor-speed coordinates as create_rotor_mpc_model
    (the OCP sees thrusts through core.rotor_mpc.thrust_view). acados has no
    'global' decision variable shared by all shooting nodes. Making p_a a
    state with zero dynamics gives exactly that: its value at node 0 is free
    (only [x; Ω] is fixed by the initial condition) and the dynamics copy it
    unchanged to every node — one decision variable p_a.

    The reference r is NOT part of the model; the OCP adds it as parameter
    (it only enters the offset cost V_o, never a constraint).
    """
    x   = ca.SX.sym('x', NXM)
    u   = ca.SX.sym('omega_cmd', NU)
    p_a = ca.SX.sym('p_a', NA)

    model             = AcadosModel()
    model.name        = 'quadrotor_tracking'
    model.x           = ca.vertcat(x, p_a)
    model.u           = u
    model.xdot        = ca.SX.sym('xdot', NXA)
    model.f_expl_expr = ca.vertcat(_speed_loop_f_expl(x, u), ca.SX.zeros(NA))

    return model


# ═════════════════════════════════════════════════════════════════
# Motor Dynamics  (thrust command as input, rotor lag as states)
# ═════════════════════════════════════════════════════════════════
# The rigid-body dynamics above take the thrusts f as the input: the rotors
# would follow a command instantly. On a real drone the controller sends a thrust command
# f_cmd, the ESC tracks the matching rotor speed, and the thrust follows
# with the speed-loop lag. Two views of that lag:
#
#   Plant  (create_rotor_plant)   rotor speeds Ω as states — the physics:
#       ω_cmd = √(clip(f_cmd, F_MIN, F_MAX) / k_f)      inverse thrust map
#       Ω̇     = (ω_cmd − Ω) / τ_m                       closed speed loop
#       f     = k_f Ω²                                  thrust on the body
#
#   MPC model  (create_thrust_lag_model)   thrusts f as states — what the MPC sees,
#   the same speed loop written in f (Ω = √(f/k_f), Ω̇ as in the plant):
#       ḟ = 2 k_f Ω Ω̇ = (f_cmd − f) · 2Ω / (ω_cmd + Ω)
#
#   Both carry the rotor torque τ_rot (rotor_torque, see J_ROTOR): the plant
#   with its own Ω, Ω̇; the thrust-coordinate model (and the EKF) with
#   Ω = √(f/k_f) and the plant's Ω̇ = (√(f_cmd/k_f) − Ω)/τ_m.
#
# The factor 2Ω / (ω_cmd + Ω) is 1 for small steps; large steps make the
# rotors slower when spinning up (ω_cmd > Ω: factor < 1) and faster when
# spinning down (factor > 1) (core/motor_check: t63 = 35 ms to full throttle,
# 18 ms to idle, 30 ms for small steps). The first-order lag (f_cmd − f)/τ_m
# misses −(√f_cmd − √f)²/τ_m: in hard thrust reversals a model with it under-
# predicts the torque and the body rate overshoots its bound (Stage 4, up to
# 2.6 rad/s for a 1.7 rad/s bound) — hence the exact speed loop everywhere.
# The OCPs and the MHE use it in rotor-speed coordinates (create_rotor_mpc_model,
# create_rotor_mhe_model): there the lag is linear and only f = k_f Ω² is
# nonlinear, which a Gauss-Newton step linearizes well; in f the lag has
# ∂ḟ/∂f_cmd ∝ 1/√f_cmd (core/rotor_mpc).
#
# Full state feedback measures Ω (ESC rpm telemetry) and hands the MPC
# f = k_f Ω²  (rotor_to_thrust_state).

def thrust_from_rotor(Omega):
    """f = k_f Ω²  (NumPy or CasADi)."""
    return K_F * Omega**2


def rotor_torque(x, Omega, Omega_dot):
    """
    Body torque of the spinning rotors (CasADi), see J_ROTOR:
        τ_rot = J_R [ (Σ sᵢΩᵢ)·q,  −(Σ sᵢΩᵢ)·p,  Σ sᵢΩ̇ᵢ ]
    x: body state (≥ 13, ω = x[10:13]), Omega / Omega_dot: rotor speeds and
    their rates (4).
    """
    spin  = ca.DM(SPIN)
    h_rot = J_ROTOR * ca.dot(spin, Omega)
    return ca.vertcat(h_rot * x[11], -h_rot * x[10], J_ROTOR * ca.dot(spin, Omega_dot))


def _rotor_speed_from_thrust(f):
    """Ω = √(f / k_f) with f floored at F_SQRT_FLOOR (CasADi)."""
    return ca.sqrt(ca.fmax(f, F_SQRT_FLOOR) / K_F)


def rotor_from_thrust(f):
    """Ω = √(f / k_f) for f ≥ 0  (NumPy)."""
    return np.sqrt(np.maximum(f, 0.0) / K_F)


def rotor_to_thrust_state(x_plant: np.ndarray) -> np.ndarray:
    """[x (13); Ω (4)]  →  [x (13); f (4)]  — rotor speeds to thrusts."""
    x_model = np.array(x_plant, dtype=float, copy=True)
    x_model[NX:NXM] = thrust_from_rotor(x_plant[NX:NXM])
    return x_model


def thrust_to_rotor_state(x_model: np.ndarray) -> np.ndarray:
    """[x (13); f (4)]  →  [x (13); Ω (4)]  — e.g. to start the plant at a model state."""
    x_plant = np.array(x_model, dtype=float, copy=True)
    x_plant[NX:NXM] = rotor_from_thrust(x_model[NX:NXM])
    return x_plant


def _build_thrust_lag_symbols():
    """
    Core symbols of the motor-dynamics MPC model: state [x (13); f (4)],
    input u = f_cmd (4). The wrench comes from the thrust STATES f, so
    _build_f_expl (which reads only x[0:13], T_total and tau) is reused as is.

    The plant's speed loop written in f and f_cmd (EKF, offline analyses):
        Ω = √(f / k_f),   Ω̇ = (√(f_cmd / k_f) − Ω) / τ_m,   ḟ = 2 k_f Ω Ω̇
    with the rotor torque rotor_torque(x, Ω, Ω̇) — the yaw row depends on the
    command directly. At hover ḟ agrees with the first-order lag
    (f_cmd − f)/τ_m to first order, so the hover linearization is that of the lag.
    """
    x  = ca.SX.sym('x', NXM)
    u  = ca.SX.sym('f_cmd', NU)
    f  = x[NX:NXM]
    wrench = ca.mtimes(ca.DM(MIXER), f)
    Omega     = _rotor_speed_from_thrust(f)
    Omega_dot = (_rotor_speed_from_thrust(u) - Omega) / TAU_MOTOR
    return {'x': x, 'u': u, 'T_total': wrench[0], 'tau': wrench[1:4],
            'tau_rot': rotor_torque(x, Omega, Omega_dot),
            'f_dot':   2.0 * K_F * Omega * Omega_dot}


def _build_thrust_lag_f_expl(s, d=None):
    """[ẋ; ḟ] = [f(x, f, d); ḟ(f, f_cmd)]  (ḟ: see _build_thrust_lag_symbols)."""
    return ca.vertcat(_build_f_expl(s, d), s['f_dot'])


def create_thrust_lag_model() -> AcadosModel:
    """
    Motor-dynamics MPC model, nominal (d = 0), no parameters:

        state  [x (13); f (4)] = 17,    input  f_cmd (4)

    Input bounds for the OCP: F_MIN ≤ f_cmd ≤ F_MAX (idle speed > 0, full
    throttle).
    """
    s = _build_thrust_lag_symbols()

    model             = AcadosModel()
    model.name        = 'quadrotor_thrust_lag'
    model.x           = s['x']
    model.u           = s['u']
    model.xdot        = ca.SX.sym('xdot', NXM)
    model.f_expl_expr = _build_thrust_lag_f_expl(s)

    return model


def create_thrust_lag_disturbance_model() -> AcadosModel:
    """
    Motor-dynamics MPC model with the disturbance d (6) as runtime parameter
    p. The disturbance acts on the body (forces, torques), not on the
    motors.
    """
    s = _build_thrust_lag_symbols()
    d = ca.SX.sym('d', ND)

    model             = AcadosModel()
    model.name        = 'quadrotor_thrust_lag_disturb'
    model.x           = s['x']
    model.u           = s['u']
    model.p           = d
    model.xdot        = ca.SX.sym('xdot', NXM)
    model.f_expl_expr = _build_thrust_lag_f_expl(s, d)

    return model


def thrust_lag_hover_point():
    """(x_hover (17), u_hover (4)) of the MPC model: level hover, f = f_cmd = f_hover."""
    x_hover = np.zeros(NXM)
    x_hover[6]      = 1.0
    x_hover[NX:NXM] = f_hover
    return x_hover, np.full(NU, f_hover)


def get_thrust_lag_hover_linearization():
    """
    Continuous-time linearization of the motor MPC model (d = 0) at hover.

    Structure:   A = [A_body + A_rot   B_body + B_rot ]     B = [ B_cmd  ]
                     [      0              −I/τ_m     ]         [ I/τ_m  ]
    (A_body, B_body = get_hover_linearization(): the old input matrix now
    couples the thrust STATES into the body. The rotor torque adds only to
    the ṙ row: −J_R sᵢ / (2 τ_m √(k_f f_hover) Izz) per thrust state (B_rot)
    and the same with + per command (B_cmd) — the motors' reaction torque
    reaches the yaw rate without the lag. The gyroscopic part vanishes at
    hover (Σ sᵢΩᵢ = 0), so A_rot = 0.)

    Returns:
        A_c (17×17), B_c (17×4)
    """
    s = _build_thrust_lag_symbols()
    f = _build_thrust_lag_f_expl(s)
    jac = ca.Function('jac_motor_hover', [s['x'], s['u']],
                      [ca.jacobian(f, s['x']), ca.jacobian(f, s['u'])])
    x_hover, u_hover = thrust_lag_hover_point()
    A_c, B_c = jac(x_hover, u_hover)
    return A_c.full(), B_c.full()


def _speed_loop_f_expl(x, omega_cmd, d=None):
    """[ẋ; Ω̇] on [x (13); Ω (4)] for the rotor speed command omega_cmd (4):
    Ω̇ = (ω_cmd − Ω)/τ_m, wrench from f = k_f Ω², rotor torque from Ω, Ω̇."""
    Omega     = x[NX:NXM]
    Omega_dot = (omega_cmd - Omega) / TAU_MOTOR              # speed loop
    wrench    = ca.mtimes(ca.DM(MIXER), thrust_from_rotor(Omega))
    s = {'x': x, 'T_total': wrench[0], 'tau': wrench[1:4],
         'tau_rot': rotor_torque(x, Omega, Omega_dot)}
    return ca.vertcat(_build_f_expl(s, d), Omega_dot)


def _build_rotor_plant_model() -> AcadosModel:
    """Plant ODE on [x (13); Ω (4)] with f_cmd as input and p = d (see section header)."""
    x     = ca.SX.sym('x', NXM)
    u     = ca.SX.sym('f_cmd', NU)
    d     = ca.SX.sym('d', ND)

    f_cmd_sat = ca.fmin(ca.fmax(u, F_MIN), F_MAX)           # ESC / motor envelope
    omega_cmd = ca.sqrt(f_cmd_sat / K_F)                     # inverse thrust map

    model             = AcadosModel()
    model.name        = 'quadrotor_rotor_plant'
    model.x           = x
    model.u           = u
    model.p           = d
    model.xdot        = ca.SX.sym('xdot', NXM)
    model.f_expl_expr = _speed_loop_f_expl(x, omega_cmd, d)
    return model


# ─────────────────────────────────────────────────────────────────
# MPC models in rotor-speed coordinates  (all OCPs, Stages 1–7)
# ─────────────────────────────────────────────────────────────────
# State [x (13); Ω (4)], input the speed command ν = Ω_cmd (4), bounds
# OMEGA_ROTOR_MIN ≤ ν ≤ OMEGA_ROTOR_MAX (= F_MIN ≤ k_f ν² ≤ F_MAX). This is the
# plant's speed loop itself, Ω̇ = (ν − Ω)/τ_m — linear in (Ω, ν); f = k_f Ω²
# enters only the wrench. The same physics in thrust coordinates,
# ḟ = 2√f (√f_cmd − √f)/τ_m, has ∂ḟ/∂f_cmd ∝ 1/√f_cmd: one Gauss-Newton
# linearization (SQP_RTI) is far off when a command jumps between idle and
# full thrust, and the closed loop overshoots its rate bound (Stage 4: up to
# 6.5 rad/s). In speed coordinates the linearization error is small.
# The OCPs keep their cost and references in thrust units through
# core.rotor_mpc.thrust_view (f = k_f Ω², f_cmd = k_f ν²); RotorMpcSolver
# converts at the solver interface.

def create_rotor_mpc_model(disturbance: bool = False) -> AcadosModel:
    """MPC model [x (13); Ω (4)], input ν = Ω_cmd (4); with disturbance=True
    p = d (6) as in create_thrust_lag_disturbance_model."""
    x = ca.SX.sym('x', NXM)
    u = ca.SX.sym('omega_cmd', NU)
    d = ca.SX.sym('d', ND) if disturbance else None

    model             = AcadosModel()
    model.name        = 'quadrotor_rotor_mpc_disturb' if disturbance else 'quadrotor_rotor_mpc'
    model.x           = x
    model.u           = u
    if disturbance:
        model.p       = d
    model.xdot        = ca.SX.sym('xdot', NXM)
    model.f_expl_expr = _speed_loop_f_expl(x, u, d)
    return model


def rotor_plant_model() -> AcadosModel:
    """The rotor-speed plant ODE as an acados model (x = [x; Ω], u = f_cmd, p = d),
    e.g. to build its RK4 step symbolically (Stage 8: disturbance set W)."""
    return _build_rotor_plant_model()


def create_rotor_plant(Ts: float) -> AcadosSimSolver:
    """
    AcadosSimSolver plant with motor dynamics: one call advances by Ts.

        plant.set('x', x_plant)          # [x (13); Ω (4)]  rotor speeds in rad/s
        plant.set('u', f_cmd)            # thrust command (saturated to [F_MIN, F_MAX] inside)
        plant.set('p', d_true)           # disturbance, zero by default
        plant.solve()
        x_plant = quat_normalize(plant.get('x'))

    The controller's input is a COMMAND, the thrust on the body lags behind
    it. 4 RK4 substeps per call resolve τ_m = 30 ms at Ts = 50 ms.
    """
    sim = AcadosSim()
    sim.model = _build_rotor_plant_model()
    sim.solver_options.T = Ts
    sim.solver_options.integrator_type = 'ERK'
    sim.solver_options.num_stages = 4
    sim.solver_options.num_steps  = 4
    sim.parameter_values = np.zeros(ND)
    sim.code_export_directory = build_path('c_generated_code')
    return AcadosSimSolver(sim, json_file=build_path(f'{sim.model.name}_sim.json'))


def rotor_plant_hover_state() -> np.ndarray:
    """Plant state [x (13); Ω (4)] at level hover: Ω = OMEGA_ROTOR_HOVER."""
    x = np.zeros(NXM)
    x[6]      = 1.0
    x[NX:NXM] = OMEGA_ROTOR_HOVER
    return x


# ─────────────────────────────────────────────────────────────────
# Augmented thrust-lag model z = [x; f; d]  (Stage 3–4 EKF)
# ─────────────────────────────────────────────────────────────────
#   ż = [f(x, f, d); ḟ(f, f_cmd); 0]   — the MPC model with d as states
#   (EKF: the exact speed loop written in f; the MHE uses create_rotor_mhe_model
#   in rotor-speed coordinates).
#   Measurement on the motor model (Stage 4): y = [p; q; ω] = z[IDX_Y], as on
#   the rigid body — the thrusts f are NOT measured and are estimated with v, d.
#   IDX_Y_TL / NYM describe the alternative with ESC rpm telemetry
#   (y = [p; q; ω; f]); only the observability check uses it, for comparison.
NZM      = NXM + ND                                       # 23
IDX_Y_TL = np.concatenate([IDX_Y, np.arange(NX, NXM)])    # [p; q; ω; f] = z[IDX_Y_TL]
NYM      = len(IDX_Y_TL)                                  # 14


def _build_thrust_lag_augmented():
    """(z, u, ż) of the augmented thrust-lag model, z = [x (13); f (4); d (6)]."""
    s = _build_thrust_lag_symbols()
    d = ca.SX.sym('d', ND)
    z = ca.vertcat(s['x'], d)
    z_dot = ca.vertcat(_build_thrust_lag_f_expl(s, d), ca.SX.zeros(ND))
    return z, s['u'], z_dot


def get_thrust_lag_augmented_dynamics():
    """
    Continuous augmented thrust-lag dynamics as CasADi functions
    (observability check):

        f_aug(z, u) = ż  (23,),     F_func(z, u) = ∂ż/∂z  (23×23)
    """
    z, u, z_dot = _build_thrust_lag_augmented()
    f_aug  = ca.Function('f_aug_tl', [z, u], [z_dot], ['z', 'u'], ['z_dot'])
    F_func = ca.Function('F_aug_tl', [z, u], [ca.jacobian(z_dot, z)], ['z', 'u'], ['F'])
    return f_aug, F_func


def get_thrust_lag_augmented_step(Ts: float, n_steps: int = 2):
    """
    One discrete prediction step of the augmented thrust-lag model and its
    exact Jacobian (EKF prediction):

        Phi(z, u) = RK4 over Ts in n_steps substeps    (23,)
        F_d(z, u) = ∂Phi/∂z                            (23×23)

    n_steps = 2 as the OCP integrator (τ_m = 30 ms < Ts = 50 ms). F_d is the
    linearization of exactly the map that predicts the mean; the Euler form
    I + F_c·Ts would give the thrust lag the factor 1 − Ts/τ_m = −0.67
    instead of e^{−Ts/τ_m} = 0.19.
    """
    z_sym, u, z_dot = _build_thrust_lag_augmented()
    f = ca.Function('f_aug_tl', [z_sym, u], [z_dot])

    z = ca.SX.sym('z', NZM)
    h = Ts / n_steps
    zk = z
    for _ in range(n_steps):
        k1 = f(zk,              u)
        k2 = f(zk + h / 2 * k1, u)
        k3 = f(zk + h / 2 * k2, u)
        k4 = f(zk + h * k3,     u)
        zk = zk + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    Phi = ca.Function('Phi_aug_tl', [z, u], [zk], ['z', 'u'], ['z_next'])
    F_d = ca.Function('F_d_aug_tl', [z, u], [ca.jacobian(zk, z)], ['z', 'u'], ['F_d'])
    return Phi, F_d


def create_rotor_mhe_model() -> AcadosModel:
    """
    Augmented model of the Lyapunov MHE in rotor-speed coordinates, as an
    acados model:

        ż = [f(x, Ω, d); (ν − Ω)/τ_m; 0] + w,   z ∈ R^23,  w ∈ R^23 (additive)

        model.x = z = [x(13); Ω(4); d(6)]
        model.u = w         process noise — the MHE's decision variable
        model.p = ν         known rotor-speed commands √(f_cmd/k_f)
                            (ocp_config_mhe augments model.p)

    The plant's speed loop exactly, in the coordinates of the MPC
    (create_rotor_mpc_model with d as states): the lag is linear, f = k_f Ω²
    enters the wrench, the rotor torque uses Ω and Ω̇ = (ν − Ω)/τ_m.
    w_d makes d a random walk: the MHE pays for every change of d̂, and a
    constant d costs nothing once it has been learned.

    Certifiable (detectability_check): d and the command enter with constant
    coefficients, and ∂f/∂z depends only on (q, ω, Ω) — affine in Ω except for
    T = k_f ΣΩ² in ∂v̇/∂q, which the certificate lifts to its own variable.
    """
    x = ca.SX.sym('x', NXM)
    d = ca.SX.sym('d', ND)
    nu = ca.SX.sym('omega_cmd', NU)
    w = ca.SX.sym('w', NZM)
    z = ca.vertcat(x, d)

    model             = AcadosModel()
    model.name        = 'quadrotor_rotor_mhe'
    model.x           = z
    model.u           = w
    model.p           = nu
    model.xdot        = ca.SX.sym('zdot', NZM)
    model.f_expl_expr = ca.vertcat(_speed_loop_f_expl(x, nu, d), ca.SX.zeros(ND)) + w
    return model


def thrust_lag_augmented_hover_point():
    """(z_hover (23), u_hover (4)): level hover, f = f_hover, d = 0."""
    x_hover, u_hover = thrust_lag_hover_point()
    return np.concatenate([x_hover, np.zeros(ND)]), u_hover


def project_thrust_lag_measurement(y: np.ndarray) -> np.ndarray:
    """
    Prior z̄₀ (23) of the augmented thrust-lag model from one measurement
    y = [p; q; ω] (10):
        p, q, ω ← measured,    v ← 0,    f ← f_hover,    d ← 0
    f_hover is the natural guess for a drone that starts hovering; the EKF's
    P0 on f says how much it trusts it.
    """
    z = np.zeros(NZM)
    z[IDX_Y] = y
    z[NX:NXM] = f_hover
    return z
