"""
rotor_mpc.py — OCPs in Rotor-Speed Coordinates, Seen in Thrust Units
====================================================================
Every OCP of Stages 1–7 predicts with the plant's speed loop in rotor-speed
coordinates (quadrotor_model.create_rotor_mpc_model / create_tracking_model):

    state  [x (13); Ω (4) (; p_a)]      input  ν = Ω_cmd (4)
    Ω̇ = (ν − Ω)/τ_m,   f = k_f Ω²,   OMEGA_ROTOR_MIN ≤ ν ≤ OMEGA_ROTOR_MAX

Why not thrust coordinates: the same physics in f reads ḟ = 2√f(√f_cmd − √f)/τ_m,
whose derivative in f_cmd goes like 1/√f_cmd. SQP_RTI takes ONE Gauss-Newton
step per sample, and when a command jumps between idle and full thrust that
linearization is far off (the planned body rate was 1.7 rad/s, the model's
own response 6.4 rad/s). In speed coordinates the lag is linear and only the
smooth f = k_f Ω² enters the wrench.

Everything around the solver stays in thrust units — weights, references,
terminal costs (DARE, Lyapunov), steady-state targets, estimators, logs:

    thrust_view(x, u)   CasADi: x_f = [x (13); k_f Ω²; rest], u_f = k_f ν²;
                        the OCPs write their cost / constraint expressions in it
    RotorMpcSolver      wraps the AcadosOcpSolver: set / get of 'x', 'u' and the
                        initial-state bounds convert f ↔ Ω, f_cmd ↔ ν

At hover the coordinate change is linear to first order (δf = 2 k_f Ω_h δΩ), so
the Gauss-Newton cost on x_f, u_f has the same quadratic form there as before:
the hover DARE / Lyapunov matrices computed in thrust coordinates stay valid.

Solver: advanced-step RTI, level D (Nurkanović et al., CDC 2019; Frey et al.,
IEEE L-CSS 2024). Plain RTI linearizes at the previous solution and solves one
QP; when the commands jump between idle and full speed that QP mispredicts the
body rate (Stage 4: plan 1.70 rad/s, model and plant 2.31 rad/s). AS-RTI
spends the time BEFORE the new state arrives: it predicts x₀ by simulating the
last (x₀, u₀) one interval and runs AS_RTI_ITER full SQP iterations for that
predicted problem; the feedback QP then only corrects predicted → estimated x₀.
Still one QP between measurement and command. configure_solver() sets the
options, RotorMpcSolver.solve() runs the two phases.
"""

import numpy as np
import casadi as ca

from core.quadrotor_model import (K_F, NX, NXM, NU, OMEGA_ROTOR_MIN, OMEGA_ROTOR_MAX,
                                  OMEGA_ROTOR_HOVER)

NU_MIN = np.full(NU, OMEGA_ROTOR_MIN)     # input bounds on ν (= F_MIN, F_MAX in thrust)
NU_MAX = np.full(NU, OMEGA_ROTOR_MAX)
AS_RTI_LEVEL = 3                          # level D: full SQP iterations in the preparation
AS_RTI_ITER  = 2                          # 2 iterations, 3–4 ms on the Stage 4 OCP
STANDARD_RTI = 4                          # acados as_rti_level of plain RTI
ACADOS_QP_FAILURE = 4                     # acados status


def configure_solver(ocp):
    """SQP_RTI with advanced-step preparation (level D) on an AcadosOcp."""
    ocp.solver_options.nlp_solver_type = 'SQP_RTI'
    ocp.solver_options.as_rti_level    = AS_RTI_LEVEL
    ocp.solver_options.as_rti_iter     = AS_RTI_ITER


def thrust_view(x, u):
    """(x_f, u_f): the OCP's state and input in thrust units (CasADi).
    x = [x (13); Ω (4); extra states], u = ν  →  [x (13); k_f Ω²; extra], k_f ν²."""
    x_f = ca.vertcat(x[:NX], K_F * x[NX:NXM] ** 2, x[NXM:])
    return x_f, K_F * u ** 2


def to_speed_state(x_f: np.ndarray) -> np.ndarray:
    """[x (13); f (4); extra] → [x (13); Ω (4); extra]."""
    x = np.array(x_f, dtype=float, copy=True)
    x[NX:NXM] = np.sqrt(np.maximum(x[NX:NXM], 0.0) / K_F)
    return x


def to_thrust_state(x: np.ndarray) -> np.ndarray:
    """[x (13); Ω (4); extra] → [x (13); f (4); extra]."""
    x_f = np.array(x, dtype=float, copy=True)
    x_f[NX:NXM] = K_F * x_f[NX:NXM] ** 2
    return x_f


def speed_command(f_cmd: np.ndarray) -> np.ndarray:
    """ν = √(f_cmd / k_f)."""
    return np.sqrt(np.maximum(np.asarray(f_cmd, dtype=float), 0.0) / K_F)


def thrust_command(nu: np.ndarray) -> np.ndarray:
    """f_cmd = k_f ν²."""
    return K_F * np.asarray(nu, dtype=float) ** 2


class RotorMpcSolver:
    """
    An AcadosOcpSolver on a rotor-speed model, with the interface of the old
    thrust-coordinate solvers: states [x; f (; extra)] and commands f_cmd in N.

        set(i, 'x', x_f)        set(i, 'u', f_cmd)        get(i, 'x') → x_f
        set(0, 'lbx'/'ubx', x_f)  (initial state)         get(i, 'u') → f_cmd

    Bounds at nodes i > 0 (|ω| box, room, …) never touch Ω and pass through,
    as do 'p', 'yref', slacks and every other attribute of the solver.
    The initial guess is level hover (Ω = ν = Ω_hover): a zero guess would make
    the thrust Jacobian 2 k_f Ω vanish in the first Gauss-Newton step.

    AS-RTI (configure_solver): set(0, 'lbx'/'ubx') only stores the new x₀;
    solve() then runs
        1. node 0 of the iterate ← the last (x₀, u₀)  (a warm-start shift of
           Stages 6–7 moved it; acados predicts x₀ ← φ(x₀, u₀) from node 0)
        2. preparation: advance + AS_RTI_ITER SQP iterations, with the
           references and parameters already set for this sample (first
           call: acados does not advance, so the new x₀ is set beforehand)
        3. the stored x₀ as initial-state bounds, feedback QP
    If a QP inside step 2 fails, acados stops before linearizing for the
    feedback QP; the preparation is then redone as plain RTI (counted in
    n_prep_fallback).
    t_preparation / t_feedback hold the acados times of the last call [s].
    """

    def __init__(self, solver):
        self.solver = solver
        opts = solver.acados_ocp.solver_options
        self.as_rti = (opts.nlp_solver_type == 'SQP_RTI' and opts.as_rti_level < 4)
        nx = solver.get(0, 'x').size
        x_h = np.zeros(nx)
        x_h[6] = 1.0
        x_h[NX:NXM] = OMEGA_ROTOR_HOVER
        for i in range(solver.N + 1):
            solver.set(i, 'x', x_h)
        for i in range(solver.N):
            solver.set(i, 'u', np.full(NU, OMEGA_ROTOR_HOVER))
        self._x0_last = x_h                       # last (x₀, u₀), speed coordinates
        self._u0_last = np.full(NU, OMEGA_ROTOR_HOVER)
        self._x0_new  = {}                        # 'lbx' / 'ubx' of the next solve
        self._first_call = True
        self.n_prep_fallback = 0                  # preparations redone as plain RTI
        self.t_preparation = self.t_feedback = 0.0

    def set(self, stage, field, value):
        if field == 'x' or (stage == 0 and field in ('lbx', 'ubx')):
            value = to_speed_state(value)
        elif field == 'u':
            value = speed_command(value)
        if self.as_rti and stage == 0 and field in ('lbx', 'ubx'):
            self._x0_new[field] = value
            return
        self.solver.set(stage, field, value)

    def get(self, stage, field):
        value = self.solver.get(stage, field)
        if field == 'x':
            return to_thrust_state(value)
        if field == 'u':
            return thrust_command(value)
        return value

    def solve(self):
        if not self.as_rti:
            return self.solver.solve()
        s = self.solver
        s.set(0, 'x', self._x0_last)
        s.set(0, 'u', self._u0_last)
        if self._first_call:
            # acados skips the advance on its first call and prepares with the
            # initial-state bounds it holds (x0 = 0 from the OCP: q = 0, Ω = 0)
            for field, value in self._x0_new.items():
                s.set(0, field, value)
            self._first_call = False
        s.options_set('rti_phase', 1)
        if s.solve() == ACADOS_QP_FAILURE:
            # a QP of the advanced-step iterations failed: acados returned before
            # linearizing for the feedback QP → plain RTI preparation instead
            s.options_set('as_rti_level', STANDARD_RTI)
            s.solve()
            s.options_set('as_rti_level', AS_RTI_LEVEL)
            self.n_prep_fallback += 1
        self.t_preparation = s.get_stats('time_tot')
        for field, value in self._x0_new.items():
            s.set(0, field, value)
        self._x0_new = {}
        s.options_set('rti_phase', 2)
        status = s.solve()
        self.t_feedback = s.get_stats('time_tot')
        self._x0_last = s.get(0, 'x')
        self._u0_last = s.get(0, 'u')
        return status

    def __getattr__(self, name):
        return getattr(self.solver, name)
