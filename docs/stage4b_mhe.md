# Stage 4b — Lyapunov MHE and Comparison with the EKF

| | |
|---|---|
| Git tag | `stage4` (13-state model; tag `rigid-body` = all stages before the motor dynamics) |
| Files | `stage4_estimation/` `detectability_check.py` (offline), `ocp_config_mhe.py`, `state_est_mhe.py`, `simulate_mhe.py`, `simulate_compare.py` (+ shared loop `closed_loop.py`) |
| Model | motor dynamics: estimator state $[x;\, \Omega;\, d]$ in rotor-speed coordinates (the plant's exact speed loop), rotor-speed commands as known input, interface in thrust units; rotor-speed plant ([model](quadrotor_model.md)) |
| Estimator | moving horizon estimator on $`z = [x;\, \Omega;\, d] \in \mathbb{R}^{23}`$, weights from an i-iIOSS (LMI) certificate |
| Certificate | `data/mhe_params.npz` — $P$, $Q$, $R$, $\lambda$, $T_{\min}$, envelope |
| Results | `results/stage4b_mhe/`, `results/stage4_compare/` |

Main references:
J. D. Schiller, S. Muntwiler, J. Köhler, M. N. Zeilinger, M. A. Müller, *A Lyapunov function
for robust stability of moving horizon estimation*, IEEE TAC 68(12), 2023
([arXiv:2202.12744](https://arxiv.org/abs/2202.12744)) — discrete time;
J. D. Schiller, M. A. Müller, *Robust stability of moving horizon estimation for
continuous-time systems*, 2024 ([arXiv:2305.06614](https://arxiv.org/abs/2305.06614)) —
continuous time, the version implemented here. Equation numbers refer to the 2024 preprint.

## 1. Motivation

The [Stage 4a](stage4a_ekf.md) EKF works, but it has three weaknesses:

- **Hand tuning.** Its covariances were chosen for a fast transient, and they directly set how
  much sensor noise reaches $\hat v$, $\hat d$ and the motors.
- **Local.** It linearizes once per step; observability was verified only at hover.
- **No guarantee.** Nothing proves that the estimation error converges.

A moving horizon estimator (MHE) solves an optimization over a window of past measurements
instead of a one-step recursion. It can use the nonlinear model over the whole window, respect
constraints, and average noise over many samples. The Lyapunov MHE of Schiller et al. adds
the missing theory: if the system satisfies a detectability condition in Lyapunov form, and
the MHE uses the weights of that Lyapunov function and a long enough horizon, the estimation
error is robustly exponentially stable. Stage 4b implements this on the same augmented state
and in the same closed loop as the EKF, so the estimator is the only difference.

## 2. Theory

### 2.1 Detectability as an incremental Lyapunov function

Consider $\dot z = f(z, u, w)$, $y = h(z)$, with a generalized disturbance $w$. The system is
**i-iIOSS** (integral incremental input/output-to-state stable, the continuous-time detectability
notion of the 2024 paper) with a quadratic Lyapunov function if there are $P \succ 0$,
$Q, R \succeq 0$ and $\kappa > 0$ such that for any two trajectories with the same input

```math
\frac{d}{dt}\|z - \tilde z\|_P^2 \;\le\; -\kappa\, \|z - \tilde z\|_P^2 + \|w - \tilde w\|_Q^2 + \|y - \tilde y\|_R^2 .
```

Reading: two trajectories converge at rate $\kappa$ *unless* their disturbances or their outputs
differ. If they produce the same outputs under the same disturbances, they must converge,
which is exactly detectability. $Q$ and $R$ are supply rates: how much a disturbance or output
difference can "pay for" growth of the Lyapunov function. The decay per second is
$\lambda = e^{-\kappa}$.

### 2.2 MHE cost and stability result

At time $t$ the MHE optimizes the state at the start of the window $[t - T, t]$ and the
disturbance trajectory, with cost (paper, eq. 9)

```math
J = 2\,\lambda^{T}\, \bigl\|\hat z(t - T) - \bar z\bigr\|_P^2
\;+\; \int_{t-T}^{t} \lambda^{\,t - \tau} \Bigl(2\,\|\hat w(\tau)\|_Q^2 + \|\hat y(\tau) - y(\tau)\|_R^2\Bigr)\, d\tau ,
```

subject to the model. The estimate is the end point $\hat z(t)$. Three features distinguish it
from a hand-tuned MHE:

1. **The weights are the certificate.** $P$, $Q$, $R$ and $\lambda$ are those of [§2.1](#21-detectability-as-an-incremental-lyapunov-function), not tuning parameters.
2. **Filtering prior.** $\bar z$ is the estimate the MHE *delivered* for time $t - T$, not a
   smoothed value from the previous window.
3. **Discounting.** Older data is weighted down by $\lambda^{t-\tau}$; the prior by $\lambda^T$.

The factors 2 come from Young's inequality in the proof, which compares the MHE solution with
the true trajectory (a feasible candidate). With $P_1 = P_2 = P$ the result is:

```math
\boxed{\;T > T_{\min} = \frac{\ln 4}{\kappa}\;} \quad \text{(paper, eq. 17)}
\quad\Longrightarrow\quad \text{robust global exponential stability of the estimation error},
```

with guaranteed contraction rate $\rho = 4^{1/T}\lambda$ per second (eq. 18). The bound is in
**seconds**, independent of the sample time: a shorter sample time needs more nodes for the
same window. The guarantee is robust, not exact: the error is bounded by a discounted
term in the true disturbances.

### 2.3 Verifying detectability with an LMI

For $\dot z = f(z, u) + w$ (so $B = \partial f / \partial w = I$) and a linear measurement
$y = Cz$ ($D = 0$), the i-iIOSS inequality holds on a **convex** set if the LMI (paper, eq. 31)

```math
\begin{bmatrix} PA + A^\top P + \kappa P - C^\top R C & PB \\ B^\top P & -Q \end{bmatrix} \preceq 0,
\qquad A = \frac{\partial f}{\partial z},
```

holds at every point of that set. The proof integrates along the straight line between two
states, so the line must stay inside the set where the LMI was imposed; this is why convexity
is required.

## 3. Detectability certificate (`detectability_check.py`)

### 3.1 Model and sets

The certificate is computed for exactly the model the MHE optimizes over:

```math
\dot z = \begin{bmatrix} f(x, \Omega, d) \\ (\nu - \Omega)/\tau_m \\ 0 \end{bmatrix} + w, \quad z \in \mathbb{R}^{23}, \quad
w \in \mathbb{R}^{23}, \qquad y = Cz = [p;\, q;\, \omega],
```

in rotor-speed coordinates (`create_rotor_mhe_model`), with the rotor-speed commands
$`\nu = (f_{\text{cmd}}/k_f)^{1/2}`$ as known input. The rotor speeds $\Omega$ are states and not
measured. This is the plant's speed loop exactly ([model](quadrotor_model.md#motor-dynamics)): the
lag is linear in $\Omega$, the thrust $`f_i = k_f \Omega_i^2`$ enters the body equations, and so does
the torque of the rotors' angular momentum,
$`\tau_{\text{rot}} = J_R [H q,\, -H p,\, \sum_i s_i \dot\Omega_i]`$ with $`H = \sum_i s_i \Omega_i`$.

**Why speed coordinates.** An earlier version estimated the thrusts $f$ with the first-order lag
$\dot f = (u - f)/\tau_m$ and the rotor torque linearized at hover, because the exact loop written in
$f$ makes $A$ depend on $`f_i^{1/2}`$ and on the command, and the vertex argument below fails. That
model mispredicted the thrust whenever the commands jumped between idle and full thrust; the
estimated body rate then lagged the true one by up to 0.8 rad/s and sat on the $\omega$ box, and
the controller, fed that estimate, drove the true rate above 2 rad/s in 15 of 20 sensor-noise seeds. In speed coordinates the exact
loop has the structure the certificate needs.

The structure of $A = \partial f / \partial z$ decides what has to be covered. The script asserts
each property before solving:

| Variable | Enters $A$? | Set used |
|---|---|---|
| $p$, $v$, $d$, $\nu$, $w$ | no | unbounded |
| $q$ | yes: affinely, except through the thrust direction $r(q) = R(q)e_3$ (see below) | ball $\Vert q\Vert \le r_{\max} = 1.02$ (the unit sphere is not convex; the ball is its convex hull, with margin for norm drift of the estimate) |
| $\omega$ | yes, affinely | box $\lvert\omega_i\rvert \le \omega_{\max} = 2$ rad/s |
| $\Omega$ | yes: affinely, except through the total thrust $`T = k_f \sum_i \Omega_i^2`$ (see below) | box $`\Omega_i \in [\Omega_{\min}, \Omega_{\max}] = [130, 1300]`$ rad/s (idle and full speed) |

### 3.2 Finite reduction and cutting-plane solve

**Two quadratic terms.** $A$ contains the thrust's effect on the acceleration,
$\dot v = T\, r(q)/m + \dots$, so

```math
\frac{\partial \dot v}{\partial q} = \frac{T}{m} \frac{\partial r}{\partial q}, \qquad
\frac{\partial \dot v}{\partial \Omega_i} = \frac{2 k_f \Omega_i}{m}\, r(q), \qquad
r(q) = \begin{bmatrix} 2(q_x q_z + q_w q_y) \\ 2(q_y q_z - q_w q_x) \\ 1 - 2(q_x^2 + q_y^2) \end{bmatrix}.
```

The thrust direction $r$ is *quadratic* in $q$, and $T$ is quadratic in $\Omega$.

**Lifting.** Treat $r$ and $T$ as extra variables. Then $A$ is affine in each of the three groups
$(q, r)$, $\omega$ and $(\Omega, T)$ when the other two are fixed (asserted; the script also checks
that the lifted $A$ at $`T = k_f \sum \Omega_i^2`$ equals the true Jacobian at random points).
An LMI that is affine in $A$ then holds on the product of the convex hulls if it holds at all
combinations of their generating points:

- **$(\Omega, T)$:** every physical pair has $\Omega$ in the box and $T$ between
  $`4 k_f \Omega_{\min}^2 = 0.29`$ N and $`4 k_f \Omega_{\max}^2 = 29.4`$ N, so the 16 corners of the
  $\Omega$ box times the 2 ends of the $T$ interval (32 rotor points) generate a set that contains it.
- **$\omega$:** the 8 corners of the box.
- **$(q, r)$:** every lifted point $(q, r(q))$ inside the ball is the midpoint of two lifted points
  *on* the sphere. Split $q = (a, b)$ with $a = (q_w, q_z)$, $b = (q_x, q_y)$: $r$ is bilinear in
  $(a, b)$ plus $-2\Vert b\Vert^2$. The two sphere points $(a \pm \alpha u,\, b)$ with $u \perp a$ a
  unit vector and $`\alpha^2 = r_{\max}^2 - \|q\|^2`$ average to $q$, keep $\Vert b \Vert$, and their
  thrust directions average to $r(q)$, because the bilinear part is linear in $a$. So the lifted
  ball lies in the convex hull of the lifted sphere, and attitudes on the sphere cover the interior.
  Only the attitude needs real gridding.

That gives $8 \times 32 = 256$ vertex combinations per attitude.

1. **Attitude pool.** A $20^3$ hyperspherical grid on the unit sphere (both hemispheres, since
   $A(q) \ne A(-q)$ and the hull must contain the interior), scaled to $r_{\max}$: 13 758 attitudes.
2. **SDP.** For a fixed $\kappa$, the LMI is affine in $(P, Q, R)$. Minimize
   $`\mathrm{tr}\,Q + \mathrm{tr}\,R`$ (tightest detectability statement) subject to $P \succeq 10^{-2} I$
   (fixes the scale), lower bounds on $\mathrm{diag}(Q)$ and $\mathrm{diag}(R)$, and the LMI
   $\preceq -10^{-5} I$ at each point. $P$ is a full $23 \times 23$ matrix, $Q$ and $R$ are diagonal.
   The floors on $Q$ for $w_p$ and $w_q$ are set to $1$ so the exact kinematics
   ($\dot p = v$, $\dot q = q \otimes \omega / 2$) stay expensive to violate in the MHE.
3. **Cutting plane over points.** With 256 combinations per attitude, imposing whole attitudes
   would need about $10^4$ LMI blocks in one SDP (CVXPY needs about 4 MB per block). The active set
   therefore holds single (attitude, vertex) points: start with all 256 vertices of 4 random
   attitudes, solve, check, and add the worst vertex of each of up to 64 violating attitudes.
   Each iteration checks 1500 random pool attitudes first; only when they are clean is the whole
   pool checked. The check is an eigenvalue computation independent of the solver: since $Q \succ 0$,
   the $46 \times 46$ LMI block is negative definite exactly when its Schur complement
   $`S = PA + A^\top P + \kappa P - C^\top R C + P Q^{-1} P`$ is, a $23 \times 23$ matrix, about
   8× cheaper. The certificate is this check over the whole pool and all 256 vertices, not the
   solver status.
4. **Spot checks.** $`20\,000`$ random attitudes on the sphere with interior $\omega$ and interior
   $\Omega$ at the physical $`T = k_f \sum \Omega_i^2`$ guard the gap between the pool's polytope
   hull and the sphere. Another $`20\,000`$ attitudes *inside* the ball test the lifting argument
   numerically.

Only a certificate that passes both checks is written to `data/mhe_params.npz`. It also stores the
rotor-speed range, so a certificate of the old thrust-coordinate model is refused when loaded.

### 3.3 Design order and result

The decay is the design input; everything else follows:

```math
\lambda = 0.5 \text{ per s} \;\to\; \kappa = \ln 2 = 0.693 \text{ s}^{-1} \;\to\; \text{LMI} \;\to\; P, Q, R \;\to\;
T_{\min} = \frac{\ln 4}{\kappa} = 2.0 \text{ s}.
```

All stored quantities are continuous time, so changing the MHE sample time or horizon factor
needs no new SDP solve. If the LMI is infeasible for a chosen $\lambda$, the options are a slower
decay ($\lambda \to 1$, longer $T_{\min}$) or a smaller envelope.

**Result on the 23-state model.** The LMI is feasible at $\lambda = 0.5$ per second, the same decay
as on the 13-state model. The cutting plane converges in 13 iterations with 1319 active points on
262 attitudes; the whole pool was checked three times (22, 6 and 0 violators). The largest
eigenvalue of $S$ is $-7.5 \cdot 10^{-6}$ over the pool and $-1.0 \cdot 10^{-5}$ in both spot checks.
$P$ has eigenvalues in $[0.01,\, 3.18]$. The rotor-speed channels get process-noise supply rates
(their entries of $Q$) of $4.7 \cdot 10^{-4}$ (the speeds are in rad/s, about 750 at hover).

**Cost.** One solve takes about 75 min (MOSEK). Each SDP takes 3–5 min, the check of 1500
attitudes 36 s and that of the whole pool about 5.5 min. The papers demonstrate the scheme on
small examples; at this size the vertex reduction, the point-wise cutting plane and the
decoupling of the certificate from the online MHE are what make it practical. If it ever became
too slow, the next levers would be the yaw symmetry of the dynamics (a yaw-invariant $P$ would
leave only tilt to be gridded) and a smaller certified attitude range.

## 4. MHE (`ocp_config_mhe.py`, `state_est_mhe.py`)

### 4.1 acados formulation

| Symbol | Dim | acados role |
|---|---|---|
| $z = [x;\, \Omega;\, d]$ | 23 | `model.x` |
| $w$ (process noise on every derivative) | 23 | `model.u` — the decision variable |
| rotor-speed command $`\nu = (f_{\text{cmd}}/k_f)^{1/2}`$ | 4 | part of `model.p` (known input) |
| per-node parameter | 40 | `[t_age, a_arr, m_meas, z_prior(23), y_meas(10), u(4)]` |

The roles of `model.u` swap compared with the MPC: the optimizer chooses the noise, and the
command becomes a parameter that differs per node. `state_est_mhe` keeps the interface of the EKF
in thrust units: it converts the commands to $\nu$ and the estimate back to
$`\hat f = k_f \hat\Omega^2`$.

**Horizon.** $`N = \lceil c\, T_{\min} / T_s \rceil`$ with $c = 1.5$, giving $N = 60$ and $T = 3.0$ s at
$T_s = 0.05$ s. The minimum allowed is $N_{\min} = 41$ (strict $T > 2$ s). The guaranteed rate is
$\rho = 4^{1/3} \cdot 0.5 = 0.794$ per second. The MHE window is independent of the 1 s MPC horizon.

**Cost on the grid.** Every stage $i$ carries its age $\tau_i = (N - i) T_s$ and uses one expression,
the integrand of [§2.2](#22-mhe-cost-and-stability-result):

```math
\ell_i = a_i \frac{2\,\lambda^{\tau_i}}{T_s} \|e_z\|_P^2 + 2\,\lambda^{\tau_i} \|w_i\|_Q^2 + m_i\, \lambda^{\tau_i} \|e_{y,i}\|_R^2 .
```

acados multiplies each stage cost by its time step (default `cost_scaling`), which turns the
integrand into the Riemann sum of the integral. The arrival term is a point cost, so the
$1/T_s$ cancels the scaling and it carries exactly $`2\lambda^T\|\cdot\|_P^2`$. The flags $`a_i, m_i \in \{0, 1\}`$
mark the node with the arrival cost and the nodes with measurements.

**Quaternion error.** For the attitude parts of $e_z$ and $e_y$:
$e_q = \lvert q \otimes q_r^{-1} \rvert - [1, 0, 0, 0]^\top$ (elementwise absolute value), which is zero
for both $q_r$ and $-q_r$.

**Constraints.**
- Soft $`\|q\|^2 = 1`$ on every node, including the terminal node whose state goes to the MPC
  (quadratic slack penalty $10^4$).
- Hard $\lvert\hat\omega_i\rvert \le \omega_{\max}$ and $`\Omega_{\min} \le \hat\Omega_i \le \Omega_{\max}`$ on every node: the
  estimated trajectory must stay in the certified set (paper, constraint 8c). It is always feasible
  because $w_\omega$ and $w_\Omega$ can bend any trajectory into the box. The MPC keeps the *true* rates
  inside with its soft $`0.85\,\omega_{\max}`$ box; the true rotor speeds stay between idle and full
  speed physically.

**Solver.** `SQP_RTI` (one SQP iteration per sample, without the advanced step of the MPC),
`PARTIAL_CONDENSING_HPIPM`, ERK4 with two steps per $T_s$ (the speed loop's $\tau_m = 30$ ms is
shorter than $T_s$), as in the MPC and the EKF.

**Hessian: Gauss-Newton, not exact.** The 13-state MHE used the exact Hessian. On the motor
model the first closed-loop run with the exact Hessian failed: HPIPM stopped with
`ACADOS_MINSTEP` in 16 of 200 solves, the wrapper returned the unchanged warm start (a stale
estimate) during the aggressive take-off, and from $t \approx 1.2$ s the loop diverged. The cause is
the dynamics' curvature: the rotor states push along the body axis, $`\dot v \ni R(q)e_3\, k_f \sum \Omega_i^2 / m`$
(at the time, $`R(q)e_3 \sum f_i / m`$ with thrust states), a bilinear term that makes the exact Lagrangian Hessian indefinite. For an `EXTERNAL` cost,
acados always evaluates the cost Hessian exactly; `GAUSS_NEWTON` only drops the second-order terms
of the dynamics. With it, all solves succeed. Regularizing the exact Hessian (`MIRROR`) also
works but takes about twice as long.

### 4.2 Window, prior and start-up

The MHE is in **prediction form**, as in the paper: nodes $0 \dots N-1$ hold the measurements
$y_{k-N} \dots y_{k-1}$ and commands $\nu_{k-N} \dots \nu_{k-1}$; node $N$ is the free end point $\hat z_k$. The
current measurement $y_k$ is stored and first used at $k + 1$, so the estimate lags the EKF by
one sample.

- **Filtering prior:** $\bar z = \hat z_{k-N}$, the estimate delivered $N$ steps earlier, kept in a
  rolling buffer.
- **Growing horizon** while $t < T$: the available $k$ samples fill the last $k$ stages, with the
  initial prior $\bar z_0$ at node $N - k$ (window length $\min(t, T)$, as in the paper). The leading
  nodes are padding: flags $a_i = m_i = 0$ switch off their arrival and measurement costs, so no
  data is invented, and the penalized $w$ makes the optimum pass straight through them.
  *Checked on the motor model* (with the earlier thrust-coordinate MHE; the lag in $\Omega$ has the
  same factor): going backward through the lag, a deviation would grow by
  $e^{T_s/\tau_m} \approx 5.3$ per node and could force $w \ne 0$ on the padding to respect the
  box. Measured over the 59 growing-phase solves, the padding carries at most $`2.6 \cdot 10^{-4}`$ of
  the total cost (median $`2 \cdot 10^{-7}`$), $\lvert w\rvert \le 2.2 \cdot 10^{-3}$ there, and no padding
  thrust touches the box. Switching the padding's $w$ cost off entirely would remove the last
  trace of it, but leave those nodes without curvature and the QP no longer strictly convex.
- **Warm start:** the previous solution shifted by one node; the first solve starts from $\bar z_0$
  rather than acados' zeros, where $q = 0$ would make the quaternion error degenerate.

Buffers for $\hat z$, $y$ and $u$ have length $N$, so the growing and the sliding phase run the
same code.

```bash
./run.sh stage4_estimation/detectability_check.py   # certificate → data/mhe_params.npz (needs cvxpy + MOSEK)
./run.sh stage4_estimation/simulate_mhe.py          # → results/stage4b_mhe/
./run.sh stage4_estimation/simulate_compare.py      # EKF vs MHE from the saved runs → results/stage4_compare/
```

The 13-state version from its tag:

```bash
git checkout stage4
./run.sh detectability_check.py   # certificate → data/mhe_params.npz (needs cvxpy + MOSEK)
./run.sh simulate_mhe.py          # → results/stage4b_mhe/
./run.sh simulate_compare.py      # EKF vs MHE from the saved runs → results/stage4_compare/
```

## 5. Scenario

Identical to [Stage 4a](stage4a_ekf.md#4-scenario): same reference, disturbance, sensor noise,
seed, prior $\bar z_0$ (with $\hat f = f_{\text{hover}}$) and controller, including the soft body-rate
box $0.85\,\omega_{\max}$. Steady-state numbers cover $t = 5\text{–}10$ s; errors are the norm of the
per-axis mean absolute error, as printed by `simulate_compare.py`.

## 6. Results

### 6.1 Velocity estimation

![Velocity estimate vs truth](../results/stage4b_mhe/velocity_estimation.png)

In steady state the velocity estimate is smooth and close to the truth (error
$11$ mm/s). During the maneuver it is visibly biased: $\hat v_x$ is too small ($2.53$ vs.
$2.70$ m/s at the peak), $\hat v_y$ and $\hat v_z$ too large ($1.26$ vs. $1.15$ m/s, $4.9$ vs. $4.2$ m/s).
Each sign matches the disturbance estimate at that time, which has not converged yet: with
$\hat d_f$ still near zero, the model underestimates the push in $+x$ and the pull in $-y$, and the
extra weight in $-z$, so it predicts too little $v_x$ and too much $v_y$ and $v_z$. The velocity error
is a consequence of the disturbance error, not an independent one.

### 6.2 Disturbance estimation

![Disturbance estimate](../results/stage4b_mhe/disturbance.png)

Starting from $\hat d = 0$, the force estimates approach the true values smoothly over about
$2$ s: the error norm stays below $0.1$ N from $t = 1.95$ s and below $0.05$ N from $t = 2.35$ s.
In steady state they are unbiased (mean error $\le 0.005$ N) with a standard deviation of about
$0.005$ N per axis, roughly $20\times$ less than the EKF. The torque estimates fluctuate with a
standard deviation of $4 \cdot 10^{-4}$ N·m.

### 6.3 Thrust estimation

![Thrust estimate vs truth](../results/stage4b_mhe/thrust_estimation.png)

The rotor thrusts are not measured, and the MHE estimates them better than the EKF: in steady
state the mean absolute error is $0.0002\text{–}0.0003$ N per motor ($5\times$ less than the
EKF), and the largest error in the take-off is $0.01$ N ($0.04$ N for the EKF). Both estimators
predict with the plant's speed loop, so the take-off is no longer the hard part. With the
earlier first-order lag in $f$ it was: the rotors spun down faster than predicted, and the MHE's
window (largest error $0.5$ N) did better than the one-step EKF ($0.9$ N).

The speed-loop asymmetry ([Stage 4a, §5.2](stage4a_ekf.md#52-disturbance-estimation)) is almost
absent here: over $t = 5\text{–}10$ s the commands sum to $12.768$ N, the rotors to $12.767$ N,
and $\hat f$ to $12.769$ N. The MHE's commands fluctuate much less ([§6.4](#64-states-and-inputs)), so
the rotors hardly spin up and down.

### 6.4 States and inputs

![Plant state](../results/stage4b_mhe/states.png)

Position settles within $2$ cm after $3.70$ s, with an $x$ overshoot of $7.2$ cm, and then holds the
reference with an error of $6.8$ mm and no bias (below $3$ mm per axis). Roll and pitch settle
at $-1.33°$ and $-2.24°$, the analytical equilibrium, with a standard deviation of only $0.35°$.
The maximum true body rate is $1.74$ rad/s, inside the certified $2$ rad/s; over 20
sensor-noise seeds it lies between $1.73$ and $1.79$ rad/s, and $\hat\omega$ stays within
$0.02$ rad/s of the truth.

![Thrust commands and rotor thrust](../results/stage4b_mhe/inputs.png)

Thrusts settle at the equilibrium ($12.77$ N total). The commands fluctuate with a standard
deviation of $0.09\text{–}0.10$ N per motor ($0.19$ N in total), the rotor thrust with $0.06$ N per
motor ($0.14$ N in total), about $5\times$ less than with the EKF.

<p align="center">
  <img src="../results/stage4b_mhe/trajectory_3d.png" alt="3D flight path" width="60%">
</p>

### 6.5 Computation time

![Computation time](../results/stage4b_mhe/solve_time.png)

One MHE solve takes $15.3$ ms on average ($23.5$ ms at the 99th percentile, $26.4$ ms maximum),
the same during the large maneuvers as afterwards. MHE plus MPC stays inside the $50$ ms sample
time in every step. The MPC itself takes $4.3$ ms (both AS-RTI phases). All SQP_RTI calls
succeeded. Compared with the 13-state MHE ($13.8$ ms), the larger state (23 instead of 19) and
the two integrator steps per sample cost little; Gauss-Newton keeps it there
([§4.1](#41-acados-formulation)). (An earlier run while other jobs shared the CPU gave
$17$ / $48$ / $66$ ms, three steps over the budget.)

## 7. EKF vs MHE

![EKF vs MHE](../results/stage4_compare/ekf_vs_mhe.png)

| Steady state ($t = 5\text{–}10$ s) | EKF | MHE | Ratio |
|---|---|---|---|
| position error $\Vert \Delta p\Vert$ | $10.4$ mm | $6.8$ mm | $1.5\times$ |
| velocity estimation error $\Vert \Delta \hat v\Vert$ | $50.2$ mm/s | $11.0$ mm/s | $4.6\times$ |
| force-disturbance error $\Vert \Delta \hat d_f\Vert$ | $0.139$ N | $0.0078$ N | $18\times$ |
| thrust estimation error per motor | $0.001\text{–}0.0015$ N | $0.0002\text{–}0.0003$ N | $5\times$ |
| roll / pitch standard deviation | $1.4°$ / $1.9°$ | $0.34°$ / $0.35°$ | $4\text{–}5\times$ |
| total rotor thrust standard deviation | $0.67$ N | $0.14$ N | $5\times$ |

| Transient and cost | EKF | MHE |
|---|---|---|
| $\hat d_f$ mean converged | $\approx 1$ s | $\approx 2$ s |
| $\Vert \hat d_f - d_f\Vert < 0.1$ N from | not reached (noise band up to $0.3$ N) | $1.95$ s |
| $\Vert p - p_{\text{ref}}\Vert < 5$ cm / $< 2$ cm from | $1.85$ s / $4.0$ s | $2.8$ s / $3.7$ s |
| $p_x$ overshoot | $6.5$ cm | $7.2$ cm |
| largest thrust estimation error (take-off) | $0.04$ N | $0.01$ N |
| max true body rate (this seed / 20 seeds) | $1.72$ / $1.72\text{–}1.83$ rad/s | $1.74$ / $1.73\text{–}1.79$ rad/s |
| estimator time, mean / p99 | $0.4$ / $0.6$ ms | $15.3$ / $23.5$ ms |

The EKF's position error crosses 2 cm a few more times after it first settles, which is why it
stays above that threshold until $4.0$ s; its typical steady-state error is $10$ mm.

**Interpretation.** The two estimators sit at different points of the same bandwidth-versus-noise
trade-off. The EKF reacts within one sample and gets the disturbance mean right in about 1 s,
but its one-step correction passes position noise straight into $\hat v$ and $\hat d$. The MHE
fits a 3 s window of measurements to the nonlinear model; this averages the noise away and
gives a $5\text{–}20\times$ more accurate estimate once converged, but it needs about 2 s to move $\hat d$
away from the zero prior. The MHE also starts with a one-sample information disadvantage
(prediction form) and still wins in steady state.

The slow start is consistent with the certificate weights: minimizing $`\mathrm{tr}\,Q + \mathrm{tr}\,R`$
makes the measurement weight $R$ as small as the LMI allows, so early on the arrival prior
($\hat d = 0$) dominates. One SQP iteration per sample (RTI) further limits how far the estimate can
move per step during large changes.

**What the comparison does not show.** The EKF tuning was chosen by hand for a fast transient;
the MHE weights come from the certificate. The two are therefore not compared at equal
bandwidth. An EKF retuned to the MHE's $\approx 2$ s convergence (smaller $Q_{c,f}$) would be less
noisy, and that comparison would isolate the benefit of the window from the effect of tuning.
Robustness to model mismatch is not tested here: both estimators predict with the plant's
speed loop. (With the earlier first-order lag, the MHE's window handled that mismatch better
than the EKF, [§6.3](#63-thrust-estimation).) Mass or inertia errors between plant and estimator
model are not tested yet; the co-simulation on the Simscape plant
([Simscape co-simulation](simscape_cosim.md)) is the one run against a different plant.

## 8. Limitations and open points

- **Quaternion metric.** The certificate bounds $`\|z - \tilde z\|_P^2`$ with a Euclidean difference in
  $q$; the MHE cost uses the multiplicative error $\lvert q \otimes q_r^{-1}\rvert - [1,0,0,0]$. For small
  errors the two agree up to a factor, but the cost is not literally the certified function.
- **Exact optimizer vs. RTI.** The stability result of [§2.2](#22-mhe-cost-and-stability-result) applies to the optimal MHE solution; `SQP_RTI` performs
  one iteration per sample with a Gauss-Newton Hessian. All solves succeeded, but optimality is
  not checked.
- **Failed solves.** If a QP fails, the wrapper returns the unchanged warm start, a stale
  estimate. That never happens with Gauss-Newton in this scenario, but a fallback (e.g. the
  previous estimate predicted one step through the model) would make the loop more robust.
- **Continuous-time certificate, discrete implementation.** The cost integral is a left Riemann
  sum on the $T_s$ grid and the model an RK4 step. Both approximations shrink with $T_s$; the
  certificate itself is purely continuous time.
- **Hull of the attitude pool.** The LMI is proven on the convex hull of a finite attitude pool,
  a polytope inside the (lifted) ball $`\|q\| \le 1.02`$. The random spot checks guard the gap but
  are not a proof.
- **Envelope.** The guarantee assumes the true and estimated trajectories stay in the certified
  set. The body rates are logged and stay inside: at most $1.79$ rad/s over 20 sensor-noise seeds
  with the MHE, $1.83$ rad/s with the EKF, against $2$ rad/s, with the MPC's soft rate box at
  $0.85\,\omega_{\max}$. That margin needed the plant's speed loop in every model and the
  advanced-step RTI in the MPC; before, 15 of 20 MHE seeds left the envelope
  ([§3.1](#31-model-and-sets)). A soft box is still no guarantee. $`\|q\|`$ of the estimate is
  not logged yet.

## 9. Takeaways

- **The Lyapunov MHE turns tuning into a certificate.** One design input, the decay
  $\lambda = 0.5$ per second, fixes the weights through an LMI and the horizon through
  $T > \ln 4 / \kappa = 2$ s. The resulting estimator is robustly stable by construction on the
  certified envelope, with the caveats of [§8](#8-limitations-and-open-points).
- **It is the more accurate estimator on this scenario.** Once converged it estimates velocity
  about $5\times$, the disturbance about $20\times$ and the unmeasured rotor thrusts $5\times$
  better than the EKF, which shows up as calmer attitude and thrust and a smaller position error.
- **The price is a slower start and $40\times$ the computation.** $\hat d$ needs about 2 s instead of
  1 s, and a solve takes $15$ ms instead of $0.4$ ms, still well inside the $50$ ms budget.
- **The motor model needed three practical fixes the theory does not mention.** A lifted
  vertex argument for the certificate (the rotor states make $A$ quadratic in $q$ and in
  $\Omega$), a Gauss-Newton Hessian for the online solve (the exact one is indefinite), and the
  plant's exact speed loop in rotor-speed coordinates, so that the estimated body rate does not
  lag the true one and the closed loop stays inside the certified envelope.

Stages 5 and 6 build on one of the two estimators. The comparison above favours the MHE as
long as the closed loop fits the time budget once the MPC grows with obstacle constraints and
time-varying references.

## References

- J. D. Schiller, S. Muntwiler, J. Köhler, M. N. Zeilinger, M. A. Müller, "A Lyapunov function for robust stability of moving horizon estimation," *IEEE TAC*, 68(12), 2023.
- J. D. Schiller, M. A. Müller, "Robust stability of moving horizon estimation for continuous-time systems," arXiv:2305.06614, 2024.
- J. B. Rawlings, D. Q. Mayne, M. M. Diehl, *Model Predictive Control: Theory, Computation, and Design*, 2nd ed., Nob Hill, 2017 (Ch. 4, state estimation).
