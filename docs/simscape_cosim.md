# Simscape Plant and Python–Simscape Co-Simulation

The stages above run their controllers against the Python rotor-speed plant
(`core.plant.RotorPlant`, the model in [quadrotor_model.md](quadrotor_model.md)).
Here the same controllers fly a second, independently built plant: a physical
Simscape Multibody model in `simscape_plant/`, stepped in lock step with the Python
controller over TCP. The controllers are not changed; only the `plant` object
handed to the closed loop is swapped.

## 1. The Simscape plant

`simscape_plant/quadrotor.slx` (MATLAB R2025a, Simscape Multibody / Electrical):

| Block | Content |
|-------|---------|
| `command` | thrust saturation $`[F_{\min}, F_{\max}]`$, $`f \to \Omega_{\text{cmd}}`$ |
| `propulsion` | battery bus → 4 × ESC (average-value model, duty $`V_{\text{ref}}/V_{\text{bus}}`$) → DC motor (R–L, back-EMF, bearing damping) → rotor (revolute joint with the propeller inertia $`J_R`$, thrust $`k_f\,\Omega^2`$ on the motor mount, drag torque $`-k_q\,\Omega\lvert\Omega\rvert`$) |
| `airframe` | hub, arms, mounts; frame port `body` at the centre of mass |
| `disturbance` | External Force and Torque on `body`: $`d_f`$ in the World frame, $`d_\tau`$ in the body frame (constants `D_F`, `D_TAU`) |
| `sensors` | mocap (position, quaternion) and gyro, ZOH at $`T_s`$, Gaussian noise with the σ of `MOCAP_NOISE_STD` → `y_meas`; the true state → `x_true` (17) |
| `u_src` | Variant Source: `u_in` (open-loop input, `compare_plant.m`) or `cosim_io` (co-simulation) |

The rotors are real rotating bodies, so the plant has the rotor reaction torque and the
gyroscopic torque without anyone writing them down. This is what exposed the missing
term in the Python models (see [quadrotor_model.md](quadrotor_model.md), rotor torque).
With that term added, `compare_plant.m` (open-loop input sequence, Python
`export_reference.py`) gives these maximum deviations between the two plants:
3.9e-3 rad/s in body rate, 2.2e-3 in the quaternion and 1.9 cm in position. Most
of the remainder comes from the ESC speed loop, whose shape differs from the
first-order lag of the Python plant.

The disturbance convention is the one of the Python models. A quick check of the
`disturbance` block: a 1 N force along World x gives $`\Delta v_x = 0.2`$ m/s after
0.2 s (mass 1 kg) and no rotation, so it acts at the centre of mass. A body z torque
of 0.01 N·m changes only $`r`$.

## 2. Lock-step link

```
Python (WSL)   TCP server 127.0.0.1:port  ←→  MATLAB (Windows)  quadrotor.slx
cosim/simscape_link.SimscapePlant              block cosim_io (CosimIO.m), client
```

* `SimscapePlant(Ts, n_sub, t_end, d=...)` has the interface of `RotorPlant`
  (`reset` / `step` / `close`, `n_sub`). `reset()` starts
  `matlab -batch "cosim_run(t_stop, h, port, d)"` itself (≈ 80–135 s until the
  compiled model connects).
* Exchange period $`h = T_s / n_{\text{sub}} = 10`$ ms. At $`t_k = k h`$, MATLAB sends
  `[t_k; y_meas (10); x_true (17)]` and Python answers `[cmd; f_cmd (4)]`. Simulink
  holds `f_cmd` (ZOH); the plant is continuous in between.
* The commanded thrust at $`t_k`$ is computed from data at $`t_k`$: zero computation
  delay, as in the Python loop.
* Both quaternions are returned with $`q_w \ge 0`$.
* A plant that has its own sensors (attribute `y`) supplies the measurement. The
  Stage 4 closed loop then estimates from Simscape's `y_meas` instead of
  `SensorSimulator`. That means the same σ but a different noise realization.

## 3. Stage 1 — NMPC with full state feedback

`cosim/simulate_stage1.py` runs the Stage 1 scenario (hover at the origin → hover at
(1.0, 0.5, 1.5), N = 20, T = 1 s, 5 s). The state fed back is
$`[x;\; k_f\,\Omega^2]`$ from `x_true`.

* Without the rotor torque in the MPC model, the NMPC fell into a period-2 yaw
  limit cycle (±0.58 rad/s, rotor pairs alternating between $`F_{\min}`$ and
  $`F_{\max}`$, z sag 5 cm). The yaw-rate gap matched $`J_R \sum_i s_i \Delta\dot\Omega_i / I_{zz}`$
  to 1e-3.
* With the rotor torque, the step settles at the target. The trajectory stays
  within 1.4 cm of the Python run (largest gap at t = 0.55 s), and both end on the
  target.

![Stage 1 on the Simscape plant](../results/cosim/stage1/states.png)

## 4. Stage 4 — offset-free NMPC with EKF / MHE (output feedback)

`cosim/simulate_stage4.py [ekf|mhe]` runs `stage4_estimation.closed_loop.simulate`
unchanged:

* reference hover at (2, 1, 3);
* disturbance $`d_f = (0.5,\, -0.3,\, -2.943)`$ N, applied in the `disturbance` block;
* estimation from $`y = [p;\, q;\, \omega]`$;
* the Stage 3 offset-free NMPC on $`\hat z`$.

The loop now closes through the measurement and the estimator. The Simscape plant
differs from the estimator's model (ESC loop, rotor and frame dynamics), and the
noise realization differs as well.

| | Python EKF | Simscape EKF | Python MHE | Simscape MHE |
|---|---:|---:|---:|---:|
| ‖Δp‖ steady state (last 5 s) [mm] | 10.4 | 10.1 | 6.8 | 8.8 |
| ‖v̂ − v‖ steady state [mm/s] | 50.2 | 46.5 | 11.0 | 11.9 |
| ‖d̂_f − d_f‖ steady state [N] | 0.139 | 0.128 | 0.0078 | 0.0072 |
| max \|ω\| true [rad/s] | 1.72 | 1.80 | 1.74 | 1.81 |
| max ‖p_sim − p_py‖ (transient) [mm] | — | 314 (t = 0.95 s) | — | 46 (t = 1.20 s) |
| ‖p_sim − p_py‖ at t = 10 s [mm] | — | 12.6 | — | 12.2 |

![MHE: Python plant vs Simscape plant](../results/cosim/stage4/mhe_python_vs_simscape.png)

![EKF: Python plant vs Simscape plant](../results/cosim/stage4/ekf_python_vs_simscape.png)

**Steady state carries over.** Both estimators remove the offset on the Simscape plant
as on the Python plant. Position error, velocity error and disturbance error all match
the Python numbers to within the noise. The mismatch between the Simscape plant and
the estimator model is small enough that $`\hat d`$ absorbs it without visible bias. The
MHE's disturbance estimate is still 18× better than the EKF's, as in
[stage4b_mhe.md](stage4b_mhe.md).

**The EKF transient is sensitive.** The EKF trajectories differ by up to 314 mm during
the climb: the Python run overshoots to $`p_x = 2.07`$ m, while the Simscape run arrives
without overshoot. During the first 0.5 s the EKF's $`\hat d`$ swings by more than 1 N
(at t = 0.3 s: $`\hat d_{f,x}`$ = −0.64 N in Python, +1.74 N in Simscape, +0.39 N in a
Python run with sensor seed 43), and the aggressive MPC follows that swing. The seed-43
run differs from the seed-42 run by 104 mm, so a single seed pair does not separate the
effect of the plant from that of the noise. The MHE transient is much less sensitive
(seed change 25 mm, Simscape 46 mm); its $`\hat d_{f,x}`$ stays within 0.02 N of zero
at t = 0.3 s in all three runs.

**Body-rate envelope.** The MHE certificate holds for $`\lvert\omega_i\rvert \le 2`$ rad/s.
The MPC keeps a soft margin, $`0.85\cdot\omega_{\max}`$. On the Simscape plant the true
rate peaks at 1.80 rad/s (EKF) and 1.81 rad/s (MHE), slightly above the Python runs
(1.72 / 1.74) and inside the envelope. Over 20 sensor seeds on the Python plant the
peaks lie in 1.72–1.83 rad/s (EKF) and 1.73–1.79 rad/s (MHE)
([Stage 4b](stage4b_mhe.md#8-limitations-and-open-points)). An earlier version, with the
first-order thrust lag in the models and plain RTI, reached 2.23 rad/s here (the MHE's
hard bound clipped its estimate to 2.00) and 2.45 rad/s in a Python EKF run with seed 43.

**Computation time is not comparable here.** While MATLAB runs on the same machine
(blocking TCP read in `CosimIO`, Simscape solver between the exchanges), every Python
solve takes 2–3× longer:

| | Python run | co-simulation |
|---|---:|---:|
| EKF mean | 0.37 ms | 1.05 ms |
| MHE mean | 15.3 ms | 36.1 ms |
| MHE p99 | 23.5 ms | 63.0 ms |
| MPC mean | 3.9–4.3 ms | 9.0–9.7 ms |

In the co-simulation the MHE exceeds 50 ms in 9 % of the steps.

The lock step does not let the plant advance while Python computes. These times
therefore do not change the closed loop, but they say nothing about real-time
capability. The Python-only figures in [stage4b_mhe.md](stage4b_mhe.md) remain the
reference.

## 5. Running

```bash
QUAD_PLOTS=none ./run.sh cosim/simulate_stage1.py          # → results/cosim/stage1/
QUAD_PLOTS=none ./run.sh cosim/simulate_stage4.py          # EKF and MHE → results/cosim/stage4/
QUAD_PLOTS=none ./run.sh cosim/simulate_stage4.py mhe      # one estimator
```

MATLAB is found as `matlab.exe` on the PATH inherited by WSL, or through `$QUAD_MATLAB`.
The Stage 4 comparison reads the saved Python runs (`results/stage4a_ekf/`,
`results/stage4b_mhe/`), so run `stage4_estimation/simulate_ekf.py` / `simulate_mhe.py` first.
