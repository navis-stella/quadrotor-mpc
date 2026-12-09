%% quad_params.m  -- mirrors quadrotor_model.py (all values in SI)
%
% HOW THIS FILE IS LOADED
%   quadrotor : into its MODEL WORKSPACE when the model opens
%                (Model Explorer > quadrotor > Model Workspace, Data source = MATLAB File);
%                airframe.slx reads its parent's workspace.
%
% >>> AFTER EDITING THIS FILE, RELOAD IT IN quadrotor <<<
%   The model workspace keeps the old values until you reload:
%     Model Explorer > quadrotor > Model Workspace > "Reinitialize from Source"
%   or close and reopen the model, or run
%     reload(get_param('quadrotor','ModelWorkspace'))
%   Do not define the run inputs here (u_ts etc.); they come from the base workspace.

% ---- rigid body -------------------------------------------------------
m     = 1.0;        g     = 9.81;      L     = 0.175;
Ixx   = 0.01;       Iyy   = 0.01;      Izz   = 0.02;
c_tau = 0.0036;     % thrust -> reactive torque [m]
f_hover = m*g/4;    F_MAX = 3*f_hover;

% '+' layout, z up. Rows = M1..M4 (front, right, back, left)
motor_pos = [ L 0 0;  0 -L 0;  -L 0 0;  0 L 0 ];
motor_spin = [-1 +1 -1 +1];          % sign of reactive tau_z (= MIXER row 4)

% ---- visual geometry (airframe.slx solids) ---------------------------------
% Only Hub carries mass (Custom inertia: m, [Ixx Iyy Izz] at the body origin).
% Arms are drawn with density 1e-12, i.e. massless for the dynamics; the props
% live in rotor_lib/Rotor (PROP_M, spin inertia J_R).
% Kinematic chain per arm i:  Hub --TA_i--> arm centre --T_i--> mount_i (-> Rotor_i)
%   TA_i : rotate arm_psi(i) about +z, translate motor_pos(i,:)/2 (hub frame)
%   T_i  : translate [L/2 0 0] along the arm (arm frame x = along the arm)
arm_psi = [0 -90 180 90];            % arm direction about +z [deg], rows of motor_pos
assert(max(abs(motor_pos - L*[cosd(arm_psi)' sind(arm_psi)' zeros(4,1)]),[],'all') < 1e-12, ...
       'arm_psi does not match motor_pos');
hub_dim = [0.10 0.10 0.02];          % hub box [x y z]
hub_xs  = hub_dim(1)/sqrt(2)*[1 0; 0 1; -1 0; 0 -1];   % hub cross-section (extrusion along z):
                                     % the hub_dim square turned 45 deg, corners on the arms
arm_w   = 0.014;                     % arm cross-section (square); arm length = L
prop_r  = 0.07;                      % propeller disc radius
prop_h  = 0.004;                     % propeller disc thickness

% ---- rotor model of the python plant (f = k_f*Omega^2, first-order lag) -
TAU_MOTOR = 0.03;
OMEGA_R_MAX = 1300;  OMEGA_R_MIN = 0.1*OMEGA_R_MAX;
K_F = F_MAX/OMEGA_R_MAX^2;           % thrust coefficient  [N s^2]
K_Q = c_tau*K_F;                     % drag-torque coeff.  [N m s^2]
F_MIN = K_F*OMEGA_R_MIN^2;
OMEGA_R_HOVER = sqrt(f_hover/K_F);

% ---- electrical propulsion chain (quadrotor/propulsion) ----------------
% battery (shared bus) -> 4 x ESC (average-value buck, duty d) -> R-L armature
% -> back-EMF -> shaft -> Rotational Multibody Interface -> rotor joint
V_BAT   = 11.1;      % [V]   3S nominal (= open-circuit voltage at full charge)
R_BAT   = 0.02;      % [Ohm] battery internal resistance + wiring
BAT_CAP = 2.2;       % [A h] capacity
BAT_V1  = 10.8;      % [V]   open-circuit voltage at half charge (BAT_CAP/2)
ESC_VCOMP = 1;       % 1: d = V_ref/V_bus (bus-voltage compensation), 0: d = V_ref/V_BAT
ESC_TAU   = 1e-4;    % [s]   duty-command filter (ESC update rate); keeps the solver smooth at input steps
R_M   = 0.20;        % [Ohm] armature resistance
L_M   = 50e-6;       % [H]   armature inductance
K_E   = 0.0075;      % [V s/rad] back-EMF constant  (K_T = K_E in SI)
B_R   = 1e-7;        % [N m s/rad] viscous friction (bearing, stator <-> rotor)
% Rotor+prop inertia chosen so the OPEN-LOOP mechanical time constant at
% hover equals TAU_MOTOR:  tau = J / ( K_E^2/R_M + 2 K_Q Om_hov + B )
% (the compensating ESC holds the motor voltage, so the battery R is not in the loop)
damp_hover = K_E^2/R_M + 2*K_Q*OMEGA_R_HOVER + B_R;
J_R   = TAU_MOTOR*damp_hover;        % ~ 9.1e-6 kg m^2, spin inertia of Prop_i
PROP_M = 1e-6;       % [kg]  rotor mass in the multibody model: negligible, the real rotor mass is lumped in m

% ---- sanity: can the bus reach full throttle? ---------------------------
I_max = (K_Q*OMEGA_R_MAX^2 + B_R*OMEGA_R_MAX)/K_E;
V_need = K_E*OMEGA_R_MAX + R_M*I_max;
assert(V_need < V_BAT - 4*R_BAT*I_max, 'Bus voltage too low for full throttle (%.1f V needed)', V_need);
fprintf('J_R = %.3g kg m^2, full-throttle needs %.1f V of %.1f V\n', J_R, V_need, V_BAT);

% ---- 'motor' helpers -----------------------------------------------------
I_HOVER    = (K_Q*OMEGA_R_HOVER^2 + B_R*OMEGA_R_HOVER)/K_E;   % armature current at hover [A]
rotor_flip = 90*(1 + motor_spin);   % [deg] about x at the mount: 0 = rotor spins +z, 180 = spins -z

% ---- sensors (quadrotor/sensors) -- mirrors core/sensor_simulator.py -----
% y = [p; q; omega] (10), sampled every SENS_TS, + white Gaussian noise
% (MOCAP_NOISE_STD), q renormalized. v and the rotor speeds are NOT measured.
% The sensors are mounted on airframe's 'body' frame inside quadrotor/sensors:
% mocap on 'marker' (MARKER_POS), gyro on 'imu' (IMU_POS) -> y_meas (ym_log);
% pose_true / vel_true / rate_true on 'body' itself -> x_true (x_log).
SENS_TS    = 0.05;   % [s]  = MPC sample time Ts (stage1: T/N = 1/20)
SENS_NOISE = 1;      % 1: noisy, 0: noise-free (= noise_std=None in Python)
SIG_P = 0.01;        % [m]      position     (MOCAP_NOISE_STD['pos'])
SIG_Q = 0.001;       % [-]      quaternion   (MOCAP_NOISE_STD['quat'])
SIG_W = 0.005;       % [rad/s]  body rates   (MOCAP_NOISE_STD['omega'])
SENS_SEED  = 42;     % base seed of the noise sources
SENS_DELAY = 0;      % [samples] measurement latency (dead-time practice)
SENS_Y0 = [0 0 0  1 0 0 0  0 0 0];   % y output during the first SENS_DELAY samples
MARKER_POS = [0 0 0];   % [m] mocap marker frame in the hub frame
IMU_POS    = [0 0 0];   % [m] IMU frame in the hub frame

% ---- input source (Variant Source u_src) ---------------------------------
% 0: u_in (From Workspace u_ts, e.g. compare_plant)
% 1: cosim_io (CosimIO.m, TCP link to the Python controller); cosim_run.m sets
%    COSIM = 1 in the model workspace after loading, with COSIM_TS / COSIM_PORT
COSIM = 0;

% ---- external disturbance (block 'disturbance' on airframe's 'body' frame) --
% Same convention as the Python d = [d_f; d_tau] (core/quadrotor_model.py):
% force in the World frame, torque in the body frame, both constant.
D_F   = [0; 0; 0];   % [N]
D_TAU = [0; 0; 0];   % [N m]
