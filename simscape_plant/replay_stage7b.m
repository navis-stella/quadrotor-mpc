function replay_stage7b(video_file)
% replay_stage7b  Play back the Stage 7b co-simulation in quadrotor_viz.slx.
%
%   replay_stage7b                    run the replay; Mechanics Explorer opens and
%                                     can play it again, at any speed and view
%   replay_stage7b('stage7b.mp4')     ... then write the replay as an MP4 video
%                                     (MATLAB desktop only: needs the Explorer window)
%
% quadrotor_viz.slx is KINEMATIC: no dynamics are simulated. It moves the
% quadrotor along the logged Simscape run of cosim/simulate_stage7.py:
%   pose   p and attitude (Bushing Joint, R = Rx(a) Ry(b) Rz(c)) every 50 ms
%   props  rotor angle = integral of the rotor speed, slowed down by
%          VIZ_PROP_SCALE for the eye (a real rotor at ~750 rad/s ~ 120 rev/s
%          would alias to a frozen or backwards prop on video)
%   reference  the helix as a Spline + a marker sphere at the reference p_r(t)
%   scene  ground plate + the three pillars of Stage 7 (only in the controller,
%          the plant has none)
% Data: results/cosim/stage7b/replay.mat, written by cosim/export_replay.py.

here = fileparts(mfilename('fullpath'));
evalin('base', sprintf('run(''%s'');', fullfile(here, 'quad_params.m')));     % geometry
data = fullfile(here, '..', 'results', 'cosim', 'stage7b', 'replay.mat');
if ~isfile(data)
    error('replay_stage7b:data', '%s not found: run ./run.sh cosim/export_replay.py first.', data);
end
evalin('base', sprintf('load(''%s'');', data));

% ---- look of the replay (visual only) ------------------------------------
prop_r = evalin('base', 'prop_r');
xs = prop_r*[1 0.95 0.80 0.55 0.30 0.12];          % two-blade outline: half widths along x
hw = [0.003 0.006 0.009 0.010 0.008 0.006];
blade = [ xs' hw';  -fliplr(xs)' fliplr(hw)';      % top edge, right tip -> left tip
          -xs' -hw';  fliplr(xs)' -fliplr(hw)' ];   % bottom edge, left -> right (counter-clockwise)
viz = struct( ...
    'VIZ_PROP_SCALE', 50, ...                 % shown rotor speed = Omega / 50 (hover ~2.4 rev/s)
    'VIZ_TAU', 0.005, ...                     % [s] input filter of the motion signals
    'VIZ_MAX_STEP', 0.01, ...                 % [s] solver step = Explorer frame spacing
    'VIZ_MOTOR_R', 0.014, 'VIZ_MOTOR_H', 0.016, ...
    'VIZ_MARKER_R', 0.04, ...                 % reference point
    'VIZ_GROUND', [7 7 0.02], ...             % ground plate [x y z], top face at z = 0
    'VIZ_PILLAR_OPACITY', 0.9, ...
    'VIZ_PROP_COLOR', [1 0.45 0.10; 0.85 0.85 0.85; 0.85 0.85 0.85; 0.85 0.85 0.85], ...  % M1 (front) orange
    'VIZ_BLADE', blade);
for f = fieldnames(viz)', assignin('base', f{1}, viz.(f{1})); end

mdl = 'quadrotor_viz';
load_system(fullfile(here, [mdl '.slx']));
out = sim(mdl);
if ~isempty(out.ErrorMessage), error(out.ErrorMessage); end
fprintf('replay_stage7b: %.2f s replayed\n', out.tout(end));

if nargin >= 1
    smwritevideo(mdl, video_file, 'PlaybackSpeedRatio', 1, 'FrameRate', 30, ...
                 'VideoFormat', 'mpeg-4');
    % smwritevideo returns at once; the Explorer records the playback and
    % finishes the file while MATLAB is idle (do not block MATLAB until then)
    fprintf(['replay_stage7b: writing %s in the background; it is complete when\n' ...
             '  Mechanics Explorer has played the replay to the end.\n'], video_file);
end
end
