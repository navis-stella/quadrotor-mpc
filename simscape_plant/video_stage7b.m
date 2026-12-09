function video_stage7b(out_file, opts)
% video_stage7b  Chase-camera video of the Stage 7b co-simulation (MATLAB graphics).
%
%   video_stage7b                         -> results/cosim/stage7b/stage7b_chase.mp4
%   video_stage7b(out_file)
%   video_stage7b(out_file, struct('fps', 30, 'size', [1280 720], 'show', true))
%   video_stage7b(out_file, struct('t', [6 11 17]))     % preview frames only
%
% Draws the logged Simscape run of cosim/simulate_stage7.py (via
% results/cosim/stage7b/replay.mat from cosim/export_replay.py) with a camera
% that follows the quadrotor from behind:
%   thin blue line    the reference helix (it runs through every pillar)
%   green dots        the MPC's predicted positions of the current solve (N = 20, 1 s)
%   orange line       the flown path so far
%   red pillars       the three obstacles; dashed ring = constraint circle
%                     rho + r_drone + delta at the quadrotor's height
%   info panel        gap = drone ball (r = 0.25 m) to the nearest pillar surface,
%                     'gap in plan' its minimum over the 1 s prediction; avoid = YES
%                     while that is below 0.25 m (a pillar shapes the plan)
% The drone geometry is the one of quadrotor.slx / quadrotor_viz.slx
% (quad_params.m); the propellers turn at Omega / PROP_SCALE so they do not
% alias on video. Nothing is simulated here.
%
% Runs without a display (matlab -batch): the figure stays invisible.

here = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(out_file)
    out_file = fullfile(here, '..', 'results', 'cosim', 'stage7b', 'stage7b_chase.mp4');
end
o = struct('fps', 30, 'size', [1280 720], 'show', false, 'prop_scale', 50, ...
           'back', 1.35, 'up', 0.55, 'ahead', 1.0, 'view_angle', 60, 'tau_cam', 0.6, ...
           'near', 0.3, 't', []);
if nargin >= 2, for f = fieldnames(opts)', o.(f{1}) = opts.(f{1}); end, end

P = geometry(here);
D = load(fullfile(here, '..', 'results', 'cosim', 'stage7b', 'replay.mat'));
Ts   = D.viz_quat(2,1) - D.viz_quat(1,1);
t_end = D.viz_t_end;
has_pred = isfield(D, 'viz_pred');
if ~has_pred, warning('video_stage7b:pred', 'replay.mat has no viz_pred: no predictions drawn'); end

% ---------------- figure + scene -------------------------------------------
bg  = [0.11 0.08 0.20];
fig = figure('Visible', onoff(o.show), 'Color', bg, 'Units', 'pixels', ...
             'Position', [50 50 o.size], 'MenuBar', 'none', 'ToolBar', 'none', ...
             'GraphicsSmoothing', 'on', 'InvertHardcopy', 'off');
ax = axes(fig, 'Position', [0 0 1 1], 'Color', bg, 'Clipping', 'off', ...
          'DataAspectRatio', [1 1 1], 'Projection', 'perspective', 'Visible', 'off');
hold(ax, 'on');
axis(ax, [-12 12 -12 12 -0.1 D.viz_z_top + 1]);

checkerboard(ax, 12, 1.0, [0.19 0.13 0.32], [0.23 0.16 0.38]);
% Geometry that can come close to or behind the camera is re-masked every frame
% (MATLAB projects points behind a perspective camera onto the screen).
pil = gobjects(1, size(D.viz_pillars, 1)); pil0 = cell(size(pil));
for j = 1:size(D.viz_pillars, 1)
    c = D.viz_pillars(j,:);
    [X, Y, Z] = cylinder(c(3)*ones(1, 29), 48);
    pil0{j} = {X + c(1), Y + c(2), Z*D.viz_z_top};
    pil(j) = surf(ax, pil0{j}{:}, 'FaceColor', [0.95 0.18 0.18], ...
                  'FaceAlpha', 0.35, 'EdgeColor', 'none', 'FaceLighting', 'gouraud');
end
th = linspace(0, 2*pi, 97);
ring = gobjects(1, numel(D.viz_r_safe));
for j = 1:numel(D.viz_r_safe)
    ring(j) = plot3(ax, D.viz_pillars(j,1) + D.viz_r_safe(j)*cos(th), ...
                        D.viz_pillars(j,2) + D.viz_r_safe(j)*sin(th), zeros(size(th)), ...
                    '--', 'Color', [1 0.45 0.45], 'LineWidth', 1.0);
end
path = plot3(ax, D.viz_path_full(:,1), D.viz_path_full(:,2), D.viz_path_full(:,3), ...
             'Color', [0.30 0.62 1.00], 'LineWidth', 1.6);
trail  = plot3(ax, NaN, NaN, NaN, 'Color', [1.00 0.55 0.25], 'LineWidth', 1.3);
pred   = plot3(ax, NaN, NaN, NaN, 'o', 'MarkerSize', 5, 'MarkerFaceColor', [0.35 1 0.35], ...
               'MarkerEdgeColor', [0.10 0.55 0.10], 'LineStyle', 'none');
refpt  = plot3(ax, NaN, NaN, NaN, 'o', 'MarkerSize', 7, 'MarkerFaceColor', [0.30 0.62 1.00], ...
               'MarkerEdgeColor', 'w', 'LineStyle', 'none');
shadow = patch(ax, 0.22*cos(th), 0.22*sin(th), 0.004*ones(size(th)), 'k', ...
               'FaceAlpha', 0.35, 'EdgeColor', 'none');
[body, props] = drone(ax, P);
light(ax, 'Position', [2 -3 6], 'Style', 'infinite');
light(ax, 'Position', [-3 2 4], 'Style', 'infinite', 'Color', [0.35 0.35 0.45]);
lighting(ax, 'gouraud');

hud = annotation(fig, 'textbox', [0.008 0.66 0.40 0.33], 'Interpreter', 'none', ...
    'FontName', 'Consolas', 'FontSize', 13, 'Color', [0.92 0.92 0.95], ...
    'BackgroundColor', [0 0 0], 'FaceAlpha', 0.45, 'EdgeColor', 'none', 'Margin', 8);
annotation(fig, 'textbox', [0.008 0.008 0.30 0.13], 'Interpreter', 'tex', ...
    'FontName', 'Consolas', 'FontSize', 11, 'Color', [0.92 0.92 0.95], ...
    'BackgroundColor', [0 0 0], 'FaceAlpha', 0.45, 'EdgeColor', 'none', 'Margin', 6, ...
    'String', {'\color[rgb]{0.30,0.62,1.00}\bf\fontsize{13}\cdot\cdot\cdot\rm\color{white} reference helix', ...
               '\color[rgb]{0.35,1.00,0.35}\bf\fontsize{13}\bullet\rm\color{white} MPC prediction (1 s)', ...
               '\color[rgb]{1.00,0.55,0.25}\bf\fontsize{13}\cdot\cdot\cdot\rm\color{white} flown path (Simscape)', ...
               '\color[rgb]{1.00,0.45,0.45}\bf\fontsize{13}- -\rm\color{white} pillar + safety circle'});

% ---------------- signals on the video time grid ---------------------------
t  = (0:1/o.fps:t_end)';
if ~isempty(o.t), t = o.t(:); end                            % preview: only these times
tx = D.viz_quat(:,1);
p  = interp1(tx, D.viz_pose(:,2:4), t);
q  = D.viz_quat(:,2:5);
for k = 2:size(q,1), if dot(q(k,:), q(k-1,:)) < 0, q(k,:) = -q(k,:); end, end
q  = interp1(tx, q, t);  q = q ./ vecnorm(q, 2, 2);
th_prop = interp1(D.viz_prop(:,1), D.viz_prop(:,2:5), t) .* (-P.motor_spin / o.prop_scale);
p_r = interp1(D.viz_ref(:,1), D.viz_ref(:,2:4), t);
kk  = min(floor(t / Ts + 1e-9) + 1, size(D.viz_hud, 1));       % solve in effect at t

% camera heading: direction of the reference velocity, low-pass filtered
v_r = gradient(D.viz_path_full(:,1:2)', Ts)';
psi_r = atan2(v_r(:,2), v_r(:,1));
spd = vecnorm(v_r, 2, 2);
first = find(spd > 0.3, 1);
psi_r(1:first) = psi_r(first);
psi_r = unwrap(psi_r);
tf  = (0:1/o.fps:t_end)';                                    % filter on the full frame grid
psi = interp1(D.viz_ref(:,1), psi_r, tf);
a = 1 - exp(-1 / (o.fps * o.tau_cam));
for k = 2:numel(psi), psi(k) = psi(k-1) + a*(psi(k) - psi(k-1)); end
psi = interp1(tf, psi, t);

vw = VideoWriter(out_file, 'MPEG-4');
vw.FrameRate = o.fps; vw.Quality = 95;
open(vw);
sz = [];
for i = 1:numel(t)
    R = quat2R(q(i,:));
    body.Matrix = [R p(i,:)'; 0 0 0 1];
    for m = 1:4
        props(m).Matrix = makehgtform('translate', P.prop_pos(m,:), 'zrotate', th_prop(i,m));
    end
    k = kk(i);
    h = [cos(psi(i)) sin(psi(i)) 0];
    cp = p(i,:) - o.back*h + [0 0 o.up];
    ct = p(i,:) + o.ahead*h - [0 0 0.15];
    fw = (ct - cp) / norm(ct - cp);
    seen = @(P) (P - cp)*fw' > o.near;                     % in front of the camera

    n_tr = find(tx <= t(i), 1, 'last');
    setmasked(trail, [D.viz_pose(1:n_tr,2:4); p(i,:)], seen);
    setmasked(path, D.viz_path_full, seen);
    if has_pred
        setmasked(pred, squeeze(D.viz_pred(k, 2:end, :)), seen);
    end
    setmasked(refpt, p_r(i,:), seen);
    setmasked(shadow, [p(i,1) + 0.22*cos(th') p(i,2) + 0.22*sin(th') 0.004*ones(numel(th),1)], seen);
    for j = 1:numel(ring)
        setmasked(ring(j), [D.viz_pillars(j,1) + D.viz_r_safe(j)*cos(th') ...
                            D.viz_pillars(j,2) + D.viz_r_safe(j)*sin(th') p(i,3)*ones(numel(th),1)], seen);
    end
    for j = 1:numel(pil)
        Z = pil0{j}{3}; m = ~reshape(seen([pil0{j}{1}(:) pil0{j}{2}(:) Z(:)]), size(Z));
        Z(m) = NaN; pil(j).ZData = Z;
    end

    campos(ax, cp); camtarget(ax, ct); camup(ax, [0 0 1]); camva(ax, o.view_angle);

    H = D.viz_hud(k,:);
    hud.String = {'Stage 7b  NMPC + DCBF obstacle avoidance', ...
                  'plant: Simscape (co-simulation)', ...
                  sprintf('t           %6.2f s', t(i)), ...
                  sprintf('speed       %6.2f m/s', H(4)), ...
                  sprintf('|p - p_ref| %6.3f m', H(2)), ...
                  sprintf('gap now     %6.3f m', H(3)), ...
                  sprintf('gap in plan %6.3f m  (>= 0.05)', H(6)), ...
                  sprintf('max |omega| %6.2f rad/s', H(5)), ...
                  sprintf('avoid       %s', yesno(H(6) < 0.25))};
    drawnow;
    fr = getframe(fig);
    if isempty(sz), sz = size(fr.cdata); end
    writeVideo(vw, fr.cdata(1:sz(1), 1:sz(2), :));
end
close(vw);
if ~o.show, close(fig); end
fprintf('video_stage7b: wrote %s (%d frames, %.1f s)\n', out_file, numel(t), t(end));
end

% ======================== geometry =========================================
function P = geometry(here)
    evalc('run(fullfile(here, ''quad_params.m''))');           % L, hub_xs, arm_w, ... (quiet)
    P.L = L; P.hub_xs = hub_xs; P.hub_h = hub_dim(3); P.arm_w = arm_w; P.arm_psi = arm_psi;
    P.motor_pos = motor_pos; P.prop_r = prop_r; P.prop_h = prop_h; P.motor_spin = motor_spin;
    P.motor_r = 0.014; P.motor_h = 0.016;
    P.prop_pos = motor_pos + [0 0 arm_w/2 + P.motor_h + prop_h];
    xs = prop_r*[1 0.95 0.80 0.55 0.30 0.12];               % two-blade outline (as quadrotor_viz)
    hw = [0.003 0.006 0.009 0.010 0.008 0.006];
    P.blade = [xs' hw'; -fliplr(xs)' fliplr(hw)'; -xs' -hw'; fliplr(xs)' -fliplr(hw)'];
end

function [body, props] = drone(ax, P)
    body = hgtransform(ax);
    grey = [0.78 0.79 0.82];
    extrude(body, P.hub_xs, -P.hub_h/2, P.hub_h/2, [0.20 0.45 0.90]);
    for i = 1:4
        c = P.motor_pos(i,:)/2; ps = P.arm_psi(i);
        box(body, c, [P.L P.arm_w P.arm_w], ps, [0.25 0.25 0.28]);
        [X, Y, Z] = cylinder(P.motor_r, 24);
        surf(X + P.motor_pos(i,1), Y + P.motor_pos(i,2), ...
             Z*P.motor_h + P.arm_w/2 + P.motor_pos(i,3), 'Parent', body, ...
             'FaceColor', grey, 'EdgeColor', 'none');
        patch('XData', X(2,:) + P.motor_pos(i,1), 'YData', Y(2,:) + P.motor_pos(i,2), ...
              'ZData', (P.motor_h + P.arm_w/2)*ones(1, size(X,2)), 'Parent', body, ...
              'FaceColor', grey, 'EdgeColor', 'none');
    end
    props = gobjects(1, 4);
    for i = 1:4
        props(i) = hgtransform(body);
        col = [0.85 0.86 0.90]; if i == 1, col = [1.00 0.50 0.15]; end   % M1 = front
        extrude(props(i), P.blade, -P.prop_h/2, P.prop_h/2, col);
    end
end

function extrude(parent, xy, z0, z1, col)
    n = size(xy, 1);
    V = [xy z0*ones(n,1); xy z1*ones(n,1)];
    side = [(1:n)' [2:n 1]' [n+2:2*n n+1]' (n+1:2*n)'];
    patch('Parent', parent, 'Vertices', V, 'Faces', side, 'FaceColor', col, 'EdgeColor', 'none');
    patch('Parent', parent, 'Vertices', V, 'Faces', [1:n; n+1:2*n], 'FaceColor', col, 'EdgeColor', 'none');
end

function box(parent, c, dims, psi_deg, col)
    [X, Y] = meshgrid([-1 1]*dims(1)/2, [-1 1]*dims(2)/2);
    xy = [X(:) Y(:)]; xy = xy([1 2 4 3], :);                 % rectangle, counter-clockwise
    R = [cosd(psi_deg) -sind(psi_deg); sind(psi_deg) cosd(psi_deg)];
    xy = (R*xy')' + c(1:2);
    extrude(parent, xy, c(3) - dims(3)/2, c(3) + dims(3)/2, col);
end

function checkerboard(ax, half, tile, c1, c2)
    e = -half:tile:half; n = numel(e) - 1;
    V = zeros(0, 3); F1 = zeros(0, 4); F2 = zeros(0, 4);
    for a = 1:n
        for b = 1:n
            k = size(V, 1);
            V = [V; e(a) e(b) 0; e(a+1) e(b) 0; e(a+1) e(b+1) 0; e(a) e(b+1) 0]; %#ok<AGROW>
            if mod(a + b, 2), F1(end+1,:) = k + (1:4); else, F2(end+1,:) = k + (1:4); end %#ok<AGROW>
        end
    end
    patch(ax, 'Vertices', V, 'Faces', F1, 'FaceColor', c1, 'EdgeColor', [0.35 0.30 0.55], 'LineWidth', 0.5, 'FaceLighting', 'none');
    patch(ax, 'Vertices', V, 'Faces', F2, 'FaceColor', c2, 'EdgeColor', [0.35 0.30 0.55], 'LineWidth', 0.5, 'FaceLighting', 'none');
end

% ======================== small helpers ====================================
function R = quat2R(q)
    w = q(1); x = q(2); y = q(3); z = q(4);
    R = [1-2*(y^2+z^2) 2*(x*y-w*z) 2*(x*z+w*y);
         2*(x*y+w*z) 1-2*(x^2+z^2) 2*(y*z-w*x);
         2*(x*z-w*y) 2*(y*z+w*x) 1-2*(x^2+y^2)];
end

function setmasked(h, P, seen)
    P(~seen(P), :) = NaN;                                   % NaN breaks the line / hides the face
    set(h, 'XData', P(:,1), 'YData', P(:,2), 'ZData', P(:,3));
end

function s = onoff(b), if b, s = 'on'; else, s = 'off'; end, end
function s = yesno(b), if b, s = 'YES'; else, s = 'no'; end, end
