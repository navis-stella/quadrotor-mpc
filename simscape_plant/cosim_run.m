function cosim_run(t_end, ts, port)
% cosim_run  Run quadrotor.slx in lock-step with the Python controller.
%
%   cosim_run(t_end, ts, port)
%     t_end  simulation stop time [s]
%     ts     exchange period of the cosim_io block [s] (Python: Ts / N_SUB)
%     port   TCP port of the Python server (WSL, reached as 127.0.0.1)
%
% Normally started by cosim/simscape_link.py (matlab -batch), after the Python
% server listens. COSIM = 1 switches the input of quadrotor.slx from the
% From Workspace block u_in to the cosim_io block (Variant Source u_src).
evalin('base', 'quad_params;');
mdl = 'quadrotor';
load_system(mdl);
mws = get_param(mdl, 'ModelWorkspace');    % COSIM = 0 there (quad_params.m)
assignin(mws, 'COSIM', 1);
assignin(mws, 'COSIM_TS', ts);
assignin(mws, 'COSIM_PORT', port);
set_param(mdl, 'StopTime', num2str(t_end, 17));
out = sim(mdl);
if ~isempty(out.ErrorMessage), error(out.ErrorMessage); end
fprintf('cosim_run: finished at t = %.3f s\n', out.tout(end));
close_system(mdl, 0);    % the COSIM assignments are not saved

end
