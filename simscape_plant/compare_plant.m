function compare_plant()
% compare_plant: simulate quadrotor.slx with the python ZOH input from ref_rotor.csv
% (export_reference.py) and plot the error of x_log = [p v q omega Omega] against
% the python rotor plant.
evalin('base','quad_params;');
R = readmatrix('ref_rotor.csv');
t = R(:,1);  U = R(:,2:5);  Xref = R(:,6:end);
assignin('base','u_ts', timeseries(U, t));
assignin('base','t_ref', t);
mdl = 'quadrotor';  load_system(mdl);
set_param(mdl,'StopTime',num2str(t(end)));
try
  out = sim(mdl);
catch ME
  disp(getReport(ME)); return
end
if ~isempty(out.ErrorMessage), disp(out.ErrorMessage); end
Xs = out.x_log;
fprintf('x_log raw size: %s (expected %d x %d)\n', mat2str(size(Xs)), numel(t), size(Xref,2));
if ndims(Xs) == 3, Xs = reshape(Xs, [], size(Xs,3))'; end     % [nx x 1 x N] -> N x nx
if size(Xs,2) ~= size(Xref,2)
  error('x_log is %d wide, expected %d. See the diagnostics above.', size(Xs,2), size(Xref,2));
end
sgn = sign(Xs(:,7)); sgn(sgn==0) = 1; Xs(:,7:10) = Xs(:,7:10).*sgn;   % python keeps qw>0
E = Xs - Xref;
names = {'p','v','q','omega','Omega'}; idx = {1:3,4:6,7:10,11:13,14:17};
figure('Name',[mdl ' vs python']);
for i = 1:numel(idx)
  subplot(numel(idx),1,i); plot(t,E(:,idx{i})); grid on; ylabel(['err ' names{i}]);
end
xlabel('t [s]');
fprintf('max |error| per group:\n');
for i = 1:numel(idx), fprintf('  %-6s %.3e\n',names{i},max(abs(E(:,idx{i})),[],'all')); end
end
