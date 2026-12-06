classdef CosimIO < matlab.System
% CosimIO  Lock-step TCP link between quadrotor.slx and the Python controller (cosim/).
%
% Block 'cosim_io' in quadrotor.slx (MATLAB System, Interpreted execution), active
% when COSIM == 1 (Variant Source 'u_src'). Python is the TCP server (WSL),
% this block the client; cosim_run.m starts the simulation.
%
% Every sample k (t = k*Period) the block
%   1. sends    [t; y_meas (10); x_true (17)]       28 doubles, little endian
%   2. waits for [cmd; f_cmd (4)]                    5 doubles
%   3. outputs  f_cmd, held until the next sample (ZOH)
% cmd = 0: apply f_cmd, cmd = 1: apply f_cmd and stop the simulation.
%
% Direct feedthrough: f_cmd at t_k is computed from the state at t_k, as in the
% Python loop (no computation delay). The plant has no feedthrough from f_cmd
% to x or y (rotor and motor dynamics), so there is no algebraic loop.

  properties (Nontunable)
    Host       = '127.0.0.1'
    Port       = 50007
    Period     = 0.01      % [s] exchange period (Python: Ts / N_SUB)
    Timeout    = 120       % [s] wait for one reply (MPC solve)
  end

  properties (Access = private)
    sock
    k
  end

  methods (Access = protected)
    function setupImpl(obj)
      obj.sock = tcpclient(obj.Host, obj.Port, 'Timeout', obj.Timeout, ...
                           'ConnectTimeout', 30);
      obj.sock.ByteOrder = 'little-endian';
      obj.k = 0;
    end

    function u = stepImpl(obj, y, x)
      t = obj.k * obj.Period;
      write(obj.sock, [t; double(y(:)); double(x(:))], 'double');
      msg = read(obj.sock, 5, 'double');
      if numel(msg) ~= 5
        error('CosimIO:timeout', 'No reply from the Python controller at t = %.3f s', t);
      end
      u = msg(2:5).';
      if msg(1) == 1
        set_param(bdroot, 'SimulationCommand', 'stop');
      end
      obj.k = obj.k + 1;
    end

    function releaseImpl(obj)
      obj.sock = [];          % closes the connection
    end

    function resetImpl(obj)
      obj.k = 0;
    end

    % ---- sample time and output signal ----------------------------------
    function sts = getSampleTimeImpl(obj)
      sts = createSampleTime(obj, 'Type', 'Discrete', 'SampleTime', obj.Period);
    end
    function n = getNumInputsImpl(~),  n = 2; end
    function n = getNumOutputsImpl(~), n = 1; end
    function sz = getOutputSizeImpl(~),       sz = [4 1]; end
    function dt = getOutputDataTypeImpl(~),   dt = 'double'; end
    function c  = isOutputComplexImpl(~),     c = false; end
    function f  = isOutputFixedSizeImpl(~),   f = true; end
    function [n1, n2] = getInputNamesImpl(~),  n1 = 'y_meas'; n2 = 'x_true'; end
    function n  = getOutputNamesImpl(~),      n = 'f_cmd'; end
  end
end
