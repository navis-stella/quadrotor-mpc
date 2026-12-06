"""
simscape_link.py — Simscape Plant over a Lock-Step TCP Link
===========================================================
SimscapePlant has the interface of core.plant.RotorPlant, but the plant is
simscape_plant/quadrotor.slx running in MATLAB on Windows, while Python (the
controller, acados) runs in WSL.

    Python (WSL)  TCP server 127.0.0.1:port  ←→  MATLAB (Windows)  quadrotor.slx
                                                 block cosim_io (CosimIO.m), client

WSL forwards Windows' localhost to sockets listening in WSL, so the block
connects to 127.0.0.1. reset() starts MATLAB itself:
    matlab -sd <simscape_plant> -batch "cosim_run(t_stop, h, port, d)"
(executable: $QUAD_MATLAB, default matlab.exe on the PATH WSL inherits).

Lock step, exchange period h = Ts / n_sub, t_k = k·h:
    MATLAB → Python   [t_k; y_meas (10); x_true (17)]   28 doubles, little endian
    Python → MATLAB   [cmd; f_cmd (4)]                    5 doubles
    cmd = 0: hold f_cmd on [t_k, t_k+1),  cmd = 1: stop (sent by close()).
f_cmd at t_k is computed from the state at t_k (zero computation delay, as in
the Python loop); Simulink holds it (ZOH), the plant is continuous in between.

    y_meas  = [p; q; ω]        quadrotor/sensors (mocap + gyro, noise, delay)
    x_true  = [p; v; q; ω; Ω]  the true state, rotor speeds in rad/s

Both quaternions are returned with qw ≥ 0 (Simscape's Transform Sensor gives
either sign).
"""

import os
import socket
import struct
import subprocess
import time

import numpy as np

from core.quadrotor_model import NXM, NY

HERE       = os.path.dirname(os.path.abspath(__file__))
PLANT_DIR  = os.path.join(os.path.dirname(HERE), 'simscape_plant')
N_OBS      = 1 + NY + NXM            # 28 doubles
OBS_FMT    = '<%dd' % N_OBS
CMD_FMT    = '<5d'
IDX_Q_X    = slice(6, 10)            # q in x_true
IDX_Q_Y    = slice(3, 7)             # q in y_meas


def _qw_positive(v: np.ndarray, idx: slice) -> np.ndarray:
    if v[idx][0] < 0.0:
        v[idx] = -v[idx]
    return v


def _windows_path(path: str) -> str:
    return subprocess.run(['wslpath', '-w', path], check=True,
                          capture_output=True, text=True).stdout.strip()


class SimscapePlant:
    """
    Args:
        Ts:       control sample time [s]
        n_sub:    exchanges per sample (logging rate Ts / n_sub)
        t_end:    last exchange time [s] (the closed loop's n_sim · Ts)
        port:     TCP port
        d:        constant disturbance [d_f (World); d_tau (body)] (6), as
                  RotorPlant's d; block 'disturbance' in quadrotor.slx
        matlab:   MATLAB executable (default $QUAD_MATLAB or 'matlab.exe')
        connect_timeout: MATLAB start + model compile [s]

    After reset/step:
        self.t, self.y   time and y_meas of the latest exchange
        self.Y_sub       y_meas at the substep ends of the last step (n_sub, 10)
    """

    def __init__(self, Ts: float, n_sub: int, t_end: float, port: int = 50007,
                 d: np.ndarray | None = None, matlab: str | None = None,
                 connect_timeout: float = 600.0):
        self.Ts, self.n_sub, self.t_end, self.port = Ts, n_sub, t_end, port
        self.h       = Ts / n_sub
        self.d       = np.zeros(6) if d is None else np.asarray(d, dtype=float)
        self.matlab  = matlab or os.environ.get('QUAD_MATLAB', 'matlab.exe')
        self.connect_timeout = connect_timeout
        self._srv = self._conn = self._proc = None
        self._u_last = np.zeros(4)
        self.t, self.y, self.Y_sub = 0.0, None, None

    # ---- connection ---------------------------------------------------------
    def _start(self):
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(('127.0.0.1', self.port))
        self._srv.listen(1)
        self._srv.settimeout(1.0)

        # stop half an exchange after t_end: the exchange at t_end surely happens,
        # no later one does
        cmd = 'cosim_run(%r, %r, %d, [%s])' % (self.t_end + 0.5 * self.h, self.h, self.port,
                                              ' '.join(repr(float(v)) for v in self.d))
        print(f'Starting MATLAB: {cmd}')
        self._proc = subprocess.Popen([self.matlab, '-sd', _windows_path(PLANT_DIR),
                                       '-batch', cmd])
        t0 = time.time()
        while True:
            try:
                self._conn, _ = self._srv.accept()
                break
            except socket.timeout:
                if self._proc.poll() is not None:
                    raise RuntimeError(f'MATLAB exited ({self._proc.returncode}) '
                                       'before connecting')
                if time.time() - t0 > self.connect_timeout:
                    raise TimeoutError('quadrotor.slx did not connect')
        self._conn.settimeout(120.0)
        self._conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f'Simscape connected after {time.time() - t0:.0f} s.')

    def _recv(self) -> np.ndarray:
        n = struct.calcsize(OBS_FMT)
        buf = bytearray()
        while len(buf) < n:
            chunk = self._conn.recv(n - len(buf))
            if not chunk:
                raise ConnectionError('Simscape closed the connection')
            buf.extend(chunk)
        obs = np.array(struct.unpack(OBS_FMT, buf))
        self.t = obs[0]
        self.y = _qw_positive(obs[1:1 + NY], IDX_Q_Y)
        return _qw_positive(obs[1 + NY:], IDX_Q_X)

    def _send(self, cmd: float, f_cmd: np.ndarray):
        self._conn.sendall(struct.pack(CMD_FMT, cmd, *np.asarray(f_cmd, dtype=float)))

    # ---- plant interface ------------------------------------------------------
    def reset(self, x0: np.ndarray | None = None) -> np.ndarray:
        """Start MATLAB and return the plant state at t = 0 (set in quadrotor.slx,
        x0 is only checked against it)."""
        self._start()
        x = self._recv()
        if x0 is not None and np.max(np.abs(x - x0)) > 1e-6:
            print(f'  note: Simscape x(0) differs from x0 by {np.max(np.abs(x - x0)):.2e}')
        return x

    def step(self, f_cmd: np.ndarray) -> np.ndarray:
        X_sub = np.zeros((self.n_sub, NXM))
        Y_sub = np.zeros((self.n_sub, NY))
        for j in range(self.n_sub):
            self._send(0.0, f_cmd)
            X_sub[j] = self._recv()
            Y_sub[j] = self.y
        self._u_last = np.array(f_cmd, dtype=float)
        self.Y_sub = Y_sub
        return X_sub

    def close(self):
        """Stop the simulation and wait for MATLAB to exit."""
        if self._conn is not None:
            try:
                self._send(1.0, self._u_last)
            except OSError:
                pass
            self._conn.close()
        if self._srv is not None:
            self._srv.close()
        if self._proc is not None:
            try:
                rc = self._proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                rc = 'killed'
            if rc != 0:
                print(f'  warning: MATLAB exit status {rc}')
        self._conn = self._srv = self._proc = None
