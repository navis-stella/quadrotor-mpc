"""
export_reference.py -- reference trajectory from quadrotor_model.py for the
Simscape comparison.  Run inside the acados env (WSL):

    python simscape_plant/export_reference.py          # writes ref_rotor.csv

ref_rotor.csv: rotor plant, thrust COMMAND as input (17 states [x; Omega]) -> quadrotor.slx
Columns: t, u1..u4, x (17). The same piecewise-constant input (Ts = 10 ms) is
applied by Simscape (ZOH); compare_plant.m reads this file.
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)          # repo root (contains core/)
sys.path.insert(0, ROOT); os.chdir(ROOT)
from core import quadrotor_model as qm

TS, T_END = 0.01, 2.0
N = int(round(T_END / TS))

def u_profile(k):
    """Command for step k, around hover. Excites roll, climb, yaw."""
    t = k * TS
    u = np.full(4, qm.f_hover)
    if 0.2 <= t < 0.3: u[1] += 0.4; u[3] -= 0.4            # roll
    if 0.5 <= t < 0.7: u += 0.3                            # climb
    if 0.9 <= t < 1.1: u[[1, 3]] += 0.25; u[[0, 2]] -= 0.25  # yaw
    if 1.3 <= t < 1.4: u[0] += 0.4; u[2] -= 0.4            # pitch
    return u

def write(name, x_hist, u_hist):
    t = np.arange(len(x_hist)) * TS
    u_pad = np.vstack([u_hist, u_hist[-1]])
    np.savetxt(os.path.join(HERE, name), np.column_stack([t, u_pad, x_hist]), delimiter=',',
               header='t,u1..u4,x...', comments='')
    print('wrote', name, x_hist.shape)

# ---- rotor plant (acados) --------------------------------------
plant = qm.create_rotor_plant(TS)
x = qm.rotor_plant_hover_state(); xs = [x.copy()]; us = []
for k in range(N):
    u = u_profile(k); us.append(u)
    plant.set('x', x); plant.set('u', u); plant.set('p', np.zeros(qm.ND))
    plant.solve(); x = qm.quat_normalize(plant.get('x')); xs.append(x.copy())
write('ref_rotor.csv', np.array(xs), np.array(us))
