"""
plant.py — Closed-Loop Plant Interface
======================================
One control sample of the plant, independent of what simulates it. A closed
loop that takes a `plant` object runs unchanged on the Python rotor-speed
plant (RotorPlant, here) or on the Simscape plant (cosim.simscape_link.SimscapePlant).

Interface:
    x0    = plant.reset(x0)     start; returns the actual initial state [x; Ω] (17,)
    X_sub = plant.step(f_cmd)   hold f_cmd for one sample Ts → states at the
                                n_sub substep ends, (n_sub, 17); X_sub[-1] = x(t + Ts)
    plant.close()               release the simulator (no-op here)
    plant.n_sub                 substeps per sample (logging rate Ts / n_sub)

States are [x (13); Ω (4)] with rotor speeds Ω in rad/s and qw ≥ 0.
"""

import numpy as np

from core.quadrotor_model import create_rotor_plant, quat_normalize, ND


class RotorPlant:
    """The Python rotor-speed plant (create_rotor_plant), n_sub RK4 calls per sample."""

    def __init__(self, Ts: float, n_sub: int, d: np.ndarray | None = None):
        self.n_sub = n_sub
        self._sim  = create_rotor_plant(Ts / n_sub)
        self._sim.set('p', np.zeros(ND) if d is None else d)
        self._x    = None

    def reset(self, x0: np.ndarray) -> np.ndarray:
        self._x = np.array(x0, dtype=float, copy=True)
        return self._x.copy()

    def step(self, f_cmd: np.ndarray) -> np.ndarray:
        X_sub = np.zeros((self.n_sub, self._x.size))
        for j in range(self.n_sub):
            self._sim.set('x', self._x)
            self._sim.set('u', f_cmd)
            self._sim.solve()
            self._x  = quat_normalize(self._sim.get('x'))
            X_sub[j] = self._x
        return X_sub

    def close(self):
        pass
