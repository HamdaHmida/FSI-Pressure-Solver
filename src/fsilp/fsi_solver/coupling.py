"""Partitioned FSI coupling accelerators: Aitken relaxation and IQN-ILS.

Solves the fixed-point problem d = S(F(d)) on the fluid-structure interface, with
residual r(d) = d_tilde - d, where d_tilde = S(F(d)).

References:
  - U. Kuettler & W. A. Wall, Comput. Mech. 43(1):61-72, 2008 (Aitken dynamic relaxation).
  - J. Degroote, K.-J. Bathe & J. Vierendeels, Comput. Struct. 87(11-12):793-801, 2009 (IQN-ILS).
"""

from __future__ import annotations

from collections import deque

import numpy as np


class AitkenCoupler:
    """Dynamic Aitken under-relaxation for partitioned FSI sub-iterations."""

    def __init__(
        self,
        omega_init: float = 0.25,
        omega_min: float = 0.01,
        omega_max: float = 1.0,
    ) -> None:
        self.omega_init = float(omega_init)
        self.omega_min = float(omega_min)
        self.omega_max = float(omega_max)
        self.omega = self.omega_init
        self._r_prev: np.ndarray | None = None

    def start_time_step(self) -> None:
        self._r_prev = None
        # Carry over a mildly clamped omega from previous step for faster warm-start
        self.omega = float(np.clip(self.omega, self.omega_min, min(self.omega_max, 0.8)))

    def update(self, d_k: np.ndarray, d_tilde: np.ndarray) -> tuple[np.ndarray, float]:
        r_k = d_tilde - d_k
        if self._r_prev is not None:
            dr = r_k - self._r_prev
            denom = float(np.dot(dr, dr))
            if denom > 1e-30:
                self.omega = -self.omega * float(np.dot(self._r_prev, dr)) / denom
                self.omega = float(np.clip(self.omega, self.omega_min, self.omega_max))
        else:
            self.omega = self.omega_init
        self._r_prev = r_k.copy()
        d_next = d_k + self.omega * r_k
        return d_next, float(np.linalg.norm(r_k))


class IQNILSCoupler:
    """Interface Quasi-Newton with Inverse Least Squares (Degroote et al. 2009).

    Supports reuse of secant pairs from the last ``q_reuse`` time steps and QR1 filtering
    to drop near-collinear columns cleanly.
    """

    def __init__(
        self,
        omega_init: float = 0.25,
        q_reuse: int = 2,
        filter_eps: float = 1e-3,
        max_cols: int = 25,
    ) -> None:
        self.omega_init = float(omega_init)
        self.q_reuse = int(q_reuse)
        self.filter_eps = float(filter_eps)
        self.max_cols = int(max_cols)

        # Past-step secant buffers: each element is (V_step, W_step)
        self._past_V: deque[list[np.ndarray]] = deque(maxlen=max(self.q_reuse, 0))
        self._past_W: deque[list[np.ndarray]] = deque(maxlen=max(self.q_reuse, 0))
        self._cur_V: list[np.ndarray] = []
        self._cur_W: list[np.ndarray] = []
        self._r_prev: np.ndarray | None = None
        self._d_tilde_prev: np.ndarray | None = None

    def start_time_step(self) -> None:
        if self.q_reuse > 0 and self._cur_V:
            self._past_V.append(self._cur_V)
            self._past_W.append(self._cur_W)
        self._cur_V = []
        self._cur_W = []
        self._r_prev = None
        self._d_tilde_prev = None

    def _assemble_VW(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        cols_V: list[np.ndarray] = list(self._cur_V)
        cols_W: list[np.ndarray] = list(self._cur_W)
        for pV, pW in zip(reversed(self._past_V), reversed(self._past_W), strict=True):
            cols_V.extend(pV)
            cols_W.extend(pW)
            if len(cols_V) >= self.max_cols:
                break
        if not cols_V:
            return None, None
        V = np.column_stack(cols_V[: self.max_cols])
        W = np.column_stack(cols_W[: self.max_cols])
        return V, W

    def _qr_filter(self, V: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """QR1 column filter: keep columns with sufficient orthogonal component."""
        _, m = V.shape
        keep: list[int] = []
        Q_cols: list[np.ndarray] = []
        for j in range(m):
            v = V[:, j].copy()
            v_norm0 = float(np.linalg.norm(v))
            if v_norm0 <= 1e-14:
                continue
            for q in Q_cols:
                v -= np.dot(q, v) * q
            v_norm = float(np.linalg.norm(v))
            if v_norm > self.filter_eps * v_norm0:
                Q_cols.append(v / v_norm)
                keep.append(j)
        if not keep:
            return V[:, :0], W[:, :0]
        return V[:, keep], W[:, keep]

    def update(self, d_k: np.ndarray, d_tilde: np.ndarray) -> tuple[np.ndarray, float]:
        r_k = d_tilde - d_k
        r_norm = float(np.linalg.norm(r_k))

        if self._r_prev is not None and self._d_tilde_prev is not None:
            # Prepend newest secant pair so newest info has priority in QR filtering
            self._cur_V.insert(0, r_k - self._r_prev)
            self._cur_W.insert(0, d_tilde - self._d_tilde_prev)

        self._r_prev = r_k.copy()
        self._d_tilde_prev = d_tilde.copy()

        V, W = self._assemble_VW()
        if V is None or V.shape[1] == 0:
            return d_k + self.omega_init * r_k, r_norm

        Vf, Wf = self._qr_filter(V, W)
        if Vf.shape[1] == 0:
            return d_k + self.omega_init * r_k, r_norm

        # Solve min || Vf c + r_k ||_2 via truncated SVD least squares
        c, *_ = np.linalg.lstsq(Vf, -r_k, rcond=1e-4)
        d_next = d_tilde + Wf @ c
        # Safeguard against ill-conditioned quasi-Newton overshoot spikes
        step_norm = float(np.linalg.norm(d_next - d_k))
        if not np.isfinite(step_norm) or step_norm > 4.0 * max(r_norm, 1e-12):
            d_next = d_k + self.omega_init * r_k
        return d_next, r_norm
