"""Measurement constraints: a sensor reading as a function of the points.

The same `C(points, points_prev)` is used both ways:
  - read:    `constraint.read(state)` is the reading the state predicts (state -> obs),
  - enforce: as a constraint it pulls the points towards the measured reading in
             `state.observation` (obs -> state), XPBD-style like any other constraint.

`MeasurementConstraint` is an `AutogradConstraint` whose `target` hook returns
`state.observation[:, obs_index]` instead of the rest value, so `apply` (inherited
unchanged) solves `C(x) = measured reading`. Whether readings are enforced is decided by
which `Simulator` method runs: `step` ignores measurements (prediction / rollout),
`estimate` applies them (state estimation). The compliance `alpha` plays the role of
sensor noise.
"""
from __future__ import annotations

import dataclasses
from typing import Callable, List

from flax import struct
import jax.numpy as jnp
import numpy as np

from tac.constraints.autograd import AutogradConstraint
from tac.constraints.builders import ConstraintBuilder
from tac.core.state import State

DOWN = jnp.array([0.0, 0.0, -1.0])


@struct.dataclass
class MeasurementConstraint(AutogradConstraint):
    obs_index: jnp.ndarray       # (m,) int32 column of state.observation per constraint

    @classmethod
    def create(
            cls,
            state: State,
            points: jnp.ndarray,
            alpha: jnp.ndarray,
            C: Callable,
            obs_index: jnp.ndarray,
            name: str = None,
            angular_wrap: bool = False,
        ) -> MeasurementConstraint:
        n = len(points)
        base = AutogradConstraint.create(
            state, points, alpha, C, rest=jnp.zeros(n), name=name, angular_wrap=angular_wrap,
            learnable=False)
        fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(base)}
        return cls(**fields, obs_index=jnp.asarray(obs_index, dtype=jnp.int32))

    def read(self, state: State) -> jnp.ndarray:
        """(B, m) the readings this state predicts."""
        x = state._get_x(self.idx)                                                  # (B, m, k, 3)
        x_prev = state.x_previous[:, self.idx.reshape(-1)].reshape(x.shape)         # (B, m, k, 3)
        return self.C(x, x_prev)                                                    # (B, m)

    def target(self, state: State) -> jnp.ndarray:
        """(B, m) the measured readings: `apply` drives `C(x)` to these."""
        return state.observation[:, self.obs_index]


class MeasurementBuilder(ConstraintBuilder):
    """ConstraintBuilder for measurements: `add_constraint(points, alpha, obs_index)`.
    (The base class's per-constraint `control` slot carries the observation column.)"""

    def add_constraint(self, points: List[int], alpha: float, obs_index: int):
        return super().add_constraint(points, alpha, control=obs_index)

    def build(self, state: State) -> List[MeasurementConstraint]:
        if not self.constraint_sets[0]['points']:
            return []
        return [
            MeasurementConstraint.create(
                state, cs['points'], cs['alphas'], self.C, obs_index=cs['controls'],
                name=cs['name'], angular_wrap=self.angular_wrap)
            for cs in self.constraint_sets
        ]


# --- IMU gravity --------------------------------------------------------------------------

def gram_schmidt(origin: jnp.ndarray, a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """Orthonormal right-handed frame from three points, (..., 3) each -> (..., 3, 3).

    Row 0 points origin -> a; row 1 is origin -> b with its row-0 part removed; row 2 is
    their cross product. Exact for an undeformed box, and still a proper rotation when
    compliant constraints leave the corners slightly off.
    """
    u = a - origin
    v = b - origin
    e0 = u / jnp.linalg.norm(u, axis=-1, keepdims=True)
    v = v - (v * e0).sum(-1, keepdims=True) * e0
    e1 = v / jnp.linalg.norm(v, axis=-1, keepdims=True)
    e2 = jnp.cross(e0, e1)
    return jnp.stack([e0, e1, e2], axis=-2)


def imu_axes(points: jnp.ndarray, mount: jnp.ndarray) -> jnp.ndarray:
    """(..., 3, 3) frame corners [origin, +axis0, +axis1] -> (..., 3, 3) rows = IMU axes
    in world. `mount` (3, 3): row k = IMU axis k in the corner frame's coordinates."""
    A = gram_schmidt(points[..., 0, :], points[..., 1, :], points[..., 2, :])
    return mount @ A


def imu_mount(corners: np.ndarray, imu_rot: np.ndarray) -> np.ndarray:
    """(3, 3) `mount` from the frame corners (3, 3) and the IMU's world orientation (3, 3,
    columns = its axes), both at the same (build-time) pose."""
    A = np.asarray(gram_schmidt(*(jnp.asarray(c) for c in corners)))
    return np.asarray(imu_rot).T @ A.T          # imu_axis_k = Σ_j mount[k, j] A[j]


class GravityBuilder(MeasurementBuilder):
    """One component (0 = x, 1 = y, 2 = z) of the IMU gravity reading: world down
    (0, 0, -1) in the IMU frame. Points: 3 corners [origin, +axis0, +axis1] of the body
    the IMU sits on. Depends only on corner differences, so it rotates that body without
    translating it, and leaves yaw free.

    Use x and y: z follows from |g| = 1 for tilts under 90° (z alone has no gradient
    when upright, and a noisy reading isn't unit length, so x, y, z can't all hold)."""

    def __init__(self, mount: np.ndarray, component: int, name: str | None = None):
        mount = jnp.asarray(mount, dtype=jnp.float32)

        def C(points: jnp.ndarray, points_prev: jnp.ndarray) -> jnp.ndarray:  # (B, n, 3, 3) -> (B, n)
            return (imu_axes(points, mount) @ DOWN)[..., component]

        super().__init__(C, name=name or f"gravity_{'xyz'[component]}")
        self.mount = mount
        self.component = component
