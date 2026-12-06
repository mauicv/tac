"""Measurement constraints: a sensor reading as a function of the points.

The same `C(points, points_prev)` is used both ways:
  - read:    `constraint.read(state)` is the reading the state predicts (state -> obs),
  - enforce: as a constraint it pulls the points towards the measured reading in
             `state.observation` (obs -> state), XPBD-style like any other constraint.

`MeasurementConstraint` is an `AutogradConstraint` whose `target` hook returns
`state.observation[:, obs_index]` (plus `rest`) instead of the rest value, so `apply`
(inherited unchanged) solves `C(x) - rest = measured reading`. `rest` is a zero offset:
0, or with `zero=True` the build-time value, so a reading is relative to the build pose
(joint angles: 0 at home). Whether readings are enforced is decided by
which `Simulator` method runs: `step` ignores measurements (prediction / rollout),
`estimate` applies them (state estimation). The compliance `alpha` plays the role of
sensor noise.
"""
from __future__ import annotations

import math
from typing import Callable, List

from flax import struct
import jax.numpy as jnp
import numpy as np

from tac.constraints.autograd import AutogradConstraint
from tac.constraints.builders import ConstraintBuilder, hinge_angle
from tac.core.state import State

DOWN = jnp.array([0.0, 0.0, -1.0])


@struct.dataclass
class MeasurementConstraint(AutogradConstraint):
    obs_index: jnp.ndarray       # (m,) int32 column of state.observation per constraint
    enforced: bool = struct.field(pytree_node=False, default=True)  # False: only read (`observe`), never pulled towards
    low: float | None = struct.field(pytree_node=False, default=None)   # sensor saturates here (see `target`)
    high: float | None = struct.field(pytree_node=False, default=None)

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
            zero: bool = False,
            enforced: bool = True,
            low: float | None = None,
            high: float | None = None,
        ) -> MeasurementConstraint:
        """`zero`: readings are relative to the build-time state (`rest` = C there);
        otherwise `rest` = 0. `low`, `high`: the sensor's range (None = unbounded)."""
        return super().create(
            state, points, alpha, C, rest=None if zero else jnp.zeros(len(points)), name=name,
            angular_wrap=angular_wrap, learnable=False,
            obs_index=jnp.asarray(obs_index, dtype=jnp.int32), enforced=enforced,
            low=low, high=high)

    def _C(self, state: State) -> jnp.ndarray:
        """(B, m) the raw measure C(x, x_prev) at `state`."""
        x = state._get_x(self.idx)                                                  # (B, m, k, 3)
        x_prev = state.x_previous[:, self.idx.reshape(-1)].reshape(x.shape)         # (B, m, k, 3)
        return self.C(x, x_prev)

    def read(self, state: State) -> jnp.ndarray:
        """(B, m) the readings this state predicts (clipped to [low, high], as the sensor)."""
        r = self._C(state) - self.rest                                              # (B, m)
        r = wrap_angle(r) if self.angular_wrap else r
        if self.low is not None or self.high is not None:
            r = jnp.clip(r, self.low, self.high)
        return r

    def target(self, state: State) -> jnp.ndarray:
        """(B, m) the measured readings (+ the zero offset): `apply` drives `C(x)` to these.

        A reading at the sensor's `low` / `high` limit is saturated ("this far or
        further", e.g. a ToF out of range), so it says too little to pull towards: there
        the target is the current `C`, the residual is 0 and the state is left alone."""
        target = state.observation[:, self.obs_index] + self.rest                  # (B, m)
        if self.low is None and self.high is None:
            return target
        return jnp.where(self.in_range(state), target, self._C(state))

    def in_range(self, state: State) -> jnp.ndarray:
        """(B, m) bool: the reading in `state.observation` is strictly inside (low, high)."""
        obs = state.observation[:, self.obs_index]                                  # (B, m)
        ok = jnp.ones(obs.shape, bool)
        if self.low is not None:
            ok &= obs > self.low
        if self.high is not None:
            ok &= obs < self.high
        return ok


def wrap_angle(a: jnp.ndarray) -> jnp.ndarray:
    """Wrap into (-pi, pi]."""
    return a - 2 * math.pi * jnp.ceil((a - math.pi) / (2 * math.pi))


class MeasurementBuilder(ConstraintBuilder):
    """ConstraintBuilder for measurements: `add_constraint(points, alpha, obs_index)`.
    (The base class's per-constraint `control` slot carries the observation column.)
    `zero`: readings relative to the build-time state (see `MeasurementConstraint`).
    `enforced`: `Simulator.estimate` pulls the state towards the reading; False: the
    reading is only read (`Simulator.observe`). Enforce the sensors the state is derived
    from (joint angles, gravity); only read those derived from it (joint velocity, gyro)."""

    def __init__(self, C: Callable, name: str = None, angular_wrap: bool = False,
                 zero: bool = False, enforced: bool = True, low: float | None = None,
                 high: float | None = None):
        super().__init__(C, name=name, angular_wrap=angular_wrap)
        self.zero = zero
        self.enforced = enforced
        self.low = low
        self.high = high

    def add_constraint(self, points: List[int], alpha: float, obs_index: int):
        return super().add_constraint(points, alpha, control=obs_index)

    def build(self, state: State) -> List[MeasurementConstraint]:
        if not self.constraint_sets[0]['points']:
            return []
        return [
            MeasurementConstraint.create(
                state, cs['points'], cs['alphas'], self.C, obs_index=cs['controls'],
                name=cs['name'], angular_wrap=self.angular_wrap, zero=self.zero,
                enforced=self.enforced, low=self.low, high=self.high)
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

    Enforce x and y: z follows from |g| = 1 for tilts under 90° (z alone has no gradient
    when upright, and a noisy reading isn't unit length, so x, y, z can't all hold).
    z is read only (`enforced=False`): it tells a tilt θ from 180° − θ, which x and y
    can't (see `tac.model.estimate.upright`)."""

    def __init__(self, mount: np.ndarray, component: int, name: str | None = None,
                 enforced: bool = True):
        mount = jnp.asarray(mount, dtype=jnp.float32)

        def C(points: jnp.ndarray, points_prev: jnp.ndarray) -> jnp.ndarray:  # (B, n, 3, 3) -> (B, n)
            return (imu_axes(points, mount) @ DOWN)[..., component]

        super().__init__(C, name=name or f"gravity_{'xyz'[component]}", enforced=enforced)
        self.mount = mount
        self.component = component


class GyroBuilder(MeasurementBuilder):
    """One component (0 = x, 1 = y, 2 = z) of the IMU gyro reading: the body's angular
    velocity in the IMU frame (rad/s), from how the IMU frame (same corners and `mount` as
    `GravityBuilder`) turned between the start of the step and now. `dt` is the sim step.

    With A = rows of IMU axes in world, the turn in the IMU frame is
    `dR = A_prev @ A.T` and ω ≈ vee((dR - dR.T) / 2) / dt (the small-angle log, sin θ ≈ θ:
    under 0.1% error below 75 rad/s at dt = 2 ms).

    Not `enforced` by default: enforcing it moves only the current points (x_prev is
    fixed), so it fights the pose readings over the last step's error and the estimate
    diverges. Enforcing a rate properly would correct the velocity (x_prev) instead."""

    def __init__(self, mount: np.ndarray, component: int, dt: float, name: str | None = None,
                 enforced: bool = False):
        mount = jnp.asarray(mount, dtype=jnp.float32)
        i, j = [(1, 2), (2, 0), (0, 1)][component]      # ω_k = (dR[j, i] - dR[i, j]) / 2

        def C(points: jnp.ndarray, points_prev: jnp.ndarray) -> jnp.ndarray:  # (B, n, 3, 3) x2 -> (B, n)
            A = imu_axes(points, mount)                                     # (B, n, 3, 3)
            A_prev = imu_axes(points_prev, mount)
            dR = A_prev @ jnp.swapaxes(A, -1, -2)                           # (B, n, 3, 3) turn, IMU frame
            return (dR[..., j, i] - dR[..., i, j]) / (2 * dt)

        super().__init__(C, name=name or f"gyro_{'xyz'[component]}", enforced=enforced)
        self.mount = mount
        self.component = component


# --- foot ToF (distance) sensors ----------------------------------------------------------

class TofBuilder(MeasurementBuilder):
    """Time-of-flight distance (m) from a sensor to the floor plane along its ray, as
    the sim's `get_tof`: `(z - floor_z) / cos`, `cos` = how straight down the ray points.
    Points: [sensor site, origin, +axis0, +axis1], the last three corners of the body it
    sits on; the ray is a fixed combination `mount` of their Gram–Schmidt frame (as the
    IMU's axes: `imu_mount` row 2 for a site whose +z is the ray).

    `floor_z` is the real floor (what the sensor sees), not the model's contact height.
    Readings at `low` / `high` are out of range and not enforced (see
    `MeasurementConstraint.target`); a ray pointing level or up predicts beyond any
    range (`cos` floored at `min_cos`), so `read` gives `high`. Enforced: it is the
    sensor the robot's height comes from."""

    def __init__(self, mount: np.ndarray, floor_z: float = 0.0, low: float | None = 0.0,
                 high: float | None = 0.2, min_cos: float = 1e-2, name: str | None = None):
        mount = jnp.asarray(mount, dtype=jnp.float32)                       # (3,) ray in the corner frame

        def C(points: jnp.ndarray, points_prev: jnp.ndarray) -> jnp.ndarray:  # (B, n, 4, 3) -> (B, n)
            frame = gram_schmidt(points[..., 1, :], points[..., 2, :], points[..., 3, :])  # (B, n, 3, 3)
            ray = mount @ frame                                             # (B, n, 3) world
            cos = jnp.maximum(-ray[..., 2], min_cos)
            return (points[..., 0, 2] - floor_z) / cos

        super().__init__(C, name=name or 'tof', low=low, high=high)
        self.mount = mount
        self.floor_z = floor_z


# --- joint encoders -----------------------------------------------------------------------

class JointAngleBuilder(MeasurementBuilder):
    """Joint encoder angle (rad), relative to the build pose. Points: [axis0, axis1, child
    arm, parent arm], as `ModelBuilder.add_actuator` orders them, so the reading has the
    MuJoCo sign (q, right-hand about +axis): `-hinge_angle` minus its build-time value."""

    def __init__(self, name: str | None = None):

        def C(points: jnp.ndarray, points_prev: jnp.ndarray) -> jnp.ndarray:  # (B, n, 4, 3) -> (B, n)
            return -hinge_angle(points)

        super().__init__(C, name=name or 'joint_angle', angular_wrap=True, zero=True)


class JointVelocityBuilder(MeasurementBuilder):
    """Joint encoder velocity (rad/s): the change of the `JointAngleBuilder` angle over
    the step (wrapped), over `dt`. Same points. Not `enforced` by default: it is derived
    from the joint angles, which are (and enforcing it fights them, as with the gyro)."""

    def __init__(self, dt: float, name: str | None = None, enforced: bool = False):

        def C(points: jnp.ndarray, points_prev: jnp.ndarray) -> jnp.ndarray:  # (B, n, 4, 3) x2 -> (B, n)
            return wrap_angle(hinge_angle(points_prev) - hinge_angle(points)) / dt

        super().__init__(C, name=name or 'joint_velocity', enforced=enforced)
