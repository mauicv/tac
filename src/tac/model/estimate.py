"""Observation -> state helpers built on the model's measurement constraints."""
from __future__ import annotations

import math

import jax.numpy as jnp

from tac.constraints.autograd import AutogradConstraint
from tac.constraints.builders import hinge_angle
from tac.constraints.measurement import DOWN, gram_schmidt, imu_axes, wrap_angle
from tac.core.sim import Simulator
from tac.core.state import State

FLOOR = ('floor_contact', 'floor_friction')     # constraint names left out of the static solve
MAX_TILT = math.radians(60)                     # the dataset's fall condition (gnoci-v2 min_upright)


def upright(model, observation: jnp.ndarray, max_tilt: float = MAX_TILT) -> jnp.ndarray:
    """(B,) bool: the IMU reading in `observation` (B, n_obs) is tilted at most `max_tilt`
    (rad) from upright. Use it to drop readings before `match_state` / `estimate` (e.g.
    for training data): both take gravity from x and y only, assuming a tilt under 90°,
    so a robot lying at 170° reads like one at 10° and comes out upright.

    Uses gravity z when the model reads it (it tells θ from 180° − θ): upright where
    g_z ≤ −cos(max_tilt) (g normalised). Without it, only |g_xy| ≤ sin(max_tilt), which
    can't catch a tilt past 90°. Without an IMU everything counts as upright."""
    imu = model.imu
    if imu is None:
        return jnp.ones(observation.shape[0], bool)
    g_xy = jnp.stack([observation[:, c] for c in imu.columns], -1)            # (B, 2)
    if imu.z_column is None:
        return jnp.linalg.norm(g_xy, axis=-1) <= math.sin(max_tilt)
    g = jnp.concatenate([g_xy, observation[:, imu.z_column, None]], -1)        # (B, 3)
    g_z = g[:, 2] / jnp.maximum(jnp.linalg.norm(g, axis=-1), 1e-8)
    return g_z <= -math.cos(max_tilt)


def _subtree_points(model, body: str) -> list[int]:
    """Point ids that move with `body` and every body below it in the joint tree: box
    corners, contacts, sites, and the axis points of the joints below (they sit on their
    parent body)."""
    children = {}
    for joint, (parent, child) in model.joint_bodies.items():
        children.setdefault(parent, []).append((joint, child))
    ids, stack = [], [body]
    while stack:
        b = stack.pop()
        ids += model.bodies[b] + model.contacts.get(b, [])
        ids += [model.sites[s] for s, sb in model.site_bodies.items() if sb == b]
        for joint, child in children.get(b, []):
            ids += list(model.joints[joint])
            stack.append(child)
    return sorted(set(ids))


def _rotate(x: jnp.ndarray, mask: jnp.ndarray, origin: jnp.ndarray, axis: jnp.ndarray,
            angle: jnp.ndarray) -> jnp.ndarray:
    """Rotate the points of x (B, N, 3) where mask (N,) by angle (B,) about the line through
    origin (B, 3) along the unit axis (B, 3), right-handed (Rodrigues)."""
    k, o = axis[:, None], origin[:, None]                                      # (B, 1, 3)
    c, s = jnp.cos(angle)[:, None, None], jnp.sin(angle)[:, None, None]       # (B, 1, 1)
    v = x - o
    v = v * c + jnp.cross(k, v) * s + k * (k * v).sum(-1, keepdims=True) * (1 - c)
    return jnp.where(mask[None, :, None], o + v, x)


def _set_joint_angles(model, state: State) -> State:
    """Set each encoder joint to its measured angle exactly, by rigidly rotating the
    child's subtree about the hinge axis (forward kinematics on the points).

    The joint-angle measurement constraints alone get there only slowly: each pulls just
    the 4 hinge points and the hard box lengths pass that on one sweep at a time (hips
    still ~0.1 rad off after 400 sweeps). Rotating a whole subtree changes no other
    joint's angle, so the order of the joints doesn't matter. Angles are relative to the
    build pose (as `JointAngleBuilder` reads them) and right-handed about +axis."""
    x = state.x_current                                                        # (B, N, 3)
    home = model.state.x_current[:1]                                           # (1, N, 3)
    n = x.shape[1]
    for joint, enc in model.encoders.items():
        pts = jnp.asarray(enc.points)
        q = -hinge_angle(x[:, pts]) + hinge_angle(home[:, pts])                # (B,) reading now
        delta = wrap_angle(state.observation[:, enc.columns[0]] - q)          # (B,)
        a0, a1 = x[:, enc.points[0]], x[:, enc.points[1]]                      # (B, 3)
        axis = (a1 - a0) / jnp.linalg.norm(a1 - a0, axis=-1, keepdims=True)
        mask = jnp.zeros(n, bool).at[jnp.asarray(_subtree_points(model, model.joint_bodies[joint][1]))].set(True)
        x = _rotate(x, mask, a0, axis, delta)
    return state.replace(x_current=x)


def _lift_to_tof(model, state: State, sigma: float = 0.003, kappa: float = 0.2
                 ) -> tuple[State, jnp.ndarray]:
    """Shift the robot vertically so its foot ToF sensors read what was measured.

    A sensor at height h above the floor with its ray at cos c from straight down reads
    h / c, so a vertical shift dz changes its reading by dz / c: each in-range sensor
    asks for dz = (measured − predicted) · c. The shift is their inverse-variance
    weighted mean, variance sigma² + (kappa · reading)²: sigma is the sensor's own noise,
    and kappa (≈ rad) how much the pose's error (noisy joint angles, gravity) tilts a
    long ray, so a raised foot's long reading counts less than a stance foot's short one
    (on the seed-0 rollout the plain mean was off by up to 45 mm, this by 16).
    Returns the state and (B,) whether any sensor was in range; where none was, the
    robot is not moved."""
    x = state.x_current                                                        # (B, N, 3)
    dzs, ws = [], []
    for t in model.tofs.values():
        p = x[:, jnp.asarray(t.points)]                                        # (B, 4, 3)
        ray = jnp.asarray(t.mount, jnp.float32) @ gram_schmidt(p[:, 1], p[:, 2], p[:, 3])  # (B, 3)
        cos = jnp.maximum(-ray[:, 2], 1e-2)                                    # (B,)
        measured = state.observation[:, t.column]                              # (B,)
        predicted = (p[:, 0, 2] - t.floor_z) / cos
        ok = jnp.ones_like(measured, bool)
        if t.low is not None:
            ok &= measured > t.low
        if t.high is not None:
            ok &= measured < t.high
        dzs.append((measured - predicted) * cos)
        ws.append(jnp.where(ok, 1.0 / (sigma**2 + (kappa * measured)**2), 0.0))
    dz, w = jnp.stack(dzs, -1), jnp.stack(ws, -1)                              # (B, n_tof)
    total = w.sum(-1)                                                          # (B,)
    dz = (w * dz).sum(-1) / jnp.where(total > 0, total, 1.0)
    return state.replace(x_current=x.at[..., 2].add(dz[:, None])), total > 0


def _rotate_to_gravity(model, state: State) -> State:
    """Rigidly rotate every point (about the IMU frame origin) by the smallest rotation
    that makes the IMU's predicted gravity equal the measured one.

    The rotation axis is horizontal, so yaw is (nearly) kept. The measurement constraints
    alone would get there too, but only slowly (the rotation has to propagate through the
    legs' length constraints, bending the bodies meanwhile), so this is the initial guess.
    g_z is taken as −sqrt(1 − g_x² − g_y²), i.e. the robot is assumed less than 90° from
    upright (in the dataset a fall is flagged at 60°).
    """
    imu = model.imu
    gx, gy = (state.observation[:, c] for c in imu.columns)                    # (B,)
    gz = -jnp.sqrt(jnp.clip(1.0 - gx**2 - gy**2, 0.0))
    g = jnp.stack([gx, gy, gz], -1)
    g = g / jnp.linalg.norm(g, axis=-1, keepdims=True)                          # (B, 3)

    x = state.x_current                                                        # (B, N, 3)
    axes = imu_axes(x[:, jnp.asarray(imu.points)], jnp.asarray(imu.mount))      # (B, 3, 3)
    d = jnp.einsum('bk,bkj->bj', g, axes)       # measured down, in world via current axes
    k = jnp.cross(d, DOWN)                      # rotate d onto DOWN about d × DOWN
    s = jnp.linalg.norm(k, axis=-1, keepdims=True)                             # sin θ
    c = (d * DOWN).sum(-1, keepdims=True)                                      # cos θ
    k = jnp.where(s > 1e-8, k / jnp.maximum(s, 1e-8), jnp.array([1.0, 0.0, 0.0]))
    k, s, c = k[:, None], s[:, None], c[:, None]                               # (B, 1, ·)
    o = x[:, imu.points[0]][:, None]                                           # (B, 1, 3)
    v = x - o
    v = v * c + jnp.cross(k, v) * s + k * (k * v).sum(-1, keepdims=True) * (1 - c)  # Rodrigues
    return state.replace(x_current=o + v)


def match_state(model, observation: jnp.ndarray, state: State | None = None, num_iter: int = 20,
                on_floor: bool = True, tof_sigma: float = 0.003, tof_kappa: float = 0.2) -> State:
    """A state at rest that reproduces `observation` (B, n_obs) (laid out by
    `model.observations`), e.g. the start of a recorded rollout.

    From `state` (default: the model's home state, broadcast to the batch): write the
    observation in, set the measured joint angles, rotate the robot to the measured
    gravity, shift it vertically to the foot ToF readings (if the model has ToF sensors
    and any reading is in range), relax the rigid + measurement constraints, then
    (`on_floor`, only where no ToF reading gave the height) shift it vertically so its
    lowest contact point sits on the floor. Velocity is zero. Assumes the robot is less
    than 90° from upright (gravity x, y only): check readings with `upright` first. `tof_sigma`, `tof_kappa`:
    how the ToF readings are weighted (see `_lift_to_tof`). x, y and yaw are kept from `state`
    (unobservable). Readings that aren't `enforced` (gyro, joint velocity) don't act. With
    encoders the joint angles come from them and the actuators are left out; without, from
    the actuator commands in `state.control` (and converge slowly that way).
    """
    if state is None:
        B = observation.shape[0]
        s = model.state
        bcast = lambda a: jnp.broadcast_to(a[:1], (B, *a.shape[1:]))
        state = s.replace(**{f: bcast(getattr(s, f)) for f in
                             ('x_current', 'x_previous', 'control',
                              'observation')})
    state = state.update_observation(observation)
    if model.encoders:
        state = _set_joint_angles(model, state)     # before gravity: that rotates the whole robot
    if model.imu is not None:
        state = _rotate_to_gravity(model, state)
    has_height = jnp.zeros(state.x_current.shape[0], bool)                     # (B,)
    if model.tofs:
        state, has_height = _lift_to_tof(model, state, tof_sigma, tof_kappa)
    # no floor; and no damping: this is a static solve, and damping (which resists
    # x - x_previous) would hold the pose back where it started
    skip = FLOOR + (('joint',) if model.encoders else ())   # actuators would fight the encoders
    rigid = [c.replace(beta=jnp.zeros_like(c.beta)) for c in model.constraints
             if isinstance(c, AutogradConstraint) and c.name not in skip]
    # the ToF readings are left out: they set the height above (weighted by how far each
    # reads); as hard constraints here they would bend the pose away from the joint and
    # gravity readings (noisy sensors can't all hold exactly: joint angles came out 0.045
    # rad off on the seed-0 rollout)
    tof_names = set(model.tofs)
    measurements = [m for m in model.measurements if m.name not in tof_names]
    sim = Simulator(rigid, [], model.masses, num_iter=num_iter, dt=1.0,
                    measurements=measurements)                        # only the enforced ones act
    state = sim.constraint_step(state, measure=True)
    if on_floor and model.contacts:   # only where no ToF reading gave the height
        ids = jnp.asarray([i for v in model.contacts.values() for i in v])
        dz = model.floor_z - state.x_current[:, ids, 2].min(axis=1)              # (B,)
        dz = jnp.where(has_height, 0.0, dz)
        state = state.replace(x_current=state.x_current.at[..., 2].add(dz[:, None]))
    return state.replace(x_previous=state.x_current)
