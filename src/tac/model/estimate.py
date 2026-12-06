"""Observation -> state helpers built on the model's measurement constraints."""
from __future__ import annotations

import jax.numpy as jnp

from tac.constraints.autograd import AutogradConstraint
from tac.constraints.builders import hinge_angle
from tac.constraints.measurement import DOWN, imu_axes, wrap_angle
from tac.core.sim import Simulator
from tac.core.state import State

FLOOR = ('floor_contact', 'floor_friction')     # constraint names left out of the static solve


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
                on_floor: bool = True) -> State:
    """A state at rest that reproduces `observation` (B, n_obs) (laid out by
    `model.observations`), e.g. the start of a recorded rollout.

    From `state` (default: the model's home state, broadcast to the batch): write the
    observation in, rotate the robot to the measured gravity, relax the rigid + actuator +
    measurement constraints, then (`on_floor`) shift it vertically so its lowest contact
    point sits on the floor. Velocity is zero. x, y and yaw are kept from `state`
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
    # no floor; and no damping: this is a static solve, and damping (which resists
    # x - x_previous) would hold the pose back where it started
    skip = FLOOR + (('joint',) if model.encoders else ())   # actuators would fight the encoders
    rigid = [c.replace(beta=jnp.zeros_like(c.beta)) for c in model.constraints
             if isinstance(c, AutogradConstraint) and c.name not in skip]
    sim = Simulator(rigid, [], model.masses, num_iter=num_iter, dt=1.0,
                    measurements=model.measurements)                  # only the enforced ones act
    state = sim.constraint_step(state, measure=True)
    if on_floor and model.contacts:
        ids = jnp.asarray([i for v in model.contacts.values() for i in v])
        dz = model.floor_z - state.x_current[:, ids, 2].min(axis=1)              # (B,)
        state = state.replace(x_current=state.x_current.at[..., 2].add(dz[:, None]))
    return state.replace(x_previous=state.x_current)
