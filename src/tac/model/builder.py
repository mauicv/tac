"""ModelBuilder: assemble points + constraints for a robot, then build a sim-ready Model.

Points are append-only: every `add_*` method appends new points and returns their ids,
and nothing is ever removed or reordered, so an id stays valid for the builder's life.
Constraints are recorded against those ids immediately; the `State` (and therefore the
constraints' rest values, captured from it) is only created in `build()`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import warnings

import jax.numpy as jnp
import numpy as np

from tac.constraints.autograd import AutogradConstraint
from tac.constraints.builders import (ConstraintBuilder, FloorContactBuilder,
                                     FloorFrictionBuilder, JointBuilder, LengthBuilder)
from tac.core.masses import Masses
from tac.core.sim import Simulator
from tac.core.state import State
from tac.effects.inertial import Gravity, Inertia
from tac.io.mjcf import RobotSpec
from tac.model.geometry import OrientedBox, box_frame_corners, oriented_box, patch_corners
from tac.constraints.measurement import (GravityBuilder, GyroBuilder, JointAngleBuilder, TofBuilder,
                                        JointVelocityBuilder, MeasurementBuilder, imu_mount)


# Default servo model: compliant + damped, so it can be learned (log-space params need
# both > 0). Tuned on a gnoci rollout with total_mass = 1 split evenly over its 79
# points (~2% overshoot, ~50 ms rise on a knee step); no physical units. A heavier robot
# (larger total_mass) behaves the same with alpha / k and beta * k, k = total_mass.
ACTUATOR_ALPHA = 0.079
ACTUATOR_BETA = 20.0 / 79

# Default floor, per contact point, at the same scale (total_mass = 1): ~1 mm of sinking
# under the robot's weight (8 contacts), critically damped (beta ≈ 2 sqrt(m / alpha), m ≈ 1/8
# per contact) so it lands without bouncing, and a stiff sideways grip.
# Positive so they can be learned (log space).
CONTACT_ALPHA = 1e-3
CONTACT_BETA = 20.0
FRICTION_ALPHA = 1e-4

# Foot ToF compliance: in `estimate` (seed-0 rollout, dt 2 ms, total_mass 1) this leaves the
# ToF residual at the sensor's own noise (±3 mm uniform: mean |error| 1.5 mm) and the joint
# angles a little closer than a hard (0) ToF does; 1e-3 lets the ToF drift by up to 23 mm.
TOF_ALPHA = 1e-4


@dataclass
class Imu:
    site: str
    points: list[int]            # body corners [origin, +axis0, +axis1] the IMU frame is built from
    mount: np.ndarray            # (3, 3) row k = IMU axis k in that corner frame
    columns: tuple[int, int]     # observation columns of gravity x, y (enforced)
    gyro_columns: tuple[int, int, int]  # observation columns of gyro x, y, z
    z_column: int | None = None  # observation column of gravity z (read only: up vs. down)
    alpha: float = 0.0           # gravity compliance (the gyro is only read, never enforced)


@dataclass
class Encoder:
    joint: str
    points: list[int]            # [axis0, axis1, child arm, parent arm], as the actuator's
    columns: tuple[int, int]     # observation columns of angle, velocity
    alpha: float = 0.0           # angle compliance (the velocity is only read, never enforced)


@dataclass
class Tof:
    site: str
    points: list[int]            # [site, body corners origin, +axis0, +axis1]
    mount: np.ndarray            # (3,) the ray in that corner frame
    column: int                  # observation column of the distance
    floor_z: float = 0.0         # the real floor the sensor sees (not the contact height)
    low: float | None = 0.0      # range: readings at a limit are out of range, not enforced
    high: float | None = 0.2
    alpha: float = 0.0           # compliance (sensor trust; 0 = hard)


@dataclass
class Model:
    state: State
    constraints: list            # ordered: lengths -> joints -> floor contact -> floor friction
    effects: list                # ordered: Inertia -> Gravity
    bodies: dict[str, list[int]] # body name -> 8 corner point ids
    joints: dict[str, tuple[int, int]]  # joint name -> (axis0, axis1), axis1 - axis0 ∥ +axis
    actuators: dict[str, int]    # actuator name -> control column
    contacts: dict[str, list[int]]  # body name -> floor-contact point ids
    sites: dict[str, int]        # site name -> point id
    boxes: dict[str, OrientedBox]
    lines: list[tuple[int, int]] # for the Renderer
    faces: list[list[int]]       # box faces (quads) for the Renderer
    floor_z: float | None = None # height of the floor (None: no contacts)
    measurements: list = field(default_factory=list)        # MeasurementConstraints
    observations: dict[str, int] = field(default_factory=dict)  # reading name -> observation column
    imu: Imu | None = None
    encoders: dict[str, Encoder] = field(default_factory=dict)  # joint name -> encoder
    tofs: dict[str, Tof] = field(default_factory=dict)  # site name -> foot ToF sensor
    masses: Masses | None = None # per-point masses
    dt: float = 0.002            # sim step the rate measurements (gyro, joint velocity) assume
    joint_bodies: dict[str, tuple[str, str]] = field(default_factory=dict)  # joint -> (parent, child)
    site_bodies: dict[str, str] = field(default_factory=dict)  # site name -> body it is fixed to
    meshes: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
                                 # body -> (V, 3) vertices at `state`'s pose, (F, 3) triangles; render only

    def render_meshes(self) -> dict[str, tuple[list[int], np.ndarray, np.ndarray]]:
        """`Renderer(..., meshes=...)` input: body -> (its 8 box corner ids, mesh vertices
        at the build pose, triangles), so each mesh follows its body's corners. Pass
        `mesh_state=model.state` to the Renderer if its `state` is not at the build pose."""
        return {b: (self.bodies[b], v, f) for b, (v, f) in self.meshes.items()}

    def simulator(self, num_iter: int = 20, dt: float | None = None) -> Simulator:
        """A `Simulator` over this model's constraints, effects, masses and measurements.
        `dt` defaults to (and must match) the one the model was built with, since the
        gyro and joint-velocity readings divide by it."""
        if dt is not None and dt != self.dt:
            raise ValueError(f"dt {dt} != the model's dt {self.dt}: pass dt to build() instead")
        return Simulator(self.constraints, self.effects, self.masses, num_iter=num_iter,
                         dt=self.dt, measurements=self.measurements)


@dataclass
class ModelBuilder:
    alpha: float = 0.0           # compliance of rigid-body lengths
    actuator_alpha: float = ACTUATOR_ALPHA  # compliance of actuated joint angles
    beta: float = 0.0            # damping of rigid-body lengths (no effect while alpha = 0)
    actuator_beta: float = ACTUATOR_BETA    # damping of actuated joint angles
    actuator_max_force: float | None = None # actuator force (torque) cap (AutogradConstraint
                                            # max_force); None = no cap. Learned with alpha,
                                            # beta when set. gnoci at total_mass 1: ~0.3-1
                                            # caps big target jumps, small moves stay linear
    learn_actuators: bool = True # actuator alpha, beta are parameters (need both > 0)
    learn_masses: bool = True    # how the total mass splits over the points is a parameter
    min_half: float = 0.003      # minimum box half-extent (m)

    positions: list[np.ndarray] = field(default_factory=list)
    bodies: dict[str, list[int]] = field(default_factory=dict)
    joints: dict[str, tuple[int, int]] = field(default_factory=dict)
    joint_bodies: dict[str, tuple[str, str]] = field(default_factory=dict)
    actuators: dict[str, int] = field(default_factory=dict)
    contacts: dict[str, list[int]] = field(default_factory=dict)
    sites: dict[str, int] = field(default_factory=dict)
    site_bodies: dict[str, str] = field(default_factory=dict)
    meshes: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # body -> (verts, faces)
    site_rots: dict[str, np.ndarray] = field(default_factory=dict)   # (3, 3) columns = axes
    imu: Imu | None = None
    encoders: dict[str, Encoder] = field(default_factory=dict)
    tofs: dict[str, Tof] = field(default_factory=dict)
    observations: dict[str, int] = field(default_factory=dict)
    boxes: dict[str, OrientedBox] = field(default_factory=dict)
    lines: list[tuple[int, int]] = field(default_factory=list)
    faces: list[list[int]] = field(default_factory=list)
    lengths: LengthBuilder = field(default_factory=LengthBuilder)
    angles: JointBuilder = field(default_factory=JointBuilder)   # rest=None: home angle

    def __post_init__(self):
        # the rigid scaffold is fixed; the actuators (servos) are what we learn
        self.lengths.learnable = False
        self.angles.learnable = self.learn_actuators
        if self.actuator_max_force is not None:
            self.angles.param_names = ('alpha', 'beta', 'max_force')

    # --- points -------------------------------------------------------------------------

    def _add_point(self, pos: np.ndarray) -> int:
        self.positions.append(np.asarray(pos, dtype=np.float64))
        return len(self.positions) - 1

    # --- components ---------------------------------------------------------------------

    def add_body(self, name: str, verts: np.ndarray) -> list[int]:
        """Rigid body from a (V, 3) world-frame vertex cloud: 8 PCA-box corners + 28 lengths."""
        if name in self.bodies:
            raise ValueError(f"body {name} already added")
        box = oriented_box(verts, min_half=self.min_half)
        ids = [self._add_point(c) for c in box.corners]
        for i, j in itertools.combinations(ids, 2):
            self.lengths.add_constraint([i, j], self.alpha, beta=self.beta)
        self.bodies[name] = ids
        self.boxes[name] = box
        self.lines += [(ids[i], ids[j]) for i, j in box.edges]
        self.faces += [[ids[i] for i in face] for face in box.faces]
        return ids

    def add_hinge(
            self,
            name: str,
            parent: str,
            child: str,
            anchor: np.ndarray,
            axis: np.ndarray,
            half_length: float | None = None,
        ) -> tuple[int, int]:
        """Revolute joint: two axis points shared by parent and child.

        The points sit at `anchor ∓ h·axis` (so axis1 − axis0 points along +axis) and are
        tied by lengths to the 8 corners of both bodies; the only motion left between the
        bodies is rotation about the line through them. `h` defaults to the smaller of the
        two boxes' half-extents along the axis.
        """
        if name in self.joints:
            raise ValueError(f"joint {name} already added")
        for body in (parent, child):
            if body not in self.bodies:
                raise ValueError(f"joint {name}: body {body} not added yet")
        anchor = np.asarray(anchor, dtype=np.float64)
        axis = np.asarray(axis, dtype=np.float64)
        axis = axis / np.linalg.norm(axis)
        if half_length is None:
            half_length = min(self.boxes[parent].extent_along(axis),
                              self.boxes[child].extent_along(axis))
        ids = (self._add_point(anchor - half_length * axis),
               self._add_point(anchor + half_length * axis))
        for p in ids:
            for c in self.bodies[parent] + self.bodies[child]:
                self.lengths.add_constraint([p, c], self.alpha, beta=self.beta)
        self.joints[name] = ids
        self.joint_bodies[name] = (parent, child)
        self.lines.append(ids)
        return ids

    def _farthest_corner(self, body: str, axis_ids: tuple[int, int]) -> int:
        """Corner of `body` farthest from the line through the two axis points."""
        p0, p1 = (self.positions[i] for i in axis_ids)
        n = (p1 - p0) / np.linalg.norm(p1 - p0)
        def dist(i):
            r = self.positions[i] - p0
            return np.linalg.norm(r - (r @ n) * n)
        return max(self.bodies[body], key=dist)

    def _hinge_points(self, joint: str) -> list[int]:
        """[axis0, axis1, child arm, parent arm]: the points an angle about `joint` is
        measured from (arms = each body's corner farthest from the axis)."""
        axis_ids = self.joints[joint]
        parent, child = self.joint_bodies[joint]
        return [*axis_ids, self._farthest_corner(child, axis_ids),
                self._farthest_corner(parent, axis_ids)]

    def add_actuator(self, name: str, joint: str) -> int:
        """Position actuator on a hinge; returns its control column.

        One angle constraint over [axis0, axis1, child arm, parent arm], arms being each
        body's corner farthest from the axis. Its rest is the home angle, so control 0 holds
        home. Child arm first makes the measured angle −q (q = MuJoCo joint angle, right-hand
        about +axis); with residual `C − rest + u` the solver drives C → rest − u, i.e.
        q → u: control is the target joint angle in radians, same sign as MuJoCo ctrl.
        """
        if name in self.actuators:
            raise ValueError(f"actuator {name} already added")
        if joint not in self.joints:
            raise ValueError(f"actuator {name}: joint {joint} not added yet")
        column = len(self.actuators)
        cap = float('inf') if self.actuator_max_force is None else self.actuator_max_force
        self.angles.add_constraint(self._hinge_points(joint), self.actuator_alpha,
                                   control=column, beta=self.actuator_beta, max_force=cap)
        self.actuators[name] = column
        return column

    def add_contacts(self, body: str, points: np.ndarray) -> list[int]:
        """Floor-contact points on `body`: each tied by 8 lengths to the body's corners.

        With 3+ points, they are rendered as one polygon (the sole), ordered around
        their centroid in xy.
        """
        if body not in self.bodies:
            raise ValueError(f"contacts: body {body} not added yet")
        points = np.atleast_2d(points)
        ids = [self._add_point(p) for p in points]
        for p in ids:
            for c in self.bodies[body]:
                self.lengths.add_constraint([p, c], self.alpha, beta=self.beta)
        self.contacts.setdefault(body, []).extend(ids)
        if len(ids) >= 3:
            d = points[:, :2] - points[:, :2].mean(axis=0)
            loop = [ids[k] for k in np.argsort(np.arctan2(d[:, 1], d[:, 0]))]
            self.faces.append(loop)
            self.lines += list(zip(loop, loop[1:] + loop[:1]))
        return ids

    def add_site(self, name: str, body: str, pos: np.ndarray, rot: np.ndarray | None = None) -> int:
        """Named point (e.g. IMU) rigidly attached to `body` by 8 lengths to its corners.
        `rot` (3, 3) is the site's world-frame orientation (columns = its axes), if known."""
        if name in self.sites:
            raise ValueError(f"site {name} already added")
        if body not in self.bodies:
            raise ValueError(f"site {name}: body {body} not added yet")
        i = self._add_point(pos)
        for c in self.bodies[body]:
            self.lengths.add_constraint([i, c], self.alpha, beta=self.beta)
        self.sites[name] = i
        self.site_bodies[name] = body
        if rot is not None:
            self.site_rots[name] = np.asarray(rot, dtype=np.float64)
        return i

    def _add_observation(self, name: str) -> int:
        if name in self.observations:
            raise ValueError(f"observation {name} already added")
        self.observations[name] = len(self.observations)
        return self.observations[name]

    def add_imu(self, site: str, alpha: float = 0.0) -> Imu:
        """IMU at `site` (which needs an orientation): observation columns
        `{site}_gravity_x`, `{site}_gravity_y` (gravity direction, enforced),
        `{site}_gyro_x/y/z` (angular velocity, rad/s) and `{site}_gravity_z` (read only: up
        vs. down, for `tac.model.estimate.upright`), one measurement constraint each. The IMU frame is a
        fixed rotation of a Gram–Schmidt frame on 3 corners of the site's body. `alpha` is the
        gravity compliance (sensor trust; 0 = hard); the gyro is only read (not `enforced`)."""
        if self.imu is not None:
            raise ValueError("only one IMU is supported")
        if site not in self.site_rots:
            raise ValueError(f"imu: site {site} not added, or added without an orientation")
        points = box_frame_corners(self.bodies[self.site_bodies[site]])
        mount = imu_mount(np.stack([self.positions[i] for i in points]), self.site_rots[site])
        columns = tuple(self._add_observation(f"{site}_gravity_{a}") for a in 'xy')
        gyro_columns = tuple(self._add_observation(f"{site}_gyro_{a}") for a in 'xyz')
        z_column = self._add_observation(f"{site}_gravity_z")
        self.imu = Imu(site=site, points=points, mount=mount, columns=columns,
                       gyro_columns=gyro_columns, z_column=z_column, alpha=alpha)
        return self.imu

    def add_encoder(self, joint: str, alpha: float = 0.0) -> Encoder:
        """Joint encoder on hinge `joint`: observation columns `{joint}_pos` (angle, rad,
        0 at the build pose, MuJoCo sign) and `{joint}_vel` (rad/s), measured from the same
        points as an actuator on it. `alpha` is the angle compliance; the velocity is only
        read (not `enforced`)."""
        if joint in self.encoders:
            raise ValueError(f"encoder {joint} already added")
        if joint not in self.joints:
            raise ValueError(f"encoder {joint}: joint not added yet")
        columns = (self._add_observation(f"{joint}_pos"), self._add_observation(f"{joint}_vel"))
        self.encoders[joint] = Encoder(joint, self._hinge_points(joint), columns, alpha)
        return self.encoders[joint]

    def add_tof(self, site: str, floor_z: float = 0.0, low: float | None = 0.0,
                high: float | None = 0.2, alpha: float = 0.0) -> Tof:
        """Foot ToF distance sensor at `site` (which needs an orientation; its +z is the
        ray): observation column `{site}`, the distance (m) to the floor plane at
        `floor_z` along the ray. Readings at `low` / `high` are out of range and not
        enforced. `alpha`: compliance (sensor trust; 0 = hard)."""
        if site in self.tofs:
            raise ValueError(f"tof {site} already added")
        if site not in self.site_rots:
            raise ValueError(f"tof: site {site} not added, or added without an orientation")
        corners = box_frame_corners(self.bodies[self.site_bodies[site]])
        mount = imu_mount(np.stack([self.positions[i] for i in corners]), self.site_rots[site])[2]
        column = self._add_observation(site)
        self.tofs[site] = Tof(site, [self.sites[site], *corners], mount, column, floor_z, low,
                              high, alpha)
        return self.tofs[site]

    def _measurement_builders(self, dt: float) -> list[MeasurementBuilder]:
        builders = []
        if self.imu is not None:
            imu = self.imu
            for k, column in enumerate(imu.columns):
                gb = GravityBuilder(imu.mount, component=k, name=f"{imu.site}_gravity_{'xy'[k]}")
                builders.append(gb.add_constraint(imu.points, imu.alpha, obs_index=column))
            gz = GravityBuilder(imu.mount, component=2, name=f"{imu.site}_gravity_z", enforced=False)
            builders.append(gz.add_constraint(imu.points, 0.0, obs_index=imu.z_column))
            for k, column in enumerate(imu.gyro_columns):
                gb = GyroBuilder(imu.mount, component=k, dt=dt, name=f"{imu.site}_gyro_{'xyz'[k]}")
                builders.append(gb.add_constraint(imu.points, 0.0, obs_index=column))
        if self.encoders:
            angle, velocity = JointAngleBuilder(), JointVelocityBuilder(dt)
            for e in self.encoders.values():
                angle.add_constraint(e.points, e.alpha, obs_index=e.columns[0])
                velocity.add_constraint(e.points, 0.0, obs_index=e.columns[1])
            builders += [angle, velocity]
        for t in self.tofs.values():
            tb = TofBuilder(t.mount, floor_z=t.floor_z, low=t.low, high=t.high, name=t.site)
            builders.append(tb.add_constraint(t.points, t.alpha, obs_index=t.column))
        return builders

    @classmethod
    def from_spec(cls, spec: RobotSpec, contact_eps: float = 0.0015,
                  imu_site: str | None = 'imu', encoders: bool = True,
                  tof_sites: tuple[str, ...] = ('l_tof', 'r_tof'), tof_floor_z: float = 0.0,
                  tof_range: tuple[float | None, float | None] = (0.0, 0.2),
                  tof_alpha: float = TOF_ALPHA, imu_alpha: float = 0.0,
                  encoder_alpha: float = 0.0,
                  **kwargs) -> ModelBuilder:
        """Build from a loaded robot. Contacts: per body, the mesh vertices within
        `contact_eps` of the robot's lowest point (reduced to ≤4 corners). The IMU is the
        site named `imu_site`, if the robot has one. `encoders`: an encoder (angle and
        velocity) on every actuated joint. `tof_sites`: foot ToF sensors on those sites
        (where the robot has them), seeing the floor at `tof_floor_z`, range `tof_range`,
        compliance `tof_alpha`. `imu_alpha`: compliance of the IMU gravity reading (0 = hard;
        > 0 trusts a noisy reading less, so the estimated body tilts less with the noise).
        `encoder_alpha`: the same for the joint-angle readings."""
        builder = cls(**kwargs)
        for body in spec.bodies.values():
            builder.add_body(body.name, body.verts)
            if len(body.faces):
                builder.meshes[body.name] = (body.verts, body.faces)
        for j in spec.joints.values():
            builder.add_hinge(j.name, j.parent, j.child, j.anchor, j.axis)
        for a in spec.actuators:
            builder.add_actuator(a.name, a.joint)
        for site in spec.sites.values():
            builder.add_site(site.name, site.body, site.pos, site.rot)
        if imu_site in spec.sites:
            builder.add_imu(imu_site, alpha=imu_alpha)
        if encoders:
            for a in spec.actuators:
                builder.add_encoder(a.joint, alpha=encoder_alpha)
        for site in tof_sites:
            if site in spec.sites:
                builder.add_tof(site, floor_z=tof_floor_z, low=tof_range[0], high=tof_range[1],
                                alpha=tof_alpha)
        z_min = min(b.verts[:, 2].min() for b in spec.bodies.values())
        for b in spec.bodies.values():
            patch = b.verts[b.verts[:, 2] < z_min + contact_eps]
            if len(patch):
                builder.add_contacts(b.name, patch_corners(patch))
        if len(builder.contacts) < 2:
            warnings.warn(f"only {len(builder.contacts)} body touches the floor: {list(builder.contacts)}")
        return builder

    # --- build --------------------------------------------------------------------------

    @staticmethod
    def _build(cb: ConstraintBuilder, state: State) -> list[AutogradConstraint]:
        # a fresh ConstraintBuilder holds one empty set; don't build it
        if not cb.constraint_sets[0]['points']:
            return []
        return cb.build(state)

    def build(
            self,
            batch: int = 1,
            floor_z: float | None = None,
            gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
            friction: float = 0.0,
            learn_friction: bool = False,
            total_mass: float | None = None,
            contact_alpha: float = CONTACT_ALPHA,
            contact_beta: float = CONTACT_BETA,
            friction_alpha: float = FRICTION_ALPHA,
            learn_contact: bool = True,
            dt: float = 0.002,
        ) -> Model:
        """`friction`: linear air drag on every point (`learn_friction`: a parameter, in
        log space, so `friction` > 0). Not the floor friction, which is `friction_alpha`.
        `total_mass`: the robot's mass, split evenly over its points to start with (if
        `learn_masses` the split is learned, the total never is); None warns and uses 1.

        Floor, per contact point: `contact_alpha`, `contact_beta` are the compliance and
        damping of the push up out of the floor (0, 0 = hard); `friction_alpha` is the
        compliance of the sideways grip (0 = full stick). `learn_contact`: all three are
        parameters (in log space, so all three > 0).

        `dt`: the sim step the gyro and joint-velocity readings assume; the model's
        `simulator()` uses it."""
        if learn_friction and not friction > 0:
            raise ValueError("learn_friction needs friction > 0 (learned in log space)")
        if learn_contact and not (contact_alpha > 0 and contact_beta > 0 and friction_alpha > 0):
            raise ValueError("learn_contact needs contact_alpha, contact_beta and "
                             "friction_alpha > 0 (learned in log space)")
        x = jnp.asarray(np.stack(self.positions), dtype=jnp.float32)          # (N, 3)
        masses = Masses.create(len(self.positions), total_mass=total_mass,
                               learnable=self.learn_masses)
        state = State.create(
            x_current=jnp.broadcast_to(x, (batch, *x.shape)),                # (B, N, 3)
            control_size=len(self.actuators),                                 # (B, n_act)
            observation_size=len(self.observations),                          # (B, n_obs)
        )
        constraints = [
            *self._build(self.lengths, state),
            *self._build(self.angles, state),
        ]
        contact_ids = [i for ids in self.contacts.values() for i in ids]
        if contact_ids:
            if floor_z is None:   # default: the floor is where the contacts are at build time
                floor_z = float(min(self.positions[i][2] for i in contact_ids))
            contact = FloorContactBuilder(floor_z, learnable=learn_contact)
            grip = FloorFrictionBuilder(floor_z, learnable=learn_contact)
            for i in contact_ids:
                contact.add_constraint([i], contact_alpha, beta=contact_beta)
                grip.add_constraint([i], friction_alpha)
            constraints += [*contact.build(state), *grip.build(state)]     # last: contact, then friction
        measurements = [m for mb in self._measurement_builders(dt) for m in mb.build(state)]
        dynamic = jnp.arange(len(self.positions), dtype=jnp.int32)          # no static points
        effects = [
            Inertia(dynamic, jnp.array([friction], dtype=jnp.float32), learnable=learn_friction),
            Gravity(dynamic, jnp.asarray(gravity, dtype=jnp.float32)),
        ]
        return Model(
            state=state,
            constraints=constraints,
            effects=effects,
            bodies=dict(self.bodies),
            joints=dict(self.joints),
            actuators=dict(self.actuators),
            contacts={k: list(v) for k, v in self.contacts.items()},
            sites=dict(self.sites),
            boxes=dict(self.boxes),
            lines=list(self.lines),
            faces=[list(f) for f in self.faces],
            floor_z=floor_z if contact_ids else None,
            measurements=measurements,
            observations=dict(self.observations),
            imu=self.imu,
            encoders=dict(self.encoders),
            tofs=dict(self.tofs),
            masses=masses,
            dt=dt,
            joint_bodies=dict(self.joint_bodies),
            site_bodies=dict(self.site_bodies),
            meshes=dict(self.meshes),
        )
