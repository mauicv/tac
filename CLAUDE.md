# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`tac` is a minimal, differentiable **XPBD (position-based dynamics) physics engine** in
**JAX**, built around a bipedal robot ("gnoci").

**Current aim (stretch goal): a diffusion world model with an XPBD prior.** One XPBD step
gives a cheap, physically plausible guess of the next state. A diffusion model is trained
to **transport that prior to the true next state**, learning the gap between the simple
XPBD model and reality. So `tac` is the prior/base distribution, not the final predictor.
Keep the XPBD step cheap, batched and differentiable, since it runs inside the
training loop.

Roadmap:
1. **Now — MuJoCo sim as ground truth.** The model is `gnoci_v2/desc/robot.xml` (loaded via
   `tac.io.load_mjcf` + `ModelBuilder`). MuJoCo rollouts (the `mujoco` dev dependency and the
   `gnoci-v2` sim package from `../gnoci/gnoci-v2`) are the "true next state" the diffusion
   model is trained toward.
2. **Later — the real robot** that the sim models, where the true next state has to come from
   onboard sensors (IMU, joint encoders, foot contacts). The observation/estimation work in
   `plan.md` (sensor readings as measurement constraints) is the bridge to that stage.

The earlier framing (`tac` as a standalone state estimator) is now secondary. It only
matters as a way to get states from real-robot sensor data.

## Core abstraction

Two things:

1. **Point** — just a position `(x, y, z)`. No stored orientation, no quaternion, no frame.
2. **Constraint** — a scalar relationship between points, projected by the XPBD solver. The
   atom is `length`; joints (revolute hinges), planarity, and contact build on it.

A **rigid body is not a primitive** — it's just a set of points wired together by pairwise
`length` constraints (see `examples/box.py`, which builds all 28 pairwise lengths across the
8 cube points). Orientation is never stored; it emerges from the point positions.

Consequences: no per-point quaternions, the solver is **positions-only**, state is **batched
from day one** as `(B, N, 3)`, and velocity is implicit (Verlet: `v = x_current − x_previous`).

## Current state of the code (JAX)

- `core/state.py` — `State(x_current, x_previous, control, observation)`, a `flax.struct`
  (immutable). `x_current`/`x_previous` are `(B, N, 3)`, `control` `(B, control_size)`,
  `observation` `(B, observation_size)` (measured readings, only enforced by
  `Simulator.estimate`). Build with `State.create(x_current, control_size=None,
  observation_size=None)` (keeps ≥1 column of each so gathers never hit an empty axis).
  Helpers: `update_x`, `update_control`, `update_observation(obs)`, `_get_x(idx)`. Masses are
  **not** in the state (see `Masses`).
- `core/masses.py` — `Masses`, per-point masses, a model parameter owned by the `Simulator`:
  mass = `total_mass * softmax(log_mass)`, `(N,)`, not batched. `total_mass` is set by the
  user (`Masses.create(N, total_mass=...)`; `None` warns and uses 1) and never learned, since
  scaling all masses is indistinguishable from scaling all compliances (a total of k behaves
  like α/k, β·k); only the split between points is learnable (`learnable=True`).
- `core/sim.py` — `Simulator(constraints, effects, masses, num_iter, dt, measurements=())`. `step` =
  `effect_step` then `constraint_step` (prediction/rollout: measurements ignored). `estimate` =
  the same but `constraint_step(state, measure=True)`, which applies `measurements` first in
  each sweep, then `constraints` (contact last), pulling the state to `state.observation`.
  `constraint_step` runs `num_iter` sweeps, threading a per-constraint Lagrange multiplier
  `lam` through each `constraint.apply(state, lam, dt, inv_mass=w) -> (state, lam)` (`w` from
  `masses.inv_mass()`, computed once per `constraint_step`). `observe(state)` returns the readings the
  state predicts, laid out like `state.observation`. **Learnable params are functional:**
  `sim.params()` is a pytree `{'constraints': [...], 'measurements': [...], 'effects': [...],
  'masses': {...}}` (log space, one dict per object, `{}` if not learnable), and
  `sim.update(params)` returns a new `Simulator` with them written in, so a loss is
  `loss(params, state) = f(sim.update(params).step(state))`.
- `constraints/autograd.py` — **`AutogradConstraint`**, the canonical XPBD constraint and the
  thing to match. A constraint is defined by a scalar measure `C(points, points_prev)` (the
  points now and at the start of the step, `state.x_previous`, so it can measure motion, e.g.
  friction; most measures ignore the second argument) and its autodiff gradient w.r.t. the
  current points, `grad_C`. `apply` does the damped XPBD update
  `Δλ = −(C + α̃λ + γ ∇C·(x − x_prev)) / ((1 + γ) Σ wᵢ|∇ᵢC|² + α̃)`, `Δxᵢ = wᵢ ∇ᵢC Δλ`,
  `α̃ = α/dt²`, `γ = αβ/dt` (`beta` = damping; no effect when α = 0), with residual
  `C = C(x, x_prev) − target(state)`. **`target(state) -> (B, m)` is the hook** for what a constraint
  aims at: override it (not `apply`) to change the goal while keeping the XPBD update. Default
  target = `rest − state.control[:, control]` (no offset where `control == −1`). Notable
  fields: `rest` (`None` ⇒ captured from the build-time state; else an absolute target),
  `control` (per-constraint index into `state.control`, `−1` = uncontrolled), `angular_wrap`
  (wraps the residual into `(−π, π]` — for joint angles), `name`, `learnable` + `param_names`
  (which of `alpha`, `beta` are learned, in log space, so they must be > 0).
- `constraints/builders.py` — `ConstraintBuilder` + `LengthBuilder`, `JointBuilder`,
  `PlanarBuilder`, and the floor: `FloorContactBuilder(floor_z)` (`C = min(0, z − floor_z)`:
  pushes a point back up; α > 0 lets it sink, a damped spring with β; α = 0 is a hard floor)
  and `FloorFrictionBuilder(floor_z)` (`C` = the point's sideways slide this step while
  touching: pulls it back; α = 0 is full stick; learns α only; no Coulomb limit). Each subclass
  just supplies a `C`. `add_constraint(points, alpha, control=-1, beta=0)` greedily partitions constraints into **point-disjoint sets** (graph
  colouring) so each built `AutogradConstraint` batches a set that can be solved in parallel.
  `build(state)` returns a `list[AutogradConstraint]`.
- `constraints/measurement.py` — **`MeasurementConstraint(AutogradConstraint)`**: overrides only
  `target` → `state.observation[:, obs_index]` (inherits `apply`); `read(state)` = `C(x, x_prev)`, the
  predicted reading. Enforced only by `Simulator.estimate`. `MeasurementBuilder.add_constraint(points, alpha, obs_index)`.
  `GravityBuilder(mount, component)`: IMU gravity x or y (z follows from |g| = 1 for tilts
  < 90°); IMU axes = fixed `mount` rotation of a Gram–Schmidt frame on 3 corners of the IMU's
  body, so it only rotates that body and leaves yaw free. `GyroBuilder(mount, component, dt)`:
  body rate in the IMU frame from the frame's turn between `x_prev` and `x`.
  `JointAngleBuilder` (MuJoCo-sign angle, 0 at the build pose via `zero=True`: `rest` is
  then a reading offset) and `JointVelocityBuilder(dt)` on an actuator's 4 hinge points.
  `enforced` (per measurement, set by its builder): whether `estimate` pulls the state
  towards it; `False` = only read by `observe`. **Principle: enforce the sensors the state is
  derived from (joint angles, gravity; ToF to come), only read those derived from the state
  (joint velocity from the joint angles; the gyro).** Velocity follows from successive
  estimates. Enforcing a rate reading by moving `x` (x_prev is fixed) fights the pose
  readings and the estimate diverges; doing it properly (e.g. a raw gyro/accelerometer
  instead of the gravity vector) needs a mode that corrects the velocity (x_prev) instead.
- `effects/inertial.py` — `Inertia` (Verlet predict: advances `x_previous`, carries velocity,
  applies linear drag) and `Gravity` (adds `g·dt²` to `x_current` only). **Inertia is the one
  effect that advances `x_previous`, and must run before Gravity** — Gravity deliberately does
  not touch `x_previous` so momentum accumulates.
- `io/mjcf.py` — `load_mjcf(path) -> RobotSpec` (body tree, mesh verts, hinges, sites,
  actuator → joint map, home keyframe) from a MuJoCo XML.
- `model/builder.py` — `ModelBuilder.from_spec(spec).build() -> Model`: a PCA box per body,
  hinge axis points, actuators, floor contacts (lowest mesh vertices) and sites. Box corners
  are only the rigid scaffold and may poke below the floor; only contact points collide.
  `from_spec(imu_site='imu', encoders=True)` also calls `add_imu` (gravity x, y + gyro x, y, z)
  and `add_encoder` per actuated joint (`{joint}_pos`, `{joint}_vel`), filling
  `model.measurements`, `model.observations` (reading name → observation column),
  `model.imu` and `model.encoders`; `model.floor_z` is stored. `build(total_mass=..., contact_alpha,
  contact_beta, friction_alpha, learn_contact=True, dt=0.002)`: the floor is a contact then a friction
  constraint per contact point, last in `model.constraints`; actuators, floor and the mass
  split are learnable by default. `model.simulator(num_iter)` builds the `Simulator` with the model's `dt` (the rate readings
  divide by it; a different `dt` is refused).
  Defaults are tuned at total_mass = 1 (no physical units).
- `model/estimate.py` — `match_state(model, observation, state=None)`: a state at rest matching
  a reading (e.g. a dataset rollout's start): exact joint angles by rigidly rotating each
  encoder joint's child subtree about its hinge (the measurement constraints alone converge
  very slowly through the hard lengths), rigid pre-rotation to the measured gravity, then
  the (pose) measurement + rigid constraints (actuators left out when there are encoders),
  then dropped onto the floor. Contact (ToF) measurements are still to do.
- `viz/renderer.py` — `pyvista`-based `Renderer(state, lines, faces)` (interactive, or
  `off_screen=True` + `image()`). Optional `meshes={name: (point_ids, verts, tris)}` (e.g.
  `model.render_meshes()`: the STL triangles `load_mjcf` keeps per body as `Body.faces`)
  move rigidly with their points (best fit, `rigid_fit`) from `mesh_state` (default `state`).
- `examples/` — `box.py`, `joint.py`, `length.py`, `gnoci.py` (open a pyvista
  window; need a display). `assets/box.gif` is a headless recording of the box rollout,
  embedded in the README.
- `gnoci_v2/` — the current robot: `desc/robot.xml` + meshes, `run.py` (tac rollout in a
  pyvista window), `generate_rollouts.py` (MuJoCo ground-truth dataset), `match_rollout.py`
  (one MuJoCo rollout vs `match_state` per reading, side-by-side video in `recordings/`) and
  `estimate_rollout.py` (same, but tac starts from `match_state` and is rolled forward with
  `Simulator.estimate`, actuator targets = measured joint angles) and `command_rollout.py`
  (from `match_state`, then open loop: `Simulator.step` driven by the recorded commands, no
  readings; the bare XPBD prior). All take `--speed` (video playback, 0.25 = 4x slower).

## Commands

uv-managed project; the virtualenv is `.venv/` (Python ≥ 3.12). Prefer `.venv/bin/python`.

```bash
# sync deps incl. the viz extra (a plain `uv sync` uninstalls pyvista/vtk)
uv sync --extra viz

# run an example (pyvista opens a window; needs a display)
.venv/bin/python examples/box.py

# tests are CO-LOCATED under src/tac/**/tests/, NOT in a top-level tests/ dir.
# pyproject's `testpaths = ["tests"]` is stale, so point pytest at src:
.venv/bin/python -m pytest src

# generate MuJoCo rollouts of noisy sensor observations (o_0, a_0, …, o_T) as .npz into gnoci_v2/dataset/
.venv/bin/python gnoci_v2/generate_rollouts.py --num-rollouts 1000 --steps 100
```

`gnoci_v2/generate_rollouts.py` rolls out the gnoci-v2 joystick env with random actions and
saves only what the real robot can measure: gyro, gravity direction, joint angles, joint
velocities and foot ToF distances (20 dims), with sensor noise and fixed latency (actuators 10 ms, IMU 6 ms). Nothing else is random:
every rollout starts at home and pushes are off. Only the sole spheres collide in
that sim, so steps after a fall are invalid. Each rollout's `length` marks where they start.

`gnoci-v2` (the MuJoCo sim package) is a **dev** dependency pointing to `../gnoci/gnoci-v2`,
so it needs that sibling checkout; `playground` (mujoco_playground, needed by its envs) is
also dev-only. Keep both out of the core dependencies.

Note: the co-located tests are currently **stale** — they construct `State` with the old
signature and fail at collection/first assert. Don't trust a red test suite as a signal about
your change; verify with a quick headless run + inline check instead (below).

`pyproject`'s `viz` extra pins `numpy<2`, but the JAX tree does not need it (that pin was for
the old x86-macOS torch wheel) and the working env runs numpy 2.x fine — treat the pin/comment
as stale if it gets in the way.

## Conventions

- **The `C` contract is the #1 shape gotcha.** `C: (B, n, k, 3), (B, n, k, 3) -> (B, n)`
  (points now, points at the start of the step) — it must reduce
  over *both* the `k` points in each constraint *and* the coordinate axis, returning **one
  scalar per constraint** (no trailing keepdim `1`). `apply` adds the `[..., None]` itself.
  See `LengthBuilder.C` for the canonical shape.
- **Application order:** effects first (`Inertia` → `Gravity`), then constraints; within the
  constraint list go length/rigidity → joints/actuators → **floor contact → floor friction
  last** (contact must come after anything that could pull a point back through the floor).
- **Batched from day one** — everything is `(B, …)` and `B > 1` is supported; document tensor
  shapes inline (e.g. `# (B, n, k, 3)`), since shape bugs are the main hazard in the batched math.
- Prefer an **optional constructor param** (e.g. `create(..., rest=None)`, `control=-1`) over a
  post-build `.replace()` when a value can be defaulted-from-state or overridden — `None`/`-1`
  means "derive it", otherwise use what's passed. [[constraint-rest-param]]
- **Do not write pytest files unless explicitly asked** ([[no-tests-unless-asked]]). Deliver the
  model/example and verify with a headless run + inline print/assert.
- Target devices are CPU + CUDA only (no MPS).
