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

- `core/state.py` — `State(x_current, x_previous, inv_mass, control, observation)`, a
  `flax.struct` (immutable). `x_current`/`x_previous` are `(B, N, 3)`, `inv_mass` `(B, N)`,
  `control` `(B, control_size)`, `observation` `(B, observation_size)` (measured readings,
  only enforced by `Simulator.estimate`). Build with `State.create(x_current, inv_mass,
  control_size=None, observation_size=None)` (keeps ≥1 column of each so gathers never hit an
  empty axis). Helpers: `update_x`, `update_control`, `update_observation(obs)`, `_get_x_w`.
- `core/sim.py` — `Simulator(constraints, effects, num_iter, dt, measurements=())`. `step` =
  `effect_step` then `constraint_step` (prediction/rollout: measurements ignored). `estimate` =
  the same but `constraint_step(state, measure=True)`, which applies `measurements` first in
  each sweep, then `constraints` (contact last), pulling the state to `state.observation`.
  `constraint_step` runs `num_iter` sweeps, threading a per-constraint Lagrange multiplier
  `lam` through each `constraint.apply(state, lam, dt) -> (state, lam)`. `observe(state)`
  returns the readings the state predicts, laid out like `state.observation`.
- `constraints/autograd.py` — **`AutogradConstraint`**, the canonical XPBD constraint and the
  thing to match. A constraint is defined by a scalar measure `C(points)` and its autodiff
  gradient `grad_C = jax.grad(...)`. `apply` does the XPBD update
  `Δλ = −(C + α̃λ) / (Σ wᵢ|∇ᵢC|² + α̃)`, `Δxᵢ = wᵢ ∇ᵢC Δλ`, with residual
  `C = C(x) − target(state)`. **`target(state) -> (B, m)` is the hook** for what a constraint
  aims at: override it (not `apply`) to change the goal while keeping the XPBD update. Default
  target = `rest − state.control[:, control]` (no offset where `control == −1`). Notable
  fields: `rest` (`None` ⇒ captured from the build-time state; else an absolute target),
  `control` (per-constraint index into `state.control`, `−1` = uncontrolled), `angular_wrap`
  (wraps the residual into `(−π, π]` — for joint angles), `name`.
- `constraints/builders.py` — `ConstraintBuilder` + `LengthBuilder`, `FloorContactBuilder`,
  `JointBuilder`, `PlanarBuilder`. Each subclass just supplies a `C`. `add_constraint(points,
  alpha, control=-1)` greedily partitions constraints into **point-disjoint sets** (graph
  colouring) so each built `AutogradConstraint` batches a set that can be solved in parallel.
  `build(state)` returns a `list[AutogradConstraint]`.
- `constraints/measurement.py` — **`MeasurementConstraint(AutogradConstraint)`**: overrides only
  `target` → `state.observation[:, obs_index]` (inherits `apply`); `read(state)` = `C(x)`, the
  predicted reading. Enforced only by `Simulator.estimate`. `MeasurementBuilder.add_constraint(points, alpha, obs_index)`.
  `GravityBuilder(mount, component)`: IMU gravity x or y (z follows from |g| = 1 for tilts
  < 90°); IMU axes = fixed `mount` rotation of a Gram–Schmidt frame on 3 corners of the IMU's
  body, so it only rotates that body and leaves yaw free.
- `constraints/hard_floor.py` — `HardFloorConstraint`, **not** XPBD: a hard projection that
  snaps penetrating points to `floor_z` and freezes their x/y (zeroes tangential velocity).
  Vectorised over a points array; matches the `apply(state, lam, dt) -> (state, lam)` interface
  so it drops into the same `Simulator` loop (it ignores `lam`).
- `effects/inertial.py` — `Inertia` (Verlet predict: advances `x_previous`, carries velocity,
  applies linear drag) and `Gravity` (adds `g·dt²` to `x_current` only). **Inertia is the one
  effect that advances `x_previous`, and must run before Gravity** — Gravity deliberately does
  not touch `x_previous` so momentum accumulates.
- `io/mjcf.py` — `load_mjcf(path) -> RobotSpec` (body tree, mesh verts, hinges, sites,
  actuator → joint map, home keyframe) from a MuJoCo XML.
- `model/builder.py` — `ModelBuilder.from_spec(spec).build() -> Model`: a PCA box per body,
  hinge axis points, actuators, floor contacts (lowest mesh vertices) and sites. Box corners
  are only the rigid scaffold and may poke below the floor; only contact points collide.
  `from_spec(imu_site='imu')` also calls `add_imu`, filling `model.measurements` (pass to
  `Simulator(..., measurements=...)`), `model.observations` (reading name → observation
  column) and `model.imu`; `model.floor_z` is stored.
- `model/estimate.py` — `match_state(model, observation, state=None)`: a state at rest matching
  a reading (e.g. a dataset rollout's start): rigid pre-rotation to the measured gravity, then
  the measurement + rigid constraints, then dropped onto the floor. Joint-angle and contact
  measurements are still to do.
- `viz/renderer.py` — `pyvista`-based interactive `Renderer(state, lines, faces)`.
- `examples/` — `box.py`, `joint.py`, `length.py`, `gnoci.py` (open a pyvista
  window; need a display). `assets/box.gif` is a headless recording of the box rollout,
  embedded in the README.
- `gnoci_v2/` — the current robot: `desc/robot.xml` + meshes, `run.py` (tac rollout in a
  pyvista window), `generate_rollouts.py` (MuJoCo ground-truth dataset).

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
saves only what the real robot can measure: gyro, gravity direction, joint angles and joint
velocities (18 dims), with sensor noise and fixed latency (actuators 10 ms, IMU 6 ms). Nothing else is random:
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

- **The `C` contract is the #1 shape gotcha.** `C: (B, n, k, 3) -> (B, n)` — it must reduce
  over *both* the `k` points in each constraint *and* the coordinate axis, returning **one
  scalar per constraint** (no trailing keepdim `1`). `apply` adds the `[..., None]` itself.
  See `LengthBuilder.C` for the canonical shape.
- **Application order:** effects first (`Inertia` → `Gravity`), then constraints; within the
  constraint list go length/rigidity → joints/actuators → **contact last** (hard/contact
  projections must come after anything that could pull a point back through the floor).
- **Batched from day one** — everything is `(B, …)` and `B > 1` is supported; document tensor
  shapes inline (e.g. `# (B, n, k, 3)`), since shape bugs are the main hazard in the batched math.
- Prefer an **optional constructor param** (e.g. `create(..., rest=None)`, `control=-1`) over a
  post-build `.replace()` when a value can be defaulted-from-state or overridden — `None`/`-1`
  means "derive it", otherwise use what's passed. [[constraint-rest-param]]
- **Do not write pytest files unless explicitly asked** ([[no-tests-unless-asked]]). Deliver the
  model/example and verify with a headless run + inline print/assert.
- Target devices are CPU + CUDA only (no MPS).
