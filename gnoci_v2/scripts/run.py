"""gnoci v2 loaded from its MJCF: PCA boxes per body, hinge axis points, actuators,
foot contacts and sites, all built by ModelBuilder. Drops the robot from 2 cm, then
drives a slow sinusoid on the hips and knees. Opens a pyvista window (needs a display),
drawing the robot's STL meshes moved rigidly with its (faint) boxes.

Also illustrates the learnable-parameter pattern: `sim.params()` gives the learnable
values (log space) as a pytree, and `sim.update(params)` returns a new simulator with
them written back. The jitted step takes `params` as an argument, the same shape a
training loss would have: `loss(params, state) = objective(sim.update(params).step(state))`.
"""
from pathlib import Path
import math
import time

import jax
import jax.numpy as jnp

from tac.io import load_mjcf
from tac.model.builder import ModelBuilder
from tac.viz.renderer import Renderer

MJCF = Path(__file__).parent / 'desc' / 'robot.xml'
DT = 0.002
NUM_ITER = 20
STEPS_PER_FRAME = 10           # 20 ms of sim per rendered frame
DROP = 0.02                    # start this far above the floor (m)
AMPLITUDE = 0.15               # rad
PERIOD = 2.0                   # s
TOTAL_MASS = 1.0               # robot mass, split evenly over its points (scale is relative to alpha)
ACTUATOR_STIFFNESS = 1.0       # >1 stiffer actuators (alpha / this), via the params pytree


def build_env():
    spec = load_mjcf(MJCF)
    model = ModelBuilder.from_spec(spec).build(total_mass=TOTAL_MASS, dt=DT)

    state = model.state
    lift = jnp.array([0.0, 0.0, DROP])
    state = state.replace(x_current=state.x_current + lift, x_previous=state.x_previous + lift)

    simulator = model.simulator(num_iter=NUM_ITER)

    @jax.jit
    def step_fn(params, state):
        sim = simulator.update(params)          # new simulator; `simulator` is untouched

        def scanstep(state, _):
            return sim.step(state), None

        state, _ = jax.lax.scan(scanstep, state, None, length=STEPS_PER_FRAME)
        return state

    return model, simulator, state, step_fn


def describe_params(params):
    """Print which constraint sets / effects carry learnable params, in natural units."""
    for group in ('constraints', 'measurements', 'effects'):
        for i, p in enumerate(params[group]):
            for name, v in p.items():
                print(f"  {group}[{i}].{name[4:]}: {jnp.exp(v)}")
    if params['masses']:            # log masses up to a constant: softmax gives the split
        m = jax.nn.softmax(params['masses']['log_mass']) * TOTAL_MASS
        print(f"  masses: {m.shape[0]} points, {float(m.min()):.4g}..{float(m.max()):.4g}, "
              f"total {float(m.sum()):.4g}")


def stiffen(params, simulator, factor: float):
    """Scale the actuators' compliance alpha by 1/factor (log space: subtract log factor).
    `params['constraints']` lines up with `simulator.constraints`, which gives the names
    (the floor's contact and friction alphas are learnable too, and left alone)."""
    constraints = [
        {k: v - math.log(factor) if (c.name == 'joint' and k == 'log_alpha') else v
         for k, v in p.items()}
        for c, p in zip(simulator.constraints, params['constraints'])
    ]
    return {**params, 'constraints': constraints}


def control_at(model, t: float) -> jnp.ndarray:
    """(1, n_act) target joint angles: hips and knees swing together, hip_lat held."""
    u = [0.0] * len(model.actuators)
    s = AMPLITUDE * math.sin(2 * math.pi * t / PERIOD)
    for name in ('left_hip_lat', 'right_hip_lat'):
        u[model.actuators[name]] = s
    for name in ('left_knee', 'right_knee'):
        u[model.actuators[name]] = -s
    return jnp.array([u])


if __name__ == "__main__":
    start = time.perf_counter()
    model, simulator, state, step_fn = build_env()

    params = simulator.params()
    print("learnable params:")
    describe_params(params)
    params = stiffen(params, simulator, ACTUATOR_STIFFNESS)

    state = step_fn(params, state)                            # compile
    print(f"{state.x_current.shape[1]} points, {len(model.constraints)} constraint sets, "
          f"startup {time.perf_counter() - start:.1f}s")

    # the boxes faint, the STL meshes moving rigidly with them; `state` is already lifted
    # and stepped, so the meshes are placed from the build pose (`model.state`)
    renderer = Renderer(state, lines=model.lines, faces=model.faces, camera_distance=0.7, opacity=0.15,
                        meshes=model.render_meshes(), mesh_state=model.state)

    t = 0.0
    for _ in range(2000):
        state = state.update_control(control_at(model, t))
        state = step_fn(params, state)
        t += DT * STEPS_PER_FRAME
        renderer.update(state)
