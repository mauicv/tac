"""Record one MuJoCo rollout and compare it with the tac states matched to its readings.

a) Roll out the gnoci-v2 joystick env from home with random actions, set up as in
   generate_rollouts.py (same noise and latencies, pushes off), and record the noisy
   sensor readings (the 20-dim `obs` of the dataset), the actions, the noiseless MuJoCo
   state and an image of the sim at every control step (dt = 20 ms).
b) Run tac's `match_state` on every reading (each step on its own, all as one batch) to
   get a sequence of tac states, and render them with tac's `Renderer` (off screen).
c) Write a side-by-side video: MuJoCo on the left, tac on the right.

`match_state` only uses what tac can measure: gravity x/y and joint angles (enforced);
gyro and joint velocities are only read, and the ToF readings aren't used yet. x, y and
yaw are unobservable, so the tac robot stays at its home x, y and yaw. To compare like
with like, the MuJoCo camera follows the robot's x, y and turns with its yaw. Each tac
state is matched independently and at rest, so the right-hand side shows the pose the
readings imply, not a simulated motion.

The sim only lets the sole spheres collide, so after a fall (`length`) the MuJoCo
robot sinks through the floor and tac (which assumes < 90° tilt) is no longer meaningful.

Outputs (in --out-dir, named by seed):
  rollout_seed{S}.npz   obs (T+1, 20), action (T, 6), fallen (T+1,), length, sim_qpos
                        (T+1, 19), sim_frames (T+1, H, W, 3) uint8, tac_x (T+1, N, 3)
                        (matched tac points), obs_names, dt
  rollout_seed{S}.mp4   side-by-side video, at --speed x real time (default 0.5: 25 fps)

Usage:
  .venv/bin/python gnoci_v2/match_rollout.py --steps 150 --seed 0
"""

import argparse
import math
import pathlib
import time

import imageio.v2 as imageio
import jax
import jax.numpy as jp
import mujoco
import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw

from generate_rollouts import JOINTS, OBS_NAMES, OBS_SLICE, make_env, reset_home
from tac.io import load_mjcf
from tac.model.builder import ModelBuilder
from tac.model.estimate import match_state, upright
from tac.viz.renderer import Renderer, rigid_fit

MJCF = pathlib.Path(__file__).parent / "desc" / "robot.xml"
VIEW = np.array([0.8, -1.0, 0.45])  # camera offset direction from the robot (world, at yaw 0)
DISTANCE = 0.9  # m, camera to look-at point
LOOKAT_Z = 0.15  # m, height of the look-at point
STEP_KEYS = ("obs", "fallen", "qpos")


def record_rollout(env, steps: int, seed: int, amplitude: float) -> dict:
    """a) One rollout from home: readings, actions, noiseless qpos. (T+1, …) per state."""
    obs_slice = jp.asarray(OBS_SLICE)
    reset = jax.jit(lambda rng: reset_home(env, rng))
    step = jax.jit(env.step)

    def rec(state):
        return {"obs": state.obs["state"][obs_slice], "fallen": state.done > 0, "qpos": state.data.qpos}

    rng = jax.random.PRNGKey(seed)
    rng, reset_rng = jax.random.split(rng)
    state = reset(reset_rng)
    out = {k: [v] for k, v in rec(state).items()}
    actions = []
    for _ in range(steps):
        rng, act_rng = jax.random.split(rng)
        action = amplitude * jax.random.uniform(act_rng, (env.action_size,), minval=-1.0, maxval=1.0)
        state = step(state, action)  # no reset on done: the rollout continues
        actions.append(action)
        for k, v in rec(state).items():
            out[k].append(v)
    out = {k: np.stack(jax.device_get(v)) for k, v in out.items()}
    out["action"] = np.stack(jax.device_get(actions))
    fallen = out["fallen"]
    out["length"] = int(fallen.argmax()) if fallen.any() else steps + 1
    return out


def yaw_of(qpos: np.ndarray) -> float:
    w, x, y, z = qpos[3:7]  # free joint quaternion
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def render_mujoco(env, qpos: np.ndarray, width: int, height: int) -> np.ndarray:
    """(T+1, H, W, 3) images of the sim, the camera following the base x, y and yaw."""
    model = env.mj_model
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = DISTANCE
    # MuJoCo: the camera sits at lookat - distance * forward, forward from azimuth/elevation.
    fwd = -VIEW / np.linalg.norm(VIEW)
    cam.elevation = math.degrees(math.asin(fwd[2]))
    azimuth0 = math.degrees(math.atan2(fwd[1], fwd[0]))
    frames = []
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for q in qpos:
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            cam.lookat[:] = (q[0], q[1], LOOKAT_Z)
            cam.azimuth = azimuth0 + math.degrees(yaw_of(q))
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render().copy())
    return np.stack(frames)


def tac_observation(model, obs: np.ndarray, default_pose: np.ndarray) -> jp.ndarray:
    """Dataset readings (T+1, 20) -> tac's observation layout (T+1, n_obs).

    Dataset joint angles are relative to the sim's default pose; tac's are 0 at its build
    pose (the MJCF's qpos0, all zeros): add the default pose back. gravity z is only read
    (it tells upright from upside down: `upright`); the foot ToF readings go to the
    model's ToF sensors, if it has them."""
    col = {n: i for i, n in enumerate(OBS_NAMES)}
    out = np.zeros((obs.shape[0], len(model.observations)), np.float32)
    for a in "xyz":
        out[:, model.observations[f"imu_gyro_{a}"]] = obs[:, col[f"gyro_{a}"]]
    for a in "xyz":
        if f"imu_gravity_{a}" in model.observations:
            out[:, model.observations[f"imu_gravity_{a}"]] = obs[:, col[f"gravity_{a}"]]
    for k, j in enumerate(JOINTS):
        out[:, model.observations[f"{j}_pos"]] = obs[:, col[f"{j}_pos"]] + default_pose[k]
        out[:, model.observations[f"{j}_vel"]] = obs[:, col[f"{j}_vel"]]
    for site, name in (("l_tof", "tof_left"), ("r_tof", "tof_right")):
        if site in model.observations:
            out[:, model.observations[site]] = obs[:, col[name]]
    return jp.asarray(out)


def render_tac(model, x: np.ndarray, width: int, height: int) -> np.ndarray:
    """(T+1, H, W, 3) images of the tac points x (T+1, N, 3), with the same view as MuJoCo.

    Each body's mesh is moved rigidly with its 8 box corners (the Renderer's `meshes`), so
    the image shows the pose the points imply; the boxes (tac's actual points) are drawn
    faintly on top. The camera follows the root body's origin, as MuJoCo's follows the base."""
    home = model.state
    x0 = np.asarray(home.x_current[0])
    renderer = Renderer(home, lines=model.lines, faces=model.faces, camera_distance=0.7,
                        opacity=0.15, off_screen=True, window_size=(width, height),
                        meshes=model.render_meshes())
    p = renderer.plotter
    p.set_background("white")
    p.add_mesh(pv.Plane(center=(0, 0, model.floor_z), direction=(0, 0, 1), i_size=40, j_size=40,
                        i_resolution=200, j_resolution=200), color="lightsteelblue", show_edges=True,
               edge_color="slategray", opacity=0.6)
    root = next(b for b in model.bodies if b not in {c for _, c in model.joint_bodies.values()})
    mj = mujoco.MjModel.from_xml_path(str(MJCF))
    data = mujoco.MjData(mj)
    mujoco.mj_forward(mj, data)
    origin0 = data.xpos[mj.body(root).id].copy()   # root body origin at the build pose
    frames = []
    for xt in x:
        renderer.update(home.replace(x_current=xt[None]))
        R, t = rigid_fit(x0[model.bodies[root]], xt[model.bodies[root]])
        o = origin0 @ R.T + t
        focal = np.array([o[0], o[1], LOOKAT_Z])
        p.camera.focal_point = focal
        p.camera.position = focal + DISTANCE * VIEW / np.linalg.norm(VIEW)
        p.camera.up = (0, 0, 1)
        p.camera.view_angle = 45.0  # MuJoCo's default fovy
        frames.append(renderer.image())
    renderer.close()
    return np.stack(frames)


def write_video(path, sim_frames, tac_frames, length: int, dt: float, tac_label: str,
                speed: float = 1.0, valid: np.ndarray | None = None) -> None:
    """Side-by-side MuJoCo | tac video, one frame per control step, played at `speed` x
    real time (0.25 = 4x slower). Below 1 the frame rate drops (to 50 * speed fps); the
    time stamps in the frames stay sim time. `valid` (T+1,) bool: frames whose reading
    tac can't use (`upright` False) are marked on the tac side."""
    if speed <= 0:
        raise ValueError(f"speed must be > 0, got {speed}")
    with imageio.get_writer(path, fps=speed / dt, codec="libx264", quality=8, macro_block_size=1) as w:
        for t, (a, b) in enumerate(zip(sim_frames, tac_frames)):
            tag = f"t = {t * dt:5.2f} s" + ("   FALLEN" if t >= length else "")
            bad = valid is not None and not valid[t]
            w.append_data(np.hstack([label(a, f"MuJoCo   {tag}"),
                                     label(b, tac_label + ("   INVALID: tilt > 60°" if bad else ""))]))


def label(frame: np.ndarray, text: str) -> np.ndarray:
    img = Image.fromarray(frame)
    ImageDraw.Draw(img).text((10, 8), text, fill=(0, 0, 0), font_size=18)
    return np.asarray(img)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=150, help="Control steps (dt = 20 ms).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amplitude", type=float, default=1.0,
                        help="Random actions are uniform in [-amplitude, amplitude] (dataset: 1).")
    parser.add_argument("--noise-level", type=float, default=1.0, help="Scales the env's sensor noise; 0 = clean.")
    parser.add_argument("--num-iter", type=int, default=20, help="match_state constraint sweeps.")
    parser.add_argument("--speed", type=float, default=0.5,
                        help="Video playback speed relative to real time (default 0.5 = 2x slower).")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(__file__).parent / "recordings")
    args = parser.parse_args()

    t0 = time.time()
    env = make_env(noise_level=args.noise_level)
    roll = record_rollout(env, args.steps, args.seed, args.amplitude)
    L = roll["length"]
    print(f"a) rollout: {args.steps} steps, "
          + (f"fell at step {L}" if L <= args.steps else "no fall") + f"  ({time.time() - t0:.1f} s)")

    t0 = time.time()
    sim_frames = render_mujoco(env, roll["qpos"], args.width, args.height)
    print(f"   MuJoCo frames {sim_frames.shape}  ({time.time() - t0:.1f} s)")

    t0 = time.time()
    model = ModelBuilder.from_spec(load_mjcf(MJCF)).build(total_mass=1.0, dt=env.sim_dt)
    obs = tac_observation(model, roll["obs"], np.asarray(env._default_pose))
    states = jax.jit(lambda o: match_state(model, o, num_iter=args.num_iter))(obs)  # batch = time
    tac_x = np.asarray(states.x_current)  # (T+1, N, 3)
    # How well the matched states reproduce the enforced readings (gravity x/y, joint angles).
    pred = np.asarray(model.simulator(num_iter=1).observe(states))
    err = lambda names: np.abs(pred[:L, [model.observations[n] for n in names]]
                               - np.asarray(obs)[:L, [model.observations[n] for n in names]])
    ok = np.asarray(upright(model, obs))
    print(f"   readings tilted > 60° (not valid for tac): {(~ok).sum()} of {len(ok)}"
          + (f", first at step {int(np.argmin(ok))}" if not ok.all() else ""))
    print(f"b) match_state: {tac_x.shape[0]} states  ({time.time() - t0:.1f} s); "
          f"max |reading error| before the fall: gravity "
          f"{err([f'imu_gravity_{a}' for a in 'xy']).max():.2e}, joint angles "
          f"{err([f'{j}_pos' for j in JOINTS]).max():.2e} rad"
          + (f", ToF {err(list(model.tofs)).max() * 1000:.1f} mm" if model.tofs else ""))

    t0 = time.time()
    tac_frames = render_tac(model, tac_x, args.width, args.height)
    print(f"   tac frames {tac_frames.shape}  ({time.time() - t0:.1f} s)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"rollout_seed{args.seed}"
    dt = float(env.dt)
    video = stem.with_suffix(".mp4")
    valid = np.asarray(upright(model, obs))
    write_video(video, sim_frames, tac_frames, L, dt, "tac  match_state", args.speed, valid)
    np.savez_compressed(
        stem.with_suffix(".npz"),
        obs=roll["obs"].astype(np.float32), action=roll["action"].astype(np.float32),
        fallen=roll["fallen"], length=np.int32(L), sim_qpos=roll["qpos"].astype(np.float32),
        sim_frames=sim_frames, tac_x=tac_x.astype(np.float32),
        obs_names=np.array(OBS_NAMES), dt=np.float32(dt),
    )
    print(f"c) wrote {video} and {stem.with_suffix('.npz')}  ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
