"""Roll out the tac + DiT world model next to MuJoCo, and the same with tac alone.

A gnoci-v2 PPO policy (--checkpoint) walks in MuJoCo with a held --command; the world model
(training/dit/world_model.py: tac's full step, then the mean of --samples DiT corrections)
starts from MuJoCo's first reading (`reset`) and then gets no readings. Modes:

  replay       open loop on the actions MuJoCo's policy took: how far does the world model
               drift from MuJoCo?
  closed_loop  the policy acting on the world model's own readings (with the env's sensor
               noise, command, last action and gait clock): can the policy walk in it?

Each mode runs with the DiT (`dit`) and with tac alone (`tac`). Outputs in recordings/dit/:
{checkpoint}_seed{S}_{mode}_{dit|tac}_{run}.mp4 (MuJoCo | world model), .npz and .png
(plot_rollout.py: base path, x, y and forward velocity against MuJoCo's).

Usage:
  .venv/bin/python gnoci_v2/scripts/dit_rollout.py --run polstruct_w256_d6
"""

import argparse
import math
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # gnoci_v2/: paths, tac_env, ...
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "training" / "dit"))

import imageio.v2 as imageio  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pyvista as pv  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from generate_rollouts import OBS_SLICE, make_env, reset_home  # noqa: E402
from eval_rollout import load_world_model  # noqa: E402
from paths import MJCF, RECORDINGS  # noqa: E402
from plot_rollout import plot  # noqa: E402
from policy import DEFAULT_CHECKPOINT, load_policy  # noqa: E402
from tac.constraints.measurement import imu_axes  # noqa: E402
from tac.viz.renderer import Renderer, rigid_fit  # noqa: E402

COMMAND = slice(6, 9)                    # the command's place in the 33-dim policy obs
VIEW = np.array([0.8, -1.0, 0.45])       # camera offset direction from the robot (world, at yaw 0)
DISTANCE, LOOKAT_Z = 0.9, 0.15           # m: camera to look-at point; look-at height


# --- MuJoCo -----------------------------------------------------------------------------------

def record_policy_rollout(env, policy, steps: int, seed: int, command) -> dict:
    """One MuJoCo rollout from home driven by the policy with a held command: per state
    (T+1, ...) obs (20), fallen, qpos, base velocity; action (T, 6); length (steps before
    the first fall, T+1 if none)."""
    command = jp.asarray(command, jp.float32)
    obs_slice = jp.asarray(OBS_SLICE)

    def hold(state):
        state.info["command"] = command
        state.info["step"] = jp.zeros_like(state.info["step"])  # never reaches the resample at 500
        return state.replace(obs={**state.obs, "state": state.obs["state"].at[COMMAND].set(command)})

    def rec(state):
        return {"obs": state.obs["state"][obs_slice], "fallen": state.done > 0,
                "qpos": state.data.qpos, "vel": env.get_local_linvel(state.data)}

    @jax.jit
    def rollout(rng):
        state = hold(reset_home(env, rng))

        def body(state, _):
            action = policy(state.obs["state"])
            state = hold(env.step(state, action))  # no reset on done: the rollout continues
            return state, (rec(state), action)

        _, (out, actions) = jax.lax.scan(body, state, None, steps)
        return jax.tree.map(lambda a, b: jp.concatenate([a[None], b]), rec(state), out), actions

    out, actions = jax.device_get(rollout(jax.random.PRNGKey(seed)))
    out = {k: np.asarray(v) for k, v in out.items()}
    out["action"] = np.asarray(actions)
    out["length"] = int(out["fallen"].argmax()) if out["fallen"].any() else steps + 1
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
    fwd = -VIEW / np.linalg.norm(VIEW)        # the camera sits at lookat - distance * forward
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


# --- tac --------------------------------------------------------------------------------------

def root_origin(model, x: np.ndarray) -> np.ndarray:
    """(T, 3) the root body's origin (MuJoCo's base position), carried by its box corners."""
    root = next(b for b in model.bodies if b not in {c for _, c in model.joint_bodies.values()})
    mj = mujoco.MjModel.from_xml_path(str(MJCF))
    data = mujoco.MjData(mj)
    mujoco.mj_forward(mj, data)
    o0, ids = data.xpos[mj.body(root).id], model.bodies[root]
    x0 = np.asarray(model.state.x_current[0, ids])
    out = []
    for xt in x:
        R, t = rigid_fit(x0, xt[ids])
        out.append(o0 @ R.T + t)
    return np.stack(out)


def forward_velocity(model, x: np.ndarray, dt: float) -> np.ndarray:
    """(T+1,) the IMU site's displacement per control step / dt along the IMU x axis (as
    MuJoCo's velocimeter). Row 0 is 0."""
    site = x[:, model.sites[model.imu.site]]
    axes = np.asarray(imu_axes(jp.asarray(x[:, model.imu.points]), jp.asarray(model.imu.mount)))
    v = np.zeros_like(site)
    v[1:] = (site[1:] - site[:-1]) / dt
    return np.einsum("tj,tj->t", axes[:, 0], v)


def render_tac(model, x: np.ndarray, width: int, height: int) -> np.ndarray:
    """(T+1, H, W, 3) images of the tac points x (T+1, N, 3), with MuJoCo's view: each body's
    mesh moved rigidly with its box corners, the boxes drawn faintly on top."""
    home = model.state
    renderer = Renderer(home, lines=model.lines, faces=model.faces, camera_distance=0.7,
                        opacity=0.15, off_screen=True, window_size=(width, height),
                        meshes=model.render_meshes())
    p = renderer.plotter
    p.set_background("white")
    p.add_mesh(pv.Plane(center=(0, 0, model.floor_z), direction=(0, 0, 1), i_size=40, j_size=40,
                        i_resolution=200, j_resolution=200), color="lightsteelblue", show_edges=True,
               edge_color="slategray", opacity=0.6)
    origins = root_origin(model, x)
    frames = []
    for xt, o in zip(x, origins):
        renderer.update(home.replace(x_current=xt[None]))
        focal = np.array([o[0], o[1], LOOKAT_Z])
        p.camera.focal_point = focal
        p.camera.position = focal + DISTANCE * VIEW / np.linalg.norm(VIEW)
        p.camera.up = (0, 0, 1)
        p.camera.view_angle = 45.0  # MuJoCo's default fovy
        frames.append(renderer.image())
    renderer.close()
    return np.stack(frames)


def write_video(path, sim_frames, tac_frames, length: int, dt: float, tac_label: str, speed: float) -> None:
    """Side-by-side MuJoCo | world model, played at `speed` x real time."""
    def label(frame, text):
        img = Image.fromarray(frame)
        ImageDraw.Draw(img).text((10, 8), text, fill=(0, 0, 0), font_size=18)
        return np.asarray(img)

    with imageio.get_writer(path, fps=speed / dt, codec="libx264", quality=8, macro_block_size=1) as w:
        for t, (a, b) in enumerate(zip(sim_frames, tac_frames)):
            tag = f"t = {t * dt:5.2f} s" + ("   FALLEN" if t >= length else "")
            w.append_data(np.hstack([label(a, f"MuJoCo   {tag}"), label(b, tac_label)]))


# --- main -------------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="A training/dit/runs/ or training/baseline/runs/ folder.")
    parser.add_argument("--mode", choices=("replay", "closed_loop", "both"), default="both")
    parser.add_argument("--checkpoint", type=pathlib.Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--command", type=float, nargs=3, default=(0.2, 0.0, 0.0), metavar=("VX", "VY", "YAW"))
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=int, default=4, help="DiT samples averaged per step.")
    parser.add_argument("--speed", type=float, default=0.5, help="Video speed relative to real time.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--out-dir", type=pathlib.Path, default=RECORDINGS / "dit")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # MuJoCo reference rollout (also the actions for replay).
    t0 = time.time()
    policy, _, _ = load_policy(args.checkpoint)
    env = make_env()
    roll = record_policy_rollout(env, policy, args.steps, args.seed, args.command)
    T, dt, L = args.steps, float(env.dt), roll["length"]
    print(f"MuJoCo {args.checkpoint.name}, command {tuple(args.command)}: "
          + (f"fell at step {L}" if L <= T else "no fall") + f"  ({time.time() - t0:.1f} s)")
    sim_frames = render_mujoco(env, roll["qpos"], args.width, args.height)
    info = reset_home(env, jax.random.PRNGKey(args.seed)).info
    phase0, phase_dt = info["phase"], info["phase_dt"]

    wm = load_world_model(args.run, args.samples)
    tenv, m, A = wm.env, wm.env.model, wm.env.action_size
    cfg = env._config
    scales = cfg.noise_config.scales
    qpos_noise = jp.asarray(env._qpos_noise_scale)
    command = jp.asarray(args.command, jp.float32)

    @jax.jit
    def policy_obs(o, last_act, phase, key):            # o (20,) dataset layout -> (33,)
        k = jax.random.split(key, 5)
        noisy = lambda kk, x, s: x + (2 * jax.random.uniform(kk, x.shape) - 1) * s
        return jp.concatenate([noisy(k[0], o[0:3], scales.gyro), noisy(k[1], o[3:6], scales.gravity), command,
                               noisy(k[2], o[6:12], qpos_noise), noisy(k[3], o[12:18], scales.joint_vel),
                               last_act, jp.cos(phase), jp.sin(phase),
                               jp.clip(noisy(k[4], o[18:20], scales.tof), 0.0, cfg.tof_max_range)])

    def rollout(mode, use_dit):
        key = jax.random.PRNGKey(args.seed)
        state = tenv.reset(jp.asarray(roll["obs"][:1]))
        state = state.update_control(tenv.targets(jp.zeros((1, A))))
        x_prev, a_prev = state.x_current, jp.zeros((1, A))
        xs, obs = [np.asarray(state.x_current[0])], [np.asarray(tenv.observe(state)[0])]
        for k in range(T):
            key, k1, k2 = jax.random.split(key, 3)
            if mode == "replay":
                a = jp.asarray(roll["action"][k][None], jp.float32)
            else:
                a = policy(policy_obs(tenv.observe(state)[0], a_prev[0], phase0 + k * phase_dt, k1))[None]
            x_prev, state, a_prev = state.x_current, wm.step(k2, x_prev, state, a, a_prev, use_dit), a
            xs.append(np.asarray(state.x_current[0]))
            obs.append(np.asarray(tenv.observe(state)[0]))
        return np.stack(xs), np.stack(obs)

    true_xy, true_v = roll["qpos"][:, :2], roll["vel"][:, 0]
    true_d = np.linalg.norm(true_xy[min(L, T + 1) - 1] - true_xy[0]) * 1000
    for mode in ("replay", "closed_loop") if args.mode == "both" else (args.mode,):
        for use_dit in (True, False):
            t0 = time.time()
            x, o = rollout(mode, use_dit)
            name = "dit" if use_dit else "tac"
            base = root_origin(m, x)
            fallen = (~np.asarray(tenv.upright(jp.asarray(o))) | (base[:, 2] < cfg.min_base_height)
                      | ~np.isfinite(x).all((1, 2)))
            n = int(fallen.argmax()) if fallen.any() else T + 1
            xy, v = base[:, :2], forward_velocity(m, x, dt)
            print(f"{mode} {name}: " + (f"fell at step {n}" if n <= T else "no fall")
                  + f"; distance {np.linalg.norm(xy[min(n, T + 1) - 1] - xy[0]) * 1000:.0f} mm (MuJoCo {true_d:.0f}), "
                  f"mean forward velocity {v[1:n].mean():.3f} m/s (MuJoCo {true_v[1:L].mean():.3f}); "
                  f"base height {base[:n, 2].mean() * 1000:.0f} mm (MuJoCo {roll['qpos'][:L, 2].mean() * 1000:.0f})"
                  f"  ({time.time() - t0:.0f} s)")
            label = (f"world model {args.run}" if use_dit else "tac alone") + f", {mode.replace('_', ' ')}"
            stem = args.out_dir / f"{args.checkpoint.name}_seed{args.seed}_{mode}_{name}_{args.run}".replace(".", "p")
            write_video(stem.with_suffix(".mp4"), sim_frames, render_tac(m, x, args.width, args.height),
                        L, dt, label, args.speed)
            np.savez_compressed(stem.with_suffix(".npz"), dt=np.float32(dt), length=np.int32(L),
                                command=np.float32(args.command), tac_x=x.astype(np.float32),
                                tac_obs=o.astype(np.float32), obs=roll["obs"].astype(np.float32),
                                tac_length=np.int32(n), true_xy=true_xy.astype(np.float32),
                                tac_xy=xy.astype(np.float32), true_forward_vel=true_v.astype(np.float32),
                                tac_forward_vel=v.astype(np.float32), tac_name=np.array(label))
            plot(stem.with_suffix(".npz"))


if __name__ == "__main__":
    main()
