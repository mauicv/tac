"""Run a trained gnoci-v2 policy in the MuJoCo joystick env and track it with tac's estimator.

a) Roll out the joystick env (set up as in generate_rollouts.py: the same sensor noise and
   fixed latencies, pushes off, start at home) with the deterministic PPO policy of a
   gnoci-v2 checkpoint (default `spent-holy-fail`, trained on the 33-dim obs incl. foot
   ToF) and a fixed joystick command (--command, held: the env never resamples it).
   Recorded per control step (dt = 20 ms): the noisy readings, the actions, the noiseless
   qpos and the true forward velocity (the `local_linvel` velocimeter at the IMU site, x:
   what the policy is trained to track).
b) tac: as estimate_rollout.py: `match_state` on the first reading, then `Simulator.estimate`
   on every reading (actuator targets = the measured joint angles, --control action for
   the commanded ones).
c) A side-by-side video, MuJoCo | tac estimate, and a log of the true and estimated
   base x, y (the root body's origin) and forward velocity (the IMU site's velocity along
   the IMU x axis; tac's from the change of its IMU site point over each control step).
   Nothing measures x, y or the velocity: tac's follow from the dynamics.

Outputs (in --out-dir): policy_{checkpoint}_seed{S}.mp4, .npz (as estimate_rollout's, plus
the logged quantities) and .csv (the log: t, fallen, upright, true/tac x, y, forward
velocity).

The policy is rebuilt from the orbax checkpoint with brax, as gnoci-v2's
training/convert.py does (that module needs onnxruntime and jax2onnx, which tac doesn't).

Usage:
  .venv/bin/python gnoci_v2/policy_rollout.py --steps 250 --seed 0 --command 0.2 0 0
"""

import argparse
import csv
import json
import pathlib
import time

import jax
import jax.numpy as jp
import numpy as np

from estimate_rollout import commanded_targets, estimate_track, report, root_origin, save
from generate_rollouts import JOINTS, OBS_SLICE, make_env, reset_home
from match_rollout import MJCF, render_mujoco, render_tac, tac_observation
from tac.constraints.measurement import imu_axes
from tac.io import load_mjcf
from tac.model.builder import TOF_ALPHA, ModelBuilder
from tac.model.estimate import upright

# The sibling gnoci-v2 checkout (the dev dependency; the installed package has no checkpoints).
GNOCI_ROOT = pathlib.Path(__file__).resolve().parents[2] / "gnoci" / "gnoci-v2"
COMMAND = slice(6, 9)  # the command's place in the 33-dim policy obs


def load_policy(checkpoint: pathlib.Path):
    """(policy obs (33,) -> action (6,), the checkpoint's env config) from an orbax
    checkpoint saved by gnoci-v2's runner: [normalizer, policy, value] weights."""
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    from mujoco_playground.config import locomotion_params
    from orbax import checkpoint as ocp

    checkpointer, path = ocp.PyTreeCheckpointer(), checkpoint.resolve()
    meta = checkpointer.metadata(path)
    meta = getattr(meta, "item_metadata", meta)
    meta = getattr(meta, "tree", meta)
    # Restore as numpy: the checkpoint's sharding names the device it was saved on.
    as_numpy = jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), meta)
    normalizer, params, _ = checkpointer.restore(path, restore_args=as_numpy)
    # The networks as training builds them (gnoci-v2 training/convert.py).
    network = ppo_networks.make_ppo_networks(
        jax.tree.map(lambda x: x.shape, normalizer["mean"]), action_size=len(JOINTS),
        preprocess_observations_fn=running_statistics.normalize,
        **locomotion_params.brax_ppo_config("BerkeleyHumanoidJoystickFlatTerrain").network_factory)
    infer = ppo_networks.make_inference_fn(network)(
        (running_statistics.RunningStatisticsState(**normalizer), params), deterministic=True)
    config_path = checkpoint / "env_config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    return (lambda obs: infer({"state": obs}, jax.random.PRNGKey(0))[0]), config, \
        normalizer["mean"]["state"].shape[0]


def record_policy_rollout(env, policy, steps: int, seed: int, command) -> dict:
    """a) One rollout from home driven by the policy with a held command. (T+1, …) per
    state; `action` (T, 6)."""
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
        first = rec(state)
        out = jax.tree.map(lambda a, b: jp.concatenate([a[None], b]), first, out)
        return out, actions

    out, actions = jax.device_get(rollout(jax.random.PRNGKey(seed)))
    out = {k: np.asarray(v) for k, v in out.items()}
    out["action"] = np.asarray(actions)
    fallen = out["fallen"]
    out["length"] = int(fallen.argmax()) if fallen.any() else steps + 1
    return out


def forward_velocity(model, x: np.ndarray, dt: float) -> np.ndarray:
    """(T+1,) tac's forward velocity: the IMU site point's displacement over each control
    step / dt, along the IMU x axis at the step's end (as MuJoCo's velocimeter, which reads
    the site's velocity in the site frame). Row 0 (at rest) is 0."""
    site = x[:, model.sites[model.imu.site]]                                        # (T+1, 3)
    axes = np.asarray(imu_axes(jp.asarray(x[:, model.imu.points]), jp.asarray(model.imu.mount)))
    v = np.zeros_like(site)
    v[1:] = (site[1:] - site[:-1]) / dt
    return np.einsum("tj,tj->t", axes[:, 0], v)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=pathlib.Path,
                        default=GNOCI_ROOT / "checkpoints" / "spent-holy-fail")
    parser.add_argument("--command", type=float, nargs=3, default=(0.2, 0.0, 0.0),
                        metavar=("VX", "VY", "YAW"), help="Joystick command, held (m/s, m/s, rad/s).")
    parser.add_argument("--steps", type=int, default=250, help="Control steps (dt = 20 ms).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise-level", type=float, default=1.0, help="Scales the env's sensor noise; 0 = clean.")
    parser.add_argument("--num-iter", type=int, default=20, help="Constraint sweeps per substep.")
    parser.add_argument("--tof-alpha", type=float, default=TOF_ALPHA,
                        help="Compliance of the foot ToF readings (0 = hard).")
    parser.add_argument("--imu-alpha", type=float, default=0.1,
                        help="Compliance of the IMU gravity reading (0 = hard). The default 0.1 "
                             "halves the body's jitter from the reading noise without a worse tilt.")
    parser.add_argument("--encoder-alpha", type=float, default=0.0,
                        help="Compliance of the joint-angle readings (0 = hard). Best with "
                             "--control action, else the actuators still pull to the reading.")
    parser.add_argument("--control", choices=("measured", "action"), default="measured",
                        help="tac actuator targets: the measured joint angles, or the commanded action.")
    parser.add_argument("--speed", type=float, default=0.5,
                        help="Video playback speed relative to real time (default 0.5 = 2x slower).")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(__file__).parent / "recordings")
    args = parser.parse_args()

    t0 = time.time()
    policy, config, obs_size = load_policy(args.checkpoint)
    env = make_env(noise_level=args.noise_level)
    if obs_size != env.observation_size["state"][0]:
        raise ValueError(f"{args.checkpoint.name} takes a {obs_size}-dim obs, the env gives "
                         f"{env.observation_size['state'][0]}")
    if "action_scale" in config and abs(config["action_scale"] - env._config.action_scale) > 1e-9:
        raise ValueError(f"{args.checkpoint.name} was trained with action_scale "
                         f"{config['action_scale']}, the env has {env._config.action_scale}")
    roll = record_policy_rollout(env, policy, args.steps, args.seed, args.command)
    L, T, dt = roll["length"], args.steps, float(env.dt)
    print(f"a) {args.checkpoint.name}, command {tuple(args.command)}: {T} steps, "
          + (f"fell at step {L}" if L <= T else "no fall") + f"  ({time.time() - t0:.1f} s)")
    sim_frames = render_mujoco(env, roll["qpos"], args.width, args.height)

    t0 = time.time()
    model = ModelBuilder.from_spec(load_mjcf(MJCF), tof_alpha=args.tof_alpha,
                                    imu_alpha=args.imu_alpha,
                                    encoder_alpha=args.encoder_alpha).build(
        total_mass=1.0, dt=env.sim_dt)
    sim = model.simulator(num_iter=args.num_iter)
    substeps = round(env.dt / env.sim_dt)
    obs = tac_observation(model, roll["obs"], np.asarray(env._default_pose))  # (T+1, n_obs)
    if args.control == "measured":
        pos_cols = jp.asarray([model.observations[f"{j}_pos"] for j in JOINTS])
        act_cols = jp.asarray([model.actuators[j] for j in JOINTS])
        control = jp.zeros((T + 1, len(model.actuators))).at[:, act_cols].set(obs[:, pos_cols])
    else:
        control = commanded_targets(env, model, roll["action"])
    tac_x, tac_obs = (np.asarray(a) for a in estimate_track(model, sim, obs, control, args.num_iter,
                                                            substeps, substeps))
    print(f"b) estimate: {T} steps x {substeps} substeps, control = {args.control}  "
          f"({time.time() - t0:.1f} s)")
    report(model, roll, obs, tac_x, tac_obs)

    # c) The log: base x, y and forward velocity, true vs tac.
    valid = np.asarray(upright(model, obs))
    true_xy, tac_xy = roll["qpos"][:, :2], root_origin(model, tac_x)[:, :2]
    true_v, tac_v = roll["vel"][:, 0], forward_velocity(model, tac_x, dt)
    keep = np.arange(T + 1) < L
    dxy = np.linalg.norm((tac_xy - tac_xy[0]) - (true_xy - true_xy[0]), axis=-1)[keep]
    dv = np.abs(tac_v - true_v)[keep][1:]
    dist = lambda xy: np.linalg.norm(xy[keep][-1] - xy[0])
    print(f"   before the fall: distance travelled true {dist(true_xy) * 1000:.0f} mm, tac "
          f"{dist(tac_xy) * 1000:.0f} mm; x/y error (from the start) max {dxy.max() * 1000:.0f} mm, "
          f"at the end {dxy[-1] * 1000:.0f} mm")
    print(f"   forward velocity mean true {true_v[keep][1:].mean():.3f} m/s, tac "
          f"{tac_v[keep][1:].mean():.3f} m/s (command {args.command[0]:g}); "
          f"|error| mean {dv.mean():.3f}, max {dv.max():.3f} m/s")

    stem = args.out_dir / (f"policy_{args.checkpoint.name}_seed{args.seed}"
                           + ("" if args.control == "measured" else f"_{args.control}")
                           + (f"_enc{args.encoder_alpha:.0e}" if args.encoder_alpha else ""))
    save(stem, env, roll, sim_frames, render_tac(model, tac_x, args.width, args.height), tac_x,
         tac_obs, f"tac  estimate ({args.control})", args.speed, valid)
    with np.load(stem.with_suffix(".npz")) as f:  # add the log to save's npz
        np.savez_compressed(stem.with_suffix(".npz"), **f, command=np.float32(args.command),
                            true_xy=true_xy.astype(np.float32), tac_xy=tac_xy.astype(np.float32),
                            true_forward_vel=true_v.astype(np.float32),
                            tac_forward_vel=tac_v.astype(np.float32))
    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "t", "fallen", "upright", "true_x", "true_y", "tac_x", "tac_y",
                    "true_forward_vel", "tac_forward_vel"])
        for k in range(T + 1):
            w.writerow([k, f"{k * dt:.2f}", int(k >= L), int(valid[k]),
                        *(f"{v:.5f}" for v in (*true_xy[k], *tac_xy[k], true_v[k], tac_v[k]))])
    print(f"   log: {stem.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
