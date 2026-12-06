"""Generate rollouts of noisy sensor observations from the gnoci-v2 MuJoCo joystick env.

Each rollout is o_0, a_0, o_1, a_1, ..., o_T: fixed length, no resets, so it suits
multi-step / self-forcing training. The sim keeps running after the robot falls, but
**only the sole spheres collide with the floor**, so after a fall the torso and legs sink
through it. Those steps are not physical: use `obs[e, :length[e]]` and
`action[e, :length[e] - 1]` only.

No randomisation except sensor noise: every rollout starts from the home keyframe at
rest, random pushes are off, and the action/IMU latencies are fixed (not sampled per
episode). Latencies are whole physics substeps (sim_dt = 2 ms), rounded from the ms
arguments: by default actuators 10 ms (5 substeps), IMU 5 ms -> 6 ms (3 substeps). (Model randomisation,
gnoci-v2 sim_mj/randomize.py, is only applied by the training runner, not here.) Rollouts
differ only in their random actions and noise.

Observations are the sensor part of the policy observation, with the env's sensor noise,
i.e. what the real robot measures:

  obs[..., 0:3]    gyro (rad/s, IMU frame)
  obs[..., 3:6]    gravity direction (IMU frame; [0, 0, -1] when upright)
  obs[..., 6:12]   joint angles - default_pose (rad)
  obs[..., 12:18]  joint velocities (rad/s)
  obs[..., 18:20]  foot ToF distances (m; left, right): from each foot's ToF site along
                   its ray to the floor, clipped to [0, tof_max_range]; out of range
                   (incl. a ray pointing level or up) reads tof_max_range

Joint order: left_hip_lat, left_hip, left_knee, right_hip_lat, right_hip, right_knee.
The policy's command, phase and last-action inputs are left out (they're controller
inputs, not measurements; the action sequence is stored separately). The real robot's
recordings (gnoci-v2 control/record.py, `obs` (N, 31)) slice to the first 18 dims with
OBS_SLICE below; they don't record the ToF readings yet.

Saved arrays (`.npz`, float32):
  obs      (E, T+1, 20)  noisy observations o_0 … o_T
  action   (E, T, 6)     random actions in [-1, 1]; motor target = default_pose + action_scale * a
  fallen   (E, T+1)      env termination condition (tilt > 60° or base < 0.15 m) at each step
  length   (E,)          valid observations per rollout: steps before the first fall (T+1 if none)
  sim_qpos, sim_qvel (E, T+1, 13 / 12)   only with --save-sim-state: noiseless MuJoCo state,
                                          for debugging, not available on the real robot
plus metadata: dt, sim_dt, action_scale, default_pose, joint_names, obs_names,
tof_max_range, seed, …

Usage:
  .venv/bin/python gnoci_v2/generate_rollouts.py --num-rollouts 1000 --steps 100
"""

import argparse
import pathlib
import time

import jax
import jax.numpy as jp
import numpy as np

from mujoco import mjx
from mujoco_playground._src import mjx_env

from gnoci_v2.sim_mj.joystick import GnociV2Joystick

# Indices of the sensor readings in the 33-dim policy obs
# [gyro 3 | gravity 3 | command 3 | joint_pos 6 | joint_vel 6 | last_act 6 | phase 4 | tof 2].
OBS_SLICE = np.r_[0:6, 9:21, 31:33]
JOINTS = ["left_hip_lat", "left_hip", "left_knee", "right_hip_lat", "right_hip", "right_knee"]
OBS_NAMES = (
    [f"gyro_{a}" for a in "xyz"]
    + [f"gravity_{a}" for a in "xyz"]
    + [f"{j}_pos" for j in JOINTS]
    + [f"{j}_vel" for j in JOINTS]
    + ["tof_left", "tof_right"]
)


SIM_DT_MS = 2.0  # the joystick env's sim_dt, checked in make_env


def make_env(impl="jax", noise_level=1.0, action_latency_ms=10.0, imu_latency_ms=5.0) -> GnociV2Joystick:
    """The joystick env with pushes off and fixed latencies, rounded to whole substeps."""
    action_delay = int(action_latency_ms / SIM_DT_MS + 0.5)  # substeps, round half up
    imu_delay = int(imu_latency_ms / SIM_DT_MS + 0.5)
    env = GnociV2Joystick(
        config_overrides={
            "impl": impl,
            "noise_config.level": noise_level,
            "push_config.enable": False,
            # Single-value ranges: the same delay in every episode.
            "latency_config.action_delay_range": [action_delay, action_delay],
            "latency_config.imu_delay_range": [imu_delay, imu_delay],
        }
    )
    assert abs(env.sim_dt * 1000 - SIM_DT_MS) < 1e-6, env.sim_dt
    assert env.observation_size["state"] == (33,), env.observation_size  # OBS_SLICE layout
    return env


def reset_home(env, rng):
    """env.reset, but from the home keyframe at rest (the env randomises x/y, yaw,
    joint angles and base velocity). The latency buffers are refilled from the home
    state, as env.reset does from its start state."""
    state = env.reset(rng)
    data = mjx_env.make_data(
        env.mj_model,
        qpos=env._init_q,
        qvel=jp.zeros(env.mjx_model.nv),
        ctrl=env._default_pose,
        impl=env.mjx_model.impl.value,
        naconmax=env._config.naconmax,
        njmax=env._config.njmax,
    )
    data = mjx.forward(env.mjx_model, data)
    contact = jp.any(data.sensordata[env._feet_floor_found_adr] > 0, axis=-1)
    info = dict(state.info)
    info["target_history"] = jp.tile(data.ctrl, (env._target_history_len, 1))
    info["imu_history"] = jp.tile(env._imu_reading(data), (env._max_imu_delay + 1, 1))
    obs = env._get_obs(data, info, contact)  # resamples the sensor noise
    return state.replace(data=data, obs=obs, info=info)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-rollouts", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=100, help="Control steps per rollout (dt = 20 ms).")
    parser.add_argument("--num-envs", type=int, default=128, help="Rollouts simulated in parallel.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--impl", default="jax", help="MJX backend: 'jax' (CPU/GPU) or 'warp' (CUDA).")
    parser.add_argument("--noise-level", type=float, default=1.0, help="Scales the env's sensor noise; 0 = clean.")
    parser.add_argument("--action-latency-ms", type=float, default=10.0, help="Actuator latency (measured ~10 ms).")
    parser.add_argument("--imu-latency-ms", type=float, default=5.0, help="IMU latency (measured ~5 ms).")
    parser.add_argument("--save-sim-state", action="store_true", help="Also save noiseless qpos/qvel.")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path(__file__).parent / "dataset" / "gnoci_v2_rollouts.npz")
    args = parser.parse_args()

    env = make_env(args.impl, args.noise_level, args.action_latency_ms, args.imu_latency_ms)
    action_delay = env._config.latency_config.action_delay_range[0]
    imu_delay = env._config.latency_config.imu_delay_range[0]
    print(f"latency: actuators {action_delay * SIM_DT_MS:g} ms, IMU {imu_delay * SIM_DT_MS:g} ms")
    B, T, nu = args.num_envs, args.steps, env.action_size
    obs_slice = jp.asarray(OBS_SLICE)

    def record(state):
        rec = {"obs": state.obs["state"][..., obs_slice], "fallen": state.done > 0}
        if args.save_sim_state:
            rec["sim_qpos"] = state.data.qpos
            rec["sim_qvel"] = state.data.qvel
        return rec

    def control_step(carry, _):
        state, rng = carry
        rng, act_rng = jax.random.split(rng)
        action = jax.random.uniform(act_rng, (B, nu), minval=-1.0, maxval=1.0)
        state = jax.vmap(env.step)(state, action)  # no reset on done: the rollout continues
        return (state, rng), {**record(state), "action": action}

    @jax.jit
    def rollout(rng):
        rng, reset_rng = jax.random.split(rng)
        state = jax.vmap(lambda r: reset_home(env, r))(jax.random.split(reset_rng, B))
        _, steps = jax.lax.scan(control_step, (state, rng), None, length=T)
        first = record(state)
        # (T, B, …) -> (B, T, …), with o_0 prepended to the per-state arrays.
        out = {k: jp.concatenate([first[k][:, None], jp.swapaxes(steps[k], 0, 1)], axis=1) for k in first}
        out["action"] = jp.swapaxes(steps["action"], 0, 1)
        return out

    rng = jax.random.PRNGKey(args.seed)
    batches = []
    start = time.time()
    num_batches = -(-args.num_rollouts // B)
    for i in range(num_batches):
        rng, batch_rng = jax.random.split(rng)
        batches.append(jax.device_get(rollout(batch_rng)))
        print(f"\r{min((i + 1) * B, args.num_rollouts):>7} rollouts  {time.time() - start:6.1f} s", end="", flush=True)
    print()

    data = {k: np.concatenate([b[k] for b in batches])[: args.num_rollouts] for k in batches[0]}
    data = {k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in data.items()}

    fallen = data["fallen"]
    data["length"] = np.where(fallen.any(axis=1), fallen.argmax(axis=1), T + 1).astype(np.int32)

    meta = {
        "dt": np.float32(env.dt),
        "sim_dt": np.float32(env.sim_dt),
        "action_scale": np.float32(env._config.action_scale),
        "default_pose": np.asarray(env._default_pose, np.float32),
        "joint_names": np.array(JOINTS),
        "obs_names": np.array(OBS_NAMES),
        "noise_level": np.float32(args.noise_level),
        "tof_max_range": np.float32(env._config.tof_max_range),
        "action_latency_ms": np.float32(action_delay * SIM_DT_MS),
        "imu_latency_ms": np.float32(imu_delay * SIM_DT_MS),
        "seed": np.int64(args.seed),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **data, **meta)
    length = data["length"]
    print(
        f"Wrote {len(length)} rollouts x {T} steps to {args.out}; {(length <= T).mean():.0%} fell, "
        f"{(length - 1).sum()} valid transitions (mean {length.mean() - 1:.1f} per rollout)"
    )


if __name__ == "__main__":
    main()
