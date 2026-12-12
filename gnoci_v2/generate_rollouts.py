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

Actions (--actions), per joint, in [-1, 1]:
  uniform  i.i.d. uniform each 20 ms step (the original dataset): white noise, mostly
           cancelled by the servo before it moves the joint far
  ou       Ornstein-Uhlenbeck: a_{t+1} = rho a_t + sqrt(1 - rho^2) sigma eps, rho = exp(-dt / tau),
           tau log-uniform in --ou-tau per rollout and joint, stationary std --ou-sigma; clipped
  interp   piecewise linear through random knots (uniform in [-1, 1]) spaced log-uniform in
           --knot-spacing seconds per rollout and joint: ramps and holds, big slow moves
  mixed    a third of the rollouts each of uniform, ou, interp (`action_type` 0, 1, 2)
  policy   a trained gnoci-v2 policy (--checkpoint) with the env's random joystick command
           per rollout (held for the rollout), plus optional OU exploration noise
           (--policy-noise, std): walking data
  policy_structured
           the policy plus structured noise on its actions: per rollout ou or interp
           (half each, `action_type` 1, 2) scaled by an amplitude log-uniform in
           --noise-amplitude: walking, stumbles and recoveries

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
  action   (E, T, 6)     actions in [-1, 1] (--actions); motor target = default_pose + action_scale * a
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
from paths import DATASET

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
    """The joystick env without domain randomisation: pushes off, no per-episode IMU error
    (frame tilt, gyro bias), fixed latencies rounded to whole substeps. (The physics
    randomiser is only applied by gnoci-v2's training runner, never here.) Sensor noise
    stays: it is measurement noise, as on the real robot."""
    action_delay = int(action_latency_ms / SIM_DT_MS + 0.5)  # substeps, round half up
    imu_delay = int(imu_latency_ms / SIM_DT_MS + 0.5)
    env = GnociV2Joystick(
        config_overrides={
            "impl": impl,
            "noise_config.level": noise_level,
            "push_config.enable": False,
            "imu_bias_config.tilt": 0.0,
            "imu_bias_config.gyro_bias": 0.0,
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


ACTION_TYPES = ("uniform", "ou", "interp")


def structured_actions(kind: str, E: int, T: int, nu: int, dt: float, rng: np.random.Generator,
                       ou_tau=(0.05, 0.5), ou_sigma=0.5, knot_spacing=(0.06, 0.6)) -> np.ndarray:
    """(E, T, nu) actions in [-1, 1] of one of ACTION_TYPES."""
    if kind == "uniform":
        return rng.uniform(-1, 1, (E, T, nu))
    log_uniform = lambda lo_hi, shape: np.exp(rng.uniform(*np.log(lo_hi), shape))
    if kind == "ou":
        rho = np.exp(-dt / log_uniform(ou_tau, (E, nu)))                     # (E, nu)
        a = np.empty((E, T, nu))
        a[:, 0] = rng.normal(0, ou_sigma, (E, nu))                             # stationary start
        for t in range(1, T):
            a[:, t] = rho * a[:, t - 1] + np.sqrt(1 - rho**2) * ou_sigma * rng.normal(size=(E, nu))
        return np.clip(a, -1, 1)
    if kind == "interp":
        a = np.empty((E, T, nu))
        t_grid = np.arange(T) * dt
        for e in range(E):
            for j in range(nu):
                gap = log_uniform(knot_spacing, ())
                knots = np.arange(-rng.uniform(0, gap), t_grid[-1] + gap, gap)
                a[e, :, j] = np.interp(t_grid, knots, rng.uniform(-1, 1, len(knots)))
        return a
    raise ValueError(kind)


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
    parser.add_argument("--actions", choices=ACTION_TYPES + ("mixed", "policy", "policy_structured"), default="uniform")
    parser.add_argument("--noise-amplitude", type=float, nargs=2, default=(0.05, 0.6),
                        help="--actions policy_structured: range of the per-rollout noise amplitude (log-uniform).")
    parser.add_argument("--ou-tau", type=float, nargs=2, default=(0.05, 0.5), help="OU time constant range (s).")
    parser.add_argument("--ou-sigma", type=float, default=0.5, help="OU stationary std (before clipping).")
    parser.add_argument("--knot-spacing", type=float, nargs=2, default=(0.06, 0.6), help="interp knot spacing range (s).")
    parser.add_argument("--checkpoint", type=pathlib.Path, default=None,
                        help="--actions policy: the checkpoint (default: policy.DEFAULT_CHECKPOINT).")
    parser.add_argument("--policy-noise", type=float, default=0.0,
                        help="--actions policy: std of OU exploration noise added to its actions.")
    parser.add_argument("--save-sim-state", action="store_true", help="Also save noiseless qpos/qvel.")
    parser.add_argument("--out", type=pathlib.Path, default=DATASET / "gnoci_v2_rollouts.npz")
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

    with_policy = args.actions in ("policy", "policy_structured")
    if with_policy:
        from policy import DEFAULT_CHECKPOINT, load_policy
        policy, _, obs_size = load_policy(args.checkpoint or DEFAULT_CHECKPOINT)
        assert obs_size == env.observation_size["state"][0], obs_size
        policy = jax.vmap(policy)
    rho_noise = float(np.exp(-env.dt / 0.1))  # exploration noise: OU, tau 0.1 s

    def control_step(carry, given):
        state, noise, rng = carry
        if args.actions == "policy":
            rng, n_rng = jax.random.split(rng)
            noise = rho_noise * noise + np.sqrt(1 - rho_noise**2) * args.policy_noise * \
                jax.random.normal(n_rng, noise.shape)
            action = jp.clip(policy(state.obs["state"]) + noise, -1.0, 1.0)
        elif args.actions == "policy_structured":
            action = jp.clip(policy(state.obs["state"]) + given, -1.0, 1.0)
        else:
            action = given
        state = jax.vmap(env.step)(state, action)  # no reset on done: the rollout continues
        return (state, noise, rng), {**record(state), "action": action}

    @jax.jit
    def rollout(rng, actions):  # actions (T, B, nu), ignored for the policy
        rng, reset_rng = jax.random.split(rng)
        state = jax.vmap(lambda r: reset_home(env, r))(jax.random.split(reset_rng, B))
        noise = jp.zeros((B, nu))
        _, steps = jax.lax.scan(control_step, (state, noise, rng), actions, length=T)
        first = record(state)
        # (T, B, …) -> (B, T, …), with o_0 prepended to the per-state arrays.
        out = {k: jp.concatenate([first[k][:, None], jp.swapaxes(steps[k], 0, 1)], axis=1) for k in first}
        out["action"] = jp.swapaxes(steps["action"], 0, 1)
        return out

    rng = jax.random.PRNGKey(args.seed)
    np_rng = np.random.default_rng(args.seed)
    num_batches = -(-args.num_rollouts // B)
    E = num_batches * B
    if args.actions == "mixed":
        action_type = np.arange(E) % 3
    elif args.actions == "policy_structured":
        action_type = 1 + np.arange(E) % 2                               # ou, interp
    else:
        action_type = np.full(E, ACTION_TYPES.index(args.actions) if args.actions in ACTION_TYPES else -1)
    all_actions = np.zeros((E, T, nu), np.float32)
    for i, kind in enumerate(ACTION_TYPES):
        sel = action_type == i
        if sel.any():
            all_actions[sel] = structured_actions(kind, int(sel.sum()), T, nu, float(env.dt), np_rng,
                                                  args.ou_tau, args.ou_sigma, args.knot_spacing)
    if args.actions == "policy_structured":                              # noise added to the policy
        amp = np.exp(np_rng.uniform(*np.log(args.noise_amplitude), E)).astype(np.float32)
        all_actions *= amp[:, None, None]
    batches = []
    start = time.time()
    for i in range(num_batches):
        rng, batch_rng = jax.random.split(rng)
        batches.append(jax.device_get(rollout(batch_rng, jp.asarray(np.swapaxes(all_actions[i * B:(i + 1) * B], 0, 1)))))
        print(f"\r{min((i + 1) * B, args.num_rollouts):>7} rollouts  {time.time() - start:6.1f} s", end="", flush=True)
    print()

    data = {k: np.concatenate([b[k] for b in batches])[: args.num_rollouts] for k in batches[0]}
    data = {k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in data.items()}
    if args.actions == "policy_structured":
        data["noise_amplitude"] = amp[: args.num_rollouts]
    data["action_type"] = action_type[: args.num_rollouts].astype(np.int8)  # index in ACTION_TYPES; -1 = policy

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
        "actions": np.array(args.actions),
        "policy_noise": np.float32(args.policy_noise),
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
