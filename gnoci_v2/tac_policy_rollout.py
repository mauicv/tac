"""Run a trained gnoci-v2 policy closed loop in tac: tac is the simulator.

Every control step (dt = 20 ms) the policy's 33-dim observation is built from tac's own
readings (`Simulator.observe`: gyro, gravity, joint angles and velocities, foot ToF),
plus the held joystick command, the last action and the gait clock, as the joystick env
builds it; the action sets tac's actuator targets (default_pose + action_scale * a) and
tac `step`s the 10 physics substeps (dt = 2 ms). As in the env (generate_rollouts.make_env):
the new target reaches the actuators after the action latency (5 substeps = 10 ms; the
previous target holds until then), and the readings get the env's uniform sensor noise
(--noise-level). Not modelled: the IMU latency, IMU tilt / gyro bias, backlash.

tac starts from `match_state` on the env's first reading (home, at rest), and the gait
clock (phase, frequency) is the env's for that seed. For reference, MuJoCo runs the same
policy and command closed loop on its own (policy_rollout.py's rollout): the two only
share the start, so they drift apart; the video shows them side by side.

tac's actuators, contacts and masses are the defaults (tuned at total_mass = 1, not
fitted to the robot), so this is the bare XPBD prior driven by the policy.

Outputs (in --out-dir): tac_policy_{checkpoint}_seed{S}.mp4, .npz (as policy_rollout's:
true_* = MuJoCo's rollout, tac_* = tac's) and .csv; plot with plot_policy_rollout.py.

Usage:
  .venv/bin/python gnoci_v2/tac_policy_rollout.py --steps 250 --seed 0 --command 0.2 0 0
"""

import argparse
import csv
import pathlib
import time

import jax
import jax.numpy as jp
import numpy as np

from estimate_rollout import root_origin, save
from generate_rollouts import JOINTS, make_env, reset_home
from match_rollout import MJCF, render_mujoco, render_tac, tac_observation
from policy_rollout import GNOCI_ROOT, forward_velocity, load_policy, record_policy_rollout
from tac.io import load_mjcf
from tac.model.builder import ModelBuilder
from tac.model.estimate import match_state, upright


def tac_policy_rollout(model, sim, env, policy, obs0, steps: int, command, phase0, phase_dt,
                       noise_level: float, seed: int, num_iter: int):
    """Closed loop: tac state -> readings -> policy -> actuator targets -> tac step.
    Returns points (T+1, N, 3), tac readings (T+1, n_obs) and actions (T, 6)."""
    col = model.observations
    gyro_c = jp.asarray([col[f"imu_gyro_{a}"] for a in "xyz"])
    grav_c = jp.asarray([col[f"imu_gravity_{a}"] for a in "xyz"])
    pos_c = jp.asarray([col[f"{j}_pos"] for j in JOINTS])
    vel_c = jp.asarray([col[f"{j}_vel"] for j in JOINTS])
    tof_c = jp.asarray([col[s] for s in ("l_tof", "r_tof")])
    act_c = jp.asarray([model.actuators[j] for j in JOINTS])
    cfg = env._config
    scales = cfg.noise_config.scales
    default = jp.asarray(env._default_pose)
    qpos_noise = jp.asarray(env._qpos_noise_scale)
    max_range = cfg.tof_max_range
    substeps = round(env.dt / env.sim_dt)
    delay = int(cfg.latency_config.action_delay_range[0])  # substeps
    command = jp.asarray(command, jp.float32)
    n_act = len(model.actuators)

    def noisy(key, x, scale):
        return x + (2 * jax.random.uniform(key, x.shape) - 1) * noise_level * scale

    def policy_obs(o, last_act, phase, key):
        k = jax.random.split(key, 5)
        tof = jp.clip(noisy(k[4], o[tof_c], scales.tof), 0.0, max_range)
        return jp.concatenate([
            noisy(k[0], o[gyro_c], scales.gyro),
            noisy(k[1], o[grav_c], scales.gravity),
            command,
            noisy(k[2], o[pos_c], qpos_noise) - default,
            noisy(k[3], o[vel_c], scales.joint_vel),
            last_act,
            jp.cos(phase), jp.sin(phase),
            tof,
        ])

    @jax.jit
    def run(obs0, key):
        state = match_state(model, obs0[None], num_iter=num_iter)
        state = state.update_control(jp.zeros((1, n_act)).at[0, act_c].set(default))

        def control_step(carry, k):
            state, last_act, key = carry
            key, obs_key = jax.random.split(key)
            o = sim.observe(state)[0]
            act = policy(policy_obs(o, last_act, phase0 + k * phase_dt, obs_key))
            old, new = state.control, state.control.at[0, act_c].set(default + cfg.action_scale * act)

            def substep(state, i):
                return sim.step(state.update_control(jp.where(i < delay, old, new))), None

            state, _ = jax.lax.scan(substep, state, jp.arange(substeps))
            return (state, act, key), (state.x_current[0], sim.observe(state)[0], act)

        x0, o0 = state.x_current[0], sim.observe(state)[0]
        carry = (state, jp.zeros(len(JOINTS)), key)
        _, (xs, os, acts) = jax.lax.scan(control_step, carry, jp.arange(steps))
        return jp.concatenate([x0[None], xs]), jp.concatenate([o0[None], os]), acts

    return run(obs0, jax.random.PRNGKey(seed))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=pathlib.Path,
                        default=GNOCI_ROOT / "checkpoints" / "spent-holy-fail")
    parser.add_argument("--command", type=float, nargs=3, default=(0.2, 0.0, 0.0),
                        metavar=("VX", "VY", "YAW"), help="Joystick command, held (m/s, m/s, rad/s).")
    parser.add_argument("--steps", type=int, default=250, help="Control steps (dt = 20 ms).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise-level", type=float, default=1.0,
                        help="Scales the sensor noise (the env's), in both sims; 0 = clean.")
    parser.add_argument("--num-iter", type=int, default=20, help="Constraint sweeps per substep.")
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
    roll = record_policy_rollout(env, policy, args.steps, args.seed, args.command)
    L, T, dt = roll["length"], args.steps, float(env.dt)
    print(f"a) MuJoCo reference, {args.checkpoint.name}, command {tuple(args.command)}: {T} steps, "
          + (f"fell at step {L}" if L <= T else "no fall") + f"  ({time.time() - t0:.1f} s)")
    sim_frames = render_mujoco(env, roll["qpos"], args.width, args.height)

    # The env's gait clock for this seed (record_policy_rollout resets with PRNGKey(seed)).
    info = reset_home(env, jax.random.PRNGKey(args.seed)).info
    phase0, phase_dt = info["phase"], info["phase_dt"]

    t0 = time.time()
    model = ModelBuilder.from_spec(load_mjcf(MJCF)).build(total_mass=1.0, dt=env.sim_dt)
    sim = model.simulator(num_iter=args.num_iter)
    obs0 = tac_observation(model, roll["obs"][:1], np.asarray(env._default_pose))[0]
    tac_x, tac_obs, tac_act = (np.asarray(a) for a in tac_policy_rollout(
        model, sim, env, policy, obs0, T, args.command, phase0, phase_dt, args.noise_level,
        args.seed, args.num_iter))
    valid = np.asarray(upright(model, jp.asarray(tac_obs)))
    base = root_origin(model, tac_x)
    tac_fallen = ~valid | (base[:, 2] < env._config.min_base_height)
    tac_L = int(tac_fallen.argmax()) if tac_fallen.any() else T + 1
    print(f"b) tac closed loop: {T} steps x {round(env.dt / env.sim_dt)} substeps, "
          + (f"fell at step {tac_L}" if tac_L <= T else "no fall") + f"  ({time.time() - t0:.1f} s)")
    if not np.isfinite(tac_x).all():
        print("   WARNING: tac diverged (non-finite points)")

    true_xy, tac_xy = roll["qpos"][:, :2], base[:, :2]
    true_v, tac_v = roll["vel"][:, 0], forward_velocity(model, tac_x, dt)
    for name, xy, v, n in (("MuJoCo", true_xy, true_v, L), ("tac", tac_xy, tac_v, tac_L)):
        n = min(n, T + 1)
        print(f"   {name:6s} before its fall ({(n - 1) * dt:.2f} s): distance {np.linalg.norm(xy[n - 1] - xy[0]) * 1000:.0f} mm, "
              f"end x, y ({xy[n - 1, 0]:.3f}, {xy[n - 1, 1]:.3f}), mean forward velocity {v[1:n].mean():.3f} m/s")
    print(f"   base height mean: MuJoCo {roll['qpos'][:L, 2].mean() * 1000:.0f} mm, "
          f"tac {base[:min(tac_L, T + 1), 2].mean() * 1000:.0f} mm")

    stem = args.out_dir / f"tac_policy_{args.checkpoint.name}_seed{args.seed}"
    save(stem, env, roll, sim_frames, render_tac(model, tac_x, args.width, args.height), tac_x,
         tac_obs, "tac  closed loop (own policy rollout)", args.speed, valid)
    with np.load(stem.with_suffix(".npz")) as f:
        np.savez_compressed(stem.with_suffix(".npz"), **f, command=np.float32(args.command),
                            tac_action=tac_act.astype(np.float32), tac_length=np.int32(tac_L),
                            true_xy=true_xy.astype(np.float32), tac_xy=tac_xy.astype(np.float32),
                            true_forward_vel=true_v.astype(np.float32),
                            tac_forward_vel=tac_v.astype(np.float32),
                            tac_name=np.array("tac (closed loop)"))
    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "t", "mujoco_fallen", "tac_fallen", "true_x", "true_y", "tac_x", "tac_y",
                    "true_forward_vel", "tac_forward_vel"])
        for k in range(T + 1):
            w.writerow([k, f"{k * dt:.2f}", int(k >= L), int(k >= tac_L),
                        *(f"{v:.5f}" for v in (*true_xy[k], *tac_xy[k], true_v[k], tac_v[k]))])
    print(f"   log: {stem.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
