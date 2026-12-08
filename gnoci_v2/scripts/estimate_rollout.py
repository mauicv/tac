"""Record one MuJoCo rollout and track it with tac's estimator, from match_state's start.

a) Roll out the gnoci-v2 joystick env exactly as match_rollout.py does (same noise,
   latencies and random actions) and record its readings, noiseless qpos and images.
b) tac: the initial state is `match_state` on the first reading (at rest, on the floor).
   Then, per control step (dt = 20 ms), `Simulator.estimate` runs for the 10 physics
   substeps (dt = 2 ms) with the step's reading in `state.observation`: inertia, gravity,
   rigid bodies, floor contact and friction act as in `step`, and the enforced readings
   (gravity x/y, joint angles) pull the state towards the measurement. Gyro and joint
   velocities are only read. With --measure-substeps n < 10 only the last n substeps
   estimate and the first ones just `step` (predict, then correct).
   Actuators: `--control measured` (default) sets each actuator's target to the measured
   joint angle, so the actuators agree with the encoders instead of fighting them;
   `--control action` uses the commanded target (default_pose + action_scale * action),
   as the servos see it (no latency). The foot ToF readings set the height (enforced,
   compliance --tof-alpha; --no-tof leaves them out).
   Unlike match_state, x, y and yaw are now not fixed: they follow from the dynamics
   (contact and friction), and nothing measures them. The base height and x, y drift
   are compared with MuJoCo's at the end.
c) Side-by-side video: MuJoCo on the left, the tac estimate on the right, at --speed x
   real time (e.g. 0.25 = 4x slower).

Outputs (in --out-dir): rollout_seed{S}_estimate.mp4 and .npz (as match_rollout's, with
tac_x the estimated points and tac_obs the readings the estimates predict).

The helpers (`commanded_targets`, `report`, `save`) are shared with command_rollout.py;
`estimate_track` and `root_origin` with policy_rollout.py.

Usage:
  .venv/bin/python gnoci_v2/estimate_rollout.py --steps 150 --seed 0
"""

import argparse
import pathlib
import time

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from generate_rollouts import JOINTS, OBS_NAMES, make_env
from match_rollout import (MJCF, record_rollout, render_mujoco, render_tac, tac_observation,
                           write_video)
from tac.io import load_mjcf
from tac.model.builder import TOF_ALPHA, ModelBuilder
from tac.model.estimate import match_state, upright
from tac.viz.renderer import rigid_fit


def root_origin(model, x: np.ndarray) -> np.ndarray:
    """(T, 3) the root body's origin (MuJoCo's base position) carried by its box corners."""
    root = next(b for b in model.bodies if b not in {c for _, c in model.joint_bodies.values()})
    mj = mujoco.MjModel.from_xml_path(str(MJCF))
    data = mujoco.MjData(mj)
    mujoco.mj_forward(mj, data)
    o0 = data.xpos[mj.body(root).id]
    ids = model.bodies[root]
    x0 = np.asarray(model.state.x_current[0, ids])
    out = []
    for xt in x:
        R, t = rigid_fit(x0, xt[ids])
        out.append(o0 @ R.T + t)
    return np.stack(out)


def commanded_targets(env, model, actions: np.ndarray) -> jp.ndarray:
    """(T+1, n_act) tac controls from the commanded actions (T, 6): the servo target
    default_pose + action_scale * a_k, applied over the step that ends at reading k + 1;
    row 0 (before any action) holds home."""
    act_cols = jp.asarray([model.actuators[j] for j in JOINTS])
    target = np.asarray(env._default_pose) + env._config.action_scale * actions   # (T, 6) JOINTS order
    return jp.zeros((len(actions) + 1, len(model.actuators))).at[1:, act_cols].set(jp.asarray(target))


def estimate_track(model, sim, obs: jp.ndarray, control: jp.ndarray, num_iter: int,
                   substeps: int, n_measure: int) -> tuple[jp.ndarray, jp.ndarray]:
    """tac's estimate of a recorded rollout: `match_state` on reading 0, then per control
    step `substeps` physics substeps with that step's reading and actuator targets (the
    last `n_measure` run `estimate`, the rest `step`). obs (T+1, n_obs), control (T+1,
    n_act) -> points (T+1, N, 3) and the readings they predict (T+1, n_obs)."""

    @jax.jit
    def track(obs, control):
        state = match_state(model, obs[:1], num_iter=num_iter)
        state = state.update_control(control[:1])

        def control_step(state, k):
            state = state.update_observation(obs[k][None]).update_control(control[k][None])

            def substep(state, i):
                return jax.lax.cond(i >= substeps - n_measure, sim.estimate, sim.step, state), None

            state, _ = jax.lax.scan(substep, state, jp.arange(substeps))
            return state, (state.x_current[0], sim.observe(state)[0])

        x0, o0 = state.x_current[0], sim.observe(state)[0]
        _, (xs, os) = jax.lax.scan(control_step, state, jp.arange(1, obs.shape[0]))
        return jp.concatenate([x0[None], xs]), jp.concatenate([o0[None], os])

    return track(obs, control)


def report(model, roll: dict, obs: jp.ndarray, tac_x: np.ndarray, tac_obs: np.ndarray,
           pose: str = "enforced", rates: str = "read only") -> None:
    """Print the tac readings' error against the recorded ones (pose: gravity, joint
    angles; rates: gyro, joint velocity), and the unmeasured base height and x/y drift
    against MuJoCo's, all before the fall."""
    L = roll["length"]
    o = np.asarray(obs)
    err = lambda names: np.abs(tac_obs[:L, [model.observations[n] for n in names]]
                               - o[:L, [model.observations[n] for n in names]])
    grav = err([f"imu_gravity_{a}" for a in "xy"])
    ang = err([f"{j}_pos" for j in JOINTS])
    gyro = err([f"imu_gyro_{a}" for a in "xyz"])
    vel = err([f"{j}_vel" for j in JOINTS])
    print(f"   before the fall, |reading error| max / mean, {pose}: gravity {grav.max():.3f} / "
          f"{grav.mean():.4f}, joint angles {ang.max():.3f} / {ang.mean():.4f} rad")
    if model.tofs:
        tof = err(list(model.tofs))
        print(f"   {pose}: foot ToF {tof.max() * 1000:.1f} / {tof.mean() * 1000:.2f} mm")
    print(f"   {rates}: gyro {gyro.max():.2f} / {gyro.mean():.3f} rad/s, "
          f"joint velocity {vel.max():.2f} / {vel.mean():.3f} rad/s")
    base = root_origin(model, tac_x)
    q = roll["qpos"]
    dz = np.abs(base[:L, 2] - q[:L, 2])
    dxy = np.linalg.norm((base[:L, :2] - base[0, :2]) - (q[:L, :2] - q[0, :2]), axis=-1)
    print(f"   unmeasured, vs MuJoCo before the fall: base height error max {dz.max() * 1000:.1f} mm "
          f"(mean {dz.mean() * 1000:.1f}), x/y drift error max {dxy.max() * 1000:.1f} mm "
          f"(at the fall {dxy[-1] * 1000:.1f})")
    if not np.isfinite(tac_x).all():
        print("   WARNING: the rollout diverged (non-finite points)")


def save(stem: pathlib.Path, env, roll: dict, sim_frames: np.ndarray, tac_frames: np.ndarray,
         tac_x: np.ndarray, tac_obs: np.ndarray, tac_label: str, speed: float,
         valid: np.ndarray | None = None) -> None:
    """Write stem.mp4 (MuJoCo | tac, at `speed` x real time; `valid` marks the frames
    whose reading is too tilted for tac) and stem.npz."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    dt = float(env.dt)
    video = stem.with_suffix(".mp4")
    write_video(video, sim_frames, tac_frames, roll["length"], dt, tac_label, speed, valid)
    np.savez_compressed(
        stem.with_suffix(".npz"),
        obs=roll["obs"].astype(np.float32), action=roll["action"].astype(np.float32),
        fallen=roll["fallen"], length=np.int32(roll["length"]),
        sim_qpos=roll["qpos"].astype(np.float32), tac_x=tac_x.astype(np.float32),
        tac_obs=tac_obs.astype(np.float32), obs_names=np.array(OBS_NAMES), dt=np.float32(dt),
        **({} if valid is None else {"upright": valid}),
    )
    print(f"c) wrote {video} and {stem.with_suffix('.npz')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=150, help="Control steps (dt = 20 ms).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amplitude", type=float, default=1.0)
    parser.add_argument("--noise-level", type=float, default=1.0, help="Scales the env's sensor noise; 0 = clean.")
    parser.add_argument("--num-iter", type=int, default=20, help="Constraint sweeps per substep.")
    parser.add_argument("--measure-substeps", type=int, default=10,
                        help="How many of the 10 substeps per reading run `estimate` (the last ones).")
    parser.add_argument("--tof-alpha", type=float, default=TOF_ALPHA,
                        help="Compliance of the foot ToF readings (0 = hard).")
    parser.add_argument("--no-tof", action="store_true", help="Leave the foot ToF sensors out.")
    parser.add_argument("--control", choices=("measured", "action"), default="measured",
                        help="Actuator targets: the measured joint angles, or the commanded action.")
    parser.add_argument("--speed", type=float, default=0.5,
                        help="Video playback speed relative to real time (default 0.5 = 2x slower).")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(__file__).parent / "recordings")
    args = parser.parse_args()

    t0 = time.time()
    env = make_env(noise_level=args.noise_level)
    roll = record_rollout(env, args.steps, args.seed, args.amplitude)
    L, T = roll["length"], args.steps
    print(f"a) rollout: {T} steps, " + (f"fell at step {L}" if L <= T else "no fall")
          + f"  ({time.time() - t0:.1f} s)")
    sim_frames = render_mujoco(env, roll["qpos"], args.width, args.height)

    t0 = time.time()
    tof = {"tof_sites": ()} if args.no_tof else {"tof_alpha": args.tof_alpha}
    model = ModelBuilder.from_spec(load_mjcf(MJCF), **tof).build(total_mass=1.0, dt=env.sim_dt)
    sim = model.simulator(num_iter=args.num_iter)
    substeps = round(env.dt / env.sim_dt)
    n_measure = min(max(args.measure_substeps, 0), substeps)
    obs = tac_observation(model, roll["obs"], np.asarray(env._default_pose))  # (T+1, n_obs)
    if args.control == "measured":
        pos_cols = jp.asarray([model.observations[f"{j}_pos"] for j in JOINTS])
        act_cols = jp.asarray([model.actuators[j] for j in JOINTS])
        control = jp.zeros((T + 1, len(model.actuators))).at[:, act_cols].set(obs[:, pos_cols])
    else:
        control = commanded_targets(env, model, roll["action"])

    tac_x, tac_obs = (np.asarray(a) for a in estimate_track(model, sim, obs, control, args.num_iter,
                                                                substeps, n_measure))              # (T+1, N, 3), (T+1, n_obs)
    print(f"b) estimate: {T} steps x {substeps} substeps ({n_measure} estimating), control = "
          f"{args.control}  ({time.time() - t0:.1f} s)")
    report(model, roll, obs, tac_x, tac_obs)

    tac_frames = render_tac(model, tac_x, args.width, args.height)
    save(args.out_dir / f"rollout_seed{args.seed}_estimate", env, roll, sim_frames, tac_frames,
         tac_x, tac_obs, f"tac  estimate ({args.control})", args.speed,
         np.asarray(upright(model, obs)))


if __name__ == "__main__":
    main()
