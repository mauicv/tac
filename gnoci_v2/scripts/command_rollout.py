"""Record one MuJoCo rollout and replay its commands open loop in tac, from match_state's start.

a) Roll out the gnoci-v2 joystick env exactly as match_rollout.py does (same noise,
   latencies and random actions) and record its readings, actions, noiseless qpos and
   images.
b) tac: the initial state is `match_state` on the first reading (at rest, on the floor).
   From there tac is driven only by the recorded commands: per control step (dt = 20 ms)
   the actuator targets are set to default_pose + action_scale * action (what the
   MuJoCo servos are commanded, without their latency) and `Simulator.step` runs the 10
   physics substeps (dt = 2 ms). No readings are used after the first: this is the
   XPBD prior rolled out on its own, so it drifts from MuJoCo as the model gap
   (servo strength, masses, contact and friction) accumulates.
   The readings the tac states predict (gravity, joint angles, gyro, joint velocity) are
   compared with the recorded ones, and the base height and x, y drift with MuJoCo's.
c) Side-by-side video: MuJoCo on the left, the tac rollout on the right, at --speed x
   real time (e.g. 0.25 = 4x slower).

Outputs (in --out-dir): rollout_seed{S}_command.mp4 and .npz (as estimate_rollout's, with
tac_x the rolled-out points and tac_obs the readings they predict).

Usage:
  .venv/bin/python gnoci_v2/command_rollout.py --steps 150 --seed 0
"""

import argparse
import pathlib
import time

import jax
import jax.numpy as jp
import numpy as np

from estimate_rollout import commanded_targets, report, save
from generate_rollouts import make_env
from match_rollout import MJCF, record_rollout, render_mujoco, render_tac, tac_observation
from tac.io import load_mjcf
from tac.model.builder import ModelBuilder
from tac.model.estimate import match_state, upright


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=150, help="Control steps (dt = 20 ms).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amplitude", type=float, default=1.0)
    parser.add_argument("--noise-level", type=float, default=1.0, help="Scales the env's sensor noise; 0 = clean.")
    parser.add_argument("--num-iter", type=int, default=20, help="Constraint sweeps per substep.")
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
    model = ModelBuilder.from_spec(load_mjcf(MJCF)).build(total_mass=1.0, dt=env.sim_dt)
    sim = model.simulator(num_iter=args.num_iter)
    substeps = round(env.dt / env.sim_dt)
    obs = tac_observation(model, roll["obs"], np.asarray(env._default_pose))  # (T+1, n_obs)
    control = commanded_targets(env, model, roll["action"])                     # (T+1, n_act)

    @jax.jit
    def rollout(obs0, control):
        state = match_state(model, obs0, num_iter=args.num_iter).update_control(control[:1])

        def control_step(state, u):
            state = state.update_control(u[None])
            state, _ = jax.lax.scan(lambda s, _: (sim.step(s), None), state, None, length=substeps)
            return state, (state.x_current[0], sim.observe(state)[0])

        x0, o0 = state.x_current[0], sim.observe(state)[0]
        _, (xs, os) = jax.lax.scan(control_step, state, control[1:])
        return jp.concatenate([x0[None], xs]), jp.concatenate([o0[None], os])

    tac_x, tac_obs = (np.asarray(a) for a in rollout(obs[:1], control))       # (T+1, N, 3), (T+1, n_obs)
    print(f"b) open-loop rollout: {T} steps x {substeps} substeps, commanded actuator targets  "
          f"({time.time() - t0:.1f} s)")
    report(model, roll, obs, tac_x, tac_obs, pose="predicted", rates="predicted")

    tac_frames = render_tac(model, tac_x, args.width, args.height)
    save(args.out_dir / f"rollout_seed{args.seed}_command", env, roll, sim_frames, tac_frames,
         tac_x, tac_obs, "tac  commands (open loop)", args.speed, np.asarray(upright(model, obs)))


if __name__ == "__main__":
    main()
