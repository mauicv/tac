"""Simulation speed: env steps per second, batched, as PPO collects data.

  mujoco  the gnoci-v2 joystick env (make_env: no domain randomisation). MJX's JAX backend:
          gnoci-v2 builds its model without `impl`, so that is what spent-holy-fail trained
          on (Warp would need NumPy 2 and mujoco_warp, not installed here).
  world   the tac + DiT world model (training/dit/world_model.py) and its parts

Each measurement jit-compiles a lax.scan of --steps batched steps, runs it once to warm up,
then times --repeats runs. Random actions in [-1, 1]; no policy.

Usage:
  .venv/bin/python gnoci_v2/scripts/benchmark.py mujoco --batch 256 1024 4096
  .venv/bin/python gnoci_v2/scripts/benchmark.py world --run polstruct_w256_d6 --batch 256 1024
"""

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # gnoci_v2/
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "training" / "dit"))

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402


def timed(fn, *args, repeats=3):
    """Seconds per call of a jitted fn (after one warm-up call, which includes compiling)."""
    t0 = time.time()
    jax.block_until_ready(fn(*args))
    compile_s = time.time() - t0
    ts = []
    for _ in range(repeats):
        t0 = time.time()
        jax.block_until_ready(fn(*args))
        ts.append(time.time() - t0)
    return min(ts), compile_s


def bench_mujoco(args):
    from generate_rollouts import make_env, reset_home
    env = make_env()
    for B in args.batch:
        @jax.jit
        def run(key):
            k1, k2 = jax.random.split(key)
            state = jax.vmap(lambda k: reset_home(env, k))(jax.random.split(k1, B))
            acts = jax.random.uniform(k2, (args.steps, B, env.action_size), minval=-1, maxval=1)
            state, _ = jax.lax.scan(lambda s, a: (jax.vmap(env.step)(s, a), None), state, acts)
            return state.data.qpos

        try:
            s, c = timed(run, jax.random.PRNGKey(0), repeats=args.repeats)
            print(f"mujoco batch {B:6d}: {B * args.steps / s:10.0f} steps/s "
                  f"({s / args.steps * 1000:.2f} ms per batched step; compile {c:.0f} s)", flush=True)
        except Exception as e:                                            # e.g. out of GPU memory
            print(f"mujoco batch {B:6d}: failed ({type(e).__name__}: {str(e)[:120]})", flush=True)


def bench_world(args):
    from paths import DATASET
    from train_dit import RUNS
    from world_model import WorldModel
    obs0 = np.load(DATASET / "gnoci_v2_test_policy.npz")["obs"][:, 0]    # home readings
    configs = [(s, n) for s in args.samples for n in args.sample_steps]
    for B in args.batch:
        o = jp.asarray(obs0[np.arange(B) % len(obs0)])
        for samples, n_euler in [(0, 0)] + configs:                       # (0, 0): tac alone
            wm = WorldModel(RUNS / args.run, samples=max(samples, 1), sample_steps=max(n_euler, 1))
            env = wm.env
            env.sim = env.model.simulator(num_iter=args.num_iter)        # tac solver iterations
            state = env.reset(o).update_control(env.targets(jp.zeros((B, env.action_size))))
            use_dit = samples > 0

            @jax.jit
            def run(key, state):
                acts = jax.random.uniform(key, (args.steps, B, env.action_size), minval=-1, maxval=1)

                def body(carry, k):
                    x_prev, st, a_prev, key = carry
                    key, sk = jax.random.split(key)
                    a = acts[k]
                    prior = env.step(st, a, a_prev)
                    if use_dit:
                        x = wm._correct(wm._weights, sk, x_prev, st.x_current, prior.x_current, a, a_prev)
                        prior = prior.replace(x_current=x, x_previous=x - (x - st.x_current) / env.substeps)
                    return (st.x_current, prior, a, key), None

                carry = (state.x_current, state, jp.zeros((B, env.action_size)), key)
                return jax.lax.scan(body, carry, jp.arange(args.steps))[0][1].x_current

            name = "tac alone" if not use_dit else f"tac + DiT, {samples} sample(s) x {n_euler} Euler"
            try:
                s, c = timed(run, jax.random.PRNGKey(0), state, repeats=args.repeats)
                print(f"world  batch {B:6d}  {name:34s} (tac {args.num_iter} it): {B * args.steps / s:9.0f} steps/s "
                      f"({s / args.steps * 1000:.1f} ms per batched step; compile {c:.0f} s)", flush=True)
            except Exception as e:
                print(f"world  batch {B:6d}  {name:34s}: failed ({type(e).__name__}: {str(e)[:120]})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("mujoco", "world"))
    parser.add_argument("--batch", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--steps", type=int, default=100, help="Steps per timed scan.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--run", default="polstruct_w256_d6", help="world: a training/dit/runs/ folder.")
    parser.add_argument("--samples", type=int, nargs="+", default=[4, 1], help="world: DiT samples per step.")
    parser.add_argument("--sample-steps", type=int, nargs="+", default=[8, 4, 2], help="world: Euler steps.")
    parser.add_argument("--num-iter", type=int, default=20, help="world: tac solver iterations per substep.")
    args = parser.parse_args()
    print(f"device: {jax.devices()[0]}")
    bench_mujoco(args) if args.what == "mujoco" else bench_world(args)


if __name__ == "__main__":
    main()
