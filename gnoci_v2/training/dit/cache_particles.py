"""Cache tac particle states for a gnoci-v2 dataset: the DiT's inputs, priors and targets.

For each rollout (robot-like: only readings and actions are used, no MuJoCo state):

    s_0      = reset(o_0)                                 at rest
    prior    = step(s_t, a_t, a_{t-1})                    tac's full step, no readings
    s_{t+1}  = track_step(s_t, o_{t+1}, a_t, a_{t-1})     the same step, pulled to the reading
                                                          o_{t+1} (the estimate)

so s_{t+1} - prior_{t+1} is exactly what the reading added to tac's prediction: the
correction the DiT learns. Rollouts are tracked in parallel (one scan over time).

Saved next to the dataset as {dataset}.particles.npz (uncompressed, float32):
  x        (E, T+1, N, 3)  estimated particle positions s_t
  prior    (E, T+1, N, 3)  tac's prediction of s_t from s_{t-1} (prior[:, 0] = x[:, 0])
  valid    (E, T+1) bool   readings t-1 and t both before the fall and upright, all finite
The particle order is the tac model's.

Usage:
  .venv/bin/python gnoci_v2/training/dit/cache_particles.py gnoci_v2/dataset/gnoci_v2_policy.npz
"""

import argparse
import pathlib
import sys
import time

import jax
import jax.numpy as jp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))   # gnoci_v2/
from tac_env import GnociV2TacEnv  # noqa: E402


def particles_path(data: pathlib.Path) -> pathlib.Path:
    return data.with_name(f"{data.stem}.particles.npz")


def make_tracker(env):
    @jax.jit
    def track(obs, action):                     # (B, T+1, 20), (B, T, 6)
        state = env.reset(obs[:, 0])
        zeros = jp.zeros_like(action[:, 0])
        state = state.update_control(env.targets(zeros))
        prev = jp.concatenate([zeros[:, None], action[:, :-1]], 1)

        def control_step(state, k):
            a, ap, o = action[:, k], prev[:, k], obs[:, k + 1]
            prior = env.step(state, a, ap)
            state = env.track_step(state, o, a, ap)
            return state, (state.x_current, prior.x_current)

        x0 = state.x_current
        _, (xs, priors) = jax.lax.scan(control_step, state, jp.arange(action.shape[1]))
        sw = lambda a: jp.swapaxes(a, 0, 1)
        return jp.concatenate([x0[:, None], sw(xs)], 1), jp.concatenate([x0[:, None], sw(priors)], 1)
    return track


def cache_dataset(env, track, path: pathlib.Path, batch: int) -> pathlib.Path:
    """Track one dataset's rollouts (`track` from make_tracker(env)), `batch` at a time, and
    write {dataset}.particles.npz."""
    d = np.load(path)
    obs, action, length = d["obs"], d["action"], d["length"]
    E, T1, _ = obs.shape
    x = np.empty((E, T1, env.model.masses.num_points, 3), np.float32)
    prior = np.empty_like(x)
    t0 = time.time()
    for i in range(0, E, batch):
        j = min(i + batch, E)
        pad = lambda a: np.concatenate([a[i:j], np.repeat(a[j - 1:j], batch - (j - i), 0)])
        x[i:j], prior[i:j] = (np.asarray(a)[:j - i] for a in track(pad(obs), pad(action)))
        print(f"\r{path.name}: {j}/{E} rollouts  {time.time() - t0:6.1f} s", end="", flush=True)
    print()

    up = np.asarray(env.upright(jp.asarray(obs.reshape(E * T1, -1)))).reshape(E, T1)
    ok = (np.arange(T1)[None] < length[:, None]) & up
    valid = np.zeros_like(ok)
    valid[:, 1:] = ok[:, 1:] & ok[:, :-1]
    valid &= np.isfinite(x).all((-1, -2)) & np.isfinite(prior).all((-1, -2))

    out_path = particles_path(path)
    np.savez(out_path, x=x, prior=prior, valid=valid)
    innov = np.linalg.norm(x - prior, axis=-1)[valid].mean()
    print(f"wrote {out_path}: {valid.sum()} valid steps; mean |estimate - prior| per particle "
          f"{innov * 1000:.2f} mm")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=pathlib.Path, nargs="+")
    parser.add_argument("--batch", type=int, default=250, help="Rollouts tracked in parallel.")
    args = parser.parse_args()

    env = GnociV2TacEnv()
    track = make_tracker(env)
    for path in args.data:
        cache_dataset(env, track, path, args.batch)


if __name__ == "__main__":
    main()
