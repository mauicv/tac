"""Multi-step (open-loop) evaluation of tac + DiT world models on held-out test rollouts.

One-step error can't show drift: this rolls each world model forward on the recorded
actions from the cached estimate at t0, with no readings, and compares with the estimate at
each horizon. The test sets (--test, default the two test_* datasets) were never trained on.

Per horizon h (control steps, 20 ms), averaged over starts and particles:
  world   RMS particle error (mm), in the world frame (includes x, y and heading drift)
  pose    RMS particle error (mm) after removing each state's root x, y and heading
          (canonical frame), i.e. the shape / tilt / height error
  travel  the root's horizontal travel over the horizon against the target's: the slope
          of a regression through 0 (1 = right amount, along the right direction) and the
          ratio of mean distances (under-action < 1). World error rewards not moving (the
          targets travel only ~60 mm a second), so travel is the under-action measure.
Rows: each run's world model, and tac alone. A run is looked up in training/dit/runs/, then
training/baseline/runs/ (the observation-space baseline, obs_world_model.py).

Usage:
  .venv/bin/python gnoci_v2/training/dit/eval_rollout.py polstruct_w256_d6 [more runs ...]
"""

import argparse
import pathlib
import sys

import jax
import jax.numpy as jp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))   # gnoci_v2/
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from model import canonical_frame, to_canonical  # noqa: E402
from paths import BASELINE_RUNS, DATASET  # noqa: E402
from train_dit import RUNS, load  # noqa: E402
from world_model import WorldModel  # noqa: E402

HORIZONS = (1, 5, 10, 25, 50)


def load_world_model(run, samples, sample_steps=None, num_iter=20):
    if (RUNS / run).is_dir():
        return WorldModel(RUNS / run, samples, sample_steps, num_iter)
    sys.path.append(str(BASELINE_RUNS.parent))
    from obs_world_model import ObsWorldModel
    return ObsWorldModel(BASELINE_RUNS / run, samples, sample_steps, num_iter)
TEST = [DATASET / f"gnoci_v2_test_{n}.npz" for n in ("policy", "policy_structured")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="training/dit/runs/ folders.")
    parser.add_argument("--test", type=pathlib.Path, nargs="+", default=TEST)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--starts", type=int, default=128, help="Start points per dataset.")
    parser.add_argument("--samples", type=int, default=4, help="DiT samples averaged per step.")
    parser.add_argument("--sample-steps", type=int, default=None, help="Euler steps per sample (default: the run's).")
    parser.add_argument("--num-iter", type=int, default=20, help="tac solver iterations per substep.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    H = args.horizon
    horizons = [h for h in HORIZONS if h <= H]

    models = {r: load_world_model(r, args.samples, args.sample_steps, args.num_iter) for r in args.runs}
    env = next(iter(models.values())).env
    sets = load(args.test, 1.0, 0)                                      # every rollout can start
    rng = np.random.default_rng(args.seed)
    m = env.model
    root_ids = jp.asarray(m.bodies[list(m.bodies)[0]])
    imu_points, imu_mount = jp.asarray(m.imu.points), jp.asarray(m.imu.mount)

    @jax.jit
    def pose(x):
        origin, R = canonical_frame(x, root_ids, imu_points, imu_mount)
        return to_canonical(x, origin, R)

    # Starts (e, t0) whose s_{t0-1} .. s_{t0+H} are all usable.
    batches = []
    for ds in sets:
        ok = np.zeros(ds["x"].shape[:2], bool)
        ok[ds["val"][:, 0], ds["val"][:, 1]] = True                   # s_{t-1}, s_t, s_{t+1} usable
        cand = [(e, t) for e in np.unique(ds["val"][:, 0]) for t in range(1, ok.shape[1] - H - 1)
                if ok[e, t:t + H].all()]
        pick = np.asarray(cand)[rng.choice(len(cand), min(args.starts, len(cand)), replace=False)]
        e, t = pick[:, :1], pick[:, 1:]
        steps = t + np.arange(-1, H + 1)[None]                         # t0-1 .. t0+H
        batches.append(dict(name=ds["name"], x=jp.asarray(ds["x"][e, steps]), act=jp.asarray(ds["action"][e, steps])))
    print("starts: " + ", ".join(f"{b['name']} {b['x'].shape[0]}" for b in batches) + f"; horizon {H}")

    def rollout(wm, b, use_dit):
        x = b["x"]                                                     # (B, H+2, N, 3)
        st = env.reset(jp.zeros((x.shape[0], 20)))                     # a State to fill in
        st = st.replace(x_current=x[:, 1], x_previous=x[:, 1] - (x[:, 1] - x[:, 0]) / env.substeps)
        x_prev = x[:, 0]
        key = jax.random.PRNGKey(args.seed)
        world, shape = [], []
        root0 = x[:, 1][:, root_ids].mean(1)[:, :2]
        for k in range(H):
            key, sk = jax.random.split(key)
            x_prev, st = st.x_current, wm.step(sk, x_prev, st, b["act"][:, k + 1], b["act"][:, k], use_dit)
            true = x[:, k + 2]
            world.append(float(jp.sqrt(((st.x_current - true) ** 2).sum(-1).mean())))
            shape.append(float(jp.sqrt(((pose(st.x_current) - pose(true)) ** 2).sum(-1).mean())))
        dm = np.asarray(st.x_current[:, root_ids].mean(1)[:, :2] - root0)     # root x, y travelled
        dt = np.asarray(x[:, H + 1][:, root_ids].mean(1)[:, :2] - root0)
        dist = dict(slope=float((dm * dt).sum() / (dt * dt).sum()),
                    ratio=float(np.linalg.norm(dm, axis=-1).mean() / np.linalg.norm(dt, axis=-1).mean()),
                    target=float(np.linalg.norm(dt, axis=-1).mean() * 1000))
        return np.asarray(world) * 1000, np.asarray(shape) * 1000, dist

    cols = "  ".join(f"h={h:<3d}" for h in horizons)
    rows = [("tac alone", next(iter(models.values())), False)] + [(r, wm, True) for r, wm in models.items()]
    for b in batches:
        print(f"\n{b['name']}: RMS particle error (mm), world / pose        {cols}   travel over h={H}: slope / |d| ratio")
        for name, wm, use_dit in rows:
            w, p, dist = rollout(wm, b, use_dit)
            print(f"  {name:40s} world " + "  ".join(f"{w[h - 1]:5.1f}" for h in horizons)
                  + f"   {dist['slope']:5.2f} / {dist['ratio']:4.2f}  (target travels {dist['target']:.0f} mm)")
            print(f"  {'':40s} pose  " + "  ".join(f"{p[h - 1]:5.1f}" for h in horizons))


if __name__ == "__main__":
    main()
