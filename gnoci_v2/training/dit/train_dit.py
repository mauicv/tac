"""Train the particle-space DiT flow model (model.py) on cached tac particle states.

Data: cache_particles.py output next to each dataset (run it first). A sample (e, t)
predicts the estimated state s_{t+1} from s_{t-1}, s_t, a base x⁻_{t+1} and the actions
a_{t-1}, a_t. In the canonical frame of s_t (root x, y and heading removed), normalised
per axis:

    y1 = (s_{t+1} - x⁻_{t+1}) / r        the correction to the base
    y0 ~ N(0, I),  y_τ = (1 - τ) y0 + τ y1,  loss = |v(y_τ, τ, context) - (y1 - y0)|²

over all particles (rectified flow). --prior: the base is tac's full step (`tac`), or s_t
itself (`none`: the DiT baseline, no physics prior; the prior feature is then 0).
Sampling: --sample-steps Euler steps from noise.

Evaluation per dataset (held-out rollouts): RMS particle error (mm) of the mean of
--eval-samples samples and of one sample, against tac's step alone and "nothing changes"
(s_{t+1} = s_t). Multi-step rollouts: eval_rollout.py.

Outputs in --out-dir/{tag}/: model.msgpack, config.json (args, normalisers, history), log.txt.

Usage:
  .venv/bin/python gnoci_v2/training/dit/train_dit.py --tag polstruct_w256_d6            # tac prior
  .venv/bin/python gnoci_v2/training/dit/train_dit.py --prior none --tag polstruct_w256_d6_none
"""

import argparse
import json
import pathlib
import sys
import time

import jax
import jax.numpy as jp
import numpy as np
import optax
from flax import nnx, serialization

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))   # gnoci_v2/
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from cache_particles import particles_path  # noqa: E402
from model import ParticleDiT, canonical_frame, to_canonical, vec_from_canonical, vec_to_canonical  # noqa: E402
from paths import DATASET, ROOT  # noqa: E402
from tac_env import GnociV2TacEnv  # noqa: E402

DATASETS = [DATASET / f"gnoci_v2_{n}.npz" for n in ("policy", "policy_structured")]
RUNS = ROOT / "training" / "dit" / "runs"


def load(paths, val_fraction, seed):
    """Per dataset: x, prior, action and the usable samples (e, t), split by rollout."""
    rng = np.random.default_rng(seed)
    sets = []
    for path in paths:
        d, c = np.load(path), np.load(particles_path(path))
        valid = c["valid"]
        E = valid.shape[0]
        ok = np.zeros_like(valid)
        ok[:, 1:-1] = valid[:, 1:-1] & valid[:, 2:]        # t >= 1: s_{t-1}, s_t, s_{t+1} usable
        idx = np.argwhere(ok)
        is_val = np.isin(idx[:, 0], rng.permutation(E)[:max(1, round(val_fraction * E))])
        sets.append(dict(name=path.stem.removeprefix("gnoci_v2_"), x=c["x"], prior=c["prior"],
                         action=d["action"], train=idx[~is_val], val=idx[is_val]))
    return sets


def gather(ds, idx, prior="tac"):
    """Raw arrays for samples idx (M, 2) = (e, t); `base` is what the flow corrects."""
    e, t = idx[:, 0], idx[:, 1]
    x, tac = ds["x"][e, t], ds["prior"][e, t + 1]
    return dict(x_prev=ds["x"][e, t - 1], x=x, base=tac if prior == "tac" else x, tac=tac,
                x_next=ds["x"][e, t + 1], a=ds["action"][e, t], a_prev=ds["action"][e, t - 1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=pathlib.Path, nargs="+", default=DATASETS)
    parser.add_argument("--prior", choices=("tac", "none"), default="tac",
                        help="What the flow corrects: tac's full step, or nothing (the baseline).")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--eval-batch", type=int, default=512, help="Validation samples per dataset.")
    parser.add_argument("--eval-samples", type=int, default=8)
    parser.add_argument("--sample-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="dit")
    parser.add_argument("--out-dir", type=pathlib.Path, default=RUNS)
    args = parser.parse_args()
    run = args.out_dir / args.tag
    run.mkdir(parents=True, exist_ok=True)
    log_file = open(run / "log.txt", "w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")

    env = GnociV2TacEnv()
    m = env.model
    root_ids = jp.asarray(m.bodies[list(m.bodies)[0]])                  # body_main's corners
    imu_points, imu_mount = jp.asarray(m.imu.points), jp.asarray(m.imu.mount)
    N, A = m.masses.num_points, env.action_size

    sets = load(args.data, args.val_fraction, args.seed)
    log(f"{args.tag}: " + ", ".join(f"{ds['name']} {len(ds['train'])} train / {len(ds['val'])} val" for ds in sets))
    rng = np.random.default_rng(args.seed + 1)

    @jax.jit
    def canon(b):
        """Canonical-frame quantities (unnormalised) and the frame."""
        origin, R = canonical_frame(b["x"], root_ids, imu_points, imu_mount)
        return dict(p=to_canonical(b["x"], origin, R), v=vec_to_canonical(b["x"] - b["x_prev"], R),
                    d=vec_to_canonical(b["base"] - b["x"], R),
                    r=vec_to_canonical(b["x_next"] - b["base"], R)), R

    # Normalisers (per axis) from a sample of training data.
    probe = [gather(ds, ds["train"][rng.choice(len(ds["train"]), min(2000, len(ds["train"])), replace=False)],
                    args.prior) for ds in sets]
    q, _ = canon({k: jp.asarray(np.concatenate([p[k] for p in probe])) for k in probe[0]})
    norm = {"p_mu": q["p"].mean((0, 1)), "p_sd": q["p"].std((0, 1)) + 1e-6,
            "v_sd": q["v"].std((0, 1)) + 1e-6, "d_sd": q["d"].std((0, 1)) + 1e-6,
            "r_sd": q["r"].std((0, 1)) + 1e-6}
    log("normalisers (m): " + "  ".join(f"{k} {np.round(np.asarray(v), 5).tolist()}" for k, v in norm.items()))

    def features(b):
        q, R = canon(b)
        ctx = jp.concatenate([(q["p"] - norm["p_mu"]) / norm["p_sd"], q["v"] / norm["v_sd"],
                              q["d"] / norm["d_sd"]], -1)               # (B, N, 9)
        act = jp.stack([b["a"], b["a_prev"]], -1)                        # (B, A, 2)
        return ctx, act, q["r"] / norm["r_sd"], R

    model = ParticleDiT(N, A, args.width, args.depth, args.heads, rngs=nnx.Rngs(args.seed))
    n_params = sum(np.prod(p.shape) for p in jax.tree.leaves(nnx.state(model, nnx.Param)))
    log(f"model: {n_params / 1e6:.2f} M parameters, {N} particles + {A} actions + 1 sink tokens")
    schedule = optax.warmup_cosine_decay_schedule(0.0, args.lr, min(1000, args.steps // 10), args.steps, args.lr * 0.05)
    opt = nnx.Optimizer(model, optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=1e-4)),
                        wrt=nnx.Param)

    @nnx.jit
    def train_step(model, opt, key, b):
        ctx, act, y1, _ = features(b)
        k1, k2 = jax.random.split(key)
        y0 = jax.random.normal(k1, y1.shape)
        tau = jax.random.uniform(k2, (y1.shape[0],))
        y_tau = (1 - tau[:, None, None]) * y0 + tau[:, None, None] * y1

        def loss_fn(model):
            return ((model(jp.concatenate([ctx, y_tau], -1), act, tau) - (y1 - y0)) ** 2).mean()

        loss, grads = nnx.value_and_grad(loss_fn)(model)
        opt.update(model, grads)
        return loss

    def sample(model, key, ctx, act):
        y = jax.random.normal(key, ctx.shape[:2] + (3,))
        n = args.sample_steps
        for i in range(n):
            y = y + model(jp.concatenate([ctx, y], -1), act, jp.full((y.shape[0],), i / n)) / n
        return y

    @nnx.jit
    def evaluate_batch(model, key, b):
        ctx, act, _, R = features(b)
        keys = jax.random.split(key, args.eval_samples)
        ys = jax.lax.map(lambda k: sample(model, k, ctx, act), keys)     # (S, B, N, 3), one at a time (memory)
        to_world = lambda y: b["base"] + vec_from_canonical(y * norm["r_sd"], R)
        err = lambda xh: ((xh - b["x_next"]) ** 2).sum(-1).mean()        # m² per particle
        return {"mean": err(to_world(ys.mean(0))), "one": err(to_world(ys[0])),
                "tac": err(b["tac"]), "persist": err(b["x"])}

    val = []
    for ds in sets:
        v = ds["val"][rng.choice(len(ds["val"]), min(args.eval_batch, len(ds["val"])), replace=False)]
        val.append({k: jp.asarray(a) for k, a in gather(ds, v, args.prior).items()})

    def evaluate(step, train_loss):
        rows = {}
        for ds, b in zip(sets, val):
            o = jax.device_get(evaluate_batch(model, jax.random.PRNGKey(10_000), b))
            p = rows[ds["name"]] = {k: float(np.sqrt(v)) * 1000 for k, v in o.items()}     # RMS mm
            log(f"step {step:6d}  train {train_loss:.4f}  | {ds['name']}: particle RMS mm  mean {p['mean']:.3f}"
                f"  one {p['one']:.3f}  tac {p['tac']:.3f}  persist {p['persist']:.3f}")
        return rows

    key = jax.random.PRNGKey(args.seed)
    sizes = np.array([len(ds["train"]) for ds in sets])
    t0, losses, history = time.time(), [], []
    for step in range(1, args.steps + 1):
        which = rng.choice(len(sets), args.batch, p=sizes / sizes.sum())
        parts = [gather(sets[i], sets[i]["train"][rng.integers(0, sizes[i], (which == i).sum())], args.prior)
                 for i in range(len(sets)) if (which == i).any()]
        b = {k: jp.asarray(np.concatenate([p[k] for p in parts])) for k in parts[0]}
        key, sub = jax.random.split(key)
        losses.append(float(train_step(model, opt, sub, b)))
        if step % args.eval_every == 0 or step == args.steps:
            history.append({"step": step, **evaluate(step, float(np.mean(losses[-200:])))})
            log(f"             ({time.time() - t0:.0f} s)")

    (run / "model.msgpack").write_bytes(serialization.to_bytes(nnx.to_pure_dict(nnx.state(model))))
    cfg = {k: str(v) if isinstance(v, pathlib.Path) else v for k, v in vars(args).items()}
    cfg["data"] = [str(p) for p in args.data]
    (run / "config.json").write_text(json.dumps({"args": cfg, "norm": {k: np.asarray(v).tolist() for k, v in norm.items()},
                                                 "history": history}, indent=1, default=float))
    log(f"wrote {run}")


if __name__ == "__main__":
    main()
