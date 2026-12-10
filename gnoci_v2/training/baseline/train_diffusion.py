"""The observation-space baseline: the DiT pipeline (training/dit/) with readings instead of
particles and an MLP instead of the DiT.

Data and targets are the DiT's: the cached estimate-tracked states (cache_particles.py), the
same datasets, split and samples (e, t). Each state is replaced by its readings (the 20
sensors, as `GnociV2TacEnv.observe` reads them, with the step's mean velocity as in the
DiT's states):

    o_t   = readings(s_t; s_{t-1})      o⁻ = readings(x⁻_{t+1}; s_t)      o_{t+1} = readings(s_{t+1}; s_t)

and an MLP flow (rectified flow, as the DiT) predicts the next reading from o_t, the prior
o⁻ and the actions a_t, a_{t-1}:

    y1 = (o_{t+1} - base) / r        base = o⁻ (--prior tac) or o_t (--prior none; prior feature 0)
    y0 ~ N(0, I),  y_τ = (1 - τ) y0 + τ y1,  loss = |v(y_τ, τ, context) - (y1 - y0)|²

Readings need no canonical frame: they are already in the body's frame. Evaluation per
dataset (held-out rollouts): RMS error per sensor group of the mean of --eval-samples samples
and of one sample, against tac's prior and "nothing changes". Multi-step and MuJoCo
rollouts: training/dit/eval_rollout.py and scripts/dit_rollout.py take baseline runs too
(world_model.py: the predicted reading is fed back through tac's `track_step`).

Outputs in --out-dir/{tag}/: model.msgpack, config.json (args, normalisers, history), log.txt.

Usage:
  .venv/bin/python gnoci_v2/training/baseline/train_diffusion.py --tag obs_polstruct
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
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "dit"))
from paths import BASELINE_RUNS  # noqa: E402
from tac.core.state import State  # noqa: E402
from tac_env import GnociV2TacEnv  # noqa: E402
from train_dit import DATASETS, gather, load  # noqa: E402

GROUPS = {"gyro": slice(0, 3), "gravity": slice(3, 6), "joint_pos": slice(6, 12),
          "joint_vel": slice(12, 18), "tof": slice(18, 20)}


def readings(env, x_next, x):
    """(B, 20) readings of a state at x_next whose last substep came along x -> x_next."""
    m = env.model
    st = State.create(x_next, control_size=len(m.actuators), observation_size=len(m.observations))
    return env.observe(st.replace(x_previous=x_next - (x_next - x) / env.substeps))


class Block(nnx.Module):
    def __init__(self, width, rngs):
        self.norm = nnx.LayerNorm(width, rngs=rngs)
        self.fc1 = nnx.Linear(width, width, rngs=rngs)
        self.fc2 = nnx.Linear(width, width, rngs=rngs)

    def __call__(self, x):
        return x + self.fc2(nnx.silu(self.fc1(nnx.silu(self.norm(x)))))


class VelocityNet(nnx.Module):
    """v(y_τ, τ, c): an MLP with residual blocks; τ as Fourier features."""

    def __init__(self, y_dim, c_dim, width, depth, rngs):
        self.freq = jp.exp(jp.linspace(0.0, jp.log(100.0), 8))
        self.inp = nnx.Linear(y_dim + c_dim + 16, width, rngs=rngs)
        self.blocks = nnx.List([Block(width, rngs) for _ in range(depth)])
        self.out_norm = nnx.LayerNorm(width, rngs=rngs)
        self.out = nnx.Linear(width, y_dim, rngs=rngs)

    def __call__(self, y, tau, c):
        f = tau[:, None] * self.freq[None]
        x = self.inp(jp.concatenate([y, c, jp.sin(f), jp.cos(f)], -1))
        for b in self.blocks:
            x = b(x)
        return self.out(nnx.silu(self.out_norm(x)))


def context(o, base, a, a_prev, norm):
    """(B, 20 + 20 + 12) the flow's conditioning, normalised."""
    return jp.concatenate([(o - norm["o_mu"]) / norm["o_sd"], (base - o) / norm["d_sd"], a, a_prev], -1)


def sample(model, key, c, steps):
    y = jax.random.normal(key, (c.shape[0], 20))
    for i in range(steps):
        y = y + model(y, jp.full((y.shape[0],), i / steps), c) / steps
    return y


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=pathlib.Path, nargs="+", default=DATASETS)
    parser.add_argument("--prior", choices=("tac", "none"), default="tac",
                        help="What the flow corrects: tac's predicted reading, or o_t (no prior).")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--eval-batch", type=int, default=512, help="Validation samples per dataset.")
    parser.add_argument("--eval-samples", type=int, default=8)
    parser.add_argument("--sample-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="obs")
    parser.add_argument("--out-dir", type=pathlib.Path, default=BASELINE_RUNS)
    args = parser.parse_args()
    run = args.out_dir / args.tag
    run.mkdir(parents=True, exist_ok=True)
    log_file = open(run / "log.txt", "w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")

    env = GnociV2TacEnv()
    sets = load(args.data, args.val_fraction, args.seed)
    log(f"{args.tag}: " + ", ".join(f"{ds['name']} {len(ds['train'])} train / {len(ds['val'])} val" for ds in sets))
    rng = np.random.default_rng(args.seed + 1)

    @jax.jit
    def to_readings(b):
        """The DiT's raw sample (gather) -> readings: o_t, tac's prior, the base, the target."""
        o = readings(env, b["x"], b["x_prev"])
        tac = readings(env, b["tac"], b["x"])
        return dict(o=o, tac=tac, base=tac if args.prior == "tac" else o,
                    o_next=readings(env, b["x_next"], b["x"]), a=b["a"], a_prev=b["a_prev"])

    def batch(ds, idx):
        return to_readings({k: jp.asarray(v) for k, v in gather(ds, idx, args.prior).items()})

    # Normalisers (per channel) from a sample of training data.
    probe = [batch(ds, ds["train"][rng.choice(len(ds["train"]), min(2000, len(ds["train"])), replace=False)])
             for ds in sets]
    q = {k: jp.concatenate([p[k] for p in probe]) for k in probe[0]}
    norm = {"o_mu": q["o"].mean(0), "o_sd": q["o"].std(0) + 1e-6,
            "d_sd": (q["base"] - q["o"]).std(0) + 1e-6, "r_sd": (q["o_next"] - q["base"]).std(0) + 1e-6}
    log("normalisers: " + "  ".join(f"{k} {np.round(np.asarray(v), 4).tolist()}" for k, v in norm.items()))

    model = VelocityNet(20, 20 + 20 + 2 * env.action_size, args.width, args.depth, nnx.Rngs(args.seed))
    n_params = sum(np.prod(p.shape) for p in jax.tree.leaves(nnx.state(model, nnx.Param)))
    log(f"model: MLP, {n_params / 1e6:.2f} M parameters")
    schedule = optax.warmup_cosine_decay_schedule(0.0, args.lr, min(1000, args.steps // 10), args.steps, args.lr * 0.05)
    opt = nnx.Optimizer(model, optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=1e-4)),
                        wrt=nnx.Param)

    @nnx.jit
    def train_step(model, opt, key, b):
        c = context(b["o"], b["base"], b["a"], b["a_prev"], norm)
        y1 = (b["o_next"] - b["base"]) / norm["r_sd"]
        k1, k2 = jax.random.split(key)
        y0 = jax.random.normal(k1, y1.shape)
        tau = jax.random.uniform(k2, (y1.shape[0],))
        y_tau = (1 - tau[:, None]) * y0 + tau[:, None] * y1

        def loss_fn(model):
            return ((model(y_tau, tau, c) - (y1 - y0)) ** 2).mean()

        loss, grads = nnx.value_and_grad(loss_fn)(model)
        opt.update(model, grads)
        return loss

    @nnx.jit
    def evaluate_batch(model, key, b):
        c = context(b["o"], b["base"], b["a"], b["a_prev"], norm)
        ys = jax.vmap(lambda k: sample(model, k, c, args.sample_steps))(jax.random.split(key, args.eval_samples))
        to_obs = lambda y: b["base"] + y * norm["r_sd"]
        err = lambda oh: ((oh - b["o_next"]) ** 2).mean(0)                # (20,) per channel
        return {"mean": err(to_obs(ys.mean(0))), "one": err(to_obs(ys[0])), "tac": err(b["tac"]),
                "persist": err(b["o"])}

    val = [batch(ds, ds["val"][rng.choice(len(ds["val"]), min(args.eval_batch, len(ds["val"])), replace=False)])
           for ds in sets]

    def evaluate(step, train_loss):
        rows = {}
        for ds, b in zip(sets, val):
            o = jax.device_get(evaluate_batch(model, jax.random.PRNGKey(10_000), b))
            r = rows[ds["name"]] = {k: {g: float(np.sqrt(v[s].mean())) for g, s in GROUPS.items()} for k, v in o.items()}
            log(f"step {step:6d}  train {train_loss:.4f}  | {ds['name']}: RMS per group (rad/s, -, rad, rad/s, m)")
            for k in ("mean", "one", "tac", "persist"):
                log(f"             {k:8s} " + "  ".join(f"{g} {v:.4f}" for g, v in r[k].items()))
        return rows

    key = jax.random.PRNGKey(args.seed)
    sizes = np.array([len(ds["train"]) for ds in sets])
    t0, losses, history = time.time(), [], []
    for step in range(1, args.steps + 1):
        which = rng.choice(len(sets), args.batch, p=sizes / sizes.sum())
        parts = [gather(sets[i], sets[i]["train"][rng.integers(0, sizes[i], (which == i).sum())], args.prior)
                 for i in range(len(sets)) if (which == i).any()]
        b = to_readings({k: jp.asarray(np.concatenate([p[k] for p in parts])) for k in parts[0]})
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
