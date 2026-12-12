"""The Dreamer loop: imagine, collect real data, refit the world model, repeat.

Each round:
  1. imagine   --iters value-gradient updates of the actor-critic in the world model
               (train_value_grad.ValueGrad: tac + DiT, gradients through the rollouts),
               starting from the previous round's actor and critic;
  2. collect   --collect-rollouts rollouts of up to --collect-steps control steps in MuJoCo
               (the "robot": generate_rollouts.make_env, no domain randomisation, sensor
               noise on), from home at rest with the env's random command, the actor plus
               OU exploration noise (--collect-noise); saved in the dataset format
               (obs, action, fallen, length) as round{r}.npz. A rollout ends at its fall;
  3. track     the readings -> tac particle states (cache_particles.cache_dataset: the
               same estimate the DiT's training data came from);
  4. refit     --dit-steps fine-tuning steps of the DiT on old + new data (half of each
               batch from the collected rounds), with the pretrained run's normalisers.

**Counting robot data.** The log's `real steps` are the MuJoCo control steps the
collection executed (to the fall, or --collect-steps): what the real robot would have to
run. They are reported next to the world model's pretraining data (`pretrain`: the valid
transitions of the DiT's datasets; those were collected with spent-holy-fail, a PPO policy
that itself took 150 M simulated steps). The per-round MuJoCo evaluation (train_td3's:
128 episodes of up to 1000 steps) is a measurement only and is not counted; on the real
robot, the collection rollouts' own statistics (also logged) would be the measure.

The DiT's one-step error on each new round is measured before it trains on it: how well
the world model predicts the states the current policy visits.

Outputs in --out-dir/{tag}/: round{r}.npz (+ .particles.npz), actor_round{r}.npz and
actor.npz (latest), dit/ (the latest fine-tuned DiT, a train_dit run folder), log.txt,
history.json.

Usage (keep the laptop awake: systemd-inhibit):
  systemd-inhibit --what=sleep:idle:handle-lid-switch .venv/bin/python \\
      gnoci_v2/training/rl/dreamer_loop.py --tag dreamer --rounds 8
"""

import argparse
import json
import pathlib
import shutil
import sys
import time

GNOCI = pathlib.Path(__file__).resolve().parents[2]
for p in (GNOCI, GNOCI / "training" / "dit", pathlib.Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from flax import nnx, serialization  # noqa: E402

from cache_particles import cache_dataset, make_tracker  # noqa: E402
from generate_rollouts import OBS_SLICE, make_env, reset_home  # noqa: E402
from imagine import ImaginedEnv  # noqa: E402
from model import (ParticleDiT, canonical_frame, to_canonical, vec_from_canonical,  # noqa: E402
                   vec_to_canonical)
from train_dit import DATASETS, RUNS as DIT_RUNS, gather, load  # noqa: E402
from train_value_grad import RUNS, StartSampler, ValueGrad, add_args, summarise  # noqa: E402
from world_model import WorldModel  # noqa: E402


# --- collection (the "robot") ---------------------------------------------------------------

def make_collector(env, E, T, noise_std, noise_tau=0.1):
    """collect(policy_params, key) -> per-rollout arrays; the policy is passed as
    (mlp, obs_stats) so one compilation serves every round."""
    obs_slice = jp.asarray(OBS_SLICE)
    rho = float(np.exp(-env.dt / noise_tau))
    from td3 import mlp_apply

    @jax.jit
    def collect(mlp, stats, key):
        k_reset, k_noise = jax.random.split(key)
        state = jax.vmap(lambda r: reset_home(env, r))(jax.random.split(k_reset, E))
        policy = lambda o: jp.tanh(mlp_apply(mlp, stats.normalize(o), True))

        def step(carry, k):
            state, noise = carry
            noise = rho * noise + np.sqrt(1 - rho ** 2) * noise_std * jax.random.normal(k, noise.shape)
            a = jp.clip(policy(state.obs["state"]) + noise, -1.0, 1.0)
            state = jax.vmap(env.step)(state, a)                  # no reset: the rollout ends at its fall
            rec = dict(obs=state.obs["state"][:, obs_slice], fallen=state.done > 0, reward=state.reward,
                       tracking=state.metrics["reward/tracking_lin_vel"], xy=state.data.qpos[:, :2], action=a)
            return (state, noise), rec

        (_, _), rec = jax.lax.scan(step, (state, jp.zeros((E, env.action_size))), jax.random.split(k_noise, T))
        sw = lambda a: jp.swapaxes(a, 0, 1)
        rec = jax.tree.map(sw, rec)
        rec["obs"] = jp.concatenate([state.obs["state"][:, None, obs_slice], rec["obs"]], 1)
        rec["fallen"] = jp.concatenate([jp.zeros((E, 1), bool), rec["fallen"]], 1)
        rec["xy0"] = state.data.qpos[:, :2]
        return rec
    return collect


def save_collection(rec, path):
    """The dataset format (generate_rollouts) + the round's statistics. A rollout's data
    stops at its fall: `length` valid observations; the robot ran min(length, T) steps."""
    rec = jax.device_get(rec)
    E, T1 = rec["fallen"].shape
    fallen = rec["fallen"]
    length = np.where(fallen.any(1), fallen.argmax(1), T1).astype(np.int32)
    np.savez(path, obs=rec["obs"].astype(np.float32), action=rec["action"].astype(np.float32),
             fallen=fallen, length=length)
    steps = np.minimum(length, T1 - 1)                                       # executed control steps
    alive = np.arange(T1 - 1)[None] < steps[:, None]
    dist = np.linalg.norm(rec["xy"][np.arange(E), steps - 1] - rec["xy0"], axis=-1)
    return dict(real_steps=int(steps.sum()), fell=float((length < T1).mean()), mean_steps=float(steps.mean()),
                return_=float((rec["reward"] * alive).sum(1).mean()),
                tracking=float((rec["tracking"] * alive).sum() / alive.sum()),
                speed=float((dist / (steps * 0.02)).mean()))


# --- DiT refit --------------------------------------------------------------------------------

class DiTTrainer:
    """Fine-tunes the world model's DiT (as train_dit's train_step, the pretrained run's
    normalisers kept) and measures its one-step error."""

    def __init__(self, run: pathlib.Path, env, lr, batch, sample_steps):
        cfg = json.loads((run / "config.json").read_text())
        self.cfg, a = cfg, cfg["args"]
        m = env.model
        self.model = model = ParticleDiT(m.masses.num_points, env.action_size, a["width"], a["depth"], a["heads"],
                                         rngs=nnx.Rngs(0))
        state = nnx.state(model)
        nnx.replace_by_pure_dict(state, serialization.from_bytes(nnx.to_pure_dict(state),
                                                                 (run / "model.msgpack").read_bytes()))
        nnx.update(model, state)
        self.opt = nnx.Optimizer(model, optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(lr, weight_decay=1e-4)),
                                 wrt=nnx.Param)
        self.batch, self.sample_steps = batch, sample_steps
        norm = {k: jp.asarray(v, jp.float32) for k, v in cfg["norm"].items()}
        root_ids = jp.asarray(m.bodies[list(m.bodies)[0]])
        imu_points, imu_mount = jp.asarray(m.imu.points), jp.asarray(m.imu.mount)

        def features(b):
            origin, R = canonical_frame(b["x"], root_ids, imu_points, imu_mount)
            ctx = jp.concatenate([(to_canonical(b["x"], origin, R) - norm["p_mu"]) / norm["p_sd"],
                                  vec_to_canonical(b["x"] - b["x_prev"], R) / norm["v_sd"],
                                  vec_to_canonical(b["base"] - b["x"], R) / norm["d_sd"]], -1)
            act = jp.stack([b["a"], b["a_prev"]], -1)
            return ctx, act, vec_to_canonical(b["x_next"] - b["base"], R) / norm["r_sd"], R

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

        @nnx.jit
        def one_step_error(model, key, b):
            ctx, act, _, R = features(b)
            y = jax.random.normal(key, ctx.shape[:2] + (3,))
            for i in range(sample_steps):
                y = y + model(jp.concatenate([ctx, y], -1), act, jp.full((y.shape[0],), i / sample_steps)) / sample_steps
            xh = b["base"] + vec_from_canonical(y * norm["r_sd"], R)
            err = lambda p: jp.sqrt(((p - b["x_next"]) ** 2).sum(-1).mean()) * 1000
            return err(xh), err(b["tac"])

        self.train_step, self.one_step_error = train_step, one_step_error

    def weights(self):
        return nnx.split(self.model)[1]

    def error(self, ds, rng, n=512):
        """RMS particle error (mm) of one DiT step (1 sample) and of tac alone on ds's samples."""
        idx = np.concatenate([ds["train"], ds["val"]])
        idx = idx[rng.choice(len(idx), min(n, len(idx)), replace=False)]
        b = {k: jp.asarray(v) for k, v in gather(ds, idx).items()}
        dit, tac = self.one_step_error(self.model, jax.random.PRNGKey(0), b)
        return float(dit), float(tac)

    def fit(self, old, new, steps, rng, key):
        """steps updates, each batch half from `old` sets and half from `new` (if any)."""
        def draw(sets, n):
            sizes = np.array([len(s["train"]) for s in sets])
            which = rng.choice(len(sets), n, p=sizes / sizes.sum())
            return [gather(sets[i], sets[i]["train"][rng.integers(0, sizes[i], (which == i).sum())])
                    for i in range(len(sets)) if (which == i).any()]
        losses = []
        for _ in range(steps):
            half = self.batch // 2 if new else self.batch
            parts = draw(old, half) + (draw(new, self.batch - half) if new else [])
            b = {k: jp.asarray(np.concatenate([p[k] for p in parts])) for k in parts[0]}
            key, k = jax.random.split(key)
            losses.append(float(self.train_step(self.model, self.opt, k, b)))
        return float(np.mean(losses[-100:]))

    def save(self, out: pathlib.Path, src: pathlib.Path):
        out.mkdir(parents=True, exist_ok=True)
        (out / "model.msgpack").write_bytes(serialization.to_bytes(nnx.to_pure_dict(nnx.state(self.model))))
        shutil.copy(src / "config.json", out / "config.json")


# --- the loop ---------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(parser)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=100, help="Imagination updates per round.")
    parser.add_argument("--collect-rollouts", type=int, default=32)
    parser.add_argument("--collect-steps", type=int, default=250, help="Max control steps per rollout (5 s).")
    parser.add_argument("--collect-noise", type=float, default=0.1, help="OU exploration noise std.")
    parser.add_argument("--dit-steps", type=int, default=1000, help="DiT fine-tuning steps per round.")
    parser.add_argument("--dit-lr", type=float, default=1e-4)
    parser.add_argument("--dit-batch", type=int, default=128)
    parser.add_argument("--new-start-fraction", type=float, default=0.5,
                        help="Share of imagination start states from the collected rounds.")
    parser.add_argument("--tag", default="dreamer")
    parser.add_argument("--out-dir", type=pathlib.Path, default=RUNS)
    args = parser.parse_args()
    run = args.out_dir / args.tag
    run.mkdir(parents=True, exist_ok=True)
    log_file = open(run / "log.txt", "w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"{args.tag}: {vars(args)}")
    t0 = time.time()
    clock = lambda: f"[{(time.time() - t0) / 60:5.1f} min]"

    # The world model's pretraining data, and the start states.
    old = load(DATASETS, 0.1, args.seed)
    pretrain = 0
    for path in DATASETS:
        d = np.load(path)
        pretrain += int((np.minimum(d["length"], d["obs"].shape[1]) - 1).sum())
    log(f"pretrain: {pretrain} MuJoCo transitions in the DiT's datasets ({[s['name'] for s in old]})")
    starts = StartSampler(old)
    x_home = jp.asarray(np.concatenate([s["x"][:, 0] for s in old]).mean(0))

    wm_run = DIT_RUNS / args.world_model
    wm = WorldModel(wm_run, samples=args.samples, sample_steps=args.sample_steps)
    agent = ValueGrad(ImaginedEnv(wm, x_home), args)
    dit = DiTTrainer(wm_run, wm.env, args.dit_lr, args.dit_batch, args.sample_steps)
    weights = dit.weights()
    collect = make_collector(make_env(), args.collect_rollouts, args.collect_steps, args.collect_noise)
    track = make_tracker(wm.env)

    key = jax.random.PRNGKey(args.seed)
    key, k = jax.random.split(key)
    ts = agent.init(k)
    rng = np.random.default_rng(args.seed)
    new, history, real_total = [], [], 0

    for r in range(1, args.rounds + 1):
        # 1. Imagine.
        ms = []
        n_new = int(round(args.new_start_fraction * args.batch)) if new else 0
        new_ids = list(range(len(old), len(starts.sets)))
        for it in range(args.iters):
            start = starts.sample(rng, args.batch - n_new, sets=list(range(len(old))))
            if n_new:
                extra = starts.sample(rng, n_new, sets=new_ids)
                start = {k: jp.concatenate([start[k], extra[k]]) for k in start}
            key, k = jax.random.split(key)
            ts, m = agent.train_step(ts, weights, start, k)
            ms.append(m)
        m, terms = summarise(ms)
        log(f"{clock()} round {r}: imagined return {m['reward']:.3f} alive@H {m['alive_end']:.2f} "
            f"objective {m['objective']:.3f} |a| {m['abs_action']:.2f} std {m['std']:.3f} critic {m['critic_loss']:.2e}")
        log(f"           weighted terms: {terms}")
        agent.save_actor(ts, run / f"actor_round{r}.npz")
        agent.save_actor(ts, run / "actor.npz")

        # 2. Collect (counted).
        key, k = jax.random.split(key)
        path = run / f"round{r}.npz"
        c = save_collection(collect(ts["actor"]["mlp"], ts["obs_stats"], k), path)
        real_total += c["real_steps"]
        log(f"{clock()} round {r}: collected {c['real_steps']} real steps ({args.collect_rollouts} rollouts, "
            f"mean {c['mean_steps']:.0f} steps, {c['fell']:.0%} fell) | return {c['return_']:.2f} "
            f"tracking {c['tracking']:.3f} speed {c['speed']:.3f} m/s | real total {real_total} "
            f"(+ {pretrain} pretrain = {real_total + pretrain})")

        # 3. Track, 4. refit.
        cache_dataset(wm.env, track, path, args.collect_rollouts)
        ds = load([path], 0.0, args.seed)[0]
        ds["name"] = f"round{r}"
        if len(ds["train"]) == 0:                       # every rollout fell at once: nothing to learn from
            log(f"{clock()} round {r}: no usable states collected")
            continue
        dit_before, tac_err = dit.error(ds, rng)
        new.append(ds)
        starts.add(ds)
        key, k = jax.random.split(key)
        loss = dit.fit(old, new, args.dit_steps, rng, k)
        weights = dit.weights()
        dit_after, _ = dit.error(ds, rng)
        dit.save(run / "dit", wm_run)
        log(f"{clock()} round {r}: DiT one-step RMS on the new data: {dit_before:.2f} mm before refit, "
            f"{dit_after:.2f} after (tac alone {tac_err:.2f}); {len(ds['train']) + len(ds['val'])} new states, "
            f"flow loss {loss:.4f}")

        # Measurement only (not counted).
        er, eL, etr = agent.mujoco_eval(ts)
        log(f"{clock()} round {r}: [eval, not counted] MuJoCo return {er:.2f} length {eL:.0f} tracking {etr:.3f}")
        history.append(dict(round=r, minutes=(time.time() - t0) / 60, real_steps=c["real_steps"],
                            real_total=real_total, pretrain=pretrain, collect=c, imagined=m,
                            dit_before=dit_before, dit_after=dit_after, tac=tac_err,
                            eval=dict(ret=er, length=eL, tracking=etr)))
        (run / "history.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                      "history": history}, indent=1, default=float))
    log(f"wrote {run}")


if __name__ == "__main__":
    main()
