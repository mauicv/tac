"""Actor-critic with value gradients through the world model (Dreamer-style), in JAX.

A port of world-model-rl's ValueGradTrainer (PyTorch) to the tac + DiT world model:

- imagination: from start states drawn from the DiT's cached training states (policy
  datasets), with a random command and gait clock, the actor rolls out --horizon control
  steps in the world model (imagine.ImaginedEnv: tac step + DiT correction, differentiable);
- λ-returns on the imagined rewards with a target critic bootstrap:
      R_t = r_t + γ [(1 − λ) V⁻(s_{t+1}) + λ R_{t+1}],   R_H = V⁻(s_H)    (0 after a fall)
- actor: maximises the mean λ-return over the rollout, the gradient flowing back through
  the rewards, the critic's input and the world model's dynamics into the actions
  (pathwise / analytic gradients), plus an entropy bonus --entropy and a penalty
  --action-reg · mean(u²) on the pre-tanh action u (keeps the actions in the range the
  world model was trained on: the datasets' mean |a| is ~0.2; outside it the actor learns
  to exploit the model's errors);
- critic: regresses V(s_t) to the detached λ-returns; the target critic is Polyak-averaged
  (--tau). The critic sees the privileged state (imagine.ImaginedEnv.priv).

The actor is a tanh-Gaussian (reparameterised) on the 33-dim MuJoCo policy obs with a
state-independent learned std; evaluated deterministically (tanh(mean)), the same actor
as train_td3.py's, so scripts/rl_rollout.py runs it. Each control step of the rollout is
rematerialised (jax.checkpoint): the backward pass recomputes the tac solver's 10 × 20
sweeps instead of storing them.

Every --eval-every iterations: the train_td3.py evaluation in MuJoCo (no domain
randomisation; return, episode length, tracking_lin_vel), plus imagined statistics.
Outputs in --out-dir/{tag}/: actor.npz, log.txt, history.json. The pieces (ValueGrad,
StartSampler, add_args) are reused by dreamer_loop.py.

Usage:
  .venv/bin/python gnoci_v2/training/rl/train_value_grad.py --tag vg --iters 2000
"""

import argparse
import json
import pathlib
import sys
import time

GNOCI = pathlib.Path(__file__).resolve().parents[2]
for p in (GNOCI, GNOCI / "training" / "dit", pathlib.Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

from imagine import OBS_SIZE, WEIGHTS, ImaginedEnv, sample_commands  # noqa: E402
from td3 import RunningStats, mlp_apply, mlp_init  # noqa: E402
from train_dit import DATASETS, RUNS as DIT_RUNS, load  # noqa: E402
from train_td3 import make_evaluator, wrapped_env  # noqa: E402
from world_model import WorldModel  # noqa: E402

RUNS = GNOCI / "training" / "rl" / "runs"
LOG_STD_MIN, LOG_STD_MAX = -5.0, 1.0


def add_args(parser):
    """The actor-critic's options (shared with dreamer_loop.py)."""
    parser.add_argument("--world-model", default="polstruct_w256_d6", help="A training/dit/runs/ folder.")
    parser.add_argument("--samples", type=int, default=1, help="DiT samples averaged per step.")
    parser.add_argument("--sample-steps", type=int, default=2, help="DiT Euler steps.")
    parser.add_argument("--batch", type=int, default=64, help="Imagined rollouts per iteration.")
    parser.add_argument("--horizon", type=int, default=16, help="Control steps per rollout.")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--actor-lr", type=float, default=1e-4)
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--tau", type=float, default=0.01, help="Target critic Polyak rate per iteration.")
    parser.add_argument("--entropy", type=float, default=1e-3, help="Entropy bonus weight (eta).")
    parser.add_argument("--action-reg", type=float, default=0.01, help="Penalty on the pre-tanh action².")
    parser.add_argument("--init-std", type=float, default=0.1)
    parser.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--eval-envs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)


def lambda_returns(r, v_next, alive_next, gamma, lam):
    """r, v_next, alive_next (H, B): reward of step t, V⁻(s_{t+1}), s_{t+1} not fallen."""
    def back(R, x):
        r_t, v_t, a_t = x
        R = r_t + gamma * a_t * ((1 - lam) * v_t + lam * R)
        return R, R
    _, R = jax.lax.scan(back, v_next[-1] * alive_next[-1], (r, v_next, alive_next), reverse=True)
    return R


class StartSampler:
    """Start states (x_{t-k}, x_{t-1}, x_t, a_{t-1}) from datasets loaded by train_dit.load."""

    def __init__(self, sets):
        self.sets = []
        self.starts = np.zeros((0, 3), np.int64)
        for s in sets:
            self.add(s)

    def add(self, s):
        i = len(self.sets)
        self.sets.append(s)
        self.starts = np.concatenate([self.starts, np.c_[np.full(len(s["train"]), i), s["train"]]])

    def sample(self, rng, n, sets=None, t=None):
        """n starts, from all sets or only from the set indices `sets`; only at step t if given."""
        pool = self.starts if sets is None else self.starts[np.isin(self.starts[:, 0], sets)]
        if t is not None:
            pool = pool[pool[:, 2] == t]
        pick = pool[rng.integers(len(pool), size=n)]
        out = {k: [] for k in ("x_back", "k", "x_last", "x", "a_prev")}
        for d, e, t in pick:
            s = self.sets[d]
            k = min(t, 10)                              # the window for the smoothed velocities
            out["x_back"].append(s["x"][e, t - k]); out["k"].append(float(k))
            out["x_last"].append(s["x"][e, t - 1]); out["x"].append(s["x"][e, t])
            out["a_prev"].append(s["action"][e, t - 1])
        return {k: jp.asarray(np.stack(v)) for k, v in out.items()}


class ValueGrad:
    """The actor-critic. `train_step(ts, dit_weights, start, key) -> (ts, metrics)`."""

    def __init__(self, ienv: ImaginedEnv, args):
        self.ienv, self.args = ienv, args
        self.A = A = ienv.env.action_size
        self.actor_tx = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adam(args.actor_lr))
        self.critic_tx = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adam(args.critic_lr))
        self.train_step = jax.jit(self._train_step)
        evaluate = make_evaluator(wrapped_env(1000), args.eval_envs, 1000)
        self.evaluate = jax.jit(lambda mlp, stats, key: evaluate(
            lambda o: jp.tanh(mlp_apply(mlp, stats.normalize(o), True)), key))

    def init(self, key):
        args, A = self.args, self.A
        ka, kc = jax.random.split(key)
        actor = {"mlp": mlp_init(ka, (OBS_SIZE, *args.hidden, A), last_scale=0.01),
                 "log_std": jp.full(A, np.log(args.init_std))}
        critic = mlp_init(kc, (self.ienv.priv_size, *args.hidden, 1))
        return dict(actor=actor, critic=critic, critic_target=critic, actor_opt=self.actor_tx.init(actor),
                    critic_opt=self.critic_tx.init(critic), obs_stats=RunningStats.create(OBS_SIZE),
                    priv_stats=RunningStats.create(self.ienv.priv_size))

    @staticmethod
    def value(params, stats, priv):
        return mlp_apply(params, stats.normalize(priv), True)[:, 0]

    def policy(self, ts):
        """The deterministic actor: obs (B, 33) -> actions (B, 6)."""
        mlp, stats = ts["actor"]["mlp"], ts["obs_stats"]
        return lambda o: jp.tanh(mlp_apply(mlp, stats.normalize(o), True))

    def rollout(self, actor, ts, weights, c, key):
        """Imagine H steps; the λ-return objective and what the critic needs."""
        args, ienv, A = self.args, self.ienv, self.A
        obs_stats, priv_stats = ts["obs_stats"], ts["priv_stats"]
        std = jp.exp(jp.clip(actor["log_std"], LOG_STD_MIN, LOG_STD_MAX))

        @jax.checkpoint
        def step(c, k):
            k_obs, k_act, k_wm = jax.random.split(k, 3)
            obs = ienv.obs(c, k_obs)
            mean = mlp_apply(actor["mlp"], obs_stats.normalize(obs), True)
            u = mean + std * jax.random.normal(k_act, (obs.shape[0], A))
            a = jp.tanh(u)
            ent = jp.sum(jp.log(std) - jp.log(1 - a ** 2 + 1e-6), -1)          # −log π up to a constant
            priv = ienv.priv(c)
            nxt, r, terms = ienv.step(c, a, k_wm, weights)
            out = dict(r=r, alive=c["alive"], priv=priv, obs=obs, ent=ent, a=a, pre2=jp.mean(mean ** 2, -1),
                       terms={k: (v * c["alive"]).mean() for k, v in terms.items()})
            return nxt, out

        c_end, tr = jax.lax.scan(step, c, jax.random.split(key, args.horizon))
        priv_all = jp.concatenate([tr["priv"], ienv.priv(c_end)[None]])               # (H+1, B, P)
        alive_all = jp.concatenate([tr["alive"], c_end["alive"][None]])               # (H+1, B)
        v_target = jax.vmap(lambda p: self.value(ts["critic_target"], priv_stats, p))(priv_all)
        R = lambda_returns(tr["r"], v_target[1:], alive_all[1:], args.gamma, args.lam)   # (H, B)
        w = tr["alive"]
        mean_w = lambda x: (x * w).sum() / jp.maximum(w.sum(), 1.0)
        objective, entropy, pre2 = mean_w(R), mean_w(tr["ent"]), mean_w(tr["pre2"])
        loss = -objective - args.entropy * entropy + args.action_reg * pre2
        aux = dict(R=jax.lax.stop_gradient(R), priv=jax.lax.stop_gradient(tr["priv"]), w=w,
                   obs=jax.lax.stop_gradient(tr["obs"]), objective=objective, entropy=entropy,
                   reward=(tr["r"]).sum(0).mean(), alive_end=c_end["alive"].mean(),
                   abs_action=jp.abs(tr["a"]).mean(), terms=jax.tree.map(jp.mean, tr["terms"]))
        return loss, aux

    def _train_step(self, ts, weights, start, key):
        args, ienv = self.args, self.ienv
        k_cmd, k_ph, k_f, k_roll = jax.random.split(key, 4)
        B = start["x"].shape[0]
        c = ienv.init(start["x_back"], start["k"], start["x_last"], start["x"], start["a_prev"],
                      sample_commands(k_cmd, B),
                      jax.random.uniform(k_ph, (B,), minval=-jp.pi, maxval=jp.pi),
                      jax.random.uniform(k_f, (B,), minval=1.65, maxval=1.85))
        (loss, aux), g = jax.value_and_grad(self.rollout, has_aux=True)(ts["actor"], ts, weights, c, k_roll)
        g_norm = optax.global_norm(g)
        g = jax.tree.map(lambda x: jp.where(jp.isfinite(g_norm), x, 0.0), g)        # skip a non-finite step
        upd, actor_opt = self.actor_tx.update(g, ts["actor_opt"], ts["actor"])
        actor = optax.apply_updates(ts["actor"], upd)

        P = aux["priv"].reshape(-1, aux["priv"].shape[-1])
        R, w = aux["R"].reshape(-1), aux["w"].reshape(-1)

        def critic_loss(critic):
            return 0.5 * (((self.value(critic, ts["priv_stats"], P) - R) ** 2) * w).sum() / jp.maximum(w.sum(), 1.0)

        c_loss, cg = jax.value_and_grad(critic_loss)(ts["critic"])
        upd, critic_opt = self.critic_tx.update(cg, ts["critic_opt"], ts["critic"])
        critic = optax.apply_updates(ts["critic"], upd)
        target = jax.tree.map(lambda t, s: (1 - args.tau) * t + args.tau * s, ts["critic_target"], critic)
        ts = dict(actor=actor, critic=critic, critic_target=target, actor_opt=actor_opt, critic_opt=critic_opt,
                  obs_stats=ts["obs_stats"].update(aux["obs"].reshape(-1, OBS_SIZE)),
                  priv_stats=ts["priv_stats"].update(P))
        m = dict(objective=aux["objective"], critic_loss=c_loss, grad_norm=g_norm, entropy=aux["entropy"],
                 reward=aux["reward"], alive_end=aux["alive_end"], abs_action=aux["abs_action"],
                 std=jp.exp(actor["log_std"]).mean(), **{f"r_{k}": v for k, v in aux["terms"].items()})
        return ts, m

    def mujoco_eval(self, ts):
        """train_td3's MuJoCo evaluation: mean return, episode length, tracking_lin_vel."""
        r, L, tr = self.evaluate(ts["actor"]["mlp"], ts["obs_stats"], jax.random.PRNGKey(10_000))
        return float(r), float(L), float(tr)

    @staticmethod
    def save_actor(ts, path):
        mlp = ts["actor"]["mlp"]
        np.savez(path, **{f"{k}{i}": np.asarray(v) for i, p in enumerate(mlp) for k, v in p.items()},
                 obs_mean=np.asarray(ts["obs_stats"].mean), obs_var=np.asarray(ts["obs_stats"].var),
                 layer_norm=True)


def summarise(ms):
    """Mean of a list of metric dicts, and the weighted reward terms as a string."""
    m = {k: float(np.mean([float(x[k]) for x in ms])) for k in ms[0]}
    terms = "  ".join(f"{k[2:]} {m[k] * WEIGHTS[k[2:]]:+.3f}" for k in m if k.startswith("r_"))
    return m, terms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(parser)
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--tag", default="vg")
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
    sets = load(DATASETS, 0.1, args.seed)
    starts = StartSampler(sets)
    x_home = jp.asarray(np.concatenate([s["x"][:, 0] for s in sets]).mean(0))
    log(f"{len(starts.starts)} start states from {[s['name'] for s in sets]}")

    wm = WorldModel(DIT_RUNS / args.world_model, samples=args.samples, sample_steps=args.sample_steps)
    agent = ValueGrad(ImaginedEnv(wm, x_home), args)
    key = jax.random.PRNGKey(args.seed)
    key, k = jax.random.split(key)
    ts = agent.init(k)

    rng = np.random.default_rng(args.seed)
    history, t0, ms = [], time.time(), []
    for it in range(1, args.iters + 1):
        key, k = jax.random.split(key)
        ts, m = agent.train_step(ts, wm._weights, starts.sample(rng, args.batch), k)
        ms.append(m)
        if it == 1:
            log(f"first iteration (compile) {time.time() - t0:.0f} s")
        if it % args.eval_every == 0 or it == args.iters:
            m, terms = summarise(ms)
            ms = []
            r, L, tr = agent.mujoco_eval(ts)
            row = {"iter": it, "seconds": time.time() - t0, "mujoco_return": r, "mujoco_length": L,
                   "mujoco_tracking": tr, **m}
            history.append(row)
            log(f"iter {it:5d} {row['seconds']:6.0f} s | MuJoCo return {r:6.2f} length {L:5.0f} tracking {tr:.3f} | "
                f"imagined return {m['reward']:.3f} alive@H {m['alive_end']:.2f} objective {m['objective']:.3f} | "
                f"critic {m['critic_loss']:.2e} |g| {m['grad_norm']:.2e} std {m['std']:.3f} |a| {m['abs_action']:.2f}")
            log(f"           weighted terms: {terms}")
            agent.save_actor(ts, run / "actor.npz")
            (run / "history.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                          "history": history}, indent=1))
    log(f"wrote {run}")


if __name__ == "__main__":
    main()
