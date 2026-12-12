"""Train the TD3 / REDQ-style agent (td3.py) on the gnoci-v2 MuJoCo joystick env.

The env is generate_rollouts.make_env (no domain randomisation: pushes off, no IMU error,
fixed latency; sensor noise on) with Brax's training wrappers: episodes of
--episode-length steps, auto-reset to a fresh random start and command (full reset). The
actor sees the 33-dim policy obs `state`, the critics the 79-dim `privileged_state`.

Loop: --num-envs envs step in parallel; each batched step's transitions go into a replay
buffer on the GPU (a ring of rows, one per batched step, one column per env), followed by
--updates-per-step critic updates (batch --batch). So the
update-to-data ratio is updates-per-step / num-envs updates per transition. The first
--warmup transitions use uniform random actions and no updates. Exploration: Gaussian
noise on the actions, std --explore-noise; or, with --explore-noise-max, a std per env
drawn uniformly from [--explore-noise, --explore-noise-max] and redrawn at each episode's
reset (as FastTD3), so some envs explore near the policy and some far from it.

TD targets are --n-step returns (n_step_batch): the rewards of the next n steps of the same
env, then a bootstrap γⁿ Q(sₙ, π(sₙ)). An episode end inside the window cuts it short: no
bootstrap after a fall (terminal); after a time-limit truncation at step k, bootstrap from
s_k with γᵏ (the truncated step's next state is already the reset one; k = 0: weight 0).

Evaluation every --eval-every transitions: --eval-envs episodes, deterministic actor:
mean return, episode length (1000 = no fall) and the tracking_lin_vel term (1 = perfect
velocity tracking). The same evaluation of `spent-holy-fail` (PPO, trained with domain
randomisation) is printed first as a reference.

Outputs in --out-dir/{tag}/: actor.npz (weights + obs normaliser), log.txt, history.json.

Usage:
  .venv/bin/python gnoci_v2/training/rl/train_td3.py --tag redq_n10 --total 5000000
"""

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))   # gnoci_v2/
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402
from mujoco_playground import wrapper  # noqa: E402

from generate_rollouts import make_env  # noqa: E402
from paths import ROOT  # noqa: E402
from td3 import TD3, TD3Config  # noqa: E402

RUNS = ROOT / "training" / "rl" / "runs"


def wrapped_env(episode_length):
    return wrapper.wrap_for_brax_training(make_env(), episode_length=episode_length, full_reset=True)


def make_buffer(rows, num_envs, obs_size, priv_size, action_size):
    """A ring of `rows` batched steps × num_envs. size = rows filled, ptr = next row to write."""
    z = lambda *s: jp.zeros((rows, num_envs, *s))
    return {"data": {"obs": z(obs_size), "priv": z(priv_size), "action": z(action_size), "reward": z(),
                     "next_obs": z(obs_size), "next_priv": z(priv_size), "terminal": z(), "truncation": z()},
            "ptr": jp.zeros((), jp.int32), "size": jp.zeros((), jp.int32)}


def buffer_insert(buf, row):
    cap = buf["data"]["reward"].shape[0]
    data = {k: v.at[buf["ptr"]].set(row[k]) for k, v in buf["data"].items()}
    return {"data": data, "ptr": (buf["ptr"] + 1) % cap, "size": jp.minimum(buf["size"] + 1, cap)}


def n_step_batch(buf, key, batch, n, gamma):
    """`batch` n-step samples: a start row t (with n filled rows from t on) and an env e."""
    d = buf["data"]
    cap, num_envs = d["reward"].shape[:2]
    k_t, k_e = jax.random.split(key)
    start = jax.random.randint(k_t, (batch,), 0, jp.maximum(buf["size"] - n + 1, 1))
    t = (buf["ptr"] - buf["size"] + start) % cap                      # (batch,)
    e = jax.random.randint(k_e, (batch,), 0, num_envs)
    rows = (t[None] + jp.arange(n)[:, None]) % cap                   # (n, batch)
    w = {k: d[k][rows, e[None]] for k in ("reward", "terminal", "truncation")}   # (n, batch)
    ended = jp.maximum(w["terminal"], w["truncation"])
    # alive[j]: the episode has not ended before step j of the window.
    alive = jp.cumprod(jp.concatenate([jp.ones((1, batch)), 1.0 - ended[:-1]]), 0)
    disc = gamma ** jp.arange(n)[:, None]
    ret = (disc * alive * (1.0 - w["truncation"]) * w["reward"]).sum(0)   # a truncated step's reward is dropped
    first = jp.argmax(ended, 0)                                       # first end in the window (0 if none)
    any_end = ended.max(0) > 0
    trunc_end = any_end & (w["truncation"][first, jp.arange(batch)] > 0)
    term_end = any_end & ~trunc_end
    # Bootstrap: the window's last next state, or s_first after a truncation.
    boot_row = jp.where(trunc_end, rows[first, jp.arange(batch)], rows[-1])
    nxt = lambda k_now, k_next: jp.where(trunc_end[:, None], d[k_now][boot_row, e], d[k_next][boot_row, e])
    steps = jp.where(trunc_end, first, n)
    return {"obs": d["obs"][t, e], "priv": d["priv"][t, e], "action": d["action"][t, e], "reward": ret,
            "next_obs": nxt("obs", "next_obs"), "next_priv": nxt("priv", "next_priv"),
            "discount": jp.where(term_end, 0.0, gamma ** steps),
            "weight": jp.where(trunc_end & (first == 0), 0.0, 1.0)}


def make_evaluator(env, num_envs, steps):
    """policy (obs (B, 33) -> actions) -> mean return, episode length and tracking_lin_vel."""
    def evaluate(policy, key):
        state = env.reset(jax.random.split(key, num_envs))

        def body(carry, _):
            state, ret, length, track, alive = carry
            state = env.step(state, policy(state.obs["state"]))
            ret = ret + alive * state.reward
            track = track + alive * state.metrics["reward/tracking_lin_vel"]
            length = length + alive
            alive = alive * (1.0 - state.done)
            return (state, ret, length, track, alive), None

        z = jp.zeros(num_envs)
        (_, ret, length, track, _), _ = jax.lax.scan(body, (state, z, z, z, z + 1.0), None, steps)
        return ret.mean(), length.mean(), (track / jp.maximum(length, 1)).mean()
    return evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--total", type=float, default=5e6, help="Environment transitions to train for.")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--updates-per-step", type=int, default=32, help="Critic updates per batched env step.")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--buffer", type=float, default=1e6)
    parser.add_argument("--warmup", type=float, default=1e4, help="Random-action transitions before learning.")
    parser.add_argument("--explore-noise", type=float, default=0.2, help="Noise std (the minimum with --explore-noise-max).")
    parser.add_argument("--explore-noise-max", type=float, default=None,
                        help="Per-env noise std drawn from [--explore-noise, this], redrawn at resets.")
    parser.add_argument("--num-critics", type=int, default=10)
    parser.add_argument("--target-critics", type=int, default=2)
    parser.add_argument("--actor-critics", type=int, default=2, help="0 = all critics.")
    parser.add_argument("--hidden", type=int, nargs="+", default=[512, 512])
    parser.add_argument("--no-layer-norm", action="store_true")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--n-step", type=int, default=3, help="TD target over this many rewards (1 = TD3's).")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--policy-delay", type=int, default=2)
    parser.add_argument("--action-reg", type=float, default=1e-3, help="Penalty on the actor's pre-tanh output².")
    parser.add_argument("--episode-length", type=int, default=1000)
    parser.add_argument("--eval-every", type=float, default=2.5e5)
    parser.add_argument("--eval-envs", type=int, default=128)
    parser.add_argument("--chunk", type=int, default=50, help="Batched env steps per jitted call.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="td3")
    parser.add_argument("--out-dir", type=pathlib.Path, default=RUNS)
    args = parser.parse_args()
    run = args.out_dir / args.tag
    run.mkdir(parents=True, exist_ok=True)
    log_file = open(run / "log.txt", "w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    env = wrapped_env(args.episode_length)
    eval_env = wrapped_env(args.episode_length)
    obs_size, priv_size = env.observation_size["state"][0], env.observation_size["privileged_state"][0]
    A = env.action_size
    cfg = TD3Config(num_critics=args.num_critics, target_critics=args.target_critics,
                    actor_critics=args.actor_critics, hidden=tuple(args.hidden),
                    layer_norm=not args.no_layer_norm, actor_lr=args.lr, critic_lr=args.lr,
                    gamma=args.gamma, policy_delay=args.policy_delay, action_reg=args.action_reg)
    agent = TD3(obs_size, priv_size, A, cfg)
    B, G = args.num_envs, args.updates_per_step
    log(f"{args.tag}: {cfg}")
    log(f"obs {obs_size}, privileged {priv_size}, actions {A}; {B} envs, {G} updates per step "
        f"(update-to-data {G / B:.3g} per transition), batch {args.batch}, {args.n_step}-step returns")

    evaluate = make_evaluator(eval_env, args.eval_envs, args.episode_length)
    eval_agent = jax.jit(lambda actor, stats, key: evaluate(lambda o: agent.policy(actor, stats, o), key))

    # Reference: spent-holy-fail (PPO) under the same evaluation.
    from policy import DEFAULT_CHECKPOINT, load_policy
    ref, _, _ = load_policy(DEFAULT_CHECKPOINT)
    r, L, tr = jax.jit(lambda key: evaluate(jax.vmap(ref), key))(jax.random.PRNGKey(10_000))
    log(f"reference {DEFAULT_CHECKPOINT.name}: return {float(r):.2f}, length {float(L):.0f}, tracking_lin_vel {float(tr):.3f}")

    key = jax.random.PRNGKey(args.seed)
    key, k_init, k_env = jax.random.split(key, 3)
    ts = agent.init(k_init)
    env_state = env.reset(jax.random.split(k_env, B))
    buf = make_buffer(int(args.buffer) // B, B, obs_size, priv_size, A)
    warmup = int(args.warmup)

    lo = args.explore_noise
    hi = lo if args.explore_noise_max is None else args.explore_noise_max
    draw_sigma = lambda k: jax.random.uniform(k, (B,), minval=lo, maxval=hi)

    def env_step(carry, _):
        ts, env_state, buf, key, sigma = carry
        key, k_act, k_rand, k_upd, k_sig = jax.random.split(key, 5)
        obs, priv = env_state.obs["state"], env_state.obs["privileged_state"]
        random = jax.random.uniform(k_rand, (B, A), minval=-1.0, maxval=1.0)
        noisy = jp.clip(agent.act(ts, obs) + sigma[:, None] * jax.random.normal(k_act, (B, A)), -1.0, 1.0)
        a = jp.where(buf["size"] * B < warmup, random, noisy)
        nxt = env.step(env_state, a)
        sigma = jp.where(nxt.done > 0, draw_sigma(k_sig), sigma)     # a new std for each new episode
        trunc = nxt.info["truncation"]
        buf = buffer_insert(buf, {"obs": obs, "priv": priv, "action": a, "reward": nxt.reward,
                                  "next_obs": nxt.obs["state"], "next_priv": nxt.obs["privileged_state"],
                                  "terminal": nxt.done * (1.0 - trunc), "truncation": trunc})
        ts = agent.update_stats(ts, obs, priv)

        def learn(ts):
            def one(ts, k):
                k1, k2 = jax.random.split(k)
                return agent.update(ts, n_step_batch(buf, k1, args.batch, args.n_step, args.gamma), k2)
            ts, m = jax.lax.scan(one, ts, jax.random.split(k_upd, G))
            return ts, jax.tree.map(jp.mean, m)

        zeros = {"critic_loss": jp.zeros(()), "actor_loss": jp.zeros(()), "q": jp.zeros(()), "pre2": jp.zeros(())}
        ts, m = jax.lax.cond(buf["size"] * B >= warmup, learn, lambda ts: (ts, zeros), ts)
        return (ts, nxt, buf, key, sigma), {**m, "reward": nxt.reward.mean(),
                                     "abs_action": jp.abs(agent.act(ts, obs)).mean()}

    @jax.jit
    def train_chunk(carry):
        carry, m = jax.lax.scan(env_step, carry, None, args.chunk)
        return carry, jax.tree.map(jp.mean, m)

    per_chunk = B * args.chunk
    total, next_eval = int(args.total), int(args.eval_every)
    key, k_sig = jax.random.split(key)
    carry, done, history, t0 = (ts, env_state, buf, key, draw_sigma(k_sig)), 0, [], time.time()
    while done < total:
        carry, m = train_chunk(carry)
        done += per_chunk
        if done >= next_eval or done >= total:
            next_eval += int(args.eval_every)
            ts = carry[0]
            r, L, tr = eval_agent(ts.actor, ts.obs_stats, jax.random.PRNGKey(10_000))
            m = {k: float(v) for k, v in m.items()}
            row = {"transitions": done, "seconds": time.time() - t0, "return": float(r), "length": float(L),
                   "tracking_lin_vel": float(tr), **m}
            history.append(row)
            log(f"{done:9d} transitions  {row['seconds']:6.0f} s | eval return {r:7.2f}  length {L:6.0f}  "
                f"tracking {tr:.3f} | train reward {m['reward']:.4f}  Q {m['q']:.2f}  "
                f"critic loss {m['critic_loss']:.4f} | mean |a| {m['abs_action']:.2f}  pre-tanh u² {m['pre2']:.2f}")
            actor = {f"{k}{i}": np.asarray(v) for i, p in enumerate(ts.actor) for k, v in p.items()}
            np.savez(run / "actor.npz", **actor, obs_mean=np.asarray(ts.obs_stats.mean),
                     obs_var=np.asarray(ts.obs_stats.var), layer_norm=cfg.layer_norm)
            (run / "history.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                          "history": history}, indent=1))
    log(f"wrote {run}")


if __name__ == "__main__":
    main()
