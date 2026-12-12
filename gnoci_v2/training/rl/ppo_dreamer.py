"""PPO in the world model, with the world model refitted on real data between segments.

Each round:
  1. imagine   Brax PPO for --segment-steps imagined steps in the tac + DiT world model
               (wm_env.WorldModelEnv: the joystick env's rewards, short episodes from
               tracked dataset states), continuing from the previous round's networks
               (restore_params: normaliser, policy and value; the Adam state restarts);
  2. collect   --collect-rollouts MuJoCo rollouts of up to --collect-steps control steps
               (the "robot": generate_rollouts.make_env, no domain randomisation, sensor
               noise on) from home at rest, with the PPO policy's own sampling noise;
  3. track     the readings -> tac particle states (cache_particles.cache_dataset);
  4. refit     --dit-steps fine-tuning steps of the DiT on old + new data (half of each
               batch new), as dreamer_loop. The next segment's start states are drawn
               half from the collected rounds.

PPO runs in segments because Brax compiles the env (and so the DiT's weights) into its
training step: a callback can't swap the world model mid-run. ADAPTIVE_KL (default)
damps the step size if a segment boundary (new model, fresh Adam) upsets the policy.

**Counting robot data.** As dreamer_loop: `real steps` are the MuJoCo control steps the
collection ran (to each rollout's fall, or --collect-steps), next to the DiT's pretraining
transitions (`pretrain`). The MuJoCo evaluation per round (128 episodes of 1000 steps,
deterministic policy) is a measurement only and is not counted.

Outputs in --out-dir/{tag}/: log.txt, metrics.jsonl (every PPO progress report),
history.json, params_round{r}.pkl and params.pkl (Brax PPO (normaliser, policy, value)
+ network config), round{r}.npz (+ .particles.npz), dit/ (the latest DiT).

Data: --world-model (a train_dit run folder: config.json, model.msgpack) and --datasets
(the DiT's training .npz files, each with its .particles.npz cache beside it). Defaults
are this checkout's; on Colab pass the uploaded copies.

Usage:
  python -m gnoci_tac.training.rl.ppo_dreamer --world-model DIT_RUN --datasets A.npz B.npz \\
      --out-dir OUT --tag ppo_dreamer                      # installed (pip, gnoci_v2/pyproject.toml)
  .venv/bin/python gnoci_v2/training/rl/ppo_dreamer.py --smoke    # local check, tiny settings
"""

import argparse
import functools
import json
import pathlib
import pickle
import sys
import time

GNOCI = pathlib.Path(__file__).resolve().parents[2]
for p in (GNOCI, GNOCI / "training" / "dit", pathlib.Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402
from brax.training.acme import running_statistics  # noqa: E402
from brax.training.agents.ppo import networks as ppo_networks  # noqa: E402
from brax.training.agents.ppo import train as ppo  # noqa: E402

from cache_particles import cache_dataset, make_tracker  # noqa: E402
from dreamer_loop import DiTTrainer, save_collection  # noqa: E402
from generate_rollouts import OBS_SLICE, make_env, reset_home  # noqa: E402
from imagine import ImaginedEnv  # noqa: E402
from train_dit import DATASETS, RUNS as DIT_RUNS, load  # noqa: E402
from train_td3 import make_evaluator, wrapped_env  # noqa: E402
from train_value_grad import StartSampler  # noqa: E402
from wm_env import WorldModelEnv, wrap_for_ppo  # noqa: E402
from world_model import WorldModel  # noqa: E402

HIDDEN = (512, 256, 128)          # spent-holy-fail's (Playground's BerkeleyHumanoid config)


def network_factory(obs_size, action_size, preprocess_observations_fn):
    return ppo_networks.make_ppo_networks(
        obs_size, action_size, preprocess_observations_fn=preprocess_observations_fn,
        policy_hidden_layer_sizes=HIDDEN, value_hidden_layer_sizes=HIDDEN,
        policy_obs_key="state", value_obs_key="privileged_state")


def make_bank(starts, ienv, rng, n, old_ids, new_ids, new_fraction, home_fraction):
    """n start states for a segment: (x, x_last, a_prev), the smoothed velocities' start
    values (v, w) over the up to 10 steps before, and `home`. new_fraction of them from the
    collected rounds; home_fraction of each part from a rollout's first step (t = 1, at
    home: the clock starts at phase 0 there, as the env's reset)."""
    def draw(m, ids):
        n_home = int(round(home_fraction * m))
        parts = [starts.sample(rng, m - n_home, sets=ids)] if m > n_home else []
        if n_home:
            parts.append(starts.sample(rng, n_home, sets=ids, t=1))
        return parts, [False] * (m - n_home) + [True] * n_home
    n_new = int(round(new_fraction * n)) if new_ids else 0
    parts, home = draw(n - n_new, old_ids)
    if n_new:
        p2, h2 = draw(n_new, new_ids)
        parts, home = parts + p2, home + h2
    s = {k: jp.concatenate([p[k] for p in parts]) for k in parts[0]}
    v, w = jax.jit(ienv.rates)(s["x_back"], s["x"], s["k"] * ienv.dt)
    return dict(x=s["x"], x_last=s["x_last"], a_prev=s["a_prev"], v=v, w=w, home=jp.asarray(home))


def make_collector(env, make_policy, E, T, priv_size):
    """collect(params, key) -> the dreamer_loop record (obs, fallen, reward, tracking, xy,
    action, xy0): E rollouts from home of T steps with the stochastic PPO policy. Not
    reset at a fall: save_collection cuts each rollout there."""
    obs_slice = jp.asarray(OBS_SLICE)

    @jax.jit
    def collect(params, key):
        policy = make_policy(params, deterministic=False)
        k_reset, k_act = jax.random.split(key)
        state = jax.vmap(lambda r: reset_home(env, r))(jax.random.split(k_reset, E))

        def step(state, k):
            obs = {"state": state.obs["state"], "privileged_state": jp.zeros((E, priv_size))}
            a, _ = policy(obs, k)
            state = jax.vmap(env.step)(state, a)
            rec = dict(obs=state.obs["state"][:, obs_slice], fallen=state.done > 0, reward=state.reward,
                       tracking=state.metrics["reward/tracking_lin_vel"], xy=state.data.qpos[:, :2], action=a)
            return state, rec

        _, rec = jax.lax.scan(step, state, jax.random.split(k_act, T))
        rec = jax.tree.map(lambda a: jp.swapaxes(a, 0, 1), rec)
        rec["obs"] = jp.concatenate([state.obs["state"][:, None, obs_slice], rec["obs"]], 1)
        rec["fallen"] = jp.concatenate([jp.zeros((E, 1), bool), rec["fallen"]], 1)
        rec["xy0"] = state.data.qpos[:, :2]
        return rec
    return collect


def save_params(params, path, priv_size):
    with open(path, "wb") as f:
        pickle.dump(dict(params=jax.device_get(params), hidden=HIDDEN, obs_size=33, priv_size=priv_size,
                         policy_obs_key="state", value_obs_key="privileged_state"), f)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = parser.add_argument_group("data")
    g.add_argument("--world-model", type=pathlib.Path, default=DIT_RUNS / "polstruct_w256_d6",
                   help="The pretrained DiT run folder.")
    g.add_argument("--datasets", type=pathlib.Path, nargs="+", default=DATASETS,
                   help="Its training datasets (.npz, each with .particles.npz beside it).")
    g.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent / "runs")
    g.add_argument("--tag", default="ppo_dreamer")
    g = parser.add_argument_group("loop")
    g.add_argument("--rounds", type=int, default=10)
    g.add_argument("--segment-steps", type=float, default=15e6, help="Imagined PPO steps per round.")
    g.add_argument("--episode-length", type=int, default=200, help="Imagined episode length (control steps).")
    g.add_argument("--bank", type=int, default=16384, help="Start states per segment.")
    g.add_argument("--new-start-fraction", type=float, default=0.5)
    g.add_argument("--home-start-fraction", type=float, default=0.5,
                   help="Starts at a rollout's first step from home (clock phase 0); the rest mid-rollout.")
    g.add_argument("--collect-rollouts", type=int, default=32)
    g.add_argument("--collect-steps", type=int, default=250, help="Max control steps per rollout (5 s).")
    g.add_argument("--dit-steps", type=int, default=1000)
    g.add_argument("--dit-lr", type=float, default=1e-4)
    g.add_argument("--dit-batch", type=int, default=128)
    g.add_argument("--samples", type=int, default=1, help="DiT flow samples averaged per step.")
    g.add_argument("--sample-steps", type=int, default=2, help="Euler steps per DiT sample.")
    g.add_argument("--eval-envs", type=int, default=128, help="MuJoCo eval episodes (not counted).")
    g.add_argument("--eval-steps", type=int, default=1000)
    g = parser.add_argument_group("PPO (defaults: spent-holy-fail's)")
    g.add_argument("--num-envs", type=int, default=8192)
    g.add_argument("--unroll-length", type=int, default=20)
    g.add_argument("--batch-size", type=int, default=256)
    g.add_argument("--num-minibatches", type=int, default=32)
    g.add_argument("--updates-per-batch", type=int, default=4)
    g.add_argument("--learning-rate", type=float, default=3e-4)
    g.add_argument("--lr-schedule", default="ADAPTIVE_KL", choices=["ADAPTIVE_KL", "NONE"])
    g.add_argument("--desired-kl", type=float, default=0.01)
    g.add_argument("--entropy-cost", type=float, default=5e-3)
    g.add_argument("--discounting", type=float, default=0.97)
    g.add_argument("--clipping-epsilon", type=float, default=0.2)
    g.add_argument("--evals-per-segment", type=int, default=4, help="Brax's in-model evals (progress reports).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="Tiny settings: check the pipeline runs.")
    args = parser.parse_args()
    if args.smoke:
        for k, v in dict(rounds=2, segment_steps=2560, episode_length=20, bank=256, collect_rollouts=4,
                         collect_steps=40, dit_steps=5, eval_envs=4, eval_steps=50, num_envs=32,
                         unroll_length=5, batch_size=32, num_minibatches=4, updates_per_batch=1,
                         evals_per_segment=2, tag="ppo_smoke").items():
            setattr(args, k, v)

    run = args.out_dir / args.tag
    run.mkdir(parents=True, exist_ok=True)
    log_file, metrics_file = open(run / "log.txt", "w"), open(run / "metrics.jsonl", "w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"{args.tag}: {vars(args)}")
    log(f"devices: {jax.devices()}")
    t0 = time.time()
    clock = lambda: f"[{(time.time() - t0) / 60:6.1f} min]"

    # World model, data and start states.
    old = load(args.datasets, 0.1, args.seed)
    pretrain = 0
    for path in args.datasets:
        d = np.load(path)
        pretrain += int((np.minimum(d["length"], d["obs"].shape[1]) - 1).sum())
    log(f"pretrain: {pretrain} MuJoCo transitions in the DiT's datasets ({[s['name'] for s in old]})")
    starts = StartSampler(old)
    old_ids = list(range(len(old)))
    x_home = jp.asarray(np.concatenate([s["x"][:, 0] for s in old]).mean(0))
    wm = WorldModel(args.world_model, samples=args.samples, sample_steps=args.sample_steps)
    ienv = ImaginedEnv(wm, x_home)
    dit = DiTTrainer(args.world_model, wm.env, args.dit_lr, args.dit_batch, args.sample_steps)
    weights = dit.weights()
    track = make_tracker(wm.env)

    # The PPO networks' inference function (as ppo.train builds it), compiled once for the
    # MuJoCo collection and evaluation.
    obs_size = {"state": (33,), "privileged_state": (ienv.priv_size,)}
    make_policy = ppo_networks.make_inference_fn(
        network_factory(obs_size, ienv.n_act, running_statistics.normalize))
    mj_env = make_env()
    collect = make_collector(mj_env, make_policy, args.collect_rollouts, args.collect_steps, ienv.priv_size)
    evaluate = make_evaluator(wrapped_env(args.eval_steps), args.eval_envs, args.eval_steps)
    zeros_priv = jp.zeros((args.eval_envs, ienv.priv_size))
    mujoco_eval = jax.jit(lambda params, key: evaluate(
        lambda o: make_policy(params, deterministic=True)({"state": o, "privileged_state": zeros_priv}, key)[0], key))

    def progress(step, metrics, r):
        m = {k: float(v) for k, v in metrics.items() if np.ndim(v) == 0}
        metrics_file.write(json.dumps(dict(round=r, step=int(step), minutes=(time.time() - t0) / 60, **m)) + "\n")
        metrics_file.flush()
        pick = lambda k, f=".3f": format(m[k], f) if k in m else "-"
        log(f"{clock()} round {r} step {step:>11,}: model return {pick('eval/episode_reward')} "
            f"length {pick('eval/avg_episode_length', '.0f')} "
            f"tracking {pick('eval/episode_reward/tracking_lin_vel')} "
            f"feet_air {pick('eval/episode_reward/feet_air_time')} "
            f"feet_contact {pick('eval/episode_reward/feet_contact')} | "
            f"kl {pick('training/kl_mean', '.4f')} v_loss {pick('training/v_loss', '.4f')} "
            f"entropy {pick('training/entropy_loss', '.4f')} sps {pick('training/sps', '.0f')}")

    key = jax.random.PRNGKey(args.seed)
    rng = np.random.default_rng(args.seed)
    params, new, history, real_total = None, [], [], 0

    for r in range(1, args.rounds + 1):
        # 1. Imagine: a PPO segment in the current world model.
        new_ids = list(range(len(old), len(starts.sets)))
        bank = make_bank(starts, ienv, rng, args.bank, old_ids, new_ids, args.new_start_fraction,
                         args.home_start_fraction)
        env = WorldModelEnv(ienv, weights, bank)
        key, k = jax.random.split(key)
        _, params, _ = ppo.train(
            environment=env, wrap_env_fn=wrap_for_ppo, num_timesteps=int(args.segment_steps),
            episode_length=args.episode_length, num_envs=args.num_envs, num_eval_envs=128 if not args.smoke else 8,
            num_evals=args.evals_per_segment, unroll_length=args.unroll_length, batch_size=args.batch_size,
            num_minibatches=args.num_minibatches, num_updates_per_batch=args.updates_per_batch,
            learning_rate=args.learning_rate, learning_rate_schedule=args.lr_schedule, desired_kl=args.desired_kl,
            entropy_cost=args.entropy_cost, discounting=args.discounting, clipping_epsilon=args.clipping_epsilon,
            max_grad_norm=1.0, normalize_observations=True, reward_scaling=1.0, bootstrap_on_timeout=True,
            network_factory=network_factory, restore_params=params, restore_value_fn=True,
            seed=int(jax.random.randint(k, (), 0, 2 ** 30)),
            progress_fn=functools.partial(lambda s, m, r: progress(s, m, r), r=r))
        save_params(params, run / f"params_round{r}.pkl", ienv.priv_size)
        save_params(params, run / "params.pkl", ienv.priv_size)
        log(f"{clock()} round {r}: PPO segment done")

        # 2. Collect (counted).
        key, k = jax.random.split(key)
        path = run / f"round{r}.npz"
        c = save_collection(collect(params, k), path)
        real_total += c["real_steps"]
        log(f"{clock()} round {r}: collected {c['real_steps']} real steps ({args.collect_rollouts} rollouts, "
            f"mean {c['mean_steps']:.0f} steps, {c['fell']:.0%} fell) | return {c['return_']:.2f} "
            f"tracking {c['tracking']:.3f} speed {c['speed']:.3f} m/s | real total {real_total} "
            f"(+ {pretrain} pretrain = {real_total + pretrain})")

        # 3. Track, 4. refit.
        dit_before = dit_after = tac_err = float("nan")
        cache_dataset(wm.env, track, path, args.collect_rollouts)
        ds = load([path], 0.0, args.seed)[0]
        ds["name"] = f"round{r}"
        if len(ds["train"]) == 0:
            log(f"{clock()} round {r}: no usable states collected; world model unchanged")
        else:
            dit_before, tac_err = dit.error(ds, rng)
            new.append(ds)
            starts.add(ds)
            key, k = jax.random.split(key)
            loss = dit.fit(old, new, args.dit_steps, rng, k)
            weights = dit.weights()
            dit_after, _ = dit.error(ds, rng)
            dit.save(run / "dit", args.world_model)
            log(f"{clock()} round {r}: DiT one-step RMS on the new data: {dit_before:.2f} mm before refit, "
                f"{dit_after:.2f} after (tac alone {tac_err:.2f}); {len(ds['train']) + len(ds['val'])} new states, "
                f"flow loss {loss:.4f}")

        # Measurement only (not counted).
        er, eL, etr = (float(v) for v in mujoco_eval(params, jax.random.PRNGKey(10_000)))
        log(f"{clock()} round {r}: [eval, not counted] MuJoCo return {er:.2f} length {eL:.0f} tracking {etr:.3f}")
        history.append(dict(round=r, minutes=(time.time() - t0) / 60, real_steps=c["real_steps"],
                            real_total=real_total, pretrain=pretrain, collect=c, dit_before=dit_before,
                            dit_after=dit_after, tac=tac_err, eval=dict(ret=er, length=eL, tracking=etr)))
        (run / "history.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                      "history": history}, indent=1, default=float))
    log(f"wrote {run}")


if __name__ == "__main__":
    main()
