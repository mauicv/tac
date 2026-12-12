"""Brax's SAC on the gnoci-v2 MuJoCo joystick env, for comparison with train_td3.py.

Same env as train_td3.py (generate_rollouts.make_env: no domain randomisation; Brax
training wrappers with full resets). Brax's SAC networks take one observation, so actor
and critics both see the 33-dim policy obs `state` (TD3's critics get the privileged
state). Settings default to the TD3 runs': 64 envs, 32 updates per batched step (0.5 per
transition), batch 256, lr 3e-4, γ 0.99, 512×512 networks, LayerNorm critics. SAC: 2
critics, 1-step targets, a stochastic tanh-Gaussian policy with the entropy temperature
tuned automatically.

Entropy (against the collapse of exploration): α is tuned to hold the policy's entropy
at --target-entropy nats per action dimension (Brax's default −0.5; ours 0 by default,
roughly a Gaussian of std 0.25 per joint around the action, before squashing). The entropy is of the
squashed (tanh) action, so a policy pinned near ±1 has very low entropy: the target also
keeps the actions off the limits. --alpha-min puts a floor under α. Both are added by
replacing Brax's make_losses (sac_entropy_losses).

Evaluation (Brax's evaluator, deterministic policy, --eval-envs episodes): return,
episode length and the mean tracking_lin_vel per step, as train_td3.py prints them.

Outputs in --out-dir/{tag}/: params.pkl (normaliser + policy, brax.io.model), config.json,
log.txt. Watch it walk: scripts/rl_rollout.py --run {tag}.

Usage:
  .venv/bin/python gnoci_v2/training/rl/train_sac.py --tag sac --total 1.5e6
"""

import argparse
import functools
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))   # gnoci_v2/

import jax  # noqa: E402
from brax.io import model as brax_model  # noqa: E402
from brax.training.acme import running_statistics  # noqa: E402
import jax.numpy as jp  # noqa: E402
from brax.training.agents.sac import losses as sac_losses  # noqa: E402
from brax.training.agents.sac import networks as sac_networks  # noqa: E402
from brax.training.agents.sac import train as sac  # noqa: E402
from mujoco_playground import wrapper  # noqa: E402
from mujoco_playground._src.wrapper import Wrapper  # noqa: E402

from generate_rollouts import make_env  # noqa: E402
from paths import ROOT  # noqa: E402

RUNS = ROOT / "training" / "rl" / "runs"


class StateObs(Wrapper):
    """Only the policy observation `state` (Brax's SAC takes a single observation)."""

    def reset(self, rng):
        s = self.env.reset(rng)
        return s.replace(obs=s.obs["state"])

    def step(self, state, action):
        # The env's step never reads state.obs, so the dict can be dropped between steps.
        s = self.env.step(state, action)
        return s.replace(obs=s.obs["state"])

    @property
    def observation_size(self):
        return self.env.observation_size["state"][0]


def sac_entropy_losses(target_entropy_per_dim, alpha_min):
    """Brax's make_losses with a configurable entropy target and a floor under α."""
    brax_make_losses = sac_losses.make_losses

    def make_losses(sac_network, reward_scaling, discounting, action_size):
        _, critic_loss, actor_loss = brax_make_losses(sac_network, reward_scaling, discounting, action_size)
        target = target_entropy_per_dim * action_size
        policy, dist = sac_network.policy_network, sac_network.parametric_action_distribution

        def alpha_loss(log_alpha, policy_params, normalizer_params, transitions, key):   # Brax's, own target
            u = dist.sample_no_postprocessing(policy.apply(normalizer_params, policy_params,
                                                           transitions.observation), key)
            log_prob = dist.log_prob(policy.apply(normalizer_params, policy_params, transitions.observation), u)
            return jp.mean(jp.exp(log_alpha) * jax.lax.stop_gradient(-log_prob - target))

        floor = lambda alpha: jp.maximum(alpha, alpha_min)
        critic = lambda q, pp, npar, tq, alpha, tr, key: critic_loss(q, pp, npar, tq, floor(alpha), tr, key)
        actor = lambda pp, npar, q, alpha, tr, key: actor_loss(pp, npar, q, floor(alpha), tr, key)
        return alpha_loss, critic, actor
    return make_losses


def make_networks(hidden, observation_size, action_size, preprocess_observations_fn=running_statistics.normalize):
    return sac_networks.make_sac_networks(observation_size, action_size, preprocess_observations_fn=preprocess_observations_fn,
                                          hidden_layer_sizes=tuple(hidden), q_network_layer_norm=True)


def load_sac_policy(run: pathlib.Path):
    """A saved run -> deterministic policy obs (B, 33) -> actions (B, 6)."""
    cfg = json.loads((run / "config.json").read_text())
    nets = make_networks(cfg["hidden"], cfg["obs_size"], cfg["action_size"])
    return sac_networks.make_inference_fn(nets)(brax_model.load_params(run / "params.pkl"), deterministic=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--total", type=float, default=1.5e6, help="Environment transitions to train for.")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--updates-per-step", type=int, default=32, help="Gradient updates per batched env step.")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--buffer", type=float, default=1e6)
    parser.add_argument("--warmup", type=float, default=1e4, help="Transitions collected before learning.")
    parser.add_argument("--hidden", type=int, nargs="+", default=[512, 512])
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--reward-scaling", type=float, default=1.0)
    parser.add_argument("--target-entropy", type=float, default=0.0,
                        help="Entropy target per action dimension, nats (Brax: -0.5).")
    parser.add_argument("--alpha-min", type=float, default=0.0, help="Floor under the entropy temperature α.")
    parser.add_argument("--episode-length", type=int, default=1000)
    parser.add_argument("--evals", type=int, default=6, help="Evaluations after the initial one.")
    parser.add_argument("--eval-envs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="sac")
    parser.add_argument("--out-dir", type=pathlib.Path, default=RUNS)
    args = parser.parse_args()
    run = args.out_dir / args.tag
    run.mkdir(parents=True, exist_ok=True)
    log_file = open(run / "log.txt", "w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    env, eval_env = StateObs(make_env()), StateObs(make_env())
    log(f"{args.tag}: {vars(args)}")
    log(f"obs {env.observation_size}, actions {env.action_size}; update-to-data "
        f"{args.updates_per_step / args.num_envs:.3g} per transition")
    t0 = time.time()

    def progress(step, m):
        L = m["eval/avg_episode_length"]
        track = m["eval/episode_reward/tracking_lin_vel"] / max(L, 1)
        train = ""
        if "training/alpha" in m:   # entropy per dimension, from alpha_loss = α · mean(−log π − target)
            ent = (m["training/alpha_loss"] / m["training/alpha"] + args.target_entropy * env.action_size) / env.action_size
            train = (f" | alpha {m['training/alpha']:.2e}  entropy/dim {ent:5.2f}  "
                     f"critic loss {m['training/critic_loss']:.4f}")
        log(f"{step:9d} transitions  {time.time() - t0:6.0f} s | eval return {m['eval/episode_reward']:7.2f}  "
            f"length {L:6.0f}  tracking {track:.3f}" + train)

    sac_losses.make_losses = sac_entropy_losses(args.target_entropy, args.alpha_min)
    make_policy, params, _ = sac.train(
        environment=env, eval_env=eval_env, num_timesteps=int(args.total), episode_length=args.episode_length,
        wrap_env_fn=functools.partial(wrapper.wrap_for_brax_training, full_reset=True),
        num_envs=args.num_envs, num_eval_envs=args.eval_envs, learning_rate=args.lr, discounting=args.gamma,
        seed=args.seed, batch_size=args.batch, num_evals=args.evals + 1, normalize_observations=True,
        reward_scaling=args.reward_scaling, min_replay_size=int(args.warmup), max_replay_size=int(args.buffer),
        grad_updates_per_step=args.updates_per_step, deterministic_eval=True,
        network_factory=functools.partial(make_networks, args.hidden), progress_fn=progress)

    brax_model.save_params(run / "params.pkl", params)
    (run / "config.json").write_text(json.dumps({"hidden": args.hidden, "obs_size": env.observation_size,
                                                 "action_size": env.action_size}))
    log(f"wrote {run}")


if __name__ == "__main__":
    main()
