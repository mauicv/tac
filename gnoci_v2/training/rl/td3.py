"""TD3 with a randomised critic ensemble (REDQ's target on a TD3 base), in JAX.

A port of world-model-rl's `td3_trainer.py` (PyTorch):

- a deterministic actor a = tanh(π(o)); critics Q_1..Q_N (N >= 2) on the critic's own
  observation (here the privileged state) and the action;
- TD target: the min over a random subset of `target_critics` (2) of the N target critics,
  re-drawn every update, at the target actor's next action plus clipped Gaussian noise
  (target policy smoothing):

      a' = clip(π⁻(o') + clip(ε, -c, c), -1, 1),   ε ~ N(0, σ²)
      y  = R + discount · min_{k ∈ K} Q⁻_k(s', a'),   K a random pair

  every critic regresses to the same y (MSE). The batch carries the return R and the
  `discount` of the bootstrap: 1-step R = r, discount = γ (1 - terminal); n-step (built by
  the replay buffer) R = Σ γʲ r_{t+j}, discount = γⁿ, 0 after a terminal;
- actor: maximises the mean of a random subset of `actor_critics` (2) critics (0 = all);
  the actor and the targets (Polyak, τ) update every `policy_delay` critic updates.

With N = 2 this is TD3 (except the actor uses both critics). With N = 10 and many updates
per transition it is REDQ's critic recipe on a deterministic policy.

Additions over the trainer: an L2 penalty `action_reg` · mean(u²) on the actor's pre-tanh
output u (keeps actions off the ±1 limits, where tanh has no gradient and exploration
noise is clipped away; without it the actor froze into a saturated pose), optional LayerNorm in the hidden layers (stabilises high
update-to-data training, as in DroQ), running mean / std normalisation of the inputs, and
a per-transition weight (0 for time-limit truncations, whose next state belongs to a reset
episode). Everything is functional: `init` -> TrainState, `update(state, batch, key)`.
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jp
import optax


@dataclass(frozen=True)
class TD3Config:
    num_critics: int = 10
    target_critics: int = 2          # the TD target's min is over this many random target critics
    actor_critics: int = 2           # the actor maximises the mean of this many random critics; 0 = all
    hidden: tuple = (512, 512)
    layer_norm: bool = True
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    grad_clip: float = 1.0
    gamma: float = 0.99
    tau: float = 5e-3
    policy_noise: float = 0.2        # target policy smoothing: std ...
    noise_clip: float = 0.5          # ... and clip
    policy_delay: int = 2            # critic updates per actor (and target) update
    action_reg: float = 1e-3         # actor loss + action_reg * mean(pre-tanh output²)


# --- networks (plain JAX, so an ensemble is just params with a leading axis) ----------------

def mlp_init(key, sizes, last_scale=1.0):
    params = []
    for i, k in enumerate(jax.random.split(key, len(sizes) - 1)):
        fan_in, fan_out = sizes[i], sizes[i + 1]
        w = jax.random.normal(k, (fan_in, fan_out)) / jp.sqrt(fan_in)
        if i == len(sizes) - 2:
            w = w * last_scale
        params.append({"w": w, "b": jp.zeros(fan_out)})
    return params


def mlp_apply(params, x, layer_norm):
    for i, p in enumerate(params):
        x = x @ p["w"] + p["b"]
        if i < len(params) - 1:
            if layer_norm:
                x = (x - x.mean(-1, keepdims=True)) * jax.lax.rsqrt(x.var(-1, keepdims=True) + 1e-5)
            x = jax.nn.relu(x)
    return x


class RunningStats(NamedTuple):
    mean: jp.ndarray
    var: jp.ndarray
    count: jp.ndarray

    @staticmethod
    def create(size):
        return RunningStats(jp.zeros(size), jp.ones(size), jp.asarray(1e-4))

    def update(self, x):                                  # x (B, size): parallel Welford
        b_mean, b_var, b = x.mean(0), x.var(0), x.shape[0]
        delta, total = b_mean - self.mean, self.count + b
        mean = self.mean + delta * b / total
        m2 = self.var * self.count + b_var * b + delta ** 2 * self.count * b / total
        return RunningStats(mean, m2 / total, total)

    def normalize(self, x):
        return jp.clip((x - self.mean) * jax.lax.rsqrt(self.var + 1e-8), -10.0, 10.0)


class TrainState(NamedTuple):
    actor: list
    actor_target: list
    critics: list                    # leading axis N on every leaf
    critics_target: list
    actor_opt: optax.OptState
    critic_opt: optax.OptState
    obs_stats: RunningStats          # the actor's input
    priv_stats: RunningStats         # the critics' input
    updates: jp.ndarray              # critic updates so far


class TD3:
    def __init__(self, obs_size, priv_size, action_size, cfg: TD3Config = TD3Config()):
        self.cfg, self.action_size = cfg, action_size
        self.obs_size, self.priv_size = obs_size, priv_size
        self.actor_tx = optax.chain(optax.clip_by_global_norm(cfg.grad_clip), optax.adam(cfg.actor_lr))
        self.critic_tx = optax.chain(optax.clip_by_global_norm(cfg.grad_clip), optax.adam(cfg.critic_lr))

    # -- init / acting ----------------------------------------------------------------------

    def init(self, key) -> TrainState:
        cfg = self.cfg
        ka, kc = jax.random.split(key)
        actor = mlp_init(ka, (self.obs_size, *cfg.hidden, self.action_size), last_scale=0.01)
        critics = jax.vmap(lambda k: mlp_init(k, (self.priv_size + self.action_size, *cfg.hidden, 1)))(
            jax.random.split(kc, cfg.num_critics))
        return TrainState(actor, actor, critics, critics, self.actor_tx.init(actor), self.critic_tx.init(critics),
                          RunningStats.create(self.obs_size), RunningStats.create(self.priv_size),
                          jp.zeros((), jp.int32))

    def policy(self, actor, obs_stats, obs):
        """(B, obs_size) -> (B, action_size) in [-1, 1], deterministic."""
        return jp.tanh(mlp_apply(actor, obs_stats.normalize(obs), self.cfg.layer_norm))

    def act(self, state: TrainState, obs, key=None, noise=0.0):
        a = self.policy(state.actor, state.obs_stats, obs)
        if key is not None:
            a = jp.clip(a + noise * jax.random.normal(key, a.shape), -1.0, 1.0)
        return a

    def q_values(self, critics, priv_stats, priv, action):
        """(N, B): every critic's Q."""
        x = jp.concatenate([priv_stats.normalize(priv), action], -1)
        return jax.vmap(lambda p: mlp_apply(p, x, self.cfg.layer_norm)[:, 0])(critics)

    def update_stats(self, state: TrainState, obs, priv) -> TrainState:
        return state._replace(obs_stats=state.obs_stats.update(obs), priv_stats=state.priv_stats.update(priv))

    # -- learning ---------------------------------------------------------------------------

    def _subset(self, key, k):
        n = self.cfg.num_critics
        return jax.random.permutation(key, n)[:k] if 0 < k < n else jp.arange(n)

    def update(self, state: TrainState, batch, key):
        """One critic update; every policy_delay-th also an actor update and a target update.
        batch: obs, priv, action, reward (the return R), next_obs, next_priv, discount (of the
        bootstrap from next_*), weight (each (B, ...))."""
        cfg = self.cfg
        k_noise, k_target, k_actor = jax.random.split(key, 3)

        # Critics.
        noise = jp.clip(cfg.policy_noise * jax.random.normal(k_noise, batch["action"].shape),
                        -cfg.noise_clip, cfg.noise_clip)
        next_a = jp.clip(self.policy(state.actor_target, state.obs_stats, batch["next_obs"]) + noise, -1.0, 1.0)
        q_next = self.q_values(state.critics_target, state.priv_stats, batch["next_priv"], next_a)   # (N, B)
        q_next = q_next[self._subset(k_target, cfg.target_critics)].min(0)
        y = jax.lax.stop_gradient(batch["reward"] + batch["discount"] * q_next)
        w = batch["weight"]

        def critic_loss(critics):
            q = self.q_values(critics, state.priv_stats, batch["priv"], batch["action"])          # (N, B)
            return (((q - y) ** 2) * w).sum(-1).sum() / jp.maximum(w.sum(), 1.0), q.mean()

        (c_loss, q_mean), grads = jax.value_and_grad(critic_loss, has_aux=True)(state.critics)
        upd, critic_opt = self.critic_tx.update(grads, state.critic_opt, state.critics)
        state = state._replace(critics=optax.apply_updates(state.critics, upd), critic_opt=critic_opt,
                               updates=state.updates + 1)

        # Actor and targets, every policy_delay critic updates.
        def actor_step(state):
            idx = self._subset(k_actor, cfg.actor_critics)

            def actor_loss(actor):
                u = mlp_apply(actor, state.obs_stats.normalize(batch["obs"]), cfg.layer_norm)   # pre-tanh
                q = self.q_values(state.critics, state.priv_stats, batch["priv"], jp.tanh(u))[idx].mean(0)
                pre2 = (u ** 2).mean(-1)
                wsum = jp.maximum(w.sum(), 1.0)
                return (-(q * w).sum() + cfg.action_reg * (pre2 * w).sum()) / wsum, (pre2 * w).sum() / wsum

            (a_loss, pre2), grads = jax.value_and_grad(actor_loss, has_aux=True)(state.actor)
            upd, actor_opt = self.actor_tx.update(grads, state.actor_opt, state.actor)
            actor = optax.apply_updates(state.actor, upd)
            soft = lambda t, s: jax.tree.map(lambda a, b: (1 - cfg.tau) * a + cfg.tau * b, t, s)
            return state._replace(actor=actor, actor_opt=actor_opt,
                                  actor_target=soft(state.actor_target, actor),
                                  critics_target=soft(state.critics_target, state.critics)), (a_loss, pre2)

        state, (a_loss, pre2) = jax.lax.cond(state.updates % cfg.policy_delay == 0, actor_step,
                                             lambda s: (s, (jp.zeros(()), jp.zeros(()))), state)
        return state, {"critic_loss": c_loss, "actor_loss": a_loss, "q": q_mean, "pre2": pre2}

