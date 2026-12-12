"""The baseline world model: tac's step, the MLP's next reading, and tac pulled to it.

    wm = ObsWorldModel(run_dir, samples=4)        # obs_world_model.py
    state = wm.step(key, x_prev, state, action, prev_action)     # use_dit=False: tac alone

The same interface as training/dit/world_model.py, so eval_rollout.py and dit_rollout.py
run both. One step: tac's full step gives the prior; the readings o_t = readings(s_t; x_prev)
and o⁻ = readings(prior; s_t) (as in training) condition the MLP flow, whose mean of
`samples` samples is the predicted reading ô_{t+1}; the next state is
`track_step(s_t, ô_{t+1}, a_t, a_{t-1})`, exactly as cache_particles.py made the targets from
the real readings. The model only ever sees and predicts readings; the tac state carried
alongside is what turns a reading into the next state.
"""

import json
import pathlib

import jax
import jax.numpy as jp
from flax import nnx, serialization

from tac_env import GnociV2TacEnv
from train_diffusion import VelocityNet, context, readings, sample


class ObsWorldModel:
    def __init__(self, run: pathlib.Path, samples: int = 4, sample_steps: int | None = None,
                 num_iter: int = 20):
        cfg = json.loads((run / "config.json").read_text())
        a = self.args = cfg["args"]
        self.env = env = GnociV2TacEnv(num_iter=num_iter)
        model = VelocityNet(20, 20 + 20 + 2 * env.action_size, a["width"], a["depth"], nnx.Rngs(0))
        state = nnx.state(model)
        nnx.replace_by_pure_dict(state, serialization.from_bytes(nnx.to_pure_dict(state),
                                                                 (run / "model.msgpack").read_bytes()))
        nnx.update(model, state)
        graph, self._weights = nnx.split(model)
        norm = {k: jp.asarray(v, jp.float32) for k, v in cfg["norm"].items()}
        n_euler = sample_steps or a["sample_steps"]
        use_tac = a["prior"] == "tac"

        self._tac_step = jax.jit(env.step)

        @jax.jit
        def predict(weights, key, state, x_prev, prior, act, act_prev):
            model = nnx.merge(graph, weights)
            x = state.x_current
            o = readings(env, x, x_prev)
            base = readings(env, prior.x_current, x) if use_tac else o
            c = context(o, base, act, act_prev, norm)
            y = jax.vmap(lambda k: sample(model, k, c, n_euler))(jax.random.split(key, samples)).mean(0)
            return env.track_step(state, base + y * norm["r_sd"], act, act_prev)

        self._predict = predict

    def step(self, key, x_prev, state, act, act_prev, use_dit=True):
        prior = self._tac_step(state, act, act_prev)
        if not use_dit:
            return prior
        return self._predict(self._weights, key, state, x_prev, prior, act, act_prev)
