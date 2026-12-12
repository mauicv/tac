"""The tac + DiT world model: tac's full step, then the DiT's correction.

    wm = WorldModel(run_dir, samples=4)
    state = wm.step(key, x_prev, state, action, prev_action)     # use_dit=False: tac alone

`state` is a tac State (B, N, 3) with Verlet velocity one substep back; `x_prev` is the
points one control step earlier (the DiT's velocity feature). The next state's velocity is
the step's mean, (x_{t+1} - x_t) / substeps, as in the training states, so the correction
carries into momentum. (Keeping tac's own velocity instead threw the correction away every
step and made rollouts under-act: log.md.) A run trained with --prior none corrects s_t
itself; tac only advances the velocity then.
"""

import json
import pathlib

import jax
import jax.numpy as jp
from flax import nnx, serialization

from model import ParticleDiT, canonical_frame, to_canonical, vec_from_canonical, vec_to_canonical
from tac_env import GnociV2TacEnv


class WorldModel:
    def __init__(self, run: pathlib.Path, samples: int = 4, sample_steps: int | None = None,
                 num_iter: int = 20):
        cfg = json.loads((run / "config.json").read_text())
        a = self.args = cfg["args"]
        self.env = env = GnociV2TacEnv(num_iter=num_iter)
        m = env.model
        model = ParticleDiT(m.masses.num_points, env.action_size, a["width"], a["depth"], a["heads"],
                            rngs=nnx.Rngs(0))
        state = nnx.state(model)
        nnx.replace_by_pure_dict(state, serialization.from_bytes(nnx.to_pure_dict(state),
                                                                 (run / "model.msgpack").read_bytes()))
        nnx.update(model, state)
        graph, self._weights = nnx.split(model)
        norm = {k: jp.asarray(v, jp.float32) for k, v in cfg["norm"].items()}
        root_ids = jp.asarray(m.bodies[list(m.bodies)[0]])
        imu_points, imu_mount = jp.asarray(m.imu.points), jp.asarray(m.imu.mount)
        n_euler = sample_steps or a["sample_steps"]
        use_tac = a.get("prior", "tac") == "tac"

        self._tac_step = jax.jit(env.step)

        @jax.jit
        def correct(weights, key, x_prev, x, prior, act, act_prev):
            model = nnx.merge(graph, weights)
            base = prior if use_tac else x
            origin, R = canonical_frame(x, root_ids, imu_points, imu_mount)
            ctx = jp.concatenate([(to_canonical(x, origin, R) - norm["p_mu"]) / norm["p_sd"],
                                  vec_to_canonical(x - x_prev, R) / norm["v_sd"],
                                  vec_to_canonical(base - x, R) / norm["d_sd"]], -1)
            actf = jp.stack([act, act_prev], -1)

            def one(k):
                y = jax.random.normal(k, x.shape)
                for i in range(n_euler):
                    tau = jp.full((x.shape[0],), i / n_euler)
                    y = y + model(jp.concatenate([ctx, y], -1), actf, tau) / n_euler
                return y

            y = jax.vmap(one)(jax.random.split(key, samples)).mean(0)
            return base + vec_from_canonical(y * norm["r_sd"], R)

        self._correct = correct

    def step(self, key, x_prev, state, act, act_prev, use_dit=True):
        prior = self._tac_step(state, act, act_prev)
        if not use_dit:
            return prior
        x = self._correct(self._weights, key, x_prev, state.x_current, prior.x_current, act, act_prev)
        return prior.replace(x_current=x, x_previous=x - (x - state.x_current) / self.env.substeps)
