from __future__ import annotations

from tac.core.state import State
from tac.constraints.autograd import AutogradConstraint
from typing import List, Sequence, Union
from tac.effects.inertial import Inertia, Gravity
from tac.core.masses import Masses
import jax
import jax.numpy as jnp


class Simulator:
    def __init__(
            self,
            constraints: List[AutogradConstraint],
            effects: List[Union[Inertia, Gravity]],
            masses: Masses,
            num_iter: int = 10,
            dt: float = 0.01,
            measurements: Sequence = (),
        ):
        """`measurements`: MeasurementConstraints. `step` ignores them (prediction /
        rollout); `estimate` applies them first in each solver iteration, then
        `constraints` (whose last entry should be contact, so contact stays last), so the
        state follows the readings in `state.observation`. Measurements with
        `enforced=False` (gyro, joint velocity) are only read (`observe`).

        `masses`: the per-point masses (the XPBD weights), a model parameter like the
        compliances; the `State` only carries positions, controls and observations.

        Parameters: `params()` returns the learnable values as a pytree,
            {'constraints': [dict per constraint], 'measurements': [...], 'effects': [...],
             'masses': {'log_mass': (N,)} or {}}
        (one dict per constraint object, i.e. per colour set, `{}` where it isn't learnable;
        values in log space). `update(params)` returns a new simulator with them written
        in; it never changes this one. To learn them, call `update` inside the
        differentiated / jitted function:

            loss = lambda p, s: objective(sim.update(p).step(s))
            g = jax.grad(loss)(sim.params(), state)
        """
        self.effects = effects
        self.masses = masses
        self.constraints = constraints
        self.measurements = list(measurements)
        self.num_iter = num_iter
        self.dt = dt

    # --- parameters ---------------------------------------------------------------------

    def params(self) -> dict:
        """The learnable parameters (a pytree), laid out as described in `__init__`."""
        get = lambda objs: [o.params() if hasattr(o, 'params') else {} for o in objs]
        return {
            'constraints': get(self.constraints),
            'measurements': get(self.measurements),
            'effects': get(self.effects),
            'masses': self.masses.params(),
        }

    def update(self, params: dict) -> Simulator:
        """A new simulator with `params` (laid out as `params()`) written into its
        constraints and effects; this one is unchanged. Only rebuilds the (small) pytrees,
        so it costs nothing extra under `jit`. Raises if `params` doesn't match this
        simulator's layout (e.g. params saved from a differently built model)."""
        shapes = lambda d: {k: jnp.shape(v) for k, v in d.items()}

        def put(kind, objs, ps):
            if len(ps) != len(objs):
                raise ValueError(f"params[{kind!r}]: {len(ps)} entries for {len(objs)} objects")
            out = []
            for i, (o, p) in enumerate(zip(objs, ps)):
                expected = o.params() if hasattr(o, 'params') else {}
                if shapes(p) != shapes(expected):
                    name = getattr(o, 'name', type(o).__name__)
                    raise ValueError(f"params[{kind!r}][{i}] ({name}): got {shapes(p)}, "
                                     f"expected {shapes(expected)}")
                out.append(o.with_params(p) if p else o)
            return out

        if shapes(params['masses']) != shapes(self.masses.params()):
            raise ValueError(f"params['masses']: got {shapes(params['masses'])}, "
                             f"expected {shapes(self.masses.params())}")
        return Simulator(
            put('constraints', self.constraints, params['constraints']),
            put('effects', self.effects, params['effects']),
            self.masses.with_params(params['masses']),
            num_iter=self.num_iter,
            dt=self.dt,
            measurements=put('measurements', self.measurements, params['measurements']),
        )

    # --- stepping -----------------------------------------------------------------------

    def constraint_step(
            self,
            state: State,
            measure: bool = False,
        ):
        """`num_iter` solver sweeps over `constraints` (preceded by `measurements` if
        `measure`), threading one Lagrange multiplier per constraint through the sweeps."""
        b = state.x_current.shape[0]
        inv_mass = self.masses.inv_mass()                                           # (N,)
        enforced = [m for m in self.measurements if m.enforced]                     # the rest are only read
        ordered = [*enforced, *self.constraints] if measure else self.constraints
        lambdas = [jnp.zeros((b, *constraint.lambda_shape)) for constraint in ordered]

        def sweep(_, carry):
            state, lambdas = carry
            new_lambdas = []
            for lambda_val, constraint in zip(lambdas, ordered):
                state, lambda_val = constraint.apply(state, lambda_val, self.dt, inv_mass=inv_mass)
                new_lambdas.append(lambda_val)
            return state, new_lambdas

        # A loop, not an unrolled Python for: under jit the graph (and XLA's compile time
        # and memory) would otherwise grow with num_iter; num_iter = 400 ran out of RAM.
        state, _ = jax.lax.fori_loop(0, self.num_iter, sweep, (state, lambdas))
        return state

    def effect_step(
            self,
            state: State,
        ):
        for effect in self.effects:
            state = effect.apply(state, self.dt)
        return state

    def step(
            self,
            state: State,
        ):
        state = self.effect_step(state=state)
        state = self.constraint_step(state=state)
        return state

    def estimate(
            self,
            state: State,
        ):
        """`step`, plus the measurement constraints pulling the state towards the readings
        in `state.observation` (write them with `state.update_observation`). Only the
        `enforced` ones: the rest (gyro, joint velocity) are only read by `observe`."""
        state = self.effect_step(state=state)
        state = self.constraint_step(state=state, measure=True)
        return state

    def observe(self, state: State) -> jnp.ndarray:
        """(B, observation_size) the readings `state` predicts, laid out like
        `state.observation`. Columns no measurement covers are 0."""
        obs = jnp.zeros_like(state.observation)
        for m in self.measurements:
            obs = obs.at[:, m.obs_index].set(m.read(state))
        return obs
