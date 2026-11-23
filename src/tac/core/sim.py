from tac.core.state import State
from tac.constraints.autograd import AutogradConstraint
from typing import List, Sequence, Union
from tac.effects.inertial import Inertia, Gravity
import jax.numpy as jnp


class Simulator:
    def __init__(
            self,
            constraints: List[AutogradConstraint],
            effects: List[Union[Inertia, Gravity]],
            num_iter: int = 10,
            dt: float = 0.01,
            measurements: Sequence = (),
        ):
        """`measurements`: MeasurementConstraints. `step` ignores them (prediction /
        rollout); `estimate` applies them first in each solver iteration, then
        `constraints` (whose last entry should be contact, so contact stays last), so the
        state follows the readings in `state.observation`."""
        self.effects = effects
        self.constraints = constraints
        self.measurements = list(measurements)
        self.num_iter = num_iter
        self.dt = dt

    def constraint_step(
            self,
            state: State,
            measure: bool = False,
        ):
        """`num_iter` solver sweeps over `constraints` (preceded by `measurements` if
        `measure`), threading one Lagrange multiplier per constraint through the sweeps."""
        b = state.x_current.shape[0]
        ordered = [*self.measurements, *self.constraints] if measure else self.constraints
        lambdas = [jnp.zeros((b, *constraint.lambda_shape)) for constraint in ordered]
        for _ in range(self.num_iter):
            new_lambdas = []
            for lambda_val, constraint in zip(lambdas, ordered):
                state, lambda_val = constraint.apply(state, lambda_val, self.dt)
                new_lambdas.append(lambda_val)
            lambdas = new_lambdas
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
        in `state.observation` (write them with `state.update_observation`)."""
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
