from __future__ import annotations
from tac.core.state import State
from flax import struct
import jax.numpy as jnp


@struct.dataclass
class Inertia:
    """Verlet predict with linear drag `friction`. If `learnable`, the drag is a
    learnable parameter, in log space (so it must be > 0)."""
    PARAMS = ('friction',)

    points: jnp.ndarray
    friction: jnp.ndarray
    learnable: bool = struct.field(pytree_node=False, default=False)

    def __post_init__(self):
        assert jnp.issubdtype(self.points.dtype, jnp.integer), "points must be int array"
        assert self.friction.shape == (1, ), "friction must be a scalar"

    def params(self) -> dict:
        """`{'log_friction': (1,)}` if learnable, else `{}`."""
        if not self.learnable:
            return {}
        return {f'log_{n}': jnp.log(getattr(self, n)) for n in self.PARAMS}

    def with_params(self, params: dict) -> Inertia:
        if not self.learnable:
            return self
        return self.replace(**{n: jnp.exp(params[f'log_{n}']) for n in self.PARAMS})

    def apply(self, state: State, dt: float):
        idx = self.points
        x_curr = state.x_current[:, idx]                # (B, len(idx), 3)
        x_prev = state.x_previous[:, idx]               # (B, len(idx), 3)
        v = x_curr - x_prev
        v = v - self.friction * v * dt
        new_x_current = state.x_current.at[:, idx].add(v)
        return state.replace(
            x_previous=state.x_current,
            x_current=new_x_current
        )

@struct.dataclass
class Gravity:
    points: jnp.ndarray
    gravity: jnp.ndarray

    def __post_init__(self):
        assert jnp.issubdtype(self.points.dtype, jnp.integer), "points must be int array"
        assert self.gravity.shape == (3, ), "gravity must be a 3D vector"

    def apply(self, state: State, dt: float):
        idx = self.points
        update = self.gravity * dt * dt                 # (3,)
        new_x_current = state.x_current.at[:, idx].add(update)
        # NB: gravity only adds to x_current; x_previous is advanced once by
        # Inertia so the Verlet velocity (x_current - x_previous) accumulates.
        return state.replace(
            x_current=new_x_current
        )