from __future__ import annotations

import warnings

from flax import struct
import jax
import jax.numpy as jnp


DEFAULT_TOTAL_MASS = 1.0


@struct.dataclass
class Masses:
    """Per-point masses: a model parameter, owned by the `Simulator` (not the `State`).

    Point i has mass `total_mass * softmax(log_mass)_i`, so the masses always sum to
    `total_mass`. The total is set by the user and never learned: scaling every mass is
    indistinguishable from scaling every compliance (alpha), so only the split between
    points is identifiable. `log_mass` is each point's log mass up to a shared constant
    (all equal = an even split).

    Not batched: masses belong to the model, shared by every state in a batch (`vmap`
    over params for per-sample masses). If `learnable`, `params()` is
    `{'log_mass': (N,)}`.
    """
    log_mass: jnp.ndarray        # (N,) unnormalised log masses
    total_mass: float = struct.field(pytree_node=False, default=DEFAULT_TOTAL_MASS)
    learnable: bool = struct.field(pytree_node=False, default=False)

    @classmethod
    def create(
            cls,
            num_points: int,
            total_mass: float | None = None,
            mass: jnp.ndarray | None = None,
            learnable: bool = False,
        ) -> Masses:
        """`total_mass`: None warns and uses 1 (its scale only matters relative to the
        compliances). `mass`: (N,) relative masses, rescaled to `total_mass` (None: an
        even split)."""
        if total_mass is None:
            warnings.warn(f"total_mass not set, using {DEFAULT_TOTAL_MASS}; pass "
                          f"total_mass=... to set the robot's mass", stacklevel=2)
            total_mass = DEFAULT_TOTAL_MASS
        if not total_mass > 0:
            raise ValueError(f"total_mass must be > 0, got {total_mass}")
        if mass is None:
            log_mass = jnp.zeros(num_points)
        else:
            mass = jnp.broadcast_to(jnp.asarray(mass, dtype=jnp.float32), (num_points,))
            if not bool((mass > 0).all()):
                raise ValueError("relative masses must be > 0 (they are kept in log space)")
            log_mass = jnp.log(mass)
        return cls(log_mass=log_mass.astype(jnp.float32), total_mass=float(total_mass),
                   learnable=learnable)

    @property
    def num_points(self) -> int:
        return self.log_mass.shape[0]

    def mass(self) -> jnp.ndarray:
        """(N,) masses, summing to `total_mass`."""
        return self.total_mass * jax.nn.softmax(self.log_mass)

    def inv_mass(self) -> jnp.ndarray:
        """(N,) inverse masses (the XPBD weights w)."""
        return 1.0 / self.mass()

    def params(self) -> dict:
        """`{'log_mass': (N,)}` if learnable, else `{}`."""
        return {'log_mass': self.log_mass} if self.learnable else {}

    def with_params(self, params: dict) -> Masses:
        return self.replace(log_mass=params['log_mass']) if self.learnable else self
