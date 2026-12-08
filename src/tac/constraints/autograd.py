from __future__ import annotations
from typing import Callable

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np

from tac.core.state import State


@struct.dataclass
class AutogradConstraint():
    """XPBD constraint defined by a scalar measure `C(points, points_prev)`. If
    `learnable`, the fields named in `param_names` (default: compliance and damping) are
    learnable parameters, exposed in log space by `params()` (so they stay positive) and
    written back by `with_params()`.

    `max_force` (m,): a cap on the constraint's force, |λ| ≤ max_force · dt² per step (λ is
    the step's accumulated multiplier; the force is λ / dt²). inf (the default) = no cap.
    E.g. a servo's torque limit. Only once λ converges to −C·dt²/α (α̃ ≫ Σ wᵢ|∇ᵢC|²) does the
    cap mean "saturates once |C| > max_force · α"; with light points (gnoci at total_mass 1)
    the masses set λ, so calibrate the cap by its effect. Learnable like alpha and beta
    (`param_names`).

    `C: (B, n, k, 3), (B, n, k, 3) -> (B, n)` gets the constraint's points now and at the
    start of the step (`state.x_previous`), so it can measure motion over the step (e.g.
    friction). Most measures ignore the second argument. Its gradient is taken with
    respect to the current points only.
    """

    idx: jnp.ndarray
    alpha: jnp.ndarray       # (m,) compliance (inverse stiffness)
    beta: jnp.ndarray        # (m,) damping; acts only where alpha > 0 (gamma = alpha*beta/dt)
    scale: jnp.ndarray
    control: jnp.ndarray
    rest: jnp.ndarray
    max_force: jnp.ndarray   # (m,) |λ| ≤ max_force · dt² (inf = no cap)

    lambda_shape: tuple[int, int]
    C: Callable = struct.field(pytree_node=False)
    grad_C: Callable = struct.field(pytree_node=False)
    name: str = struct.field(pytree_node=False)
    angular_wrap: bool = struct.field(pytree_node=False)
    learnable: bool = struct.field(pytree_node=False)    # param_names are parameters (see params())
    param_names: tuple = struct.field(pytree_node=False) # which of ('alpha', 'beta', 'max_force') are learned

    @classmethod
    def create(
            cls,
            state: State,
            points: jnp.ndarray,
            alpha: jnp.ndarray,
            C: Callable,
            rest: jnp.ndarray = None,
            name: str = None,
            angular_wrap: bool = False,
            control: jnp.ndarray = None,
            beta: jnp.ndarray = None,
            learnable: bool = False,
            param_names: tuple = ('alpha', 'beta'),
            max_force: jnp.ndarray = None,
            **fields,
        ):
        """Derives the solver fields (`idx`, `scale`, `rest`, `grad_C`, ...) and builds `cls`.
        `**fields`: a subclass's own fields, passed straight to `cls(...)` (e.g.
        `MeasurementConstraint`'s `obs_index`), so subclasses call `super().create(...)`."""
        N = state.x_current.shape[1]
        points = jnp.asarray(points, dtype=jnp.int32)
        alpha = jnp.asarray(alpha, dtype=jnp.float32)
        n, k = points.shape
        beta = jnp.zeros(n) if beta is None else beta
        beta = jnp.broadcast_to(jnp.asarray(beta, dtype=jnp.float32), (n,))
        max_force = jnp.full(n, jnp.inf) if max_force is None else max_force
        max_force = jnp.broadcast_to(jnp.asarray(max_force, dtype=jnp.float32), (n,))
        param_names = tuple(param_names)
        if not set(param_names) <= {'alpha', 'beta', 'max_force'}:
            raise ValueError(f"constraint {name}: param_names must be from ('alpha', 'beta', "
                             f"'max_force'), got {param_names}")
        values = {'alpha': alpha, 'beta': beta, 'max_force': max_force}
        if learnable and not all(np.all(np.asarray(values[p]) > 0) for p in param_names):
            raise ValueError(f"constraint {name}: learnable needs {' and '.join(param_names)} "
                             "> 0 (learned in log space)")
        idx = points.reshape(-1)
        counts = jnp.bincount(idx, length=N)
        scale = (1.0 / counts[idx]).reshape(n, k, 1)
        lambda_shape = (n, 1)
        if rest is None:
            x = state.x_current[:, idx].reshape(-1, n, k, 3)
            x_prev = state.x_previous[:, idx].reshape(-1, n, k, 3)
            rest = C(x, x_prev)[0]
        else:
            rest = jnp.asarray(rest, dtype=jnp.float32)
        grad_C = jax.grad(lambda x, x_prev: C(x, x_prev).sum())    # w.r.t. x only

        if control is None:
            control = -jnp.ones(n, dtype=jnp.int32)
        else:
            control = jnp.asarray(control, dtype=jnp.int32)

        return cls(
            idx=points,
            alpha=alpha,
            beta=beta,
            scale=scale,
            control=control,
            rest=rest,
            max_force=max_force,
            lambda_shape=lambda_shape,
            grad_C=grad_C,
            C=C,
            name=name,
            angular_wrap=angular_wrap,
            learnable=learnable,
            param_names=param_names,
            **fields,
        )

    def params(self) -> dict:
        """Learnable parameters: `{'log_<name>': (m,)}` for each of `param_names`
        (default `log_alpha`, `log_beta`), or `{}`."""
        if not self.learnable:
            return {}
        return {f'log_{n}': jnp.log(getattr(self, n)) for n in self.param_names}

    def with_params(self, params: dict) -> AutogradConstraint:
        """A copy with `params` (laid out as `params()`) written in."""
        if not self.learnable:
            return self
        return self.replace(**{n: jnp.exp(params[f'log_{n}']) for n in self.param_names})

    def target(self, state: State) -> jnp.ndarray:
        """(B, m) the value each constraint drives `C(x)` towards; `apply` solves
        `C(x) - target(state) = 0` (wrapped into (-pi, pi] if `angular_wrap`).

        This is the one hook a subclass overrides to change *what* a constraint aims
        for without touching the XPBD update itself (gradient, compliance, multiplier).
        Here: `rest` minus the control offset `state.control[:, control]` (uncontrolled
        constraints, `control == -1`, get no offset), so an actuator's control shifts the
        rest value. `MeasurementConstraint` overrides it to read `state.observation`.
        """
        idx = jnp.clip(self.control, 0)                                             # (m,)
        offset = state.control[:, idx]                                              # (B, m)
        offset = jnp.where(self.control >= 0, offset, 0.0)                          # (B, m)
        return self.rest - offset                                                   # (B, m)

    def apply(self, state: State, lam: jnp.ndarray, dt: float, inv_mass: jnp.ndarray,
              **kwargs):
        """XPBD update with constraint damping (Macklin et al. 2016, eq. 26):

            Δλ = −(C + α̃λ + γ ∇C·(x − x_prev)) / ((1 + γ) Σ wᵢ|∇ᵢC|² + α̃),
            α̃ = α/dt²,  γ = α̃ β̃ / dt = α β / dt  (β̃ = dt² β).

        `x_prev` is the position at the start of the step (`Inertia` leaves it in
        `state.x_previous`), so ∇C·(x − x_prev) is the change of C over the step. β = 0, or
        α = 0 (a rigid constraint has no motion along C to damp), gives γ = 0: plain XPBD.
        `inv_mass` (N,): every point's wᵢ (from the simulator's `Masses`).
        """
        _alpha = self.alpha[None, :, None]/dt**2                                    # (1, m, 1)
        gamma = (self.alpha * self.beta)[None, :, None]/dt                          # (1, m, 1)
        x = state._get_x(self.idx)                                                  # (B, m, k, 3)
        w = inv_mass[self.idx][None, ..., None]                                     # (1, m, k, 1)
        x_prev = state.x_previous[:, self.idx.reshape(-1)].reshape(x.shape)         # (B, m, k, 3)
        C = self.C(x, x_prev) - self.target(state)                                  # (B, m)
        if self.angular_wrap:
            # angular residual: take the shortest way round the ±pi seam so an
            # actuator moves 20deg across the seam instead of 340deg the long way.
            C = (C + jnp.pi) % (2 * jnp.pi) - jnp.pi
        grad = self.grad_C(x, x_prev)                                               # (B, m, k, 3)
        g2 = (grad * grad).sum(-1)[..., None]                                       # (B, m, k, 1)
        w_sum = (w * g2).sum(-2)                                                    # (B, m, 1)
        dC = (grad * (x - x_prev)).sum((-2, -1))[..., None]                         # (B, m, 1) change of C this step
        residual = - (C[..., None] + _alpha * lam + gamma * dC)                     # (B, m, 1)
        denom = jnp.clip((1 + gamma) * w_sum + _alpha, min=1e-6)
        d_lambda = residual / denom                                                 # (B, m, 1)
        lam_max = self.max_force[None, :, None] * dt**2                             # (1, m, 1)
        d_lambda = jnp.clip(lam + d_lambda, -lam_max, lam_max) - lam                # force cap
        upd = x + w * grad * d_lambda[:, :, :, None] * self.scale[None, :, :, :]    # (B, m, k, 3)
        state = state.update_x(self.idx, upd)
        return state, lam + d_lambda
