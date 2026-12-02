from flax import struct
import jax.numpy as jnp


@struct.dataclass
class State:
    x_current: jnp.ndarray         # (B, N, 3)
    x_previous: jnp.ndarray        # (B, N, 3)
    control: jnp.ndarray           # (B, control_size)
    observation: jnp.ndarray       # (B, observation_size) measured sensor readings

    def __post_init__(self):
        assert len(self.x_current.shape) == 3
        assert len(self.x_previous.shape) == 3
        assert self.x_current.shape == self.x_previous.shape, f"x_current.shape: {self.x_current.shape}, x_previous.shape: {self.x_previous.shape}"
        assert len(self.observation.shape) == 2

    @classmethod
    def create(cls, x_current, control_size=None, observation_size=None):
        B = x_current.shape[0]
        # (B, control_size), per-batch controls. Keep at least one column so the
        # per-constraint gather never indexes an empty axis (uncontrolled
        # constraints read this column and get masked to zero anyway).
        control = jnp.zeros((B, control_size or 1))
        # Same for observations (only read by Simulator.estimate).
        observation = jnp.zeros((B, observation_size or 1))
        return cls(
            x_current=x_current,
            x_previous=x_current,
            control=control,
            observation=observation,
        )

    def update_control(self, control: jnp.ndarray):
        return self.replace(control=control)

    def update_observation(self, observation: jnp.ndarray):
        """Write measured readings (B, observation_size), laid out by `model.observations`.
        Only `Simulator.estimate` enforces them; `step` ignores them."""
        return self.replace(observation=observation)

    def _get_x(self, idx: jnp.ndarray):
        """(B, n, k, 3) positions of the (n, k) point ids `idx`."""
        n, k = idx.shape
        return self.x_current[:, idx.flatten()].reshape(-1, n, k, 3)

    def update_x(self, idx: jnp.ndarray, update: jnp.ndarray):
        B = self.x_current.shape[0]
        update = update.reshape(B, -1, 3)       # (B, m*k, 3) - keep per-batch updates distinct
        idx = idx.flatten()                      # (m*k,)
        x_current = self.x_current.at[:, idx].set(update)
        r = self.replace(x_current=x_current)
        return r
