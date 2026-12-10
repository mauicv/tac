"""GnociV2TacEnv: the gnoci-v2 robot as a tac environment, in the dataset's terms.

Observations are the dataset's 20-dim sensor vector (generate_rollouts.OBS_NAMES: gyro 3 |
gravity 3 | joint angles - default_pose 6 | joint velocities 6 | foot ToF 2); actions are
the env's (motor target = default_pose + action_scale * a, a in [-1, 1]). One `step` is a
control step (dt = 20 ms): the targets are set, then 10 tac physics substeps (2 ms), the
first LATENCY (5 = 10 ms, the servo delay) still with the previous action's targets.

tac is untrained: the model builder's default parameters (they roll out better than
parameters fitted to the readings, which damp the motion; see log.md). Everything is
batched, (B, ...):

    env = GnociV2TacEnv()
    state = env.reset(o_0)                              # (B, 20) -> a state at rest
    state = env.step(state, a, a_prev)                  # (B, 6) each
    o = env.observe(state)                              # (B, 20)
    state = env.track_step(state, o_next, a, a_prev)    # the step, pulled to a reading
"""

import jax
import jax.numpy as jp
import numpy as np

from generate_rollouts import JOINTS, OBS_NAMES
from paths import MJCF
from tac.io import load_mjcf
from tac.model.builder import ModelBuilder
from tac.model.estimate import match_state, upright

ACTION_SCALE = 0.42                     # the joystick env's
DEFAULT_POSE = np.zeros(len(JOINTS))    # the joystick env's (motor targets at a = 0)
LATENCY = 5                             # actuator latency, substeps (10 ms)
IMU_ALPHA = 0.1                         # gravity reading compliance in `track_step`


class GnociV2TacEnv:
    dt = 0.02
    sim_dt = 0.002
    action_size = len(JOINTS)

    def __init__(self, num_iter: int = 20):
        self.num_iter = num_iter
        self.substeps = round(self.dt / self.sim_dt)
        self.default_pose = jp.asarray(DEFAULT_POSE, jp.float32)
        self.model = model = ModelBuilder.from_spec(load_mjcf(MJCF), imu_alpha=IMU_ALPHA).build(
            total_mass=1.0, dt=self.sim_dt)
        self.sim = model.simulator(num_iter=num_iter)

        # Dataset obs <-> tac observation columns (the same 20 readings, reordered).
        col = model.observations
        tac_names = ([f"imu_gyro_{a}" for a in "xyz"] + [f"imu_gravity_{a}" for a in "xyz"]
                     + [f"{j}_pos" for j in JOINTS] + [f"{j}_vel" for j in JOINTS]
                     + ["l_tof", "r_tof"])
        assert len(tac_names) == len(OBS_NAMES) == len(col), (len(col), sorted(col))
        self._tac_cols = jp.asarray([col[n] for n in tac_names])   # dataset column i -> tac column
        # tac joint angles are 0 at the MJCF build pose; the dataset's at default_pose.
        self._offset = jp.zeros(len(OBS_NAMES)).at[6:12].set(self.default_pose)
        self._act_cols = jp.asarray([model.actuators[j] for j in JOINTS])

    # --- observations ---------------------------------------------------------------------

    def to_tac(self, obs: jp.ndarray) -> jp.ndarray:
        """(B, 20) dataset readings -> (B, 20) tac observation layout."""
        return jp.zeros_like(obs).at[:, self._tac_cols].set(obs + self._offset)

    def observe(self, state) -> jp.ndarray:
        """(B, 20) the readings the state predicts, in the dataset's layout. Gyro and joint
        velocity are over the state's last substep."""
        return self.sim.observe(state)[:, self._tac_cols] - self._offset

    def upright(self, obs: jp.ndarray) -> jp.ndarray:
        """(B,) bool: readings tac can use (tilt under 60°; `tac.model.estimate.upright`)."""
        return upright(self.model, self.to_tac(obs))

    # --- states ---------------------------------------------------------------------------

    def reset(self, obs: jp.ndarray):
        """(B, 20) readings -> a state at rest matching them (`match_state`)."""
        return match_state(self.model, self.to_tac(obs), num_iter=self.num_iter)

    # --- dynamics -------------------------------------------------------------------------

    def targets(self, action: jp.ndarray) -> jp.ndarray:
        """(B, 6) actions -> (B, n_act) tac actuator targets (absolute joint angles)."""
        n = len(self.model.actuators)
        return jp.zeros((action.shape[0], n)).at[:, self._act_cols].set(
            self.default_pose + ACTION_SCALE * action)

    def _substeps(self, state, action, prev_action, substep):
        new, old = self.targets(action), self.targets(prev_action)

        def body(state, i):
            return substep(state.update_control(jp.where(i < LATENCY, old, new))), None

        return jax.lax.scan(body, state, jp.arange(self.substeps))[0]

    def step(self, state, action: jp.ndarray, prev_action: jp.ndarray):
        """One control step from `action` (B, 6); the first LATENCY substeps still use
        `prev_action`'s targets."""
        return self._substeps(state, action, prev_action, self.sim.step)

    def track_step(self, state, obs: jp.ndarray, action: jp.ndarray, prev_action: jp.ndarray):
        """`step`, every substep also pulled to the reading `obs` (B, 20) that ends it
        (`Simulator.estimate`: joint angles, gravity, foot ToF). Estimating a recorded
        rollout is `reset(o_0)`, then `track_step` per action and reading."""
        return self._substeps(state.update_observation(self.to_tac(obs)), action, prev_action,
                              self.sim.estimate)
