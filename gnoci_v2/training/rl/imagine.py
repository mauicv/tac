"""The tac + DiT world model as a differentiable RL environment ("imagination").

Everything is a pure function of arrays, so a rollout can be differentiated end to end:
action -> tac step -> DiT correction -> next state -> rewards / next observation.

The carry (dict of (B, ...) arrays):
  x, xv     tac State x_current / x_previous (Verlet velocity, one substep back)
  x_last    the points one control step earlier (the DiT's velocity feature)
  a_prev    the last action applied (B, 6)
  phase     the gait clock per foot (B, 2), rad in [-π, π); phase_dt (B, 1)
  cmd       the velocity command (vx, vy, yaw rate) (B, 3)
  v, w      smoothed root velocity and body rate, IMU frame (B, 3) each
  alive     1 until the robot falls (B,)

`obs` is the MuJoCo env's 33-dim policy observation, in its order: gyro 3 | gravity 3 |
command 3 | joint angles − default 6 | joint velocities 6 | last action 6 | cos(phase) 2 |
sin(phase) 2 | foot ToF 2, with the env's uniform sensor noise. The readings come from the
state (`GnociV2TacEnv.observe`), so a policy trained here runs unchanged in MuJoCo. As in
MuJoCo, the observation and the rewards of a step use the clock before it advances.

Rewards: the joystick env's terms with non-zero weight, computed from the particles, with
the non-differentiable foot terms (feet_air_time, feet_contact, feet_height: contact
events) replaced by a smooth gait target: each foot site's height tracks
mujoco_playground's gait.get_rz(phase) swing curve (0 in stance, up to 5.5 cm mid-swing),
as the env's own (unused) feet_phase term. feet_slip uses a soft contact weight. The sum
is scaled by dt and passed through a softplus with temperature SOFT_CLIP instead of the
env's clip at 0 (which has no gradient below 0): per-step reward stays ~non-negative, so
falling still costs the future reward.

Velocities in the rewards are smoothed (EMA_ALPHA): the tracked states the DiT learned
from jitter with the sensor noise they were pulled to (about 0.03 rad of tilt per step
from the ±0.05 gravity noise), so a single step's root velocity carries ~0.4 m/s and its
body rate ~2 rad/s of noise, more than the commands. The moving averages (time constant
~0.2 s) start from each start state's velocity over the 10 steps before it.
"""

import jax
import jax.numpy as jp
from mujoco_playground._src import gait

from tac.constraints.measurement import imu_axes
from tac.core.state import State

# The joystick env's reward weights (spent-holy-fail), terms we can compute from particles.
WEIGHTS = dict(tracking_lin_vel=1.0, tracking_ang_vel=0.5, ang_vel_xy=-0.15, orientation=-1.0,
               action_rate=-0.5, feet_slip=-0.25, joint_deviation_knee=-0.1, joint_deviation_hip=-0.25,
               pose=-1.0, termination=-1.0,
               feet_phase=1.0)                # ours: replaces feet_air_time 2, feet_contact 1, feet_height −15
TRACKING_SIGMA, ANG_TRACKING_SIGMA = 0.025, 0.25
MAX_FOOT_HEIGHT = 0.055                         # m, the env's swing height
FEET_PHASE_SIGMA = 0.001                        # m², as the env's feet_phase
POSE_WEIGHTS = jp.array([1.0, 0.01, 0.01, 1.0, 0.01, 0.01])   # hip_lat, hip, knee per leg
HIP_LAT, KNEES = jp.array([0, 3]), jp.array([2, 5])
SOFT_CLIP = 0.01                                # softplus temperature of the per-step reward (×dt units)
CONTACT_Z, CONTACT_WIDTH = 0.005, 0.002         # m: soft contact weight sigmoid((CONTACT_Z − z) / width)
MIN_UPRIGHT, MAX_DROP = 0.5, 0.05               # termination: gravity z > −0.5, or root 5 cm below home
EMA_ALPHA = 0.1                                 # smoothing of the reward velocities, per control step
# The env's uniform sensor noise (noise_config.scales, level 1), in the 33-dim obs order.
NOISE = jp.concatenate([jp.full(3, 0.2), jp.full(3, 0.05), jp.zeros(3),
                        jp.array([0.03, 0.03, 0.05, 0.03, 0.03, 0.05]), jp.full(6, 1.5),
                        jp.zeros(10), jp.full(2, 0.003)])
OBS_SIZE = 33


class ImaginedEnv:
    def __init__(self, wm, x_home):
        """wm: a training/dit WorldModel (its tac env and DiT). x_home (N, 3): particles at
        rest at home, the reference for the base and foot heights."""
        self.wm, self.env = wm, wm.env
        m = self.env.model
        self.dt, self.substeps = self.env.dt, self.env.substeps
        self.root = jp.asarray(m.bodies["body_main"])
        self.feet = jp.asarray([m.sites["l_foot"], m.sites["r_foot"]])
        self.imu_points, self.imu_mount = jp.asarray(m.imu.points), jp.asarray(m.imu.mount)
        self.n_act, self.n_obs = len(m.actuators), len(m.observations)
        self.h0 = x_home[self.root, 2].mean()
        self.foot_z0 = x_home[self.feet, 2]                       # (2,)
        self.priv_size = OBS_SIZE + 1 + 3 + 3 + 2 + 4

    # --- state -------------------------------------------------------------------------------

    def init(self, x_back, k, x_last, x, a_prev, cmd, phase0, freq):
        """Start states: points one control step apart (B, N, 3) each, the points k (B,)
        steps before x (for the smoothed velocities), the action before (B, 6), a command
        (B, 3), the left foot's clock phase (B,) and its frequency (B,) Hz."""
        v, w = self.rates(x_back, x, k * self.dt)
        return dict(x=x, xv=x - (x - x_last) / self.substeps, x_last=x_last, a_prev=a_prev,
                    phase=jp.stack([phase0, wrap(phase0 + jp.pi)], -1),
                    phase_dt=(2 * jp.pi * self.dt * freq)[:, None], cmd=cmd, v=v, w=w,
                    alive=jp.ones(x.shape[0]))

    def rates(self, x0, x1, dt):
        """Root velocity and body rate from x0 to x1 over dt (B,) or scalar, in x1's IMU frame."""
        dt = jp.broadcast_to(dt, x1.shape[:1])[:, None]
        R0, R1 = self.body_frame(x0), self.body_frame(x1)            # rows = IMU axes in world
        v = jp.einsum("bij,bj->bi", R1, x1[:, self.root].mean(1) - x0[:, self.root].mean(1)) / dt
        D = jp.einsum("bij,bkj->bik", R0, R1)                       # the turn R0 R1ᵀ, in the body frame
        w = jp.stack([D[:, 2, 1] - D[:, 1, 2], D[:, 0, 2] - D[:, 2, 0], D[:, 1, 0] - D[:, 0, 1]], -1) / 2 / dt
        return v, w

    def tac_state(self, c):
        s = State.create(c["x"], control_size=self.n_act, observation_size=self.n_obs)
        return s.replace(x_previous=c["xv"])

    def step(self, c, a, key, weights):
        """One control step from action a (B, 6) with the DiT's weights -> (next carry,
        reward (B,), terms). The weights are an argument (not wm._weights) so a jitted
        caller can swap in a fine-tuned DiT without recompiling."""
        state = self.tac_state(c)
        prior = self.env.step(state, a, c["a_prev"])
        x = self.wm._correct(jax.lax.stop_gradient(weights), key, c["x_last"], c["x"],
                             prior.x_current, a, c["a_prev"])
        v, w = self.rates(c["x"], x, self.dt)
        nxt = dict(c, x=x, xv=x - (x - c["x"]) / self.substeps, x_last=c["x"], a_prev=a,
                   v=(1 - EMA_ALPHA) * c["v"] + EMA_ALPHA * v, w=(1 - EMA_ALPHA) * c["w"] + EMA_ALPHA * w)
        terms, done = self.reward_terms(c, nxt, a)
        raw = sum(WEIGHTS[k] * v for k, v in terms.items())
        reward = SOFT_CLIP * jax.nn.softplus(raw * self.dt / SOFT_CLIP) * c["alive"]
        nxt["alive"] = c["alive"] * (1.0 - done)
        nxt["phase"] = wrap(c["phase"] + c["phase_dt"])
        return nxt, reward, terms

    # --- observations ------------------------------------------------------------------------

    def readings(self, c):
        """(B, 20) the sensor readings the state predicts (dataset layout: gyro, gravity,
        joint angles, joint velocities, ToF)."""
        return self.env.observe(self.tac_state(c))

    def obs(self, c, key=None):
        """(B, 33) the policy observation; sensor noise when a key is given."""
        r = self.readings(c)
        o = jp.concatenate([r[:, 0:6], c["cmd"], r[:, 6:18], c["a_prev"],
                            jp.cos(c["phase"]), jp.sin(c["phase"]), r[:, 18:20]], -1)
        if key is not None:
            o = o + (2 * jax.random.uniform(key, o.shape) - 1) * NOISE
        return o

    def body_frame(self, x):
        return imu_axes(x[:, self.imu_points], self.imu_mount)    # (B, 3, 3): row i = IMU axis i (world)

    def base(self, c):
        """Root height above home (B,), foot heights above stance (B, 2), foot velocities
        over the last control step (B, 2, 3)."""
        x, xl = c["x"], c["x_last"]
        foot_v = (x[:, self.feet] - xl[:, self.feet]) / self.dt
        return x[:, self.root, 2].mean(1) - self.h0, x[:, self.feet, 2] - self.foot_z0, foot_v

    def priv(self, c):
        """(B, priv_size) the critic's input: the noise-free obs + base and feet."""
        h, fz, fv = self.base(c)
        return jp.concatenate([self.obs(c), h[:, None], c["v"], c["w"], fz, fv[..., :2].reshape(-1, 4)], -1)

    # --- rewards -----------------------------------------------------------------------------

    def reward_terms(self, c, nxt, a):
        """Per-term rewards (B,) of the step c -> nxt (unweighted), and done (B,) at nxt."""
        r = self.readings(nxt)
        grav, q = r[:, 3:6], r[:, 6:12]
        v, w = nxt["v"], nxt["w"]                                            # smoothed
        h, fz, fv = self.base(nxt)
        cmd = c["cmd"]
        rz = gait.get_rz(c["phase"], swing_height=MAX_FOOT_HEIGHT)            # (B, 2)
        contact = jax.nn.sigmoid((CONTACT_Z - fz) / CONTACT_WIDTH)
        done = ((grav[:, 2] > -MIN_UPRIGHT) | (h < -MAX_DROP)).astype(jp.float32)
        terms = dict(
            tracking_lin_vel=jp.exp(-jp.sum((cmd[:, :2] - v[:, :2]) ** 2, -1) / TRACKING_SIGMA),
            tracking_ang_vel=jp.exp(-(cmd[:, 2] - w[:, 2]) ** 2 / ANG_TRACKING_SIGMA),
            ang_vel_xy=jp.sum(w[:, :2] ** 2, -1),
            orientation=jp.sum(grav[:, :2] ** 2, -1),
            action_rate=jp.sum((a - c["a_prev"]) ** 2, -1),
            feet_slip=jp.sum(jp.sum(fv[..., :2] ** 2, -1) * contact, -1),
            joint_deviation_knee=jp.sum(jp.abs(q[:, KNEES]), -1),
            joint_deviation_hip=jp.sum(jp.abs(q[:, HIP_LAT]), -1) * (jp.abs(cmd[:, 1]) <= 0.1),
            pose=jp.sum(q ** 2 * POSE_WEIGHTS, -1),
            termination=done,
            feet_phase=jp.exp(-jp.sum((fz - rz) ** 2, -1) / FEET_PHASE_SIGMA),
        )
        return terms, done


def wrap(phase):
    return jp.fmod(phase + jp.pi, 2 * jp.pi) - jp.pi


def sample_commands(key, n):
    """The joystick env's command distribution (10% zero)."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    cmd = jp.stack([jax.random.uniform(k1, (n,), minval=-0.3, maxval=0.3),
                    jax.random.uniform(k2, (n,), minval=-0.2, maxval=0.2),
                    jax.random.uniform(k3, (n,), minval=-1.0, maxval=1.0)], -1)
    return jp.where(jax.random.bernoulli(k4, 0.1, (n, 1)), 0.0, cmd)
