"""The tac + DiT world model as a Brax PPO environment.

A natively batched env (every array is (B, ...)): Brax's PPO is handed `wrap_for_ppo(env)` (an
EpisodeWrapper and Playground's auto-reset with full resets, no VmapWrapper), so the DiT
runs on the whole batch at once.

Dynamics and observations come from imagine.ImaginedEnv (tac's step, then the DiT's
correction; the 33-dim MuJoCo policy observation with its sensor noise; the critic's
privileged input). The rewards are the joystick env's own terms (spent-holy-fail's
weights), computed from the particles, including the contact-event foot terms
(feet_air_time, feet_contact, feet_height) that the value-gradient method could not use:
PPO needs no gradient through them. As in the env, the sum × dt is clipped at 0.
Differences from MuJoCo:
  - contact: a foot site within CONTACT_Z of its height at home (no contact sensor);
    foot heights (feet_height's swing peak) are above that stance height;
  - velocities are smoothed (imagine.EMA_ALPHA): the tracked training states jitter with
    the sensor noise (~0.4 m/s per step of fake root velocity), more than the commands;
  - left out: torques (no forces in the particles) and dof_pos_limits (both small);
  - episodes are short (the world model's error compounds) and start from tracked
    dataset states (a bank sampled per segment), with a random command, gait phase and
    gait frequency (U(1.65, 1.85) Hz as the env). PPO should bootstrap at the time limit
    (bootstrap_on_timeout).

The DiT weights and the start bank are fixed per env instance: Brax compiles the env
into its training step, so a refitted world model is a new env (and a new ppo.train).
"""

import functools

import jax
import jax.numpy as jp
from brax.envs.base import Wrapper
from brax.envs.wrappers.training import EpisodeWrapper
from mujoco_playground._src import mjx_env
from mujoco_playground._src.wrapper import BraxAutoResetWrapper

from imagine import (ANG_TRACKING_SIGMA, EMA_ALPHA, HIP_LAT, KNEES, MAX_DROP, MAX_FOOT_HEIGHT,
                     MIN_UPRIGHT, OBS_SIZE, POSE_WEIGHTS, TRACKING_SIGMA, sample_commands)
from imagine import wrap as wrap_phase

# The joystick env's reward scales (spent-holy-fail's config), less torques and dof_pos_limits.
SCALES = dict(tracking_lin_vel=1.0, tracking_ang_vel=0.5, ang_vel_xy=-0.15, orientation=-1.0,
              action_rate=-0.5, feet_air_time=2.0, feet_slip=-0.25, feet_height=-15.0,
              feet_contact=1.0, termination=-1.0, joint_deviation_knee=-0.1,
              joint_deviation_hip=-0.25, pose=-1.0)
STANCE_FRACTION = 0.67
CONTACT_Z = 0.005                     # m above the foot's stance height
AIR_TIME_MIN, AIR_TIME_MAX = 0.2, 0.5
GAIT_FREQ = (1.65, 1.85)              # Hz


class WorldModelEnv:
    def __init__(self, ienv, weights, bank):
        """ienv: imagine.ImaginedEnv; weights: the DiT's nnx state; bank: start states,
        dict of (M, ...) arrays x, x_last (M, N, 3), a_prev (M, 6), v, w (M, 3) and home (M,):
        a rollout's first step from home, which starts the clock at phase 0 as the env's
        reset (other starts are mid-rollout, with a random phase)."""
        self.ienv, self.weights, self.bank = ienv, weights, bank
        self.dt = ienv.dt
        self.action_size = ienv.n_act
        self.observation_size = {"state": (OBS_SIZE,), "privileged_state": (ienv.priv_size,)}

    # --- reset ---------------------------------------------------------------------------------

    def reset(self, rng):
        """rng (B, 2) -> State with B envs from random bank entries. Batch-wide draws use
        the first env's key (the auto-reset wrapper hands in fresh keys every step)."""
        B = rng.shape[0]
        k_i, k_cmd, k_ph, k_f, k_obs = jax.random.split(rng[0], 5)
        i = jax.random.randint(k_i, (B,), 0, self.bank["x"].shape[0])
        b = {k: v[i] for k, v in self.bank.items()}
        phase0 = jp.where(b["home"], 0.0, jax.random.uniform(k_ph, (B,), minval=-jp.pi, maxval=jp.pi))
        freq = jax.random.uniform(k_f, (B,), minval=GAIT_FREQ[0], maxval=GAIT_FREQ[1])
        x, x_last = b["x"], b["x_last"]
        c = dict(x=x, xv=x - (x - x_last) / self.ienv.substeps, x_last=x_last, a_prev=b["a_prev"],
                 phase=jp.stack([phase0, wrap_phase(phase0 + jp.pi)], -1),
                 phase_dt=(2 * jp.pi * self.dt * freq)[:, None],
                 cmd=sample_commands(k_cmd, B), v=b["v"], w=b["w"],
                 last_contact=jp.zeros((B, 2), bool), air_time=jp.zeros((B, 2)), swing_peak=jp.zeros((B, 2)))
        metrics = {f"reward/{k}": jp.zeros(B) for k in SCALES} | {"speed": jp.zeros(B)}
        return mjx_env.State(data=c, obs=self._obs(c, c["phase"], k_obs), reward=jp.zeros(B),
                             done=jp.zeros(B), metrics=metrics,
                             info={"rng": jax.vmap(lambda r: jax.random.fold_in(r, 1))(rng),
                                   "time_out": jp.zeros(B)})          # set by TimeOut

    def _obs(self, c, phase, key):
        o = dict(c, phase=phase)
        return {"state": self.ienv.obs(o, key), "privileged_state": self.ienv.priv(o)}

    # --- step ----------------------------------------------------------------------------------

    def step(self, state, action):
        c = state.data
        k_dit, k_obs = jax.random.split(state.info["rng"][0])
        nxt_rng = jax.vmap(lambda r: jax.random.fold_in(r, 1))(state.info["rng"])
        ienv = self.ienv
        a = action
        prior = ienv.env.step(ienv.tac_state(c), a, c["a_prev"])
        x = ienv.wm._correct(self.weights, k_dit, c["x_last"], c["x"], prior.x_current, a, c["a_prev"])
        v, w = ienv.rates(c["x"], x, self.dt)
        nxt = dict(c, x=x, xv=x - (x - c["x"]) / ienv.substeps, x_last=c["x"], a_prev=a,
                   v=(1 - EMA_ALPHA) * c["v"] + EMA_ALPHA * v, w=(1 - EMA_ALPHA) * c["w"] + EMA_ALPHA * w)
        terms, done, nxt = self._rewards(c, nxt, a)
        reward = jp.clip(sum(SCALES[k] * t for k, t in terms.items()) * self.dt, 0.0, 1e4)
        obs = self._obs(nxt, c["phase"], k_obs)            # as the env: the clock before it advances
        nxt["phase"] = wrap_phase(c["phase"] + c["phase_dt"])
        metrics = state.metrics | {f"reward/{k}": SCALES[k] * t for k, t in terms.items()} | {"speed": jp.linalg.norm(nxt["v"][:, :2], axis=-1)}
        return state.replace(data=nxt, obs=obs, reward=reward, done=done, metrics=metrics,
                             info=dict(state.info, rng=nxt_rng))

    def _rewards(self, c, nxt, a):
        """The env's terms (unscaled) for the step c -> nxt, done at nxt, and nxt with the
        foot-contact bookkeeping (air time, swing peak, last contact) advanced as the env."""
        ienv = self.ienv
        r = ienv.readings(nxt)
        grav, q = r[:, 3:6], r[:, 6:12]
        v, w, cmd = nxt["v"], nxt["w"], c["cmd"]
        h, fz, fv = ienv.base(nxt)
        contact = fz < CONTACT_Z                                              # (B, 2)
        contact_filt = contact | c["last_contact"]
        first_contact = (c["air_time"] > 0) & contact_filt
        air_time = c["air_time"] + self.dt
        swing_peak = jp.maximum(c["swing_peak"], fz)
        x_clock = (c["phase"] + jp.pi) / (2 * jp.pi)
        stance = jp.abs(x_clock - 0.5) >= (1 - STANCE_FRACTION) / 2
        done = ((grav[:, 2] > -MIN_UPRIGHT) | (h < -MAX_DROP)).astype(jp.float32)
        moving = jp.linalg.norm(cmd, axis=-1) > 0.1
        terms = dict(
            tracking_lin_vel=jp.exp(-jp.sum((cmd[:, :2] - v[:, :2]) ** 2, -1) / TRACKING_SIGMA),
            tracking_ang_vel=jp.exp(-(cmd[:, 2] - w[:, 2]) ** 2 / ANG_TRACKING_SIGMA),
            ang_vel_xy=jp.sum(w[:, :2] ** 2, -1),
            orientation=jp.sum(grav[:, :2] ** 2, -1),
            action_rate=jp.sum((a - c["a_prev"]) ** 2, -1),
            feet_air_time=jp.sum(jp.clip((air_time - AIR_TIME_MIN) * first_contact, max=AIR_TIME_MAX - AIR_TIME_MIN), -1) * moving,
            feet_slip=jp.sum(jp.sum(fv[..., :2] ** 2, -1) * contact, -1),
            feet_height=jp.sum((swing_peak / MAX_FOOT_HEIGHT - 1.0) ** 2 * first_contact, -1),
            feet_contact=jp.mean(jp.where(contact == stance, 1.0, -0.3), -1),
            termination=done,
            joint_deviation_knee=jp.sum(jp.abs(q[:, KNEES]), -1),
            joint_deviation_hip=jp.sum(jp.abs(q[:, HIP_LAT]), -1) * (jp.abs(cmd[:, 1]) <= 0.1),
            pose=jp.sum(q ** 2 * POSE_WEIGHTS, -1),
        )
        nxt = dict(nxt, air_time=air_time * ~contact, swing_peak=swing_peak * ~contact, last_contact=contact)
        return terms, done, nxt


def wrap_for_ppo(env, episode_length, action_repeat=1, randomization_fn=None):
    """ppo.train's wrap_env_fn: episodes and full auto-resets (env is already batched), and
    info['time_out'] for bootstrap_on_timeout."""
    assert randomization_fn is None
    return TimeOut(BraxAutoResetWrapper(EpisodeWrapper(env, episode_length, action_repeat), full_reset=True),
                   episode_length)


class TimeOut(Wrapper):
    """info['time_out'] = 1 where an episode ended at the time limit. (Playground's full
    reset replaces info, `truncation` included, with the reset state's; `steps` is kept.)
    Brax then bootstraps that step's reward with γ V(s). The env's reset carries the key."""

    def __init__(self, env, episode_length):
        super().__init__(env)
        self.episode_length = episode_length

    def step(self, state, action):
        state = self.env.step(state, action)
        state.info["time_out"] = (state.done > 0) & (state.info["steps"] >= self.episode_length)
        state.info["time_out"] = state.info["time_out"].astype(jp.float32)
        return state
