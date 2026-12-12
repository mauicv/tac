"""Watch a TD3 actor (training/rl/train_td3.py) or a SAC policy (train_sac.py) walk in
MuJoCo, next to spent-holy-fail.

Both policies get the same held --command from home (make_env: no domain randomisation).
Writes to recordings/rl/:
  {run}_cmd{vx}_{vy}_{yaw}.mp4   MuJoCo side by side: the TD3 actor | spent-holy-fail
  {run}_cmd{vx}_{vy}_{yaw}.png   per joint: action and joint angle over time, both policies

Usage:
  .venv/bin/python gnoci_v2/scripts/rl_rollout.py --run redq_n10_utd0p5_areg1e-3
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # gnoci_v2/
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "training" / "dit"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "training" / "rl"))

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import imageio.v2 as imageio  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from dit_rollout import record_policy_rollout, render_mujoco  # noqa: E402
from generate_rollouts import JOINTS, make_env  # noqa: E402
from paths import RECORDINGS, ROOT  # noqa: E402
from policy import DEFAULT_CHECKPOINT, load_policy  # noqa: E402
from td3 import mlp_apply  # noqa: E402

RUNS = ROOT / "training" / "rl" / "runs"
RL_COLOR, PPO_COLOR = "#2a6fdb", "#e0731f"         # the two policies, fixed across panels
TEXT, GRID = "#333333", "#e6e6e6"


def load_actor(run: pathlib.Path):
    if (run / "params.pkl").exists():                # a train_sac.py run
        from train_sac import load_sac_policy
        sac = load_sac_policy(run)
        return lambda o: sac(o, None)[0]
    d = np.load(run / "actor.npz")
    n = len([k for k in d.files if k.startswith("w")])
    actor = [{"w": jp.asarray(d[f"w{i}"]), "b": jp.asarray(d[f"b{i}"])} for i in range(n)]
    mean, var, ln = jp.asarray(d["obs_mean"]), jp.asarray(d["obs_var"]), bool(d["layer_norm"])
    return lambda o: jp.tanh(mlp_apply(actor, jp.clip((o - mean) / jp.sqrt(var + 1e-8), -10, 10), ln))


def write_video(path, frames, names, dt, speed):
    """Side by side, one labelled panel per policy, at `speed` x real time."""
    def label(frame, text):
        img = Image.fromarray(frame)
        ImageDraw.Draw(img).text((10, 8), text, fill=(0, 0, 0), font_size=18)
        return np.asarray(img)

    with imageio.get_writer(path, fps=speed / dt, codec="libx264", quality=8, macro_block_size=1) as w:
        for t, panels in enumerate(zip(*frames)):
            w.append_data(np.hstack([label(f, f"{n}   t = {t * dt:4.2f} s") for f, n in zip(panels, names)]))


def plot(path, rolls, names, dt, title):
    T = len(rolls[0]["action"])
    t = np.arange(T) * dt
    fig, axes = plt.subplots(len(JOINTS), 2, figsize=(13, 2.0 * len(JOINTS)), sharex=True, constrained_layout=True)
    for j, name in enumerate(JOINTS):
        for (ax, key, unit), col in zip(((axes[j, 0], "action", ""), (axes[j, 1], "angle", " (rad)")), range(2)):
            for r, n, c in zip(rolls, names, (RL_COLOR, PPO_COLOR)):
                y = r["action"][:, j] if key == "action" else r["obs"][1:, 6 + j]
                ax.plot(t, y, color=c, linewidth=1.6, label=n)
            ax.set_ylabel(f"{name}\n{key}{unit}", color=TEXT, fontsize=9)
            if key == "action":
                ax.set_ylim(-1.05, 1.05)
            ax.grid(color=GRID, linewidth=0.8)
            ax.tick_params(colors=TEXT, labelsize=8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)", color=TEXT)
    axes[0, 0].set_title("action (motor target = 0.42 rad × action)", color=TEXT, fontsize=10, loc="left")
    axes[0, 1].set_title("joint angle − default pose (measured)", color=TEXT, fontsize=10, loc="left")
    fig.suptitle(title, color=TEXT)
    fig.legend(*axes[0, 1].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False, fontsize=9)
    fig.savefig(path, dpi=110, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="A run folder in --runs-dir.")
    parser.add_argument("--runs-dir", type=pathlib.Path, default=RUNS)
    parser.add_argument("--command", type=float, nargs=3, default=(0.2, 0.0, 0.0), metavar=("VX", "VY", "YAW"))
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speed", type=float, default=0.5, help="Video speed relative to real time.")
    parser.add_argument("--out-dir", type=pathlib.Path, default=RECORDINGS / "rl")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    env = make_env()
    ppo, _, _ = load_policy(DEFAULT_CHECKPOINT)
    kind = "SAC" if (args.runs_dir / args.run / "params.pkl").exists() else "actor"
    rolls, names = [], [f"{kind} {args.run}", DEFAULT_CHECKPOINT.name]
    for pol in (load_actor(args.runs_dir / args.run), ppo):
        r = jax.device_get(record_policy_rollout(env, pol, args.steps, args.seed, args.command))
        rolls.append(r)
    stem = args.out_dir / f"{args.run}_cmd{'_'.join(f'{c:g}' for c in args.command)}".replace(".", "p")
    for r, n in zip(rolls, names):
        d = np.linalg.norm(r["qpos"][-1, :2] - r["qpos"][0, :2]) * 1000
        print(f"{n}: {d:.0f} mm in {args.steps * env.dt:.0f} s, " + ("fell at step %d" % r["length"] if r["length"] <= args.steps else "no fall"))

    title = f"command vx={args.command[0]:g} vy={args.command[1]:g} yaw={args.command[2]:g}"
    plot(stem.with_suffix(".png"), rolls, names, env.dt, title)
    frames = [render_mujoco(env, r["qpos"], 640, 480) for r in rolls]
    write_video(stem.with_suffix(".mp4"), frames, names, env.dt, args.speed)
    print(f"wrote {stem}.mp4 and .png")


if __name__ == "__main__":
    main()
