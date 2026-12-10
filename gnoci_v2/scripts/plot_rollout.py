"""Plot a dit_rollout.py run: true (MuJoCo) vs world-model base x, y and forward velocity.

Four panels: the top-down path, x and y against time, and the forward velocity against
time (per control step, thin, and a 0.5 s moving average, thick). Steps after a fall are
shaded. Writes <npz stem>.png next to the .npz.

Usage:
  .venv/bin/python gnoci_v2/scripts/plot_rollout.py gnoci_v2/recordings/dit/<run>.npz   (dit_rollout.py calls it)
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TRUE, TAC = "#257de0", "#f47230"       # categorical slots 1, 2 (dataviz reference palette)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"
SMOOTH_S = 0.5                         # s, velocity moving-average window


def moving_average(v: np.ndarray, n: int) -> np.ndarray:
    """Centred moving average over n samples, shrinking at the ends (same length as v)."""
    k = np.ones(n)
    return np.convolve(v, k, "same") / np.convolve(np.ones_like(v), k, "same")


def style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)


def end_labels(ax, ends) -> None:
    """Direct labels at the lines' ends, [(x, y, text, color), ...] (text ink; a dot in the
    series colour carries identity). Two ends closer than ~6% of the y range are pushed
    apart, the higher one up."""
    lo, hi = ax.get_ylim()
    close = len(ends) == 2 and abs(ends[0][1] - ends[1][1]) < 0.06 * (hi - lo)
    order = np.argsort([e[1] for e in ends])
    for rank, i in enumerate(order):
        x, y, text, color = ends[i]
        dy = (-6 if rank == 0 else 6) if close else 0
        ax.plot([x], [y], "o", color=color, markersize=5, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center",
                    color=TEXT, fontsize=9)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("npz", type=pathlib.Path)
    plot(parser.parse_args().npz)


def plot(npz: pathlib.Path) -> None:
    d = np.load(npz)
    dt, L = float(d["dt"]), int(d["length"])
    true_xy, tac_xy = d["true_xy"], d["tac_xy"]
    true_v, tac_v = d["true_forward_vel"], d["tac_forward_vel"]
    t = np.arange(len(true_v)) * dt
    n = max(1, min(round(SMOOTH_S / dt), len(true_v)))
    cmd = d["command"] if "command" in d.files else None

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    (ax_path, ax_v), (ax_x, ax_y) = axes
    fig.patch.set_facecolor("white")
    title = npz.stem + (f"   command vx={cmd[0]:g} vy={cmd[1]:g} yaw={cmd[2]:g}" if cmd is not None else "")
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=12)

    # Top-down path.
    ends = []
    tac_name = str(d["tac_name"]) if "tac_name" in d.files else "tac estimate"
    for xy, c, name in ((true_xy, TRUE, "MuJoCo (true)"), (tac_xy, TAC, tac_name)):
        ax_path.plot(xy[:, 0], xy[:, 1], color=c, linewidth=2, label=name)
        ax_path.plot(xy[0, 0], xy[0, 1], "o", color=c, markersize=8, markerfacecolor="white",
                     markeredgewidth=2)
        ends.append((*xy[-1], f"end ({xy[-1, 0]:.2f}, {xy[-1, 1]:.2f})", c))
    ax_path.set_aspect("equal", adjustable="datalim")
    end_labels(ax_path, ends)
    style(ax_path, "Base path, top down (open circle = start)", "x (m)", "y (m)")
    ax_path.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left")

    # x, y against time.
    for ax, k, name in ((ax_x, 0, "x"), (ax_y, 1, "y")):
        for xy, c, lab in ((true_xy, TRUE, "MuJoCo"), (tac_xy, TAC, "tac")):
            ax.plot(t, xy[:, k], color=c, linewidth=2, label=lab)
        end_labels(ax, [(t[-1], xy[-1, k], f"{lab} {xy[-1, k]:.3f}", c)
                        for xy, c, lab in ((true_xy, TRUE, "MuJoCo"), (tac_xy, TAC, "tac"))])
        style(ax, f"Base {name}", "time (s)", f"{name} (m)")
        ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left")
        ax.margins(x=0.12)

    # Forward velocity.
    ends = []
    for v, c, lab in ((true_v, TRUE, "MuJoCo"), (tac_v, TAC, "tac")):
        ax_v.plot(t, v, color=c, linewidth=1, alpha=0.35)
        s = moving_average(v, n)
        ax_v.plot(t, s, color=c, linewidth=2, label=f"{lab} ({SMOOTH_S:g} s average)")
        ends.append((t[-1], s[-1], f"{lab} {s[-1]:.3f}", c))
    end_labels(ax_v, ends)
    if cmd is not None:
        ax_v.axhline(cmd[0], color=TEXT2, linewidth=1, linestyle="--")
        ax_v.annotate(f"command {cmd[0]:g} m/s", (t[0], cmd[0]), xytext=(2, 4),
                      textcoords="offset points", color=TEXT2, fontsize=9)
    style(ax_v, "Forward velocity (thin: per 20 ms step)", "time (s)", "m/s")
    ax_v.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower right")
    ax_v.margins(x=0.12)

    if L < len(t):  # shade after the fall
        for ax in (ax_x, ax_y, ax_v):
            ax.axvspan(t[L], t[-1], color=GRID, alpha=0.6, linewidth=0)
            ax.annotate("fallen", (t[L], 1), xycoords=("data", "axes fraction"), xytext=(4, -12),
                        textcoords="offset points", color=TEXT2, fontsize=9)

    out = npz.with_suffix(".png")
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
