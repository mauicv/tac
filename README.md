# TAC

Tac is a simple [XPBD](https://matthias-research.github.io/pages/publications/XPBD.pdf) physics engine built with [JAX](https://docs.jax.dev/en/latest/index.html).

The goal is a world model for the gnoci biped. An XPBD step gives a cheap physics prior
for the next state, and a diffusion model learns to transport that prior to the true
next state. The model is trained first against a MuJoCo simulation of the robot and later
against the real robot.

<p align="center">
  <img src="assets/box.gif" alt="A rigid box falling and settling on the floor" width="480">
</p>

A rigid box (8 points held together by pairwise length constraints) dropped onto a hard
floor with friction — see [`examples/box.py`](examples/box.py).

<p align="center">
  <img src="assets/joint.gif" alt="Two rigid bodies flexing about an actuated hinge" width="480">
</p>

Two rigid bodies sharing a revolute hinge, driven back and forth by an actuated joint
constraint (`control = sin(t)`) — see [`examples/joint.py`](examples/joint.py).

<p align="center">
  <img src="assets/gnoci.gif" alt="The gnoci biped taking random actions and toppling over" width="480">
</p>

"gnoci", the bipedal robot this engine models — a skeleton of points
wired by length, joint, and planar constraints, here taking random actions and toppling
over — see [`examples/gnoci.py`](examples/gnoci.py).
