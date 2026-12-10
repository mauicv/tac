# DiT flow model on tac particles

A world model for the gnoci-v2 biped: tac's (untrained) XPBD step predicts the next particle
state, and a DiT flow model samples the correction to the state the readings imply. The
design and results are in `diffusion-model.md` (repo root) and `log.md`.

| File | What it does |
|---|---|
| `cache_particles.py` | The targets, from readings and actions only (as on the robot). Each rollout is estimate-tracked (`reset(o_0)`, then `GnociV2TacEnv.track_step` per step); tac's step without readings is the prior. Writes `{dataset}.particles.npz` (`x`, `prior`, `valid`). |
| `model.py` | `ParticleDiT`: 81 particle + 6 action + 1 sink tokens (per-type linear map of the features, + type and ID embeddings), adaLN-Zero DiT blocks conditioned on τ, a learned per-layer attention-bias table `B[h, i, j]`. Canonical-frame helpers remove the root's x, y and heading. |
| `train_dit.py` | Rectified-flow training on the correction s_{t+1} − base. `--prior tac` (base = tac's step) or `--prior none` (base = s_t: the DiT baseline without physics). Reports one-step particle RMS error. |
| `world_model.py` | `WorldModel(run)`: tac's step, then the mean of `samples` DiT corrections; the next state's velocity is the step's mean, so the correction carries into momentum. |
| `eval_rollout.py` | Open-loop rollouts on the held-out test sets: RMS particle error (world and pose) at 1–50 steps, and the root's travel against the targets', with tac alone for reference. |

The observation-space baseline is in `../baseline/`: the same data, targets and training,
on the states' readings with an MLP (`train_diffusion.py`, `obs_world_model.py`).
`eval_rollout.py` and `scripts/dit_rollout.py` take its runs too.

```bash
# data: policy rollouts, plus policy rollouts with OU / interpolated action noise (+ two test sets)
.venv/bin/python gnoci_v2/generate_rollouts.py --actions policy --policy-noise 0.1 --num-rollouts 1000 --out gnoci_v2/dataset/gnoci_v2_policy.npz
.venv/bin/python gnoci_v2/generate_rollouts.py --actions policy_structured --num-rollouts 3000 --seed 1 --out gnoci_v2/dataset/gnoci_v2_policy_structured.npz
.venv/bin/python gnoci_v2/generate_rollouts.py --actions policy --policy-noise 0.1 --num-rollouts 256 --seed 101 --out gnoci_v2/dataset/gnoci_v2_test_policy.npz
.venv/bin/python gnoci_v2/generate_rollouts.py --actions policy_structured --num-rollouts 256 --seed 102 --out gnoci_v2/dataset/gnoci_v2_test_policy_structured.npz

.venv/bin/python gnoci_v2/training/dit/cache_particles.py gnoci_v2/dataset/gnoci_v2_{policy,policy_structured,test_policy,test_policy_structured}.npz
XLA_PYTHON_CLIENT_MEM_FRACTION=.9 .venv/bin/python gnoci_v2/training/dit/train_dit.py --tag polstruct_w256_d6   # 7.8 M params, ~1.5 h on a 4 GB GPU
.venv/bin/python gnoci_v2/training/dit/train_dit.py --prior none --tag polstruct_w256_d6_none                     # the baseline
.venv/bin/python gnoci_v2/training/baseline/train_diffusion.py --tag obs_polstruct                            # obs-space baseline
.venv/bin/python gnoci_v2/training/dit/eval_rollout.py polstruct_w256_d6 polstruct_w256_d6_none obs_polstruct
.venv/bin/python gnoci_v2/scripts/dit_rollout.py --run polstruct_w256_d6       # MuJoCo vs the world model: videos + plots
```

Runs are written to `runs/{tag}/` (`model.msgpack`, `config.json`, `log.txt`).
