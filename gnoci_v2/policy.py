"""Loading a trained gnoci-v2 PPO policy (orbax checkpoint from the sibling checkout)."""

import json
import pathlib

import jax
import numpy as np

from generate_rollouts import JOINTS
from paths import GNOCI_ROOT

DEFAULT_CHECKPOINT = GNOCI_ROOT / "checkpoints" / "spent-holy-fail"


def load_policy(checkpoint: pathlib.Path):
    """(policy obs (33,) -> action (6,), the checkpoint's env config) from an orbax
    checkpoint saved by gnoci-v2's runner: [normalizer, policy, value] weights."""
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    from mujoco_playground.config import locomotion_params
    from orbax import checkpoint as ocp

    checkpointer, path = ocp.PyTreeCheckpointer(), checkpoint.resolve()
    meta = checkpointer.metadata(path)
    meta = getattr(meta, "item_metadata", meta)
    meta = getattr(meta, "tree", meta)
    # Restore as numpy: the checkpoint's sharding names the device it was saved on.
    as_numpy = jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), meta)
    normalizer, params, _ = checkpointer.restore(path, restore_args=as_numpy)
    # The networks as training builds them (gnoci-v2 training/convert.py).
    network = ppo_networks.make_ppo_networks(
        jax.tree.map(lambda x: x.shape, normalizer["mean"]), action_size=len(JOINTS),
        preprocess_observations_fn=running_statistics.normalize,
        **locomotion_params.brax_ppo_config("BerkeleyHumanoidJoystickFlatTerrain").network_factory)
    infer = ppo_networks.make_inference_fn(network)(
        (running_statistics.RunningStatisticsState(**normalizer), params), deterministic=True)
    config_path = checkpoint / "env_config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    return (lambda obs: infer({"state": obs}, jax.random.PRNGKey(0))[0]), config, \
        normalizer["mean"]["state"].shape[0]
