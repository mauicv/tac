"""Where gnoci_v2's files live. Scripts in scripts/ and training/*/ put this folder on
sys.path first (`sys.path.insert(0, <gnoci_v2>)`), then import from here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent              # .../tac/gnoci_v2
MJCF = ROOT / "desc" / "robot.xml"
DATASET = ROOT / "dataset"                          # generate_rollouts.py output (+ cached priors)
RECORDINGS = ROOT / "recordings"                    # dit_rollout.py videos and plots
BASELINE_RUNS = ROOT / "training" / "baseline" / "runs"
GNOCI_ROOT = ROOT.parents[1] / "gnoci" / "gnoci-v2" # sibling checkout: the MuJoCo sim + checkpoints
