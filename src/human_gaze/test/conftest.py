import sys
from pathlib import Path

# human_gaze imports human_head_pose. Outside a sourced colcon workspace, use
# the sibling source package.
try:
    import human_head_pose  # noqa: F401
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2] / "human_head_pose"))
