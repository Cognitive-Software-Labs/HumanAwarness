"""Camera-motion tests use human_head_pose's camera model (a sibling package
in this workspace); make it importable when the tests run from source."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "human_head_pose"))
