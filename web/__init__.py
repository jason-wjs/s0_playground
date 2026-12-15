"""Interactive Sparse5 playground. GUI imports live exclusively in viser_app."""

import os
import sys

if sys.platform.startswith("linux") and not os.getenv("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
