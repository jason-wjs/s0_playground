import mujoco
import numpy as np

from .base import BaseScene


class EmptySandbox(BaseScene):
    scene_id = "empty_sandbox"
    display_name = "Empty sandbox"
    role = "debug"
    default_prompt = "Move freely on level ground and finish standing."

    def sample(self, model, data):
        ground = model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
        supported = any(c.efc_address >= 0 and ground[c.geom].any() for c in data.contact)
        return {**super().sample(model, data), "standing": supported and np.linalg.norm(data.qvel[:3]) < 0.1}

    def verify(self, model, data, history):
        settled = self.settled(data, history, "standing")
        return {
            "passed": bool(settled and self.no_weld(model) and self.sample(model, data)["standing"]),
            "settled": settled,
        }


def b1_commands(scale: float = 1.0):
    """The four harness.cli.run_b1_empty command sequences, in observation frame O.

    ``scale`` defaults to 1.0 (exact G1 parity); taller robots (A3/H2) pass
    ``height_m / 1.29`` so crouch height and arm reach targets stay in-workspace.
    """

    def pt(x, y, z):
        return [round(x * scale, 4), round(y * scale, 4), round(z * scale, 4)]

    def reach(xyz, duration, wait):
        return {
            "duration_s": duration,
            "wait_s": wait,
            "hands": {
                "right": {
                    "frame": "O",
                    "grip": "closed",
                    "grip_at": "end",
                    "waypoints": [{"pos": xyz, "orientation": "inward"}],
                }
            },
        }

    return {
        "1_walk_turn_90": [{"base_move": {"target_xy": [0.6, 0], "turn_deg": 90}, "wait_s": 0.4}],
        "2_crouch_bimanual_reach": [
            {
                "duration_s": 2.2,
                "pelvis_z": round(0.58 * scale, 4),
                "torso_rpy_deg": [0, 15, 0],
                "wait_s": 0.4,
                "hands": {
                    side: {"frame": "O", "waypoints": [{"pos": pt(0.36, y, 0.72), "orientation": orientation}]}
                    for side, y, orientation in [("left", 0.18, "inward"), ("right", -0.18, "down")]
                },
            }
        ],
        "3_stepback_arc_pull_dex3": [
            reach(pt(0.35, -0.14, 0.88), 1.4, 0.3),
            {
                "duration_s": 2.5,
                "base_move": {"target_xy": [-0.30, 0], "turn_deg": 0},
                "wait_s": 0.3,
                "hands": {
                    "right": {
                        "frame": "O",
                        "grip": "closed",
                        "grip_at": "start",
                        "waypoints": [
                            {"pos": pt(0.22, -0.10, 0.88), "t_frac": 0.5, "orientation": "inward"},
                            {"pos": pt(0.06, -0.06, 0.88), "t_frac": 1.0, "orientation": "inward"},
                        ],
                    }
                },
            },
        ],
        "4_unpaused_standing_raised_hold": [reach(pt(0.30, -0.18, 0.96), 1.4, 0.4)],
    }
