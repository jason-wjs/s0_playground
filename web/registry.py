"""Discover independent policy bundles without collapsing versions by robot."""

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from s0_assets.registry import ASSETS_ROOT, get_robot_spec

from .scenes.base import BaseScene
from .scenes.desk_can_to_basket import DeskCanToBasket
from .scenes.empty_sandbox import EmptySandbox

ROOT = Path(__file__).resolve().parents[1]
HANDS = {
    "unitree_g1": ("none", "dex3_1", "brainco_revo2", "inspire_rh56"),
    "unitree_g1_plus": ("none", "dex3_1"),
    "agibot_a3": ("none", "omnihand_std"),
    "unitree_h2": ("none", "inspire_rh56"),
}
ROBOTS = tuple(HANDS)
SCENES: dict[str, BaseScene] = {}


def get_scenes() -> dict[str, BaseScene]:
    """Refresh in place so existing imports (including composer) see the catalog."""
    try:
        from .scenes.catalog import ALL_SCENES
    except ModuleNotFoundError as exc:
        if exc.name != f"{__package__}.scenes.catalog":
            raise
        if not SCENES:
            SCENES.update({s.scene_id: s for s in (EmptySandbox(), DeskCanToBasket())})
    else:
        scenes = ALL_SCENES.values() if isinstance(ALL_SCENES, dict) else ALL_SCENES
        SCENES.update({s.scene_id: s for s in scenes})
    return SCENES


get_scenes()


def robot_spec(robot):
    if robot not in ROBOTS:
        raise ValueError(f"Unsupported robot {robot!r}")
    return get_robot_spec(robot)


def hand_manifest(hand_id):
    return ASSETS_ROOT / "hands" / hand_id / "hand_manifest.yaml"


def available_hands(robot):
    return {h: h == "none" or hand_manifest(h).is_file() for h in HANDS[robot]}


@dataclass(frozen=True)
class Tracker:
    name: str
    robot: str
    yaml_path: Path
    onnx_path: Path


def discover_trackers(deploy_root=None, *, policy_yaml=None, robot=None) -> list[Tracker]:
    root = (
        Path(deploy_root or os.getenv("S0_DEPLOY_ROOT") or ROOT / "outputs/deploy").expanduser().resolve()
    )
    if root.is_file():
        paths = {root}
        root = root.parent
    else:
        paths = set(root.rglob("policy*.yaml"))
    if policy_yaml:
        paths.add(Path(policy_yaml).expanduser().resolve())
    trackers = []
    for path in sorted(paths):
        try:
            raw = yaml.safe_load(path.read_text()) or {}
            if not isinstance(raw, dict):
                continue
            onnx = path.parent / str(raw.get("model_path", path.with_suffix(".onnx").name))
            if onnx.suffix != ".onnx" or not onnx.is_file():
                continue
            name = (
                raw.get("robot_name")
                or raw.get("robot")
                or next((r for r in sorted(ROBOTS, key=len, reverse=True) if r in str(path.parent)), None)
            )
            if name in ROBOTS and (robot is None or name == robot):
                label = path.relative_to(root) if path.is_relative_to(root) else path
                trackers.append(Tracker(str(label), name, path, onnx.resolve()))
        except (OSError, yaml.YAMLError, UnicodeError, ValueError):
            continue
    return trackers
