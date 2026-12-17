"""Stateless scenes shared by the registry, UI and benchmarks."""

from .active_perception import BilateralCanSearch, BimanualCarryFind, CloseFloorPick, LateralDeskCan
from .base import BaseScene
from .desk_can_to_basket import DeskCanToBasket
from .empty_sandbox import EmptySandbox
from .factory_bimanual_box import FactoryBimanualBox
from .home_floor_crouch_pick import HomeFloorCrouchPick
from .kitchen_drawer_open_pick import KitchenDrawerOpenPick
from .kitchen_fridge_door import KitchenFridgeDoor
from .office_tidy_composite import OfficeTidyComposite
from .retail_shelf_carry_place import RetailShelfCarryPlace

ALL_SCENES: tuple[BaseScene, ...] = (
    EmptySandbox(),
    DeskCanToBasket(),
    KitchenDrawerOpenPick(),
    KitchenFridgeDoor(),
    RetailShelfCarryPlace(),
    HomeFloorCrouchPick(),
    FactoryBimanualBox(),
    OfficeTidyComposite(),
)
SCENE_BY_ID: dict[str, BaseScene] = {s.scene_id: s for s in ALL_SCENES}
SCENE_SPLITS: dict[str, tuple[str, ...]] = {
    role: tuple(s.scene_id for s in ALL_SCENES if s.role == role) for role in ("debug", "dev", "heldout")
}
assert len(ALL_SCENES) == len(SCENE_BY_ID) == 8
assert tuple(map(len, SCENE_SPLITS.values())) == (1, 5, 2)

# Keep the calibrated B-Web-2 split and its eight reference oracles frozen.
ACTIVE_PERCEPTION_SCENES = (LateralDeskCan(), BilateralCanSearch(), CloseFloorPick(), BimanualCarryFind())
WEB_SCENES = ALL_SCENES + ACTIVE_PERCEPTION_SCENES
