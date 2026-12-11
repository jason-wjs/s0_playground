"""Frozen LocoManiLab Wave 1 & Wave 2 evaluation and data-production task suites."""

from __future__ import annotations

WAVE1_ATOMIC_10: tuple[str, ...] = (
    "IThorKitchenOpenDrawer_scene13",
    "IThorKitchenOpenFridge_scene13",
    "IThorKitchenCloseCabinet_scene13",
    "IThorKitchenLiftEggplant_scene13",
    "IThorBedroomLiftBasket_scene329",
    "IThorKitchenAppleIntoBox_scene13",
    "IThorKitchenBendAndPutAppleOnPlate_scene13",
    "IThorKitchenCupToSink_scene13",
    "IThorBedroomOpenLaptop_scene329",
    "HolodeckPlaceCupOnPlacemat_scene117",
)

WAVE1_COMPOSITE_15: tuple[str, ...] = (
    "IThorBedroomApproachDeskAndPutCanInBasket_scene329",
    "IThorKitchenApproachTableAndLiftApple_scene13",
    "IThorBedroomApproachDeskAndLiftBasket_scene329",
    "IThorKitchenApproachOpenFridge_scene13",
    "IThorKitchenApproachDrawerAndOpen_scene13",
    "IThorKitchenApproachCabinetAndOpenClose_scene13",
    "IThorKitchenApproachSinkAndPutCup_scene13",
    "IThorKitchenApproachTableAndPutAppleOnPlate_scene13",
    "IThorKitchenDrawerPnP_scene13",
    "IThorKitchenOpenDrawerTakeApple_scene13",
    "IThorKitchenPackProduceIntoBox_scene13",
    "IThorBedroomApproachDeskAndCloseLaptop_scene329",
    "IThorBedroomOpenThenCloseDrawer_scene329",
    "HolodeckApproachDeskThenOpenJar_scene117",
    "HolodeckOpenDrawerTakeTissueBoxToDesk_scene117",
)

WAVE1_ANCHOR_3: tuple[str, ...] = (
    "IThorKitchenOpenDrawer_scene13",
    "IThorKitchenOpenFridge_scene13",
    "IThorBedroomApproachDeskAndPutCanInBasket_scene329",
)

WAVE1_ABLATION_1X_6: tuple[str, ...] = (
    "IThorKitchenOpenFridge_scene13",
    "IThorBedroomLiftBasket_scene329",
    "IThorKitchenCupToSink_scene13",
    "IThorKitchenApproachTableAndLiftApple_scene13",
    "IThorKitchenDrawerPnP_scene13",
    "HolodeckApproachDeskThenOpenJar_scene117",
)

WAVE2_COMPOSITE_20: tuple[str, ...] = (
    "IThorBedroomApproachDeskAndPutCanThenBoxedFoodInBasket_scene329",
    "IThorBedroomApproachDeskAndPutMugInBasketThenCloseLaptop_scene329",
    "IThorBedroomCloseLaptopThenApproachBedAndCloseTopDrawer_scene329",
    "HolodeckOpenJarAddSugarThenCloseJar_scene117",
    "HolodeckApproachDeskThenCloseLaptopMoveCup_scene117",
    "IThorKitchenAppleCabinetPnP_scene13",
    "IThorKitchenCloseThenOpenLowMicrowave_scene13",
    "IThorKitchenOpenDrawerAndTurnAppleToTrash_scene13",
    "IThorKitchenPickAppleAndTurnToTrash_scene13",
    "IThorKitchenBananaBasketToTable_scene13",
    "IThorKitchenApproachTableAndStandCannedDrinkUpright_scene13",
    "IThorBedroomApproachStorageAndOpenBoxFlap_scene329",
    "IThorKitchenAppleBananaPlateSwap_scene13",
    "IThorKitchenApproachStoveAndPutPan_scene13",
    "IThorKitchenApproachSinkAndPutBowl_scene13",
    "IThorKitchenApproachTableAndLiftBowl_scene13",
    "IThorBedroomPutCanThenBoxedFoodThenMugInBasket_scene329",
    "HolodeckApproachDeskThenPullChair_scene117",
    "HolodeckIceCubeThenPlaceCup_scene117",
    "HolodeckApproachTrashCanThenPickBoxFromFloor_scene117",
)

_ATOMIC_SET: frozenset[str] = frozenset(WAVE1_ATOMIC_10)
_ANCHOR_SET: frozenset[str] = frozenset(WAVE1_ANCHOR_3)

SUITE_REGISTRY: dict[str, tuple[str, ...]] = {
    "wave1": WAVE1_ATOMIC_10 + WAVE1_COMPOSITE_15,
    "wave1_atomic": WAVE1_ATOMIC_10,
    "wave1_composite": WAVE1_COMPOSITE_15,
    "wave1_anchor": WAVE1_ANCHOR_3,
    "wave1_ablation_1x": WAVE1_ABLATION_1X_6,
    "wave2": WAVE2_COMPOSITE_20,
    "all": WAVE1_ATOMIC_10 + WAVE1_COMPOSITE_15 + WAVE2_COMPOSITE_20,
}


def get_suite_tasks(suite_name: str) -> list[str]:
    key = str(suite_name or "").strip().lower()
    if key not in SUITE_REGISTRY:
        raise KeyError(f"Unknown task suite {suite_name!r}; expected one of {sorted(SUITE_REGISTRY)}")
    return list(SUITE_REGISTRY[key])


def is_atomic_task(task_id: str) -> bool:
    return str(task_id).strip() in _ATOMIC_SET


def is_anchor_task(task_id: str) -> bool:
    return str(task_id).strip() in _ANCHOR_SET
