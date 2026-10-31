"""Canonical ShapeNetPart category and part-label definitions."""

from __future__ import annotations

CATEGORY_NAMES: tuple[str, ...] = (
    "Airplane",
    "Bag",
    "Cap",
    "Car",
    "Chair",
    "Earphone",
    "Guitar",
    "Knife",
    "Lamp",
    "Laptop",
    "Motorbike",
    "Mug",
    "Pistol",
    "Rocket",
    "Skateboard",
    "Table",
)

CATEGORY_SYNSETS: dict[str, str] = {
    "Airplane": "02691156",
    "Bag": "02773838",
    "Cap": "02954340",
    "Car": "02958343",
    "Chair": "03001627",
    "Earphone": "03261776",
    "Guitar": "03467517",
    "Knife": "03624134",
    "Lamp": "03636649",
    "Laptop": "03642806",
    "Motorbike": "03790512",
    "Mug": "03797390",
    "Pistol": "03948459",
    "Rocket": "04099429",
    "Skateboard": "04225987",
    "Table": "04379243",
}

CATEGORY_PARTS: dict[str, tuple[int, ...]] = {
    "Airplane": (0, 1, 2, 3),
    "Bag": (4, 5),
    "Cap": (6, 7),
    "Car": (8, 9, 10, 11),
    "Chair": (12, 13, 14, 15),
    "Earphone": (16, 17, 18),
    "Guitar": (19, 20, 21),
    "Knife": (22, 23),
    "Lamp": (24, 25, 26, 27),
    "Laptop": (28, 29),
    "Motorbike": (30, 31, 32, 33, 34, 35),
    "Mug": (36, 37),
    "Pistol": (38, 39, 40),
    "Rocket": (41, 42, 43),
    "Skateboard": (44, 45, 46),
    "Table": (47, 48, 49),
}

CATEGORY_TO_ID: dict[str, int] = {
    name: category_id for category_id, name in enumerate(CATEGORY_NAMES)
}
ID_TO_CATEGORY: dict[int, str] = {
    category_id: name for name, category_id in CATEGORY_TO_ID.items()
}
SYNSET_TO_CATEGORY: dict[str, str] = {
    synset: name for name, synset in CATEGORY_SYNSETS.items()
}

NUM_CATEGORIES = len(CATEGORY_NAMES)
NUM_PARTS = sum(len(parts) for parts in CATEGORY_PARTS.values())


def parts_for_category(category: int | str) -> tuple[int, ...]:
    """Return the legal global part labels for a category ID or name."""

    if isinstance(category, int):
        try:
            category = ID_TO_CATEGORY[category]
        except KeyError as exc:
            raise ValueError(f"Unknown ShapeNetPart category ID: {category}") from exc

    try:
        return CATEGORY_PARTS[category]
    except KeyError as exc:
        raise ValueError(f"Unknown ShapeNetPart category name: {category}") from exc
