import pytest

from pointseg.constants import (
    CATEGORY_NAMES,
    CATEGORY_PARTS,
    CATEGORY_SYNSETS,
    NUM_CATEGORIES,
    NUM_PARTS,
    parts_for_category,
)


def test_category_and_part_counts() -> None:
    assert NUM_CATEGORIES == 16
    assert NUM_PARTS == 50
    assert len(CATEGORY_SYNSETS) == NUM_CATEGORIES


def test_global_part_labels_are_complete_and_disjoint() -> None:
    labels = [label for name in CATEGORY_NAMES for label in CATEGORY_PARTS[name]]
    assert sorted(labels) == list(range(NUM_PARTS))
    assert len(labels) == len(set(labels))


def test_parts_can_be_looked_up_by_name_or_id() -> None:
    assert parts_for_category("Chair") == (12, 13, 14, 15)
    assert parts_for_category(4) == (12, 13, 14, 15)


@pytest.mark.parametrize("category", [-1, 16, "Unknown"])
def test_unknown_category_is_rejected(category: int | str) -> None:
    with pytest.raises(ValueError):
        parts_for_category(category)
