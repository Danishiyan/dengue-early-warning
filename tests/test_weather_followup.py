"""Tests for the v1.4 piece 3 variant selection (docs/EXPERIMENT_PLAN.md)."""

import pytest

from src.weather_followup import pick_variant, select_variant


def test_b_is_chosen_only_when_strictly_lower():
    assert pick_variant(10.0, 9.0) == "B"


def test_a_tie_goes_to_a():
    assert pick_variant(10.0, 10.0) == "A"


def test_a_is_chosen_when_lower():
    assert pick_variant(9.0, 10.0) == "A"


def test_select_variant_rejects_a_final_test_year():
    with pytest.raises(AssertionError):
        select_variant(1, validation_years=[2021])
