"""Guard the lessons learned while building the model."""

from src.features import WEATHER_FEATURES
from src.train import FEATURE_SETS, FEATURES, load_training_data, make_model


def test_model_sees_current_week():
    # Lesson from PR #6: without this week's cases the model lost to the baseline.
    assert "cases" in FEATURES


def test_target_is_never_a_feature():
    # Using next week's value as an input would be data leakage.
    assert "target" not in FEATURES


def test_v2_is_v1_plus_weather_only():
    assert FEATURE_SETS["v2"] == FEATURE_SETS["v1"] + WEATHER_FEATURES


def test_v1_has_no_weather():
    assert not set(WEATHER_FEATURES) & set(FEATURE_SETS["v1"])


def test_target_is_in_no_feature_set():
    for features in FEATURE_SETS.values():
        assert "target" not in features


def test_training_targets_are_fully_reported():
    for h in (1, 2, 4):
        df = load_training_data(h)
        assert df[f"target_h{h}_reported"].all()
        assert (df["target"] == df[f"target_h{h}"]).all()


def test_model_uses_a_fixed_number_of_trees():
    model = make_model()
    assert model.early_stopping is False
    assert model.max_iter == 100
