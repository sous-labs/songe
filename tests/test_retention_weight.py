from dataclasses import replace

import pytest

from songe.config import Config, training_fingerprint


@pytest.mark.parametrize("weight", [0, -1, float("nan"), float("inf"), -float("inf")])
def test_retention_weight_must_be_positive_and_finite(weight):
    with pytest.raises(ValueError, match="distillation objective"):
        Config(retention_weight=weight).validate()


def test_retention_weight_persists_and_invalidates_training_snapshot(tmp_path):
    original = Config(retention_weight=1.0)
    changed = replace(original, retention_weight=4.0)
    changed.save(tmp_path)
    assert Config.load(tmp_path).retention_weight == 4.0
    assert training_fingerprint(changed) != training_fingerprint(original)


@pytest.mark.parametrize("learning", ["hindsight", "dreams"])
def test_neutral_retention_keeps_an_existing_night_resumable(config, store, monkeypatch, learning):
    from songe import config as configuration
    from songe.schedule import resumable

    config.learning = learning
    config.retention_weight = 1.0
    store.set("current", "base")
    # Simulate the stored signature before this neutral option existed,
    # retaining any other admission/evaluation policy in the current code.
    with monkeypatch.context() as old:
        old.setattr(configuration, "TRAINING_KEYS", tuple(
            key for key in configuration.TRAINING_KEYS if key != "retention_weight"))
        previous = configuration.training_fingerprint(config)
    night = {"status": "interrupted", "record": {
        "expected": "base", "configuration": previous, "base_fingerprint": "fixed",
        "generation": store.get("candidate_generation"),
        "environment": store.get("environment_fingerprint")}}
    assert resumable(night, store, config, base="fixed")
    assert not resumable(night, store, replace(config, retention_weight=4.0), base="fixed")
