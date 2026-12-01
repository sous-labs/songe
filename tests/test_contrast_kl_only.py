from dataclasses import replace

import pytest

from songe.config import Config, training_fingerprint


def test_contrast_kl_option_persists_and_changes_the_objective(tmp_path):
    config = replace(Config(), contrast_kl_only=True)
    config.save(tmp_path)
    assert Config.load(tmp_path).contrast_kl_only is True
    assert training_fingerprint(config) != training_fingerprint(replace(config, contrast_kl_only=False))


@pytest.mark.parametrize("learning", ["hindsight", "dreams"])
def test_default_contrast_objective_keeps_old_nights_resumable(config, store, monkeypatch, learning):
    from songe import config as configuration
    from songe.schedule import resumable

    config.learning = learning
    config.contrast_kl_only = False
    store.set("current", "base")
    with monkeypatch.context() as old:
        old.setattr(configuration, "TRAINING_KEYS", tuple(
            key for key in configuration.TRAINING_KEYS if key != "contrast_kl_only"))
        previous = training_fingerprint(config)
    night = {"status": "interrupted", "record": {
        "expected": "base", "configuration": previous, "base_fingerprint": "fixed",
        "generation": store.get("candidate_generation"),
        "environment": store.get("environment_fingerprint")}}
    assert resumable(night, store, config, base="fixed")
    assert not resumable(night, store, replace(config, contrast_kl_only=True), base="fixed")
