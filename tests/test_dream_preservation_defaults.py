import json
from dataclasses import replace

import pytest

from songe.config import Config
from songe.log import Store
from songe.models import registry


def test_old_written_defaults_follow_the_preservation_recipe(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        "config_schema = 7\nresponse_tokens = 128\nretention_weight = 1.0\ncontrast_kl_only = false\n",
        encoding="utf-8",
    )
    config = Config.load(tmp_path)
    assert config.response_tokens == 384
    assert config.retention_weight == 4.0 and config.contrast_kl_only
    # A current explicit choice is not repeatedly upgraded on every load.
    path.write_text(path.read_text().replace("config_schema = 7", "config_schema = 8"), encoding="utf-8")
    explicit = Config.load(tmp_path)
    assert (explicit.response_tokens, explicit.retention_weight, explicit.contrast_kl_only) == (128, 1.0, False)


def test_old_explicit_short_context_keeps_a_valid_response_budget(tmp_path):
    (tmp_path / "config.toml").write_text(
        "config_schema = 7\nmax_sequence = 256\nresponse_tokens = 128\n",
        encoding="utf-8",
    )
    config = Config.load(tmp_path)
    assert (config.max_sequence, config.response_tokens) == (256, 128)
    config.validate()


@pytest.mark.parametrize("response,sequence,schema,expected", [
    (128, 1024, None, 384),
    (128, 256, None, 128),
    (256, 1024, None, 256),
    (128, 1024, 8, 128),
])
def test_old_model_response_default_remeasures_without_losing_choices(tmp_path, response, sequence, schema, expected):
    store = Store(tmp_path)
    config = Config(max_sequence=1024)
    registry.register(config, store, "local-model", legacy=True)
    row = registry.find(store, "local-model")
    saved = row["config"] | {"response_tokens": response, "max_sequence": sequence, "calibration_available": True}
    saved.pop("recipe_schema", None)
    if schema is not None:
        saved["recipe_schema"] = schema
    with store.connect() as db:
        db.execute("UPDATE models SET config=? WHERE id=?", (json.dumps(saved), "local-model"))
    policy, _, ignored = registry.model_config_with_keys(config, store, "local-model")
    assert policy.response_tokens == expected
    assert policy.calibration_available is (expected == response)
    assert "recipe_schema" not in ignored
    policy.validate()
    # Saving a deliberate per-model choice makes the migration one-time.
    registry.save_config(replace(policy, response_tokens=128), store)
    assert registry.model_config(config, store, "local-model").response_tokens == 128
