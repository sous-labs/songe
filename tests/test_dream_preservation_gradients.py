from dataclasses import replace

import pytest

from songe.config import Config
from tests.test_torch_backend import backend as backend
from tests.test_torch_backend import step as step

torch = pytest.importorskip("torch")


def test_default_contrast_has_no_sharpening_gradient_at_the_base(backend, step):
    defaults = Config()
    backend.config = replace(backend.config, retention_weight=defaults.retention_weight,
                             contrast_kl_only=defaults.contrast_kl_only)
    contrast = step | {"hindsight": [], "contrast": True,
                       "teacher_answer": {"content": "correct Answer", "finished": True}}
    loss, grads, count = backend.train_step(contrast)
    assert count > 0 and abs(loss) < 1e-6
    assert max(g.abs().max().item() for g in grads.values()) < 1e-6


def test_default_rehearsal_preserves_four_times_the_base_gradient(backend, step, monkeypatch):
    with torch.no_grad():
        for name, value in backend.model.named_parameters():
            if "lora_B" in name:
                value.fill_(0.07)
    monkeypatch.setattr(backend, "sample", lambda *a, **kw: ([7, 8, 9], "", None))
    sample = step | {"hindsight": []}
    backend.config.retention_weight = 1.0
    neutral, old_grads, _ = backend.train_step(sample)
    assert neutral > 1e-8
    backend.config.retention_weight = Config().retention_weight
    retained, new_grads, _ = backend.train_step(sample)
    assert retained == pytest.approx(4 * neutral, rel=2e-5, abs=1e-7)
    for name, gradient in old_grads.items():
        torch.testing.assert_close(new_grads[name], 4 * gradient, atol=3e-7, rtol=5e-4)
