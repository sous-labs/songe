import json
import sys
from pathlib import Path
from types import SimpleNamespace

from songe.models import discovery
from tests.crossplatform_helpers import write_gguf


def _write_ollama_model(root: Path, digest_hex: str, name: str = "demo") -> Path:
    blob = root / "blobs" / f"sha256-{digest_hex}"
    blob.parent.mkdir(parents=True, exist_ok=True)
    write_gguf(blob)
    manifest = root / "manifests/registry.ollama.ai/library" / name / "latest"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": f"sha256:{digest_hex}",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return blob


def test_lmstudio_downloads_ignores_blank_env_vars(tmp_path, monkeypatch):
    home = tmp_path / "home"
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    win_library = tmp_path / "win-models"
    win_settings = home / "AppData/Roaming/LM Studio/settings.json"
    win_settings.parent.mkdir(parents=True)
    win_settings.write_text(
        json.dumps({"downloadsFolder": str(win_library)}), encoding="utf-8"
    )
    monkeypatch.setenv("APPDATA", "")
    assert discovery.lmstudio_downloads(home=home, os_name="win32") == win_library

    linux_library = tmp_path / "linux-models"
    linux_settings = home / ".config/LM Studio/settings.json"
    linux_settings.parent.mkdir(parents=True)
    linux_settings.write_text(
        json.dumps({"downloadsFolder": str(linux_library)}), encoding="utf-8"
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", "   ")
    assert discovery.lmstudio_downloads(home=home, os_name="linux") == linux_library


def test_ollama_ignores_blank_ollama_models_env_var(tmp_path, monkeypatch):
    home = tmp_path / "home"
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    home_blob = _write_ollama_model(home / ".ollama/models", "a" * 64, "home-model")
    monkeypatch.setenv("OLLAMA_MODELS", "")
    found = discovery.ollama(home=home)
    assert [(r.serving_id, r.path) for r in found] == [("home-model:latest", home_blob)]

    # On Linux, blank OLLAMA_MODELS must still allow the system service fallback.
    empty_home = tmp_path / "empty-home"
    empty_home.mkdir()
    svc_home = tmp_path / "svc-ollama"
    svc_blob = _write_ollama_model(svc_home / ".ollama/models", "b" * 64, "svc-model")
    monkeypatch.setenv("OLLAMA_MODELS", "   ")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: empty_home))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(
        sys.modules,
        "pwd",
        SimpleNamespace(getpwnam=lambda user: SimpleNamespace(pw_dir=str(svc_home))),
    )
    found_svc = discovery.ollama()
    assert [(r.serving_id, r.path) for r in found_svc] == [
        ("svc-model:latest", svc_blob)
    ]


def test_cached_path_ignores_blank_hf_env_vars(tmp_path, monkeypatch):
    hf_home = tmp_path / "hf"
    rev1 = hf_home / "hub/models--org--model/snapshots/rev1"
    (hf_home / "hub/models--org--model/refs").mkdir(parents=True)
    (hf_home / "hub/models--org--model/refs/main").write_text("rev1", encoding="utf-8")
    rev1.mkdir(parents=True)
    monkeypatch.setenv("HF_HUB_CACHE", "")
    monkeypatch.setenv("HF_HOME", str(hf_home))
    assert discovery._cached_path("org/model") == rev1

    fake_home = tmp_path / "fake-home"
    rev2 = fake_home / ".cache/huggingface/hub/models--org--model/snapshots/rev2"
    (fake_home / ".cache/huggingface/hub/models--org--model/refs").mkdir(parents=True)
    (fake_home / ".cache/huggingface/hub/models--org--model/refs/main").write_text(
        "rev2", encoding="utf-8"
    )
    rev2.mkdir(parents=True)
    monkeypatch.setenv("HF_HUB_CACHE", "   ")
    monkeypatch.setenv("HF_HOME", "")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    assert discovery._cached_path("org/model") == rev2
