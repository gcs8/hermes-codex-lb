"""codex-lb-native through a real Hermes checkout. Skipped by the standalone runner."""

import json
import os
import shutil
from pathlib import Path

import pytest

manifest = pytest.importorskip("hermes_cli.plugins_manifest", reason="needs HERMES_SRC")
if not hasattr(manifest, "companion_providers"):
    pytest.skip("needs Hermes with provides_model_providers", allow_module_level=True)

URL = "http://lb.test:2455/v1"


def test_native_provider_uses_only_its_own_key_and_url(tmp_path, monkeypatch):
    from hermes_cli.auth import AuthError, resolve_provider
    from hermes_cli.runtime_provider import resolve_runtime_provider

    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    shutil.copytree(Path(os.environ["CODEX_LB_PLUGIN_DIR"]), home / "plugins/codex-lb")
    config = {
        "plugins": {"enabled": ["codex-lb"]},
        "providers": {"other": {"base_url": URL, "key_env": "OTHER_KEY", "api_mode": "chat_completions"}},
    }
    (home / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OTHER_KEY", "dummy-other-key-0001")
    monkeypatch.setenv("CODEX_LB_PLUGIN_API_KEY", "dummy-plugin-key-0001")

    with pytest.raises(AuthError, match="CODEX_LB_NATIVE_API_KEY"):
        resolve_runtime_provider(requested="codex-lb-native")

    monkeypatch.setenv("CODEX_LB_NATIVE_API_KEY", "dummy-native-key-0001")
    with pytest.raises(AuthError, match="CODEX_LB_NATIVE_BASE_URL"):  # refused before any request
        resolve_runtime_provider(requested="codex-lb-native")
    explicit = resolve_runtime_provider(requested="codex-lb-native", explicit_api_key="dummy-explicit-key-0001")
    assert explicit["base_url"].endswith(".invalid/v1")

    monkeypatch.setenv("CODEX_LB_NATIVE_BASE_URL", URL)
    route = resolve_runtime_provider(requested="codex-lb-native")
    assert (route["base_url"], route["api_key"], route["api_mode"]) == (URL, "dummy-native-key-0001", "codex_responses")
    assert resolve_runtime_provider(requested="other")["api_key"] == "dummy-other-key-0001"
    with pytest.raises(AuthError):  # a key alone never makes it the automatic provider
        resolve_provider("auto")
