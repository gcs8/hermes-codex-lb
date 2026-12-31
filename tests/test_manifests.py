"""Validate the metadata used to discover the plugin and its dashboard."""

import json
import os
from pathlib import Path

import yaml


def test_plugin_and_dashboard_manifests_agree():
    root = Path(os.environ["CODEX_LB_PLUGIN_DIR"])
    plugin = yaml.safe_load((root / "plugin.yaml").read_text())
    dashboard = json.loads((root / "dashboard/manifest.json").read_text())

    for key in ("name", "version"):
        assert isinstance(plugin[key], str) and plugin[key].strip()
        assert dashboard[key] == plugin[key]
    for value in (plugin["description"], dashboard["description"], dashboard["label"]):
        assert isinstance(value, str) and value.strip()
    assert plugin["manifest_version"] == 2
    assert plugin["api_version"] == 1
    assert dashboard["tab"]["path"] == "/" + plugin["name"]
    assert isinstance(dashboard["tab"]["hidden"], bool)
    assert (root / "dashboard" / dashboard["api"]).is_file()
    # Hermes rejects the whole plugin, middleware included, if a listed provider package is missing.
    for name in plugin["provides_model_providers"]:
        assert (root / name / "__init__.py").is_file()
        assert yaml.safe_load((root / name / "plugin.yaml").read_text())["kind"] == "model-provider"
