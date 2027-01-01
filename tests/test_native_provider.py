"""codex-lb-native through a real Hermes checkout. Skipped by the standalone runner."""

import json
import logging
import os
import shutil
import socket
import sys
import threading
import urllib.request
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

manifest = pytest.importorskip("hermes_cli.plugins_manifest", reason="needs HERMES_SRC")
if not hasattr(manifest, "companion_providers"):
    pytest.skip("needs Hermes with provides_model_providers", allow_module_level=True)

URL = "http://lb.test:2455/v1"


def _make_usage_server():
    """Start a local HTTP server whose response can be reconfigured per test."""
    state = {
        "status": 200,
        "body": b"{}",
        "headers": {"Content-Type": "application/json"},
        "chunked": False,
        "delay_event": None,
        "requests": [],
    }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler hook
            state["requests"].append((self.command, self.path, dict(self.headers)))
            event = state["delay_event"]
            if event is not None:
                event.wait(timeout=5.0)
            body = state["body"]
            self.send_response(state["status"])
            headers = dict(state["headers"])
            if state["chunked"]:
                headers["Transfer-Encoding"] = "chunked"
            else:
                headers.setdefault("Content-Length", str(len(body)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                if state["chunked"]:
                    chunk_size = 65536
                    for start in range(0, len(body), chunk_size):
                        piece = body[start : start + chunk_size]
                        self.wfile.write(f"{len(piece):x}\r\n".encode("ascii") + piece + b"\r\n")
                    self.wfile.write(b"0\r\n\r\n")
                else:
                    self.wfile.write(body)
                self.wfile.flush()
            except OSError:
                pass

        def log_message(self, format, *args):  # noqa: A002 - BaseHTTPRequestHandler signature
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, state


@pytest.fixture
def usage_server():
    server, thread, state = _make_usage_server()
    base_url = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        yield base_url, state
    finally:
        if state["delay_event"] is not None:
            state["delay_event"].set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


@pytest.fixture
def native_profile(tmp_path, monkeypatch):
    from providers import get_provider_profile

    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    shutil.copytree(Path(os.environ["CODEX_LB_PLUGIN_DIR"]), home / "plugins/codex-lb")
    (home / "config.yaml").write_text(json.dumps({"plugins": {"enabled": ["codex-lb"]}}))
    profile = get_provider_profile("codex-lb-native")
    assert profile is not None
    return profile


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


def test_account_usage_policy(native_profile):
    from agent.account_usage import declared_account_usage_policy

    raw = native_profile.account_usage_policy()
    assert raw["display_mode"] == "persistent"
    assert raw["fetch_mode"] == "background"
    assert raw["precision"] == 0
    assert isinstance(raw["summary_label"], str) and raw["summary_label"].strip()

    normalized = declared_account_usage_policy("codex-lb-native")
    assert normalized is not None
    assert normalized["display_mode"] == "persistent"
    assert normalized["fetch_mode"] == "background"
    assert normalized["precision"] == 0
    assert normalized["show_unavailable"] is True
    assert normalized["summary_label"] == raw["summary_label"]


def test_fetch_account_usage_both_windows_and_secrets_resolution(native_profile, usage_server, monkeypatch):
    base_url, state = usage_server
    state["body"] = json.dumps({"account_pool_usage": {"primary": 75, "secondary": 60.5}}).encode()
    monkeypatch.setenv("CODEX_LB_PLUGIN_API_KEY", "dummy-plugin-key-never-use")
    monkeypatch.setenv("CODEX_LB_NATIVE_API_KEY", "dummy-inference-key-123")
    monkeypatch.setenv("CODEX_LB_NATIVE_BASE_URL", base_url)

    usage = native_profile.fetch_account_usage()
    assert usage is not None
    assert usage.provider == "codex-lb-native"
    assert usage.unavailable_reason == ""
    assert len(usage.windows) == 2
    assert usage.windows[0].label == "5-hour"
    assert usage.windows[0].used_percent == 25.0
    assert usage.windows[0].reset_at is None
    assert usage.windows[0].scope == "account"
    assert usage.windows[1].label == "Weekly"
    assert usage.windows[1].used_percent == 39.5
    assert usage.windows[1].reset_at is None
    assert usage.windows[1].scope == "account"

    assert len(state["requests"]) == 1
    method, path, headers = state["requests"][0]
    assert method == "GET"
    assert path == "/v1/usage"
    assert headers.get("Authorization") == "Bearer dummy-inference-key-123"


def test_fetch_account_usage_never_uses_plugin_api_key(native_profile, usage_server, monkeypatch):
    base_url, state = usage_server
    state["body"] = json.dumps({"account_pool_usage": {"primary": 50, "secondary": 50}}).encode()
    monkeypatch.setenv("CODEX_LB_PLUGIN_API_KEY", "dummy-plugin-key-only")
    monkeypatch.delenv("CODEX_LB_NATIVE_API_KEY", raising=False)
    monkeypatch.setenv("CODEX_LB_NATIVE_BASE_URL", base_url)

    assert native_profile.fetch_account_usage() is None
    assert state["requests"] == []

    monkeypatch.setenv("CODEX_LB_NATIVE_API_KEY", "dummy-native-key-only")
    usage = native_profile.fetch_account_usage()
    assert usage is not None and len(usage.windows) == 2
    assert len(state["requests"]) == 1
    assert state["requests"][0][2].get("Authorization") == "Bearer dummy-native-key-only"


def test_fetch_account_usage_weekly_only(native_profile, usage_server):
    base_url, state = usage_server
    state["body"] = json.dumps({"account_pool_usage": {"primary": None, "secondary": 83}}).encode()

    usage = native_profile.fetch_account_usage(base_url=base_url, api_key="dummy-key")
    assert usage is not None
    assert usage.unavailable_reason == ""
    assert len(usage.windows) == 1
    assert usage.windows[0].label == "Weekly"
    assert usage.windows[0].used_percent == 17.0
    assert usage.windows[0].reset_at is None


def test_fetch_account_usage_zero_and_full_remaining(native_profile, usage_server):
    base_url, state = usage_server
    state["body"] = json.dumps({"account_pool_usage": {"primary": 0, "secondary": 100}}).encode()

    usage = native_profile.fetch_account_usage(base_url=base_url, api_key="dummy-key")
    assert usage is not None
    assert usage.unavailable_reason == ""
    assert [(w.label, w.used_percent, w.reset_at) for w in usage.windows] == [
        ("5-hour", 100.0, None),
        ("Weekly", 0.0, None),
    ]


@pytest.mark.parametrize(
    "raw_body",
    [
        b'{"account_pool_usage": {"primary": null, "secondary": null}}',
        b"{}",
        b'{"account_pool_usage": null}',
        b'{"account_pool_usage": []}',
        b"[]",
        b"not json",
        b'{"account_pool_usage": {"primary": "50", "secondary": 80}}',
        b'{"account_pool_usage": {"primary": true, "secondary": 80}}',
        b'{"account_pool_usage": {"primary": false, "secondary": 80}}',
        b'{"account_pool_usage": {"primary": -1, "secondary": 80}}',
        b'{"account_pool_usage": {"primary": 101, "secondary": 80}}',
        b'{"account_pool_usage": {"primary": NaN, "secondary": 80}}',
        b'{"account_pool_usage": {"primary": Infinity, "secondary": 80}}',
        b'{"account_pool_usage": {"primary": 1e400, "secondary": 80}}',
        (f'{{"account_pool_usage": {{"primary": {10**400}, "secondary": 80}}}}').encode(),
    ],
)
def test_fetch_account_usage_unavailable_on_null_missing_or_bad_types(native_profile, usage_server, raw_body):
    base_url, state = usage_server
    state["body"] = raw_body

    usage = native_profile.fetch_account_usage(base_url=base_url, api_key="dummy-key")
    assert usage is not None
    assert usage.windows == ()
    assert usage.unavailable_reason


@pytest.mark.parametrize("status", [401, 403, 404, 500])
def test_fetch_account_usage_http_errors(native_profile, usage_server, status):
    base_url, state = usage_server
    state["status"] = status
    state["body"] = b'{"error": "denied"}'

    usage = native_profile.fetch_account_usage(base_url=base_url, api_key="dummy-key")
    assert usage is not None
    assert usage.windows == ()
    assert f"HTTP {status}" in usage.unavailable_reason


def test_fetch_account_usage_timeout(native_profile, usage_server, monkeypatch):
    base_url, state = usage_server
    state["delay_event"] = threading.Event()
    state["body"] = b'{"account_pool_usage": {"secondary": 50}}'  # a late but good reply must not count
    mod = sys.modules[type(native_profile).__module__]
    monkeypatch.setattr(mod, "_USAGE_TIMEOUT", 0.15)

    usage = native_profile.fetch_account_usage(base_url=base_url, api_key="dummy-key")
    assert usage is not None
    assert usage.windows == ()
    assert usage.unavailable_reason


@pytest.mark.parametrize("chunked", [False, True])
def test_fetch_account_usage_oversized_body(native_profile, usage_server, chunked):
    base_url, state = usage_server
    state["chunked"] = chunked
    state["body"] = b"{" + b" " * (1 << 20) + b"}"

    usage = native_profile.fetch_account_usage(base_url=base_url, api_key="dummy-key")
    assert usage is not None
    assert usage.windows == ()
    assert "large" in usage.unavailable_reason.lower()


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_fetch_account_usage_refuses_redirect_to_another_host(native_profile, usage_server, status):
    base_url, state = usage_server
    trap_server, trap_thread, trap_state = _make_usage_server()
    try:
        trap_url = f"http://127.0.0.1:{trap_server.server_port}/steal"
        state["status"] = status
        state["headers"] = {"Location": trap_url}
        state["body"] = b""

        usage = native_profile.fetch_account_usage(base_url=base_url, api_key="secret-redirect-key")
        assert usage is not None
        assert usage.windows == ()
        assert f"HTTP {status}" in usage.unavailable_reason
        assert trap_state["requests"] == []
    finally:
        trap_server.shutdown()
        trap_server.server_close()
        trap_thread.join(timeout=5.0)


def test_fetch_account_usage_placeholder_url_makes_no_request(native_profile, usage_server, monkeypatch):
    base_url, state = usage_server
    state["body"] = json.dumps({"account_pool_usage": {"primary": 90, "secondary": 80}}).encode()
    live = native_profile.fetch_account_usage(base_url=base_url, api_key="dummy-key")
    assert live is not None and len(live.windows) == 2

    mod = sys.modules[type(native_profile).__module__]
    opened = []
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", lambda self, *a, **kw: opened.append(a))

    monkeypatch.setenv("CODEX_LB_NATIVE_API_KEY", "dummy-key")
    monkeypatch.delenv("CODEX_LB_NATIVE_BASE_URL", raising=False)
    assert native_profile.fetch_account_usage() is None
    assert native_profile.fetch_account_usage(base_url=mod.NO_URL, api_key="dummy-key") is None
    assert native_profile.fetch_account_usage(base_url=mod.NO_URL + "/", api_key="dummy-key") is None
    assert opened == []


def test_fetch_account_usage_never_leaks_key_or_url_in_logs_or_errors(
    native_profile, usage_server, monkeypatch, caplog
):
    from agent.account_usage import fetch_account_usage

    base_url, state = usage_server
    secret_key = "secret-native-key-sentinel-98765"
    url_sentinel = "secret-path-sentinel-54321"
    body_sentinel = "secret-body-sentinel-11111"
    custom_base = base_url.replace("/v1", f"/{url_sentinel}/v1")

    monkeypatch.setenv("CODEX_LB_NATIVE_API_KEY", secret_key)
    monkeypatch.setenv("CODEX_LB_NATIVE_BASE_URL", custom_base)

    # Grab a closed local port for a guaranteed connection-refused transport failure.
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]
    dead_base = f"http://127.0.0.1:{closed_port}/{url_sentinel}/v1"

    errors: list[BaseException] = []
    reasons: list[str] = []
    with caplog.at_level(logging.DEBUG):
        for status, headers, body in (
            (401, {}, f"{secret_key} {custom_base} {body_sentinel}".encode()),
            (500, {}, f"{secret_key} {body_sentinel}".encode()),
            (302, {"Location": f"http://127.0.0.1:{closed_port}/other"}, b""),
            (200, {}, f"bad-json-{secret_key}-{body_sentinel}".encode()),
        ):
            state["status"] = status
            state["headers"] = headers
            state["body"] = body
            snap = fetch_account_usage("codex-lb-native", on_error=errors.append)
            assert snap is not None and not snap.available
            reasons.append(snap.unavailable_reason or "")

        dead_snap = fetch_account_usage(
            "codex-lb-native", base_url=dead_base, api_key=secret_key, on_error=errors.append
        )
        assert dead_snap is not None and not dead_snap.available
        reasons.append(dead_snap.unavailable_reason or "")

    combined = "\n".join([caplog.text, *reasons, *(str(exc) for exc in errors)])
    for sentinel in (secret_key, url_sentinel, body_sentinel, custom_base, dead_base):
        assert sentinel not in combined


def test_picker_row_shows_persistent_pool_usage_and_unavailable(native_profile, usage_server, monkeypatch):
    from agent import account_usage_cache as cache
    from hermes_cli import inventory

    base_url, state = usage_server
    state["body"] = json.dumps({"account_pool_usage": {"primary": 80, "secondary": 65}}).encode()
    monkeypatch.setenv("CODEX_LB_NATIVE_API_KEY", "dummy-picker-key-1")
    monkeypatch.setenv("CODEX_LB_NATIVE_BASE_URL", base_url)

    for thread in cache.refresh_account_usage_async(["codex-lb-native"]):
        thread.join(timeout=5.0)
    row = {"slug": "codex-lb-native", "authenticated": True}
    inventory._apply_usage([row])
    usage = row["usage"]
    assert usage["display_mode"] == "persistent"
    assert usage["precision"] == 0
    assert usage["summary_label"]
    assert usage["windows"] == [
        {"label": "5-hour", "used_percent": 20.0, "resets_at": None, "scope": "account"},
        {"label": "Weekly", "used_percent": 35.0, "resets_at": None, "scope": "account"},
    ]

    state["status"] = 500
    state["body"] = b"{}"
    cache._last_try.clear()
    for thread in cache.refresh_account_usage_async(["codex-lb-native"]):
        thread.join(timeout=5.0)
    row_after = {"slug": "codex-lb-native", "authenticated": True}
    inventory._apply_usage([row_after])
    assert row_after["usage"]["unavailable"] is True
    assert "windows" not in row_after["usage"]


def test_picker_variants_switch_validate_and_leave_side_calls_as_they_were(tmp_path, monkeypatch):
    # Some Hermes modules run its startup check on import, which can update the checkout under test.
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "1")
    from agent.compaction.attempt import resolve_model_threshold
    from agent.model_metadata import get_model_context_length
    from hermes_cli import models
    from hermes_cli.model_switch import _config_declares_model
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from providers import get_provider_profile

    base, name = "gpt-6.3-astra", "codex-lb-native"
    fast, large = f"{base}-fast", f"{base}-900k"
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    shutil.copytree(Path(os.environ["CODEX_LB_PLUGIN_DIR"]), home / "plugins/codex-lb")
    providers = {name: {"models": {fast: {}, large: {}}}}  # from the README
    (home / "config.yaml").write_text(json.dumps({"plugins": {"enabled": ["codex-lb"]}, "providers": providers}))
    monkeypatch.setenv("CODEX_LB_NATIVE_API_KEY", "dummy-native-key-0001")
    monkeypatch.setenv("CODEX_LB_NATIVE_BASE_URL", URL)

    route = resolve_runtime_provider(requested=name)  # that entry doesn't replace the provider
    assert (route["provider"], route["base_url"], route["api_key"]) == (name, URL, "dummy-native-key-0001")
    profile = get_provider_profile(name)
    # Desktop finds the switches by these ids, next to the base id.
    assert models.merge_profile_catalog(name, profile, [base, "other"]) == [base, fast, large, "other"]
    assert all(_config_declares_model(model, name, URL, providers, None) for model in (fast, large))
    # Typing a bare id in another provider's session must not land here, and nothing defaults to a variant.
    assert models.static_catalog(name) == []

    thresholds = {f"{name}:{base}": 0.27, f"{name}:{large}": 0.85}
    window = {model: get_model_context_length(model, base_url=URL, provider=name) for model in (fast, large)}
    trigger = {m: round(size * resolve_model_threshold(m, thresholds, 0.5, name)) for m, size in window.items()}
    assert trigger == {fast: 243_000, large: 765_000}
    assert resolve_model_threshold(base, thresholds, 0.5, name) == 0.27

    # Main turns: Hermes chooses the reasoning field before the plugin restores the real id.
    from agent.transports.codex import ResponsesApiTransport

    def reasoning(model, config):
        kwargs = ResponsesApiTransport().build_kwargs(
            model, [{"role": "user", "content": "hi"}], [], provider=name, base_url=URL, reasoning_config=config
        )
        return kwargs.get("reasoning")

    assert reasoning(base, {"enabled": True, "effort": "max"})["effort"] == "max"
    for config in ({"enabled": True, "effort": "max"}, {"enabled": False}, None):
        assert reasoning(fast, config) == reasoning(large, config) == reasoning(base, config)

    # Titles, compaction summaries and image descriptions take the model id and reasoning from this hook.
    def extras(model, reasoning=None):
        return profile.build_api_kwargs_extras(reasoning_config=reasoning, model=model, base_url=URL)

    assert extras(fast) == extras(large) == ({}, {"model": base})
    assert extras(base) == extras("gpt-x-fast") == ({}, {})
    for given, sent in (
        ({"effort": "high"}, {"enabled": True, "effort": "high"}),
        ({"enabled": True}, {"enabled": True, "effort": "medium"}),
        ({"enabled": False}, {"enabled": False}),
    ):
        assert extras(base, given) == ({"reasoning": sent}, {})


def test_gateway_model_list_decides_what_each_model_can_do(tmp_path, monkeypatch, usage_server):
    """Without this, images are dropped, "max" is lowered and ids the gateway doesn't have are offered."""
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "1")
    from agent.auxiliary_client import _build_call_kwargs, _responses_fields_from_extra_body
    from agent.image_routing import decide_image_input_mode
    from agent.media_input import decide_media_input_mode
    from agent.model_metadata import get_model_context_length
    from agent.transports.codex import ResponsesApiTransport
    from hermes_cli.models import probe_profile_catalog
    from providers import get_provider_profile

    url, state = usage_server
    name, key = "codex-lb-native", "dummy-catalog-key-0001"
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    shutil.copytree(Path(os.environ["CODEX_LB_PLUGIN_DIR"]), home / "plugins/codex-lb")
    monkeypatch.setenv("CODEX_LB_NATIVE_API_KEY", key)
    monkeypatch.setenv("CODEX_LB_NATIVE_BASE_URL", url)
    switches = ("gpt-6.3-astra-fast", "gpt-6.2-sol-fast", "gpt-6.2-sol-ultrafast", "gpt-6.1-sol-fast")
    config = {
        "plugins": {"enabled": ["codex-lb"]},
        "providers": {name: {"models": {**{model: {} for model in switches}, "gpt-9": {"supports_audio": True}}}},
    }
    (home / "config.yaml").write_text(json.dumps(config))

    def row(model, inputs, window, efforts, tiers=()):
        return {"id": model, "supports_reasoning": bool(efforts), "metadata": {
            "input_modalities": inputs, "context_window": window, "service_tiers": [{"id": tier} for tier in tiers],
            "supported_reasoning_levels": [{"effort": effort} for effort in efforts]}}

    def sent(model, effort):
        kwargs = ResponsesApiTransport().build_kwargs(
            model, [{"role": "user", "content": "hi"}], [], provider=name, base_url=url,
            reasoning_config={"enabled": True, "effort": effort})
        return (kwargs.get("reasoning") or {}).get("effort")

    levels = ["low", "high", "xhigh", "max", "ultra", "persistent"]
    state["body"] = json.dumps({"data": [
        row("gpt-6.2-sol", ["text", "image"], 500_000, levels, ("priority", "ultrafast")),
        row("gpt-6.1-sol", ["text", "image"], 500_000, levels),  # no priority tier: no Fast switch
        row("gpt-9", ["text", "image", "audio"], 640_000, ["low", "max", "later"], ("priority",)),
        row("words-only", ["text"], 64_000, []),
        {"id": "no-facts", "metadata": {"input_modalities": None, "supported_reasoning_levels": [{"effort": None}]}},
        "junk",
    ]}).encode()
    profile = get_provider_profile(name)
    listed = ["gpt-6.2-sol", "gpt-6.2-sol-fast", "gpt-6.2-sol-ultrafast", "gpt-6.1-sol", "gpt-9", "words-only",
              "no-facts"]
    assert probe_profile_catalog(name, profile, key, url) == listed  # no Astra: this key doesn't have it

    cfg = json.loads((home / "config.yaml").read_text())
    images = {model: decide_image_input_mode(name, model, cfg) for model in listed}
    assert images == {**dict.fromkeys(listed, "native"), "words-only": "text", "no-facts": "text"}
    # Hermes takes audio support from config, not from the provider.
    assert decide_media_input_mode("audio", name, "gpt-9", cfg, api_mode="codex_responses") == "native"
    assert get_model_context_length("gpt-6.2-sol-ultrafast", base_url=url, provider=name) == 500_000
    assert [sent("gpt-9", effort) for effort in ("max", "ultra", "persistent", "high")] == ["max", "max", "max", "low"]
    assert sent("gpt-6.2-sol-fast", "max") == "max" and sent("words-only", "max") is None
    assert sent("no-facts", "max") == "xhigh"  # nothing stated: what Hermes does by itself

    def side_call(model, effort):  # a compaction summary, as Hermes puts it on the wire
        call = _build_call_kwargs(name, model, [{"role": "user", "content": "hi"}], base_url=url, task="compression",
                                  reasoning_config={"enabled": True, "effort": effort})
        fields = _responses_fields_from_extra_body(
            call.get("extra_body"), call["model"], url, SimpleNamespace(is_codex_backend=False), False)
        return call["model"], (fields.get("reasoning") or {}).get("effort"), fields.get("service_tier")

    assert side_call("gpt-9", "high") == ("gpt-9", "low", None)
    assert side_call("words-only", "high") == ("words-only", None, None)
    assert side_call("gpt-6.2-sol-ultrafast", "high") == ("gpt-6.2-sol", "high", None)

    # The gateway being down keeps the last list; the saved copy has neither the key nor the address.
    state["status"] = 500
    assert probe_profile_catalog(name, profile, key, url) == listed
    saved = (home / "cache/codex-lb-native-models.json").read_text()
    assert key not in saved and url not in saved
    assert profile.fetch_models(api_key=key, base_url=profile.base_url) is None  # no gateway set: no request

    # Another key or gateway gets nothing from that list, and the first one still has it afterwards.
    for variable, other in (("CODEX_LB_NATIVE_API_KEY", "dummy-other-key"), ("CODEX_LB_NATIVE_BASE_URL", URL)):
        with monkeypatch.context() as changed:
            changed.setenv(variable, other)
            assert profile.fallback_models == ("gpt-6.3-astra", "gpt-6.3-astra-fast")
            assert "gpt-6.2-sol" not in profile.model_capabilities
            assert profile.supported_reasoning_efforts("gpt-9") is None
    assert list(profile.fallback_models) == listed

    # What the gateway takes away stays away, also when the list can't be saved or the key is refused.
    state["status"] = 200
    state["body"] = json.dumps({"data": [row("gpt-9", ["text"], 64_000, [])]}).encode()
    with monkeypatch.context() as readonly:
        readonly.setattr(Path, "replace", Mock(side_effect=PermissionError))
        assert probe_profile_catalog(name, profile, key, url) == ["gpt-9"]
    assert profile.model_capabilities["gpt-9"]["supports_vision"] is False
    state["status"] = 401
    assert not probe_profile_catalog(name, profile, key, url) and profile.model_capabilities == {}
