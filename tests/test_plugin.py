"""Run standalone with tests/run.sh [pytest args], or use a Hermes checkout:

HERMES_SRC=/path/to/hermes-agent tests/run.sh [pytest args]
"""

from __future__ import annotations

import http.client
import importlib.util
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import types
import urllib.error
import urllib.request
from contextlib import closing
from contextvars import Context
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(os.environ.get("CODEX_LB_PLUGIN_DIR") or Path(__file__).resolve().parents[1])
BASE = "http://lb.test:2455/v1"


def _load_package():
    spec = importlib.util.spec_from_file_location(
        "codexlb_under_test", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["codexlb_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    mod = _load_package()
    core = mod.lbcore
    cfg = {"base_urls": [BASE], "default_fast": "off", "mode": "read_only"}
    monkeypatch.setattr(core, "settings", lambda: dict(cfg))
    monkeypatch.setattr(core, "api_key", lambda: "test-key")
    yield types.SimpleNamespace(mod=mod, core=core, cfg=cfg)
    for name in [k for k in sys.modules if k == "codexlb_under_test" or k.startswith("codexlb_under_test.")]:
        sys.modules.pop(name, None)


def _request():
    return {"model": "gpt-x", "input": [], "stream": True}


def test_request_untouched_when_fast_off(plugin):
    assert plugin.mod._on_llm_request(request=_request(), base_url=BASE, session_id="s1", api_call_count=1) is None


def test_fast_on_adds_priority_only_for_codex_lb(plugin):
    plugin.core.set_fast("s1", "on")
    out = plugin.mod._on_llm_request(request=_request(), base_url=BASE + "/", session_id="s1", api_call_count=1)
    assert out["request"]["service_tier"] == "priority"
    assert (
        plugin.mod._on_llm_request(
            request=_request(), base_url="https://api.openai.com/v1", session_id="s1", api_call_count=1
        )
        is None
    )


def test_existing_tier_is_respected(plugin):
    plugin.core.set_fast("s1", "on")
    req = {**_request(), "service_tier": "flex"}
    assert plugin.mod._on_llm_request(request=req, base_url=BASE, session_id="s1", api_call_count=1) is None


def test_fast_state_is_per_session(plugin):
    plugin.core.set_fast("s1", "on")
    assert plugin.mod._on_llm_request(request=_request(), base_url=BASE, session_id="s2", api_call_count=1) is None


def test_auto_opens_on_first_call_and_expires(plugin):
    core = plugin.core
    core.set_fast("s1", "auto")
    assert core.wants_priority("s1", api_call_count=2, now=1000.0) is False  # no window yet
    assert core.wants_priority("s1", api_call_count=1, now=1000.0) is True
    assert core.wants_priority("s1", api_call_count=3, now=1000.0 + core.AUTO_WINDOW_SECONDS - 1) is True
    assert core.wants_priority("s1", api_call_count=4, now=1000.0 + core.AUTO_WINDOW_SECONDS + 1) is False


def test_default_fast_applies_to_sessions_without_a_choice(plugin):
    plugin.cfg["default_fast"] = "on"
    assert plugin.core.wants_priority("fresh") is True
    plugin.core.set_fast("fresh", "off")
    assert plugin.core.wants_priority("fresh") is False


@pytest.mark.parametrize("new_count", [1, 4])
def test_auto_window_follows_turn_identity(plugin, monkeypatch, new_count):
    plugin.core.set_fast("s1", "auto")
    clock = Mock(side_effect=[1000, 1061, 1110, 1122, 1130])
    monkeypatch.setattr(plugin.core, "time", types.SimpleNamespace(time=clock))
    calls = [("a", 1), ("a", 1), ("a", 2), ("a", 3), ("b", new_count)]
    tiers = []
    for turn, count in calls:
        result = plugin.mod._on_llm_request(_request(), BASE, "s1", count, turn_id=turn)
        tiers.append(result and result["request"]["service_tier"])
    assert tiers == ["priority", None, None, None, "priority"]


def test_auto_window_clock_and_mode_changes(plugin):
    core = plugin.core
    core.set_fast("s1", "auto")
    assert core.wants_priority("s1", 1, now=1000)
    assert not core.wants_priority("s1", 2, now=999)
    core.set_fast("s1", "off")
    core.set_fast("s1", "auto")
    assert not core.wants_priority("s1", 2, now=1001)


@pytest.mark.parametrize("turn_id", [None, ""])
def test_auto_without_turn_identity(plugin, turn_id):
    core = plugin.core
    core.set_fast("s1", "auto")
    assert not core.wants_priority("s1", True, now=1000, turn_id=turn_id)
    assert core.wants_priority("s1", 1, now=1000, turn_id=turn_id)
    assert core.wants_priority("s1", 1, now=1059, turn_id=turn_id)
    assert not core.wants_priority("s1", 2, now=1060, turn_id=turn_id)
    assert core.wants_priority("s1", 1, now=1061, turn_id=turn_id)


def test_existing_turn_window_migrates(plugin):
    from plugins.plugin_storage import plugin_db

    with closing(plugin_db(plugin.core.PLUGIN_ID, "state.db")) as conn, conn:
        conn.execute("CREATE TABLE turn_window (session_id TEXT PRIMARY KEY, opened_at REAL NOT NULL)")
        conn.execute("INSERT INTO turn_window VALUES ('s1', 1000)")
    with closing(plugin.core._db()) as conn:
        assert conn.execute("SELECT opened_at, turn_id FROM turn_window").fetchone() == (1000, "")
    plugin.core.set_fast("s1", "auto")
    assert plugin.core.wants_priority("s1", 2, now=1059)
    assert plugin.core.wants_priority("s1", 2, now=1061, turn_id="new")


def test_current_turn_can_be_checked_with_a_read_only_connection(plugin, monkeypatch):
    core = plugin.core
    core.set_fast("s1", "auto")
    assert core.wants_priority("s1", 1, now=1000, turn_id="a")
    open_db = core._db

    def read_only_db():
        conn = open_db()
        conn.execute("PRAGMA query_only=ON")
        return conn

    monkeypatch.setattr(core, "_db", read_only_db)
    assert core.wants_priority("s1", 1, now=1059, turn_id="a")
    assert not core.wants_priority("s1", 1, now=1060, turn_id="a")


def test_disabling_fast_during_request_clears_window(plugin, monkeypatch):
    core = plugin.core
    core.set_fast("s1", "auto")
    get_fast = core.get_fast

    def disable_after_read(session_id):
        previous = get_fast(session_id)
        core.set_fast(session_id, "off")
        return previous

    with monkeypatch.context() as patch:
        patch.setattr(core, "get_fast", disable_after_read)
        assert not core.wants_priority("s1", 1, now=1000, turn_id="a")
    core.set_fast("s1", "auto")
    assert not core.wants_priority("s1", 2, now=1001)


def test_execution_records_served_tier(plugin):
    served = types.SimpleNamespace(service_tier="default")
    req = {**_request(), "service_tier": "priority"}
    result = plugin.mod._on_llm_execution(request=req, next_call=lambda r: served, base_url=BASE, session_id="s1")
    assert result is served
    summary = plugin.core.tier_summary("s1")
    assert summary["priority_requested"] == 1 and summary["priority_reported"] == 0
    assert summary["priority_reported_other"] == 1 and summary["priority_unreported"] == 0
    assert "downgraded" not in summary
    assert summary["last"]["served"] == "default"


def test_tier_summary_separates_other_tier_from_missing_tier(plugin):
    core = plugin.core
    core.record_tier("s1", "priority", "priority")
    core.record_tier("s1", "priority", "default")
    core.record_tier("s1", "priority", "default")
    core.record_tier("s1", "priority", None)  # response carried no tier
    core.record_tier("s1", None, "default")  # fast off: not counted
    summary = core.tier_summary("s1")
    assert summary["priority_requested"] == 4
    assert summary["priority_reported"] == 1
    assert summary["priority_reported_other"] == 2
    assert summary["priority_unreported"] == 1


def test_status_text_does_not_call_reported_default_a_failure(plugin):
    plugin.core.set_fast("s1", "on")
    plugin.core.record_tier("s1", "priority", "default")
    plugin.core.record_tier("s1", "priority", None)
    text = plugin.mod._status_text("s1")
    assert "downgraded" not in text and "served every priority request" not in text
    assert "reported tier for 2 priority request(s): 1 default, 1 none" in text
    assert "reports default even when fast is applied" in text


def test_execution_ignores_other_providers(plugin):
    plugin.mod._on_llm_execution(
        request=_request(), next_call=lambda r: object(), base_url="https://x/v1", session_id="s1"
    )
    assert plugin.core.tier_summary()["counts"] == []


def test_execution_never_fails_the_call_when_recording_breaks(plugin, monkeypatch):
    monkeypatch.setattr(plugin.core, "record_tier", lambda *a: (_ for _ in ()).throw(RuntimeError("db gone")))
    sentinel = object()
    assert plugin.mod._on_llm_execution(request=_request(), next_call=lambda r: sentinel, base_url=BASE) is sentinel


def test_lbfast_command(plugin, monkeypatch):
    monkeypatch.setattr(plugin.mod, "_session_id", lambda: "s9")
    assert "on for this session" in plugin.mod._lbfast("on")
    assert plugin.core.get_fast("s9") == "on"
    assert "fast mode: on" in plugin.mod._lbfast("status")
    assert plugin.mod._lbfast("bogus").startswith("Usage:")


@pytest.mark.parametrize("failure", [sqlite3.OperationalError, OSError])
@pytest.mark.parametrize("source", ["settings", "_db"])
def test_middleware_preserves_request_and_result_on_error(plugin, monkeypatch, failure, source):
    broken = Mock(side_effect=failure())
    monkeypatch.setattr(plugin.core, source, broken)
    req = _request()
    assert plugin.mod._on_llm_request(req, BASE, "s1") is None
    next_call = Mock()
    assert plugin.mod._on_llm_execution(req, next_call, BASE, "s1") is next_call.return_value
    next_call.assert_called_once_with(req)
    assert broken.call_count == 2


@pytest.mark.parametrize("config", [
    "bad",
    {"plugins": "bad"},
    {"plugins": {"entries": {"codex-lb": {"settings": {"base_urls": True}}}}},
])
def test_malformed_config_leaves_provider_alone(config, monkeypatch, tmp_path):
    from hermes_cli import config as config_module

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(config_module, "load_config_readonly", lambda: config)
    mod = _load_package()
    try:
        assert mod.lbcore.base_urls() == []
        req = _request()
        next_call = Mock()
        assert mod._on_llm_request(req, BASE, "s1") is None
        assert mod._on_llm_execution(req, next_call, BASE, "s1") is next_call.return_value
        next_call.assert_called_once_with(req)
        assert mod.lbcore.tier_summary("s1")["counts"] == []
    finally:
        for name in [k for k in sys.modules if k == "codexlb_under_test" or k.startswith("codexlb_under_test.")]:
            sys.modules.pop(name, None)


@pytest.mark.parametrize("value", [True, 1, {BASE: True}])
def test_base_urls_rejects_invalid_shapes(plugin, value):
    assert plugin.core.base_urls({"base_urls": value}) == []


@pytest.mark.parametrize(("top", "extra", "expected"), [
    (None, {"service_tier": "flex"}, "flex"),
    ("priority", types.MappingProxyType({"service_tier": "flex"}), "flex"),
    ("flex", {"service_tier": None}, "none"),
    ("flex", "unused", "flex"),
])
def test_middleware_respects_requested_tier(plugin, top, extra, expected):
    plugin.core.set_fast("s1", "on")
    req = {**_request(), "service_tier": top, "extra_body": extra}
    assert plugin.mod._on_llm_request(req, BASE, "s1") is None
    plugin.mod._on_llm_execution(req, lambda r: object(), BASE, "s1")
    assert plugin.core.tier_summary("s1")["last"]["requested"] == expected


def test_lbfast_default_and_unavailable_storage(plugin, monkeypatch):
    monkeypatch.setattr(plugin.mod, "_session_id", lambda: "s1")
    assert "fast mode: off" in plugin.mod._lbfast()
    assert plugin.mod._lbfast(17).startswith("Usage:")
    monkeypatch.setattr(plugin.core, "_db", Mock(side_effect=sqlite3.OperationalError()))
    assert "unavailable" in plugin.mod._lbfast()
    assert "unavailable" in plugin.mod._lbfast("on")


# ── codex-lb client against a local fake ─────────────────────────────────────────


class _Fake:
    def __init__(self):
        self.calls = []
        self.usage_status = 200
        self.usage_payload = {
            "request_count": 3,
            "total_tokens": 100,
            "cached_input_tokens": 80,
            "total_cost_usd": 1.5,
            "limits": [],
            "upstream_limits": [],
            "account_pool_usage": {"primary": 72.0, "secondary": 40.5},
        }
        self.usage_raw = None
        self.credits_status = 200
        self.credits = [
            {
                "account_id": "acc1",
                "email": "someone@example.test",
                "redeem_id": "r1",
                "expiredAt": "2026-10-20T00:00:00Z",
            }
        ]
        self.post_status = 200
        self.post_payload = {"code": "ok", "windows_reset": 1, "redeemed_at": None}


def _serve(fake):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send_bytes(self, code, body):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send(self, code, payload):
            self._send_bytes(code, json.dumps(payload).encode())

        def do_GET(self):
            fake.calls.append(("GET", self.path, self.headers.get("Authorization")))
            if self.path == "/v1/usage":
                if fake.usage_raw is not None:
                    return self._send_bytes(fake.usage_status, fake.usage_raw)
                return self._send(fake.usage_status, fake.usage_payload)
            if self.path == "/v1/reset-credit":
                return self._send(fake.credits_status, fake.credits)
            self._send(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.calls.append(("POST", self.path, body))
            self._send(fake.post_status, fake.post_payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, thread


@pytest.fixture
def lb(plugin):
    fake = _Fake()
    srv, thread = _serve(fake)
    plugin.cfg["base_urls"] = [f"http://127.0.0.1:{srv.server_address[1]}/v1"]
    yield types.SimpleNamespace(fake=fake, core=plugin.core, cfg=plugin.cfg)
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=5)


def test_usage_maps_pool_and_sends_key(lb):
    u = lb.core.usage()
    assert u["pool_remaining_percent"] == {"primary": 72.0, "secondary": 40.5}
    assert u["requests"] == 3
    assert lb.fake.calls[0][2] == "Bearer test-key"


def test_reset_credits_mask_email(lb):
    credits = lb.core.reset_credits()
    assert credits[0]["account"] == "so…@example.test"
    assert "someone" not in json.dumps(credits)


def test_redeem_refused_in_read_only(lb):
    with pytest.raises(lb.core.CodexLbError) as err:
        lb.core.redeem("acc1", "r1")
    assert err.value.status == 403
    assert not [c for c in lb.fake.calls if c[0] == "POST"]


def test_redeem_in_read_write_posts_and_logs(lb):
    lb.cfg["mode"] = "read_write"
    out = lb.core.redeem("acc1", "r1")
    assert out["audit_logged"] is True
    assert out["account"] == "so…@example.test"
    assert ("POST", "/v1/reset-credit", {"account_id": "acc1", "redeem_id": "r1"}) in lb.fake.calls
    assert lb.core.redeem_history()[0]["ok"] is True


def test_redeem_unknown_credit_is_refused(lb):
    lb.cfg["mode"] = "read_write"
    with pytest.raises(lb.core.CodexLbError) as err:
        lb.core.redeem("acc1", "nope")
    assert err.value.status == 404


def test_missing_configuration_is_a_clear_error(plugin):
    plugin.cfg["base_urls"] = []
    with pytest.raises(plugin.core.CodexLbError, match="base URL"):
        plugin.core.usage()


@pytest.mark.parametrize(("configured", "canonical"), [
    ("HTTPS://LB.Example/TeamA/v1///", "https://lb.example/TeamA/v1"),
    ("https://lb.test:443/v1", "https://lb.test/v1"),
    ("http://lb.test:80/v1", "http://lb.test/v1"),
    ("http://[0:0:0:0:0:0:0:1]:2455/v1", "http://[::1]:2455/v1"),
])
def test_base_url_matches_equivalent_authority(plugin, configured, canonical):
    assert plugin.core.base_urls({"base_urls": configured}) == [canonical]
    assert plugin.core.is_codex_lb_url(configured, {"base_urls": [canonical]})


def test_base_url_matches_exact_path_case(plugin):
    cfg = {"base_urls": "https://LB.Example/TeamA/v1"}
    assert plugin.core.is_codex_lb_url("https://lb.example/TeamA/v1", cfg)
    assert not plugin.core.is_codex_lb_url("https://lb.example/teama/v1", cfg)


@pytest.mark.parametrize("url", [
    "file:///v1", "ftp://lb.test/v1", "data:,example", "https:///v1",
    "https://name@lb.test/v1", "http://lb.test/v1?", "http://lb.test/v1#",
    "http://lb.test/v1?q=1", "http://lb.test/v1#here", "http://lb.test:/v1",
    "http://lb.test:abc/v1", "http://lb.test:65536/v1", "http://[::1/v1",
    "http://[::1]extra/v1", "http://bad host.test/v1", "http://lb..test/v1",
    "http://lb.\ntest/v1", None,
])
def test_only_valid_http_bases_are_selected(plugin, url):
    plugin.cfg["base_urls"] = [url]
    assert plugin.core.base_urls() == []
    assert not plugin.core.is_codex_lb_url(url, plugin.cfg)
    with pytest.raises(plugin.core.CodexLbError, match="base URL"):
        plugin.core.usage()
    plugin.cfg["base_urls"].append(BASE)
    assert plugin.core.base_urls() == [BASE]


def test_requests_finish_at_the_configured_path(plugin):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            calls.append((self.command, self.path, self.headers.get("Authorization")))
            self.send_response(status if self.path == "/TeamA/v1/usage" else 204)
            self.send_header("Location", "/next")
            self.end_headers()

        do_POST = do_GET

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        plugin.cfg["base_urls"] = [f"http://127.0.0.1:{server.server_port}/TeamA/v1"]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for status in (300, 301, 302, 303, 307, 308):
                for method in ("GET", "POST"):
                    calls.clear()
                    body = {} if method == "POST" else None
                    with pytest.raises(plugin.core.CodexLbError) as err:
                        plugin.core._request(method, "/usage", body)
                    assert err.value.status == status
                    assert calls == [(method, "/TeamA/v1/usage", "Bearer test-key")]
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("size", [7, 8, 9])
def test_response_size_boundary(plugin, monkeypatch, size):
    stream = io.BytesIO(b"1".ljust(size))
    read = Mock(wraps=stream.read)
    monkeypatch.setattr(stream, "read", read)
    monkeypatch.setattr(plugin.core, "_MAX_BODY", 8)
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", Mock(return_value=stream))
    if size <= 8:
        assert plugin.core._request("GET", "/usage") == 1
    else:
        with pytest.raises(plugin.core.CodexLbError, match="^codex-lb response too large$"):
            plugin.core._request("GET", "/usage")
    read.assert_called_once_with(9)
    assert stream.closed


def test_transport_opens_only_http_and_https(plugin):
    assert set(plugin.core._HTTP_OPENER.handle_open) == {"http", "https"}


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirect_response_closes_at_headers(plugin, status):
    response = Mock()
    response.code = status
    response.info.return_value = {"Location": "/next"}
    handler = plugin.core._HTTP_OPENER.process_response["http"][0]
    with pytest.raises(plugin.core.CodexLbError) as err:
        handler.http_response(urllib.request.Request(BASE), response)  # noqa: S310 - fixed HTTP fixture
    assert err.value.status == status
    response.close.assert_called_once_with()
    response.read.assert_not_called()


@pytest.mark.parametrize("error", [http.client.IncompleteRead(b""), http.client.BadStatusLine("status")])
def test_protocol_errors_use_client_error(plugin, monkeypatch, error):
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", Mock(side_effect=error))
    with pytest.raises(plugin.core.CodexLbError, match=type(error).__name__):
        plugin.core.usage()


def test_request_construction_uses_client_error(plugin, monkeypatch):
    monkeypatch.setattr(urllib.request, "Request", Mock(side_effect=ValueError))
    with pytest.raises(plugin.core.CodexLbError, match="ValueError"):
        plugin.core.usage()


def test_http_error_closes_response(plugin, monkeypatch):
    stream = io.BytesIO()
    error = urllib.error.HTTPError(BASE, 403, "Forbidden", {}, stream)
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", Mock(side_effect=error))
    with pytest.raises(plugin.core.CodexLbError) as err:
        plugin.core.usage()
    assert err.value.status == 403
    assert stream.closed


def test_empty_session_has_its_own_summary(plugin, monkeypatch):
    core = plugin.core
    core.record_tier("s1", "priority", "priority")
    assert core.tier_summary("")["counts"] == []
    assert core.tier_summary("")["last"] is None
    assert core.tier_summary()["priority_requested"] == 1
    monkeypatch.setattr(plugin.mod, "_session_id", lambda: "")
    monkeypatch.setattr(plugin.mod, "_status_text", lambda *_: pytest.fail("status needs an active session"))
    for command in ("", "status"):
        assert plugin.mod._lbfast(command) == "No active session."


def test_session_id_uses_dispatcher_context(plugin, monkeypatch):
    monkeypatch.setenv("HERMES_SESSION_ID", "process")
    monkeypatch.setitem(sys.modules, "gateway.session_context", None)
    assert plugin.mod._session_id() == ""
    context = types.SimpleNamespace(get_session_env={"HERMES_SESSION_ID": "process"}.get)
    monkeypatch.setitem(sys.modules, "gateway.session_context", context)
    assert plugin.mod._session_id() == ""


def test_lbfast_uses_the_explicit_or_bound_session(plugin, monkeypatch):
    from gateway.session_context import scoped_current_session_id
    from hermes_cli.plugin_command_dispatch import invoke_plugin_command

    monkeypatch.setenv("HERMES_SESSION_ID", "other-session")
    fresh = Context()
    command = plugin.mod._lbfast
    assert fresh.run(plugin.mod._session_id) == ""
    with monkeypatch.context() as guard:
        guard.setattr(plugin.core, "_db", lambda: pytest.fail("Session storage requires an active session"))
        for arg in ("status", "on"):
            assert fresh.run(command, arg) == "No active session."

    assert "on for this session" in fresh.run(invoke_plugin_command, command, "on", session_id=" explicit-session ")
    assert "fast mode: on" in fresh.run(command, "status", session_id="explicit-session")
    with scoped_current_session_id("bound-session"):
        assert plugin.mod._session_id() == "bound-session"
        assert "fast mode: off" in command("status", session_id=None)
        assert "fast mode: on" in command("status", session_id="explicit-session")
        assert command("on", session_id=" ") == "No active session."
    assert plugin.core.get_fast("other-session") == "off"


def test_listed_credits_have_complete_identifiers(plugin, monkeypatch):
    rows = [
        {"account_id": 0, "redeem_id": " r "},
        {"account_id": " a ", "redeem_id": 0},
        {},
        {"redeem_id": "r"},
        {"account_id": "a"},
        {"account_id": None, "redeem_id": "r"},
        {"account_id": "a", "redeem_id": "  "},
    ]
    monkeypatch.setattr(plugin.core, "_request", lambda *args: rows)
    assert [(c["account_id"], c["redeem_id"]) for c in plugin.core.reset_credits()] == [("0", "r"), ("a", "0")]


@pytest.mark.parametrize(("account", "credit"), [(" ", "r"), ("a", ""), ("a" * 257, "r"), ("a", "r" * 257)])
def test_core_redeem_requires_valid_identifiers(plugin, monkeypatch, account, credit):
    plugin.cfg["mode"] = "read_write"
    monkeypatch.setattr(plugin.core, "_request", lambda *args: pytest.fail("validation must precede lookup"))
    with pytest.raises(plugin.core.CodexLbError) as err:
        plugin.core.redeem(account, credit)
    assert err.value.status == 400


def test_redeem_checks_current_mode_and_releases_credit(plugin, monkeypatch):
    core = plugin.core
    plugin.cfg["mode"] = "read_write"
    rows = [{"account_id": "a", "redeem_id": "r"}]

    def lookup(*args):
        assert args == ("GET", "/reset-credit")
        plugin.cfg["mode"] = "read_only"
        return rows

    monkeypatch.setattr(core, "_request", lookup)
    with pytest.raises(core.CodexLbError) as err:
        core.redeem("a", "r")
    assert err.value.status == 403

    plugin.cfg["mode"] = "read_write"
    monkeypatch.setattr(core, "_request", lambda method, *args: rows if method == "GET" else {"redeemed": True})
    assert core.redeem("a", "r")["result"] == {"redeemed": True}


@pytest.mark.parametrize("field", ["upstream_limits", "limits"])
def test_usage_returns_public_limit_fields(plugin, monkeypatch, field):
    public = {
        "limit_type": "credits",
        "limit_window": "5h",
        "max_value": 10,
        "current_value": 4,
        "remaining_value": 6,
        "source": "aggregate",
        "reset_at": "2026-01-01T00:00:00Z",
    }
    private = "alice@sample.test"
    entries = [
        {**public, "email": private, "model_filter": private},
        private,
        {},
        {"source": private, "limit_window": [private], "max_value": private},
    ]
    monkeypatch.setattr(plugin.core, "_request", lambda *args: {field: entries})
    assert plugin.core.usage()["limits"] == [public]


@pytest.mark.parametrize("error", [OSError(), sqlite3.OperationalError()])
def test_redeem_preserves_success_when_audit_is_unavailable(lb, monkeypatch, error, caplog):
    lb.cfg["mode"] = "read_write"
    monkeypatch.setattr(lb.core, "log_redeem", Mock(side_effect=error))
    out = lb.core.redeem("acc1", "r1")
    assert out == {
        "account": "so…@example.test",
        "result": {"code": "ok", "windows_reset": 1, "redeemed_at": None},
        "audit_logged": False,
        "audit_warning": "Reset credit redeemed upstream, but local audit logging failed",
    }
    assert out["audit_warning"] in caplog.text
    assert [method for method, *_ in lb.fake.calls] == ["GET", "POST"]


def _state_db_path(core) -> Path:
    db_path = Path(os.environ["HERMES_HOME"]) / "plugin-data" / core.PLUGIN_ID / "state.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return db_path


def test_db_closes_connection_when_schema_init_fails(plugin, monkeypatch):
    import plugins.plugin_storage as plugin_storage

    class _BoomConn:
        def __init__(self):
            self.closed = False

        def executescript(self, _sql):
            raise RuntimeError("schema boom")

        def close(self):
            self.closed = True

    conn = _BoomConn()
    monkeypatch.setattr(plugin_storage, "plugin_db", lambda *_a, **_k: conn)
    with pytest.raises(RuntimeError, match="schema boom"):
        plugin.core._db()
    assert conn.closed is True


def test_set_fast_rejects_blank_session_and_invalid_mode(plugin):
    for bad_sid in ("", "   ", "\t\n", None):
        with pytest.raises(ValueError, match="session_id"):
            plugin.core.set_fast(bad_sid, "on")
    with pytest.raises(ValueError, match="fast mode"):
        plugin.core.set_fast("s1", "turbo")


def test_record_tier_normalizes_scalars_avoids_unknown_collision_and_handles_non_scalars(plugin):
    core = plugin.core
    core.record_tier("s1", " Priority ", " PRIORITY ")
    core.record_tier("s1", "priority", " unknown ")  # literal "unknown" must not collide with unreported
    core.record_tier("s1", "priority", None)
    core.record_tier("s1", "priority", "   ")
    core.record_tier("s1", "priority", {"nested": "obj"})
    core.record_tier("s1", ["not", "scalar"], object())
    summary = core.tier_summary("s1")
    assert summary["priority_requested"] == 5
    assert summary["priority_reported"] == 1
    assert summary["priority_reported_other"] == 1
    assert summary["priority_unreported"] == 3
    assert summary["priority_reported_by_tier"][f"{core._LITERAL_PREFIX}{core.UNKNOWN_TIER}"] == 1
    assert summary["priority_reported_by_tier"][core.UNKNOWN_TIER] == 3
    assert summary["last"]["requested"] == "none"
    assert summary["last"]["served"] == core.UNKNOWN_TIER


def test_record_tier_bijective_literal_escaping_and_lbfast_status_rendering(plugin, monkeypatch):
    core = plugin.core
    ticks = iter([10.0, 20.0, 30.0])
    monkeypatch.setattr(core.time, "time", lambda: next(ticks))
    monkeypatch.setattr(plugin.mod, "_session_id", lambda: "s-esc")

    core.record_tier("s-esc", "priority", None)
    core.record_tier("s-esc", "priority", "unknown")
    core.record_tier("s-esc", "priority", "literal:unknown")

    summary = core.tier_summary("s-esc")
    assert len(summary["counts"]) == 3
    assert summary["priority_requested"] == 3
    assert summary["priority_reported"] == 0
    assert summary["priority_unreported"] == 1
    assert summary["priority_reported_other"] == 2
    assert summary["priority_reported_by_tier"] == {
        "literal:literal:unknown": 1,
        "literal:unknown": 1,
        "unknown": 1,
    }

    status = plugin.mod._lbfast("status")
    assert "reported tier for 3 priority request(s): 1 literal:unknown, 1 unknown, 1 none" in status
    assert "last request: asked priority, reported literal:unknown" in status

    assert plugin.mod._tier_word("unknown") == "none"
    assert plugin.mod._tier_word("literal:unknown") == "unknown"
    assert plugin.mod._tier_word("literal:literal:unknown") == "literal:unknown"


def test_fresh_db_initializes_schema_user_version(plugin):
    conn = plugin.core._db()
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == plugin.core._SCHEMA_VERSION
    finally:
        conn.close()


def test_legacy_db_migrates_literal_served_tiers_without_collision(plugin, monkeypatch):
    core = plugin.core
    db_path = _state_db_path(core)
    raw = sqlite3.connect(db_path)
    try:
        raw.executescript(core._SCHEMA)
        with raw:
            raw.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s1", "priority", "literal:unknown", 1, 10.0),
            )
            raw.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s1", "priority", "literal:literal:unknown", 1, 9.0),
            )
            raw.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s2", "priority", "literal:unknown", 1, 10.0),
            )
        assert raw.execute("PRAGMA user_version").fetchone()[0] == 0
    finally:
        raw.close()

    ticks = iter([20.0, 21.0])
    monkeypatch.setattr(core.time, "time", lambda: next(ticks))
    core.record_tier("s1", "priority", "unknown")
    core.record_tier("s2", "priority", "unknown")

    check = sqlite3.connect(db_path)
    try:
        assert check.execute("PRAGMA user_version").fetchone()[0] == 1
        s1_rows = check.execute(
            "SELECT served, n FROM tier_counts WHERE session_id = 's1' ORDER BY served"
        ).fetchall()
        s2_rows = check.execute(
            "SELECT served, n FROM tier_counts WHERE session_id = 's2' ORDER BY served"
        ).fetchall()
    finally:
        check.close()

    assert s1_rows == [
        ("literal:literal:literal:unknown", 1),
        ("literal:literal:unknown", 1),
        ("literal:unknown", 1),
    ]
    assert s2_rows == [
        ("literal:literal:unknown", 1),
        ("literal:unknown", 1),
    ]

    monkeypatch.setattr(plugin.mod, "_session_id", lambda: "s1")
    s1_status = plugin.mod._lbfast("status")
    assert (
        "reported tier for 3 priority request(s): 1 literal:literal:unknown, 1 literal:unknown, 1 unknown" in s1_status
    )
    assert "last request: asked priority, reported unknown" in s1_status

    monkeypatch.setattr(plugin.mod, "_session_id", lambda: "s2")
    s2_status = plugin.mod._lbfast("status")
    assert "reported tier for 2 priority request(s): 1 literal:unknown, 1 unknown" in s2_status
    assert "last request: asked priority, reported unknown" in s2_status

    # Reopening after migration is idempotent and does not re-escape rows.
    assert core.tier_summary("s1")["priority_reported_by_tier"] == {
        "literal:literal:literal:unknown": 1,
        "literal:literal:unknown": 1,
        "literal:unknown": 1,
    }


def test_legacy_db_migrates_turn_window_and_literal_served_tiers_together(plugin):
    core = plugin.core
    db_path = _state_db_path(core)
    raw = sqlite3.connect(db_path)
    try:
        with raw:
            raw.execute("CREATE TABLE turn_window (session_id TEXT PRIMARY KEY, opened_at REAL NOT NULL)")
            raw.execute("INSERT INTO turn_window VALUES ('s1', 1000.0)")
            raw.execute(
                "CREATE TABLE tier_counts ("
                "session_id TEXT NOT NULL, requested TEXT NOT NULL, served TEXT NOT NULL, "
                "n INTEGER NOT NULL DEFAULT 0, last_at REAL NOT NULL, "
                "PRIMARY KEY (session_id, requested, served))"
            )
            raw.execute("INSERT INTO tier_counts VALUES ('s1', 'priority', 'literal:unknown', 2, 10.0)")
        assert raw.execute("PRAGMA user_version").fetchone()[0] == 0
    finally:
        raw.close()

    with closing(core._db()) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == core._SCHEMA_VERSION
        assert conn.execute("SELECT opened_at, turn_id FROM turn_window WHERE session_id = 's1'").fetchone() == (
            1000.0,
            "",
        )
        assert conn.execute("SELECT served, n FROM tier_counts WHERE session_id = 's1'").fetchall() == [
            ("literal:literal:unknown", 2)
        ]


def test_legacy_db_migrates_mixed_case_and_padded_literal_served_tiers(plugin, monkeypatch):
    core = plugin.core
    db_path = _state_db_path(core)
    raw = sqlite3.connect(db_path)
    try:
        raw.executescript(core._SCHEMA)
        with raw:
            raw.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s1", "priority", "literal:Unknown", 1, 10.0),
            )
            raw.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s2", "priority", "literal:Unknown", 1, 10.0),
            )
            raw.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s2", "priority", "literal:unknown", 1, 15.0),
            )
            raw.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s3", "priority", "LITERAL:unknown", 2, 12.0),
            )
            raw.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s3", "priority", " literal:Unknown ", 3, 18.0),
            )
        assert raw.execute("PRAGMA user_version").fetchone()[0] == 0
    finally:
        raw.close()

    monkeypatch.setattr(core.time, "time", lambda: 20.0)
    core.record_tier("s1", "priority", "literal:Unknown")

    check = sqlite3.connect(db_path)
    try:
        assert check.execute("PRAGMA user_version").fetchone()[0] == 1
        s1_rows = check.execute(
            "SELECT session_id, requested, served, n, last_at FROM tier_counts WHERE session_id = 's1'"
        ).fetchall()
        s2_rows = check.execute(
            "SELECT session_id, requested, served, n, last_at FROM tier_counts WHERE session_id = 's2'"
        ).fetchall()
        s3_rows = check.execute(
            "SELECT session_id, requested, served, n, last_at FROM tier_counts WHERE session_id = 's3'"
        ).fetchall()
    finally:
        check.close()

    assert s1_rows == [("s1", "priority", "literal:literal:unknown", 2, 20.0)]
    assert s2_rows == [("s2", "priority", "literal:literal:unknown", 2, 15.0)]
    assert s3_rows == [("s3", "priority", "literal:literal:unknown", 5, 18.0)]

    monkeypatch.setattr(plugin.mod, "_session_id", lambda: "s1")
    s1_status = plugin.mod._lbfast("status")
    assert "reported tier for 2 priority request(s): 2 literal:unknown" in s1_status
    assert "literal:Unknown" not in s1_status
    assert "last request: asked priority, reported literal:unknown" in s1_status

    s2_summary = core.tier_summary("s2")
    assert s2_summary["priority_reported_by_tier"] == {"literal:literal:unknown": 2}
    assert s2_summary["last"] == {"requested": "priority", "served": "literal:literal:unknown", "at": 15.0}

    s3_summary = core.tier_summary("s3")
    assert s3_summary["priority_reported_by_tier"] == {"literal:literal:unknown": 5}
    assert s3_summary["last"] == {"requested": "priority", "served": "literal:literal:unknown", "at": 18.0}


def test_tier_summary_case_folds_remaining_mixed_case_served_rows(plugin, monkeypatch):
    core = plugin.core
    conn = core._db()
    try:
        with conn:
            conn.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s1", "priority", "literal:literal:Unknown", 1, 10.0),
            )
            conn.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s1", "priority", "literal:literal:unknown", 1, 15.0),
            )
            conn.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s1", "priority", " Default ", 2, 12.0),
            )
            conn.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s1", "priority", "default", 1, 11.0),
            )
    finally:
        conn.close()

    summary = core.tier_summary("s1")
    assert summary["priority_requested"] == 5
    assert summary["priority_reported_other"] == 5
    assert summary["priority_unreported"] == 0
    assert summary["priority_reported_by_tier"] == {"default": 3, "literal:literal:unknown": 2}
    assert summary["last"] == {"requested": "priority", "served": "literal:literal:unknown", "at": 15.0}

    monkeypatch.setattr(plugin.mod, "_session_id", lambda: "s1")
    status = plugin.mod._lbfast("status")
    assert "reported tier for 5 priority request(s): 3 default, 2 literal:unknown" in status
    assert "literal:Unknown" not in status


def test_desktop_tier_section_decodes_escaped_served_tiers():
    node = shutil.which("node")
    assert node is not None, "node is required to verify desktop/plugin.js"
    js_harness = r"""
import fs from 'node:fs'
import vm from 'node:vm'

const pluginPath = process.argv[1]
const source = fs.readFileSync(pluginPath, 'utf8')
let activeTiers = null

const sdkStub = new vm.SyntheticModule(
  [
    'Badge', 'Button', 'ConfirmDialog', 'EmptyState', 'host', 'relativeTime',
    'ROUTES_AREA', 'SIDEBAR_NAV_AREA', 'STATUSBAR_AREAS', 'StatusDot', 'Tip',
    'useMutation', 'useQuery', 'useQueryClient',
  ],
  function () {
    const pass = props => props
    for (const name of ['Badge', 'Button', 'ConfirmDialog', 'EmptyState', 'StatusDot', 'Tip']) {
      this.setExport(name, pass)
    }
    this.setExport('host', { notify() {}, navigate() {} })
    this.setExport('relativeTime', String)
    this.setExport('ROUTES_AREA', 'routes')
    this.setExport('SIDEBAR_NAV_AREA', 'sidebar')
    this.setExport('STATUSBAR_AREAS', { right: 'statusbar-right' })
    this.setExport('useMutation', () => ({ mutateAsync: async () => {} }))
    this.setExport('useQueryClient', () => ({ invalidateQueries() {} }))
    this.setExport('useQuery', ({ queryKey }) => {
      if (queryKey[1] === 'status') {
        return {
          isLoading: false,
          refetch() {},
          data: { configured: true, mode: 'read_only', tiers: activeTiers },
        }
      }
      return { isLoading: false, isError: false, refetch() {}, data: {} }
    })
  }
)

const reactStub = new vm.SyntheticModule(['useEffect', 'useRef', 'useState'], function () {
  this.setExport('useEffect', () => {})
  this.setExport('useRef', init => ({ current: init }))
  this.setExport('useState', init => [init, () => {}])
})

const jsxStub = new vm.SyntheticModule(['jsx', 'jsxs'], function () {
  const mk = (type, props) => ({ type, props })
  this.setExport('jsx', mk)
  this.setExport('jsxs', mk)
})

const mod = new vm.SourceTextModule(source, { identifier: pluginPath })
await mod.link(specifier => {
  if (specifier === '@hermes/plugin-sdk') return sdkStub
  if (specifier === 'react') return reactStub
  if (specifier === 'react/jsx-runtime') return jsxStub
  throw new Error(`Unexpected import: ${specifier}`)
})
await mod.evaluate()

const registered = new Map()
mod.namespace.default.register({
  rest: async () => ({}),
  registerMany(items) {
    for (const item of items) registered.set(item.id, item)
  },
})

function collectRows(node, out = []) {
  if (node == null || typeof node !== 'object') return out
  if (Array.isArray(node)) {
    for (const item of node) collectRows(item, out)
    return out
  }
  if (typeof node.type === 'function') {
    if (node.type.name === 'Row') out.push({ label: node.props.label, value: node.props.value })
    return collectRows(node.type(node.props || {}), out)
  }
  return collectRows(node.props?.children, out)
}

const cases = [
  ['literal:literal:unknown', 'asked priority, reported literal:unknown'],
  ['literal:unknown', 'asked priority, reported unknown'],
  ['unknown', 'asked priority, reported none'],
  ['default', 'asked priority, reported default'],
]

for (const [served, expected] of cases) {
  activeTiers = {
    priority_requested: 1,
    priority_reported: 0,
    priority_reported_other: served === 'unknown' ? 0 : 1,
    priority_unreported: served === 'unknown' ? 1 : 0,
    last: { requested: 'priority', served, at: 10.0 },
  }
  const rows = collectRows(registered.get('page').render())
  const lastRow = rows.find(r => r.label === 'Last request')
  if (!lastRow || lastRow.value !== expected) {
    throw new Error(`For served=${served}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(lastRow?.value)}`)
  }
}
"""
    proc = subprocess.run(  # noqa: S603 - fixed local node binary verifying desktop/plugin.js
        [
            node,
            "--experimental-vm-modules",
            "--input-type=module",
            "-e",
            js_harness,
            str(ROOT / "desktop" / "plugin.js"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node check failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_tier_summary_merges_legacy_mixed_case_rows_with_normalized_rows(plugin, monkeypatch):
    core = plugin.core
    conn = core._db()
    try:
        with conn:
            conn.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s1", "Priority", "priority", 1, 10.0),
            )
    finally:
        conn.close()

    monkeypatch.setattr(core.time, "time", lambda: 20.0)
    core.record_tier("s1", "priority", "priority")

    summary = core.tier_summary("s1")
    assert summary["priority_requested"] == 2
    assert summary["priority_reported"] == 2
    assert summary["priority_reported_other"] == 0
    assert summary["priority_unreported"] == 0
    assert summary["priority_reported_by_tier"] == {"priority": 2}
    assert summary["counts"] == [{"requested": "priority", "served": "priority", "n": 2}]
    assert summary["last"] == {"requested": "priority", "served": "priority", "at": 20.0}

    total = core.tier_summary(None)
    assert total["priority_requested"] == 2
    assert total["priority_reported"] == 2


def test_tier_summary_distinguishes_empty_session_and_aggregates_multi_session(plugin, monkeypatch):
    core = plugin.core
    ticks = iter([100.0, 200.0, 300.0])
    monkeypatch.setattr(core.time, "time", lambda: next(ticks))
    core.record_tier("s1", "priority", "default")
    core.record_tier("s2", "priority", "priority")
    core.record_tier("s2", None, "default")

    s1 = core.tier_summary("s1")
    assert s1["priority_requested"] == 1
    assert s1["last"] == {"requested": "priority", "served": "default", "at": 100.0}

    empty = core.tier_summary("")
    assert empty["counts"] == []
    assert empty["priority_requested"] == 0
    assert empty["last"] is None

    total = core.tier_summary(None)
    assert total["priority_requested"] == 2
    assert total["priority_reported"] == 1
    assert total["priority_reported_other"] == 1
    assert total["last"] == {"requested": "none", "served": "default", "at": 300.0}


def test_settings_and_api_key_read_hermes_sources(tmp_path, monkeypatch):
    import hermes_cli.config as hermes_config

    try:
        import agent.secret_scope as secret_scope
    except ImportError:
        agent_pkg = types.ModuleType("agent")
        secret_scope = types.ModuleType("agent.secret_scope")
        agent_pkg.secret_scope = secret_scope
        monkeypatch.setitem(sys.modules, "agent", agent_pkg)
        monkeypatch.setitem(sys.modules, "agent.secret_scope", secret_scope)

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    mod = _load_package()
    try:
        core = mod.lbcore
        monkeypatch.setattr(
            hermes_config,
            "load_config_readonly",
            lambda: {"plugins": {"entries": {"codex-lb": {"settings": {"mode": "read_write"}}}}},
        )
        assert core.settings() == {"mode": "read_write"}

        bad_configs = (
            None,
            {},
            {"plugins": None},
            {"plugins": {"entries": []}},
            {"plugins": {"entries": {"codex-lb": "x"}}},
        )
        for raw in bad_configs:
            monkeypatch.setattr(hermes_config, "load_config_readonly", lambda r=raw: r)
            assert core.settings() == {}

        monkeypatch.setattr(
            secret_scope,
            "get_secret",
            lambda name: "  tok-value  " if name == core.SECRET_NAME else "",
            raising=False,
        )
        assert core.api_key() == "tok-value"

        monkeypatch.setattr(secret_scope, "get_secret", lambda _name: None, raising=False)
        assert core.api_key() == ""
    finally:
        for name in [k for k in sys.modules if k == "codexlb_under_test" or k.startswith("codexlb_under_test.")]:
            sys.modules.pop(name, None)


def test_register_wires_middleware_and_command(plugin):
    middleware = []
    commands = []

    class _Ctx:
        def register_middleware(self, hook, fn):
            middleware.append((hook, fn))

        def register_command(self, name, fn, **kw):
            commands.append((name, fn, kw))

    plugin.mod.register(_Ctx())
    assert middleware == [
        ("llm_request", plugin.mod._on_llm_request),
        ("llm_execution", plugin.mod._on_llm_execution),
    ]
    assert len(commands) == 1
    assert commands[0][0] == "lbfast"
    assert commands[0][1] is plugin.mod._lbfast
    assert commands[0][2]["args_hint"] == "on|off|auto|status"


def test_lbfast_auto_off_status_and_no_session(plugin, monkeypatch):
    monkeypatch.setattr(plugin.mod, "_session_id", lambda: "s10")
    auto_out = plugin.mod._lbfast("auto")
    assert "auto for this session" in auto_out and "subscription quota" in auto_out
    assert plugin.core.get_fast("s10") == "auto"

    off_out = plugin.mod._lbfast("off")
    assert "off for this session" in off_out and "subscription quota" not in off_out
    assert plugin.core.get_fast("s10") == "off"

    plugin.cfg["base_urls"] = []
    status_out = plugin.mod._lbfast("")
    assert "fast mode: off" in status_out
    assert "No codex-lb base URL configured" in status_out

    monkeypatch.setattr(plugin.mod, "_session_id", lambda: "")
    assert plugin.mod._lbfast("on") == "No active session."


def test_mask_email_edge_cases(plugin):
    mask = plugin.core.mask_email
    assert mask("someone@example.com") == "so…@example.com"
    assert mask("a@example.com") == "a…@example.com"
    assert mask("@example.com") == "…@example.com"
    assert mask("plain-alias") == "account"
    assert mask("") == "account"
    assert mask(None) == "account"
    assert mask(12345) == "account"


def test_client_errors_missing_key_http_url_and_bad_shapes(lb, monkeypatch):
    # Missing API key
    monkeypatch.setattr(lb.core, "api_key", lambda: "")
    with pytest.raises(lb.core.CodexLbError, match="CODEX_LB_PLUGIN_API_KEY"):
        lb.core.usage()
    monkeypatch.setattr(lb.core, "api_key", lambda: "test-key")

    # Upstream HTTP error
    lb.fake.usage_status = 500
    with pytest.raises(lb.core.CodexLbError, match="HTTP 500") as err:
        lb.core.usage()
    assert err.value.status == 500
    lb.fake.usage_status = 200

    # Malformed JSON response
    lb.fake.usage_raw = b"{not-json"
    with pytest.raises(lb.core.CodexLbError, match="Invalid upstream response"):
        lb.core.usage()
    lb.fake.usage_raw = None

    # Unexpected payload shapes
    lb.fake.usage_payload = ["not", "a", "mapping"]
    with pytest.raises(lb.core.CodexLbError, match="unexpected /v1/usage"):
        lb.core.usage()
    lb.fake.credits = {"not": "a list"}
    with pytest.raises(lb.core.CodexLbError, match="unexpected /v1/reset-credit"):
        lb.core.reset_credits()

    # Network URLError
    def fail_open(*_a, **_k):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", fail_open)
    with pytest.raises(lb.core.CodexLbError, match="unreachable: URLError"):
        lb.core.usage()


def test_redeem_upstream_error_logs_failure_and_raises(lb):
    lb.cfg["mode"] = "read_write"
    lb.fake.post_status = 502
    with pytest.raises(lb.core.CodexLbError, match="HTTP 502") as err:
        lb.core.redeem("acc1", "r1")
    assert err.value.status == 502
    history = lb.core.redeem_history()
    assert len(history) == 1
    assert history[0]["ok"] is False
    assert history[0]["account"] == "so…@example.test"
    assert "HTTP 502" in history[0]["detail"]


def test_redeem_history_ordering_truncation_and_limit_guards(plugin, monkeypatch):
    core = plugin.core
    core.log_redeem("a1", True, json.dumps({"code": "ok"}))
    core.log_redeem("a2", False, "x" * 700)
    core.log_redeem("a3", True, json.dumps({"code": "reset"}))

    hist = core.redeem_history(2)
    assert [h["account"] for h in hist] == ["a3", "a2"]
    assert hist[0]["ok"] is True and json.loads(hist[0]["detail"]) == {"code": "reset"}
    assert hist[1]["ok"] is False and len(hist[1]["detail"]) == 500

    assert core.redeem_history(0) == []
    assert core.redeem_history(-1) == []
    assert len(core.redeem_history(10_000)) == 3
    monkeypatch.setattr(core, "_MAX_REDEEM_HISTORY", 2)
    assert len(core.redeem_history(10_000)) == 2
    for bad_limit in (True, False, 1.5, "10", None):
        with pytest.raises(TypeError):
            core.redeem_history(bad_limit)
