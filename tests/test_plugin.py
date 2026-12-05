"""Run standalone with tests/run.sh [pytest args], or use a Hermes checkout:

HERMES_SRC=/path/to/hermes-agent tests/run.sh [pytest args]
"""

from __future__ import annotations

import http.client
import importlib.util
import io
import json
import os
import sqlite3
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
    sys.modules.pop("codexlb_under_test", None)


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
    assert mod.lbcore.base_urls() == []
    req = _request()
    next_call = Mock()
    assert mod._on_llm_request(req, BASE, "s1") is None
    assert mod._on_llm_execution(req, next_call, BASE, "s1") is next_call.return_value
    next_call.assert_called_once_with(req)
    assert mod.lbcore.tier_summary("s1")["counts"] == []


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
        self.credits = [
            {
                "account_id": "acc1",
                "email": "someone@example.test",
                "redeem_id": "r1",
                "expiredAt": "2026-10-20T00:00:00Z",
            }
        ]


def _serve(fake):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, payload):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            fake.calls.append(("GET", self.path, self.headers.get("Authorization")))
            if self.path == "/v1/usage":
                return self._send(
                    200,
                    {
                        "request_count": 3,
                        "total_tokens": 100,
                        "cached_input_tokens": 80,
                        "total_cost_usd": 1.5,
                        "limits": [],
                        "upstream_limits": [],
                        "account_pool_usage": {"primary": 72.0, "secondary": 40.5},
                    },
                )
            if self.path == "/v1/reset-credit":
                return self._send(200, fake.credits)
            self._send(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.calls.append(("POST", self.path, body))
            self._send(200, {"code": "ok", "windows_reset": 1, "redeemed_at": None})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture
def lb(plugin):
    fake = _Fake()
    srv = _serve(fake)
    plugin.cfg["base_urls"] = [f"http://127.0.0.1:{srv.server_address[1]}/v1"]
    yield types.SimpleNamespace(fake=fake, core=plugin.core, cfg=plugin.cfg)
    srv.shutdown()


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
