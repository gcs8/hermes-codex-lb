"""The dashboard backend routes, loaded the way Hermes's dashboard loads them (by file path)."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import os
import sqlite3
import sys
import threading
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

PLUGIN = Path(os.environ.get("CODEX_LB_PLUGIN_DIR") or Path(__file__).resolve().parents[1])


def _load_dashboard():
    spec = importlib.util.spec_from_file_location(
        "codexlb_dashboard_under_test", PLUGIN / "dashboard" / "plugin_api.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    mod = _load_dashboard()
    core = mod.lbcore
    cfg = {"base_urls": ["http://lb.test/v1"], "mode": "read_only"}
    monkeypatch.setattr(core, "settings", lambda: dict(cfg))
    monkeypatch.setattr(core, "api_key", lambda: "k")
    monkeypatch.setattr(
        core, "reset_credits", lambda: [{"account_id": "a", "account": "so…@account.test", "redeem_id": "r"}]
    )
    app = FastAPI()
    app.include_router(mod.router, prefix="/api/plugins/codex-lb")
    with TestClient(app) as client:
        yield client, core, cfg


def test_status_and_usage(api, monkeypatch):
    client, core, _ = api
    mock_response(monkeypatch, b'{"account_pool_usage":{"primary":50,"secondary":80}}')
    core.record_tier("s", "priority", "default")
    status = client.get("/api/plugins/codex-lb/status").json()
    assert status["configured"] is True and status["mode"] == "read_only"
    assert status["tiers"]["priority_reported_other"] == 1
    assert "downgraded" not in status["tiers"]
    assert client.get("/api/plugins/codex-lb/usage").json()["pool_remaining_percent"]["primary"] == 50.0


def test_unconfigured_status(api):
    client, core, cfg = api
    cfg["base_urls"] = []
    assert client.get("/api/plugins/codex-lb/status").json()["configured"] is False


def test_status_unconfigured_when_api_key_empty(api, monkeypatch):
    client, core, _ = api
    monkeypatch.setattr(core, "api_key", lambda: "")
    assert client.get("/api/plugins/codex-lb/status").json()["configured"] is False


def test_redeem_refused_read_only(api):
    client, _, _ = api
    resp = client.post("/api/plugins/codex-lb/reset-credits/redeem", json={"account_id": "a", "redeem_id": "r"})
    assert resp.status_code == 403
    credits = client.get("/api/plugins/codex-lb/reset-credits").json()
    assert credits["can_redeem"] is False and credits["credits"][0]["account"] == "so…@account.test"


def test_upstream_error_maps_to_502(api, monkeypatch):
    client, core, _ = api

    def boom():
        raise core.CodexLbError("codex-lb unreachable: URLError")

    monkeypatch.setattr(core, "usage", boom)
    resp = client.get("/api/plugins/codex-lb/usage")
    assert resp.status_code == 502 and "unreachable" in resp.json()["detail"]


@pytest.mark.parametrize(
    ("method", "path", "operation", "result"),
    [
        ("GET", "/status", "settings", {"base_urls": ["http://lb.test/v1"]}),
        ("GET", "/usage", "usage", {"requests": 1}),
        ("GET", "/reset-credits", "reset_credits", []),
        ("POST", "/reset-credits/redeem", "redeem", {"account": "test"}),
    ],
)
def test_blocking_operations_run_outside_the_asgi_event_loop(api, monkeypatch, method, path, operation, result):
    """Exercise FastAPI dispatch, not handler syntax. Regression for #9 / PR13."""
    client, core, _ = api
    operation_threads = []

    def blocking_operation(*args):
        operation_threads.append(threading.get_ident())
        return result

    monkeypatch.setattr(core, operation, blocking_operation)

    async def request_on_loop():
        loop_thread = threading.get_ident()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app), base_url="http://test") as ac:
            body = {"account_id": "a", "redeem_id": "r"} if method == "POST" else None
            response = await ac.request(method, "/api/plugins/codex-lb" + path, json=body)
        assert response.status_code == 200, response.text
        assert operation_threads and all(t != loop_thread for t in operation_threads)

    asyncio.run(request_on_loop())


@pytest.mark.parametrize("field", ["account_id", "redeem_id"])
@pytest.mark.parametrize("value", ["", " \t", "a" * 257, "a" + " " * 256, None, 0])
def test_redeem_requires_bounded_text_identifiers(api, monkeypatch, field, value):
    client, core, cfg = api
    cfg["mode"] = "read_write"
    monkeypatch.setattr(core, "redeem", lambda *args: pytest.fail("validation must precede redemption"))
    body = {"account_id": "a", "redeem_id": "r", field: value}
    assert client.post("/api/plugins/codex-lb/reset-credits/redeem", json=body).status_code == 422


def test_redeem_accepts_only_declared_fields(api, monkeypatch):
    client, core, _ = api
    monkeypatch.setattr(core, "redeem", lambda *args: pytest.fail("validation must precede redemption"))
    body = {"account_id": "a", "redeem_id": "r", "other": True}
    assert client.post("/api/plugins/codex-lb/reset-credits/redeem", json=body).status_code == 422


def test_redeem_returns_and_records_public_fields(api, monkeypatch):
    client, core, cfg = api
    cfg["mode"] = "read_write"
    result = {
        "ok": True,
        "redeemed": True,
        "email": "alice@sample.test",
        "secret": "x",
        "message": "alice@sample.test",
        "nested": {"value": "x"},
        "status": "private-value",
    }
    monkeypatch.setattr(core, "_request", lambda *args: result)
    path = "/api/plugins/codex-lb/reset-credits"
    resp = client.post(path + "/redeem", json={"account_id": " a ", "redeem_id": " r "})
    assert resp.status_code == 200
    expected = {"ok": True, "redeemed": True}
    assert resp.json()["result"] == expected
    assert json.loads(client.get(path).json()["history"][0]["detail"]) == expected
    conn = core._db()
    try:
        assert json.loads(conn.execute("SELECT detail FROM redeem_log").fetchone()[0]) == expected
    finally:
        conn.close()


def test_concurrent_redemption_admits_one_request_per_credit(api, monkeypatch):
    client, core, cfg = api
    cfg["mode"] = "read_write"
    assert _load_dashboard().lbcore is sys.modules["codex_lb_plugin_lbcore"] is core
    entered = threading.Event()
    release = threading.Event()
    posts = []

    def post(method, path, body):
        posts.append((method, path, body))
        if len(posts) == 1:
            entered.set()
            assert release.wait(5)
        return {"ok": True}

    credits = [{"account_id": a, "redeem_id": r, "account": "account"} for a, r in (("a", "r"), ("b", "r"), ("a", "s"))]
    monkeypatch.setattr(core, "reset_credits", lambda: credits)
    monkeypatch.setattr(core, "_request", post)
    path = "/api/plugins/codex-lb/reset-credits/redeem"
    first = {"account_id": "a", "redeem_id": "r"}
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(client.post, path, json=first)
        try:
            assert entered.wait(5)
            duplicate = client.post(path, json={"account_id": " a", "redeem_id": "r "})
            assert duplicate.status_code == 409
            for other in ({"account_id": "b", "redeem_id": "r"}, {"account_id": "a", "redeem_id": "s"}):
                assert client.post(path, json=other).status_code == 200
        finally:
            release.set()
        assert pending.result().status_code == 200
    assert posts.count(("POST", "/reset-credit", first)) == 1


def test_redeem_accepts_maximum_identifier_length(api, monkeypatch):
    client, core, _ = api
    body = {"account_id": "a" * 256, "redeem_id": "r" * 256}
    monkeypatch.setattr(
        core, "redeem", lambda account_id, redeem_id: {"account_id": account_id, "redeem_id": redeem_id}
    )
    resp = client.post("/api/plugins/codex-lb/reset-credits/redeem", json=body)
    assert resp.status_code == 200
    assert resp.json() == body


def test_history_projects_existing_success_details(api):
    client, core, _ = api
    public = {"code": "reset", "windows_reset": 1, "redeemed_at": "2026-01-01T00:00:00Z"}
    core.log_redeem("account", True, json.dumps({**public, "email": "alice@sample.test"}))
    core.log_redeem("account", True, "{")
    history = client.get("/api/plugins/codex-lb/reset-credits").json()["history"]
    assert [json.loads(row["detail"]) for row in history] == [{}, public]


def mock_response(monkeypatch, body):
    monkeypatch.setattr("urllib.request.OpenerDirector.open", Mock(return_value=io.BytesIO(body)))


def post_redeem(client, redeem_id="r"):
    return client.post("/api/plugins/codex-lb/reset-credits/redeem", json={"account_id": "a", "redeem_id": redeem_id})


@pytest.mark.parametrize("result", [{"ok": True}, {"redeemed": True}, {"code": "reset"}])
def test_redeem_reports_audit_warning(api, monkeypatch, result):
    client, core, cfg = api
    cfg["mode"] = "read_write"
    post = Mock(return_value=result)
    monkeypatch.setattr(core, "_request", post)
    monkeypatch.setattr(core, "log_redeem", Mock(side_effect=sqlite3.OperationalError()))
    response = post_redeem(client)
    assert response.status_code == 200
    assert response.json() == {
        "account": "so…@account.test",
        "result": result,
        "audit_logged": False,
        "audit_warning": "Reset credit redeemed upstream, but local audit logging failed",
    }
    post.assert_called_once_with("POST", "/reset-credit", {"account_id": "a", "redeem_id": "r"})


@pytest.mark.parametrize(
    "result",
    [None, False, [], {}, {"ok": False}, {"ok": False, "code": "ok"}, {"code": "no_credit"},
     {"ok": True, "code": {"value": "x"}}],
)
def test_redeem_requires_upstream_confirmation(api, monkeypatch, result):
    client, core, cfg = api
    cfg["mode"] = "read_write"
    mock_response(monkeypatch, json.dumps(result).encode())
    assert post_redeem(client).status_code == 502
    assert [entry["ok"] for entry in core.redeem_history()] == [False]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 409, 500, 503, 504])
def test_redeem_preserves_upstream_http_error(api, monkeypatch, status):
    client, core, cfg = api
    cfg["mode"] = "read_write"
    error = urllib.error.HTTPError("http://lb.test/v1/reset-credit", status, "unavailable", {}, None)
    monkeypatch.setattr("urllib.request.OpenerDirector.open", Mock(side_effect=error))
    audit = Mock(side_effect=OSError())
    monkeypatch.setattr(core, "log_redeem", audit)
    response = post_redeem(client)
    assert response.status_code == 502
    detail = response.json()["detail"]
    assert f"HTTP {status}" in detail
    audit.assert_called_once_with("so…@account.test", False, detail)


def test_missing_credit(api):
    client, _, cfg = api
    cfg["mode"] = "read_write"
    assert post_redeem(client, "missing").status_code == 404


@pytest.mark.parametrize("missing", ["base_urls", "api_key"])
def test_usage_requires_configuration(api, monkeypatch, missing):
    client, core, cfg = api
    if missing == "base_urls":
        cfg["base_urls"] = []
    else:
        monkeypatch.setattr(core, "api_key", lambda: "")
    assert client.get("/api/plugins/codex-lb/usage").status_code == 503


@pytest.mark.parametrize("error", [TimeoutError(), urllib.error.URLError(TimeoutError())])
def test_usage_timeout(api, monkeypatch, error):
    client, _, _ = api
    monkeypatch.setattr("urllib.request.OpenerDirector.open", Mock(side_effect=error))
    assert client.get("/api/plugins/codex-lb/usage").status_code == 504


@pytest.mark.parametrize(
    "body",
    [
        b'{"account_pool_usage":[]}',
        b'{"limits":42}',
        b'{"limits":"none"}',
        b'{"upstream_limits":"none"}',
        b'{"total_cost_usd":NaN}',
        b'{"total_cost_usd":Infinity}',
        b'{"total_cost_usd":-Infinity}',
        b'{"total_cost_usd":1e400}',
    ],
)
def test_usage_requires_expected_upstream_shape(api, monkeypatch, body):
    client, _, _ = api
    mock_response(monkeypatch, body)
    assert client.get("/api/plugins/codex-lb/usage").status_code == 502


@pytest.mark.parametrize(
    ("route", "reader", "error"),
    [
        ("status", "settings", FileNotFoundError()),
        ("status", "tier_summary", sqlite3.OperationalError()),
        ("status", "api_key", OSError()),
        ("usage", "api_key", FileNotFoundError()),
        ("reset-credits", "mode", FileNotFoundError()),
        ("reset-credits/redeem", "mode", sqlite3.OperationalError()),
    ],
)
def test_routes_report_local_state_unavailable(api, monkeypatch, route, reader, error):
    client, core, _ = api
    monkeypatch.setattr(core, reader, Mock(side_effect=error))
    response = post_redeem(client) if route.endswith("/redeem") else client.get(f"/api/plugins/codex-lb/{route}")
    assert response.status_code == 503
    assert response.json()["detail"]


def test_reset_credits_preserves_list_when_history_is_unavailable(api, monkeypatch):
    client, core, _ = api
    monkeypatch.setattr(core, "redeem_history", Mock(side_effect=sqlite3.OperationalError()))
    response = client.get("/api/plugins/codex-lb/reset-credits")
    assert response.status_code == 200
    body = response.json()
    assert body["credits"] == core.reset_credits()
    assert body["can_redeem"] is False
    assert body["history"] == [] and body["history_warning"]


@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ({"upstream_limits": [{"max_value": 1}], "limits": [{"max_value": 2}]}, [{"max_value": 1}]),
        ({"upstream_limits": [], "limits": [{"max_value": 2}]}, [{"max_value": 2}]),
        ({"upstream_limits": None}, []),
    ],
)
def test_usage_preserves_limit_precedence(api, monkeypatch, limits, expected):
    client, _, _ = api
    mock_response(monkeypatch, json.dumps({"account_pool_usage": None, **limits}).encode())
    response = client.get("/api/plugins/codex-lb/usage")
    assert response.status_code == 200
    assert response.json()["limits"] == expected
    assert response.json()["pool_remaining_percent"] == {"primary": None, "secondary": None}


def test_redeem_success_unknown_and_upstream_error(api, monkeypatch):
    client, core, cfg = api
    cfg["mode"] = "read_write"

    # 200 success path
    monkeypatch.setattr(core, "_request", lambda method, path, body=None: {"code": "ok", "windows_reset": 1})
    ok = client.post("/api/plugins/codex-lb/reset-credits/redeem", json={"account_id": "a", "redeem_id": "r"})
    assert ok.status_code == 200
    assert ok.json() == {
        "account": "so…@account.test",
        "result": {"code": "ok", "windows_reset": 1},
        "audit_logged": True,
    }

    credits = client.get("/api/plugins/codex-lb/reset-credits").json()
    assert credits["can_redeem"] is True
    assert len(credits["history"]) == 1 and credits["history"][0]["ok"] is True

    # 404 unknown credit
    missing = client.post("/api/plugins/codex-lb/reset-credits/redeem", json={"account_id": "a", "redeem_id": "nope"})
    assert missing.status_code == 404

    # 502 upstream failure on POST
    def post_fail(method, path, body=None):
        raise core.CodexLbError("codex-lb answered HTTP 500 for /reset-credit", 500)

    monkeypatch.setattr(core, "_request", post_fail)
    err = client.post("/api/plugins/codex-lb/reset-credits/redeem", json={"account_id": "a", "redeem_id": "r"})
    assert err.status_code == 502 and "HTTP 500" in err.json()["detail"]

    # 502 upstream failure on GET /reset-credits
    monkeypatch.setattr(core, "reset_credits", lambda: (_ for _ in ()).throw(core.CodexLbError("unreachable")))
    credits_err = client.get("/api/plugins/codex-lb/reset-credits")
    assert credits_err.status_code == 502
