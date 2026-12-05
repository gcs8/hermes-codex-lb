"""codex-lb plugin: dashboard backend, mounted at ``/api/plugins/codex-lb/``.

The desktop half calls these through ``ctx.rest``. The codex-lb API key stays here, in the
gateway process; the renderer only receives numbers and masked account names.

The routes are plain ``def``: ``lbcore`` talks to codex-lb with blocking HTTP calls (10 s
timeout, two calls on a redeem), so FastAPI must run them in its threadpool rather than on
the event loop the dashboard and gateway share (gcs8/hermes-codex-lb#9).
"""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator


def _load_core():
    # The dashboard imports this file on its own (not as part of the plugin package), so load
    # the sibling ``lbcore.py`` by path under a name private to this plugin.
    path = Path(__file__).resolve().parent.parent / "lbcore.py"
    name = f"codex_lb_plugin_lbcore:{path}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"codex-lb plugin: cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return sys.modules.setdefault(name, module)


lbcore = _load_core()
sys.modules["codex_lb_plugin_lbcore"] = lbcore
router = APIRouter()


def _fail(exc: lbcore.CodexLbError) -> HTTPException:
    status = 502
    if isinstance(exc, lbcore.CodexLbTimeout):
        status = 504
    elif exc.source == "local" and exc.status in (400, 403, 404, 409, 503):
        status = exc.status
    return HTTPException(status_code=status, detail=str(exc))


@contextmanager
def _dashboard_errors():
    try:
        yield
    except lbcore.CodexLbError as exc:
        raise _fail(exc) from None
    except (sqlite3.Error, OSError):
        raise HTTPException(status_code=503, detail="Local plugin state is unavailable") from None


@router.get("/status")
def status() -> dict:
    with _dashboard_errors():
        cfg = lbcore.settings()
        return {
            "configured": bool(lbcore.base_urls(cfg)) and bool(lbcore.api_key()),
            "mode": lbcore.mode(cfg),
            "default_fast": lbcore.default_fast(cfg),
            "tiers": lbcore.tier_summary(),
        }


@router.get("/usage")
def usage() -> dict:
    with _dashboard_errors():
        return lbcore.usage()


@router.get("/reset-credits")
def reset_credits() -> dict:
    with _dashboard_errors():
        cfg = lbcore.settings()
        with lbcore.using_settings(cfg):
            credits = lbcore.reset_credits()
        can_redeem = lbcore.mode(cfg) == "read_write"
        response = {"credits": credits, "can_redeem": can_redeem}
        try:
            response["history"] = lbcore.redeem_history()
        except (sqlite3.Error, OSError):
            response.update(history=[], history_warning="History unavailable")
        return response


class RedeemBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    account_id: str = Field(min_length=1, max_length=lbcore.MAX_CREDIT_ID_LENGTH)
    redeem_id: str = Field(min_length=1, max_length=lbcore.MAX_CREDIT_ID_LENGTH)

    @field_validator("account_id", "redeem_id")
    @classmethod
    def trim_identifier(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Identifier must contain non-whitespace text")
        return value


@router.post("/reset-credits/redeem")
def redeem(body: RedeemBody) -> dict:
    with _dashboard_errors():
        return lbcore.redeem(body.account_id, body.redeem_id)
