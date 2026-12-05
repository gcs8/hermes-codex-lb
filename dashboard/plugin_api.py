"""codex-lb plugin: dashboard backend, mounted at ``/api/plugins/codex-lb/``.

The desktop half calls these through ``ctx.rest``. The codex-lb API key stays here, in the
gateway process; the renderer only receives numbers and masked account names.

The routes are plain ``def``: ``lbcore`` talks to codex-lb with blocking ``urllib`` (10 s
timeout, two calls on a redeem), so FastAPI must run them in its threadpool rather than on
the event loop the dashboard and gateway share (gcs8/hermes-codex-lb#9).
"""

from __future__ import annotations

import importlib.util
import sys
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


def _fail(exc: Exception) -> HTTPException:
    status = getattr(exc, "status", 0)
    return HTTPException(status_code=status if status in (400, 403, 404, 409) else 502, detail=str(exc))


@router.get("/status")
def status() -> dict:
    cfg = lbcore.settings()
    return {
        "configured": bool(lbcore.base_urls(cfg)) and bool(lbcore.api_key()),
        "mode": lbcore.mode(cfg),
        "default_fast": lbcore.default_fast(cfg),
        "tiers": lbcore.tier_summary(),
    }


@router.get("/usage")
def usage() -> dict:
    try:
        return lbcore.usage()
    except lbcore.CodexLbError as exc:
        raise _fail(exc) from None


@router.get("/reset-credits")
def reset_credits() -> dict:
    try:
        credits = lbcore.reset_credits()
    except lbcore.CodexLbError as exc:
        raise _fail(exc) from None
    return {"credits": credits, "can_redeem": lbcore.mode() == "read_write", "history": lbcore.redeem_history()}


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
    try:
        return lbcore.redeem(body.account_id, body.redeem_id)
    except lbcore.CodexLbError as exc:
        raise _fail(exc) from None
