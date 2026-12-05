"""codex-lb plugin: agent half.

* ``llm_request`` middleware adds ``service_tier: "priority"`` to requests bound for a
  configured codex-lb base URL when the session's fast mode says so.
* ``llm_execution`` middleware records the tier the response was actually served at.
* ``/lbfast on|off|auto|status`` sets the mode for the current session.

Verified on Hermes 0.22.0 in the CLI, tui_gateway, and the turn-isolation compute-host child
(docs/probes/).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from . import lbcore

log = logging.getLogger(__name__)

_SOURCE = "codex-lb"


def _on_llm_request(
    request: Any = None,
    base_url: Any = None,
    session_id: Any = None,
    api_call_count: Any = None,
    turn_id: Any = None,
    **_: Any,
) -> Any:
    if not isinstance(request, dict):
        return None
    try:
        extra = request.get("extra_body")
        if request.get("service_tier") or (isinstance(extra, Mapping) and extra.get("service_tier")):
            return None
        if not lbcore._norm_url(base_url):
            return None
        cfg = lbcore.settings()
        if not lbcore.is_codex_lb_url(base_url, cfg):
            return None
        if not lbcore.wants_priority(str(session_id or ""), api_call_count, turn_id=turn_id, cfg=cfg):
            return None
    except Exception:
        log.debug("Could not determine the requested tier", exc_info=True)
        return None
    return {
        "request": {**request, "service_tier": lbcore.PRIORITY},
        "source": _SOURCE,
        "reason": "fast mode on for this session",
    }


def _on_llm_execution(
    request: Any = None, next_call: Any = None, base_url: Any = None, session_id: Any = None, **_: Any
) -> Any:
    result = next_call(request)
    try:
        if lbcore._norm_url(base_url):
            cfg = lbcore.settings()
            if lbcore.is_codex_lb_url(base_url, cfg):
                requested = None
                if isinstance(request, Mapping):
                    requested = request.get("service_tier")
                    extra = request.get("extra_body")
                    if isinstance(extra, Mapping):
                        requested = extra.get("service_tier", requested)
                lbcore.record_tier(str(session_id or ""), requested, getattr(result, "service_tier", None))
    except Exception:  # counters must never fail a model call
        log.debug("Could not record served tier", exc_info=True)
    return result


def _session_id() -> str:
    """Return the session bound in the current gateway context, or an empty string."""
    try:
        from gateway.session_context import bound_session_env
    except ImportError:
        return ""
    return bound_session_env("HERMES_SESSION_ID")


def _tier_word(tier: str) -> str:
    return lbcore.format_served_tier(tier)


def _status_text(session_id: str) -> str:
    cfg = lbcore.settings()
    current = lbcore.get_fast(session_id, cfg=cfg)
    summary = lbcore.tier_summary(session_id)
    lines = [f"codex-lb fast mode: {current}"]
    if summary["priority_requested"]:
        by_tier = ", ".join(f"{n} {_tier_word(tier)}" for tier, n in summary["priority_reported_by_tier"].items())
        lines.append(f"reported tier for {summary['priority_requested']} priority request(s): {by_tier}")
        if summary["priority_reported_other"] or summary["priority_unreported"]:
            lines.append(
                "The ChatGPT subscription backend reports default even when fast is applied, "
                "so this doesn't show whether fast ran."
            )
    if (last := summary["last"]) is not None:
        lines.append(f"last request: asked {last['requested']}, reported {_tier_word(last['served'])}")
    if not lbcore.base_urls(cfg):
        lines.append("No codex-lb base URL configured: set base_urls in the plugin's settings.")
    return "\n".join(lines)


def _lbfast(raw_args: str = "", session_id: str | None = None) -> str:
    arg = raw_args.strip().lower() if isinstance(raw_args, str) else None
    if arg not in ("", "status", *lbcore.FAST_MODES):
        return "Usage: /lbfast on|off|auto|status"
    try:
        session_id = _session_id() if session_id is None else session_id.strip()
        if not session_id:
            return "No active session."
        if arg in ("", "status"):
            return _status_text(session_id)
        lbcore.set_fast(session_id, arg)
    except Exception:
        log.debug("Could not access fast mode settings", exc_info=True)
        return "Fast mode settings are unavailable. Try /lbfast again."
    note = " The priority tier uses more of your subscription quota." if arg != "off" else ""
    return f"codex-lb fast mode {arg} for this session.{note}"


def register(ctx) -> None:
    ctx.register_middleware("llm_request", _on_llm_request)
    ctx.register_middleware("llm_execution", _on_llm_execution)
    ctx.register_command(
        "lbfast", _lbfast, description="codex-lb fast tier for this session", args_hint="on|off|auto|status"
    )
