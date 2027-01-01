"""codex-lb plugin: agent half.

* ``llm_request`` middleware adds ``service_tier: "priority"`` to requests bound for a
  configured codex-lb base URL when the session's fast mode says so.
* On ``codex-lb-native``, a picker ``-fast`` or ``-ultrafast`` model id is sent as the real model at
  its tier.
* The same middleware gives each subagent its own ``prompt_cache_key`` on those URLs.
* With ``image_retention: turn`` it also leaves earlier turns' images out of ``codex-lb-native`` requests.
* ``llm_execution`` middleware records the tier the response was actually served at.
* ``/lbfast on|off|auto|status`` sets the mode for the current session.

Historical middleware probes for Hermes 0.22.0 are in docs/probes/.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping
from typing import Any

from . import lbcore

log = logging.getLogger(__name__)

_SOURCE = "codex-lb"


def _wants_priority(request: dict[str, Any], session_id: Any, api_call_count: Any, turn_id: Any, cfg: Any) -> bool:
    try:
        extra = request.get("extra_body")
        if request.get("service_tier") or (isinstance(extra, Mapping) and extra.get("service_tier")):
            return False
        return lbcore.wants_priority(str(session_id or ""), api_call_count, turn_id=turn_id, cfg=cfg)
    except Exception:
        log.debug("Could not determine the requested tier", exc_info=True)
        return False


def _on_native_fast(
    request: Any = None, provider: Any = None, base_url: Any = None, platform: Any = None, **_: Any
) -> Any:
    """Send a picker ``-fast`` or ``-ultrafast`` id as the real model at its tier. Runs before the rest."""
    known = lbcore.NATIVE_TIER_MODELS.get(str(request.get("model"))) if isinstance(request, dict) else None
    if known is None:
        return None
    if provider != lbcore.NATIVE_PROVIDER:
        # A subagent sent to the same gateway by URL inherits the id under another provider name.
        # Other providers' own chats on that URL keep the id they asked for.
        try:
            if platform != "subagent" or not lbcore.is_codex_lb_url(base_url):
                return None
        except Exception:
            log.debug("Could not read the codex-lb settings", exc_info=True)
            return None
    base, tier = known
    changes = {"model": base}
    extra = request.get("extra_body")
    if not (request.get("service_tier") or (isinstance(extra, Mapping) and extra.get("service_tier"))):
        changes["service_tier"] = tier
    return {"request": {**request, **changes}, "source": _SOURCE, "reason": f"{tier} tier picked in the model picker"}


def _has_session_header(headers: Mapping, base_url: str) -> bool:
    """Hermes puts configured headers on the SDK client, outside the request dict."""
    from hermes_cli.config import get_custom_provider_extra_headers, load_config_readonly

    config = load_config_readonly()
    if type(config).__name__ == "FailedConfigRead":
        return True
    model = config.get("model") or {}
    sources = (headers, model.get("default_headers"), model.get("extra_headers"),
               get_custom_provider_extra_headers(base_url, config=config))
    names = {"session-id", "x-codex-session-id", "x-codex-conversation-id", "thread-id", "conversation-id"}
    return any(str(key).lower().replace("_", "-") in names for source in sources if source for key in source)


def _on_llm_request(
    request: Any = None,
    base_url: Any = None,
    session_id: Any = None,
    api_call_count: Any = None,
    turn_id: Any = None,
    platform: Any = None,
    provider: Any = None,
    api_mode: Any = None,
    task_id: Any = None,
    **_: Any,
) -> Any:
    if not isinstance(request, dict):
        return None
    changes: dict[str, Any] = {}
    reasons = []
    try:
        target = lbcore._norm_url(base_url)
        if not target:
            return None
        cfg = lbcore.settings()
        if not lbcore.is_codex_lb_url(base_url, cfg):
            return None
        if platform == "subagent" and lbcore.separate_subagent_keys(cfg):
            # extra_body wins on the wire, so a key there is the one to replace.
            extra = request.get("extra_body")
            in_extra = isinstance(extra, Mapping) and "prompt_cache_key" in extra
            key = lbcore.subagent_cache_key((extra if in_extra else request).get("prompt_cache_key"), session_id)
            if key:
                if in_extra:
                    changes["extra_body"] = {**extra, "prompt_cache_key": key}
                else:
                    changes["prompt_cache_key"] = key
                reasons.append("own cache key for this subagent")
    except Exception:
        log.debug("Could not read the codex-lb settings", exc_info=True)
        return None
    if _wants_priority(request, session_id, api_call_count, turn_id, cfg):
        changes["service_tier"] = lbcore.PRIORITY
        reasons.append("fast mode on for this session")
    native = provider == lbcore.NATIVE_PROVIDER and api_mode == "codex_responses"
    try:
        # Give one native chat the same Codex session-id on every request, including
        # image requests that do not travel through the relay's session bridge.
        headers = request.get("extra_headers")
        if headers is None:
            headers = {}
        if (
            native and cfg.get("native_session_affinity") is True and platform != "subagent"
            and isinstance(session_id, str) and session_id.strip() and isinstance(headers, Mapping)
            and not _has_session_header(headers, base_url)
        ):
            tag = uuid.uuid5(uuid.NAMESPACE_URL, f"codex-lb-native:{target}\n{session_id}")
            changes["extra_headers"] = {**headers, "session-id": str(tag)}
            reasons.append("native session affinity")
    except Exception as exc:
        log.debug("Could not set native session affinity: %s", type(exc).__name__)
    try:
        if native and lbcore.image_retention(cfg) == "turn":
            items = lbcore.omit_earlier_images(request, api_call_count, turn_id, task_id)
            if items is not None:
                changes["input"] = items
                reasons.append("images from earlier turns left out")
    except Exception as exc:  # no traceback: the request holds the images
        log.debug("Could not check for earlier images: %s", type(exc).__name__)
    if not changes:
        return None
    return {"request": {**request, **changes}, "source": _SOURCE, "reason": "; ".join(reasons)}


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


def _tier_word(tier: str) -> str:
    return lbcore.format_served_tier(tier)


def _status_text(session_id: str) -> str:
    cfg = lbcore.settings()
    current = lbcore.get_fast(session_id, cfg=cfg)
    summary = lbcore.tier_summary(session_id)
    lines = [f"codex-lb fast mode: {current}"]
    picker = lbcore.picker_tier(session_id)
    if picker:
        how = "on (Fast switch in the model picker)" if picker == lbcore.PRIORITY else f"{picker} (picked model)"
        lines = [f"codex-lb fast mode: {how}", f"/lbfast: {current}, unused for now"]
    elif picker is None and current != "on":
        lines.append(
            "If this new session's model ends in -fast or -ultrafast, fast is on anyway. "
            "That shows here after one message."
        )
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
    if not isinstance(session_id, str) or not (session_id := session_id.strip()):
        return "No active session."
    try:
        if arg in ("", "status"):
            return _status_text(session_id)
        lbcore.set_fast(session_id, arg)
        if lbcore.picker_tier(session_id):
            return f"Saved /lbfast {arg}. Fast stays on while the picked model asks for it."
    except Exception:
        log.debug("Could not access fast mode settings", exc_info=True)
        return "Fast mode settings are unavailable. Try /lbfast again."
    note = " The priority tier uses more of your subscription quota." if arg != "off" else ""
    return f"codex-lb fast mode {arg} for this session.{note}"


def register(ctx) -> None:
    ctx.register_middleware("llm_request", _on_native_fast)
    ctx.register_middleware("llm_request", _on_llm_request)
    ctx.register_middleware("llm_execution", _on_llm_execution)
    ctx.register_command(
        "lbfast", _lbfast, description="codex-lb fast tier for this session", args_hint="on|off|auto|status"
    )
