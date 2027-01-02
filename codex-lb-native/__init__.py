"""codex-lb as its own Hermes inference provider, used only when it's selected by name."""

import hmac
import http.client
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from hermes_sdk import ModelServices, Plugin
from hermes_sdk.models import AccountUsage, UsageWindow
from hermes_sdk.providers import ProviderProfile

# There is no default gateway. The hooks below refuse a missing URL locally. Callers that supply
# their own key skip those hooks, so the default is also a reserved name (RFC 2606).
NO_URL = "https://set-codex-lb-native-base-url.invalid/v1"
_USAGE_TIMEOUT = 8.0  # Hermes gives this hook 10 s; time out here first, with a reason
_MAX_USAGE_BODY = 1 << 20
_MAX_MODELS_BODY = 8 << 20
_POOL_TITLE = "codex-lb account pool"
_HTTP_ERROR = "codex-lb answered HTTP {}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect could carry the key to another host, so a 3xx reply is an error."""

    def redirect_request(self, *args: Any) -> None:
        return None


def _get_json(base_url: str, key: str, path: str, timeout: float, limit: int) -> tuple[Any, str]:
    """The parsed ``/usage`` or ``/models`` reply and "", or None and a reason naming neither the URL nor the key."""
    if not base_url.lower().startswith(("http://", "https://")):
        return None, "the base URL is not http or https"
    try:
        request = urllib.request.Request(  # noqa: S310 - scheme checked above
            f"{base_url.rstrip('/')}/{path}",
            headers={"Authorization": f"Bearer {key}", "User-Agent": "hermes-codex-lb"},
        )
        with urllib.request.build_opener(_NoRedirect()).open(request, timeout=timeout) as reply:
            body = reply.read(limit + 1)
        if len(body) > limit:
            return None, f"the {path} reply is too large"
        return json.loads(body), ""
    except urllib.error.HTTPError as exc:
        exc.close()
        return None, _HTTP_ERROR.format(exc.code)
    except (OSError, ValueError, RecursionError, http.client.HTTPException):
        return None, f"codex-lb did not return a {path} reply"


def _pool_windows(reply: Any) -> tuple[UsageWindow, ...]:
    """codex-lb reports what is left, already weighted over the key's accounts. A weekly-only pool has
    no 5-hour value. Any value that isn't a percentage drops the whole reading: no guessed 0% or 100%."""
    pool = reply.get("account_pool_usage") if isinstance(reply, Mapping) else None
    if not isinstance(pool, Mapping):
        return ()
    named = (("5-hour", pool.get("primary")), ("Weekly", pool.get("secondary")))
    left = [(label, value) for label, value in named if value is not None]
    if any(type(value) not in (int, float) or not 0 <= value <= 100 for _label, value in left):
        return ()
    return tuple(UsageWindow(label=label, used_percent=100.0 - value) for label, value in left)


MODEL = "gpt-6.3-astra"
LARGE = f"{MODEL}-900k"
# Not real models: {id: (real model, the service tier it needs)}. Hermes Desktop folds "-fast" and "-900k" into the
# real model's row as switches; "-ultrafast" gets its own row. Only models whose suffixed id codex-lb also accepts
# are here, because Hermes' step-limit summary skips the plugin. lbcore.NATIVE_TIER_MODELS holds the same ids.
VARIANTS: dict[str, tuple[str, str | None]] = {
    **{f"{model}-fast": (model, "priority") for model in (
        MODEL, "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-sol", "gpt-6-astra", "gpt-5.6-sol", "gpt-5.6-terra",
        "gpt-5.6-luna")},
    LARGE: (MODEL, None),
    "gpt-6.2-sol-ultrafast": ("gpt-6.2-sol", "ultrafast"),
}
FAST = f"{MODEL}-fast"


def _real(model: Any) -> Any:
    return VARIANTS[model][0] if isinstance(model, str) and model in VARIANTS else model


def _parse_models(reply: Any) -> dict[str, dict[str, Any]] | None:
    """{id: facts} from codex-lb's ``/v1/models``, or None if that isn't what the reply is. An empty list is an
    answer: this key has no models. A fact the reply doesn't state is left out, never guessed."""
    from hermes_cli.chat_catalog import chat_catalog_ids

    data = reply.get("data") if isinstance(reply, Mapping) else None
    rows = data if isinstance(data, list) else []
    rows = [row for row in rows if isinstance(row, Mapping) and row.get("id") and isinstance(row["id"], str)]
    if not rows and data != []:
        return None
    chat = set(chat_catalog_ids([dict(row) for row in rows]))
    models: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["id"] not in chat or row["id"] in VARIANTS:  # _listed adds those, if config.yaml has them
            continue
        meta = row["metadata"] if isinstance(row.get("metadata"), Mapping) else {}
        facts: dict[str, Any] = {}
        if type(window := meta.get("context_window")) is int and window > 0:
            facts["context"] = window
        inputs = meta.get("input_modalities")
        if isinstance(inputs, list) and any(isinstance(kind, str) for kind in inputs):
            facts["vision"] = "image" in inputs
        levels = meta.get("supported_reasoning_levels")
        levels = [level for level in levels if isinstance(level, Mapping)] if isinstance(levels, list) else []
        efforts = [level["effort"] for level in levels if isinstance(level.get("effort"), str)]
        if row.get("supports_reasoning") is False:
            facts["efforts"] = []
        elif efforts:
            facts["efforts"] = efforts
        if isinstance(tiers := meta.get("service_tiers"), list):
            ids = [tier.get("id") for tier in tiers if isinstance(tier, Mapping)]
            facts["tiers"] = [tier for tier in ids if isinstance(tier, str)]
        models[row["id"]] = facts
    return models


def _configured(services: ModelServices) -> tuple[str, str] | None:
    """The gateway URL and key this profile sends requests with, or None if that can't be told from here."""
    from hermes_cli.config import load_config_readonly

    try:
        url = (services.secrets.get("CODEX_LB_NATIVE_BASE_URL") or "").strip().rstrip("/")
        key = (services.secrets.get("CODEX_LB_NATIVE_API_KEY") or "").strip()
    except RuntimeError:  # no profile bound to this call
        return None
    if not key or url in ("", NO_URL):
        return None
    default = load_config_readonly().get("model")  # as the default provider, its base_url replaces the variable
    if isinstance(default, Mapping) and default.get("provider") == "codex-lb-native":
        if str(default.get("base_url") or url).strip().rstrip("/") != url:
            return None
    return url, key


def _route(url: str, key: str) -> str:
    """Bind the saved catalog to the gateway and API key without storing either."""
    message = b"hermes-codex-lb:catalog:v1\0" + url.encode("utf-8", "surrogatepass")
    return hmac.digest(key.encode("utf-8", "surrogatepass"), message, "sha256").hex()


def _catalog_path() -> Path:
    from hermes_constants import get_hermes_home

    return Path(get_hermes_home()) / "cache" / "codex-lb-native-models.json"


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def _usable(facts: Any) -> bool:
    return (isinstance(facts, dict) and type(facts.get("context", 0)) is int
            and type(facts.get("vision", False)) is bool
            and all(isinstance(facts.get(name, []), list) for name in ("efforts", "tiers")))


def _capabilities(models: dict[str, dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    known = {  # what Astra has before the first model list
        model: {"context_window": 900_000, "supports_tools": True, "supports_vision": True,
                "supports_reasoning": True}
        for model in (MODEL, FAST, LARGE) if models is None or MODEL in models
    }
    models = models or {}
    for model in (*models, *(variant for variant in VARIANTS if _real(variant) in models)):
        facts = models[_real(model)]
        found = {"context_window": 900_000 if model in (FAST, LARGE) else facts.get("context"),
                 "supports_vision": facts.get("vision"),
                 "supports_reasoning": bool(facts["efforts"]) if "efforts" in facts else None}
        found = {name: value for name, value in found.items() if value is not None}
        if model == MODEL:  # its window here stays as it was
            found.pop("context_window", None)
        if found or model in known:
            known[model] = {**known.get(model, {}), **found}
    return known


_DEFAULT_CAPABILITIES = _capabilities(None)


def _prepare_catalog(saved: Any) -> tuple[str, dict[str, dict[str, Any]], dict[str, dict[str, Any]]] | None:
    if not isinstance(saved, dict):
        return None
    route, models = saved.get("route"), saved.get("models")
    if not isinstance(route, str) or not isinstance(models, dict) or not all(map(_usable, models.values())):
        return None
    clean = {model: facts for model, facts in models.items() if model not in VARIANTS}
    return route, clean, _capabilities(clean)


# {file: (its stamp when read or written, prepared (route, models, capabilities))}.
# After a failed write this is newer than the file.
_catalogs: dict[Path, tuple[tuple[int, int] | None, Any]] = {}


def _catalog(
    services: ModelServices, configured: tuple[str, str] | None = None
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]] | None:
    """Validated (models, capabilities) the configured gateway last gave the configured key, or None.
    On disk because chats run in processes that never fetch it. Called on every request: no network."""
    if configured is None:
        configured = _configured(services)
    if configured is None:
        return None
    try:
        path = _catalog_path()
        stamp = _stamp(path)
        entry = _catalogs.get(path)
        if entry is None or entry[0] != stamp:
            if stamp is None:
                _catalogs.pop(path, None)
                return None
            entry = (stamp, _prepare_catalog(json.loads(path.read_text(encoding="utf-8"))))
            _catalogs[path] = entry
        prepared = entry[1]
        if prepared is None or prepared[0] != _route(*configured):
            return None
        return prepared[1], prepared[2]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_catalog(route: str, models: dict[str, dict[str, Any]]) -> None:
    from hermes_constants import mkdir_under_hermes_home

    path, saved = _catalog_path(), {"route": route, "models": models}
    part = path.with_suffix(f".{os.getpid()}.{time.monotonic_ns()}.tmp")
    try:
        mkdir_under_hermes_home(path.parent)
        part.write_text(json.dumps(saved), encoding="utf-8")
        stamp = _stamp(part)
        part.replace(path)
    except OSError:  # this process still goes by the new list, until another one replaces the file
        stamp = _stamp(path)
        with suppress(OSError):
            part.unlink(missing_ok=True)
    _catalogs[path] = (stamp, _prepare_catalog(saved))


def _listed(models: dict[str, dict[str, Any]]) -> list[str]:
    """The gateway's own ids, each followed by its switches. A switch needs its tier in the catalog and its id in
    ``providers.codex-lb-native.models``: Hermes refuses to select an id that is in neither list."""
    from hermes_cli.config import load_config_readonly

    try:
        declared = load_config_readonly()["providers"]["codex-lb-native"]["models"]
        declared = set(declared) if isinstance(declared, (dict, list)) else set()
    except (KeyError, TypeError):
        declared = set()
    listed = []
    for model, facts in models.items():
        listed.append(model)
        listed += [
            variant for variant, (real, tier) in VARIANTS.items()
            if real == model and variant in declared
            and (tier is None or tier in facts.get("tiers", ()))
        ]
    return listed


def _supported_efforts(model: str | None, models: dict[str, dict[str, Any]] | None) -> tuple[str, ...] | None:
    from agent.reasoning_effort import OPENAI_COMPAT_WIRE_EFFORTS, codex_supported_efforts

    real = _real(model)
    known = codex_supported_efforts(real)
    listed = (models or {}).get(real, {}).get("efforts") if isinstance(real, str) else None
    if listed is None:
        return known if model in VARIANTS else None
    if not listed:
        return ()
    levels = tuple(level for level in listed if level in OPENAI_COMPAT_WIRE_EFFORTS)
    return (("none",) if "none" in known and "none" not in levels else ()) + levels if levels else None


def native(services: ModelServices) -> ProviderProfile:
    class Native(ProviderProfile):
        # Hermes reads these two fields when it needs them, so they can follow the gateway's model list.
        # ProviderProfile's constructor also assigns them, which the setters ignore.
        @property
        def fallback_models(self) -> tuple[str, ...]:
            entry = _catalog(services)
            return tuple(_listed({MODEL: {"tiers": ["priority"]}} if entry is None else entry[0]))

        @fallback_models.setter
        def fallback_models(self, _value: Any) -> None:
            pass

        @property
        def model_capabilities(self) -> dict[str, dict[str, Any]]:
            entry = _catalog(services)
            return _DEFAULT_CAPABILITIES if entry is None else entry[1]

        @model_capabilities.setter
        def model_capabilities(self, _value: Any) -> None:
            pass

        def fetch_models(
            self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0
        ) -> list[str] | None:
            url, api_key = (base_url or "").strip().rstrip("/"), (api_key or "").strip()
            if not api_key or url in ("", NO_URL):
                return None
            reply, reason = _get_json(url, api_key, "models", timeout, _MAX_MODELS_BODY)
            refused = reason in (_HTTP_ERROR.format(401), _HTTP_ERROR.format(403))
            models = {} if refused else _parse_models(reply)
            if models is None:  # an outage: keep the last list
                return None
            # Hermes adds fallback_models to this answer, so they have to agree, also when it's empty.
            if (url, api_key) == _configured(services):
                _save_catalog(_route(url, api_key), models)
            return _listed(models)

        def prepare_pool_entry(self, entry: Any, api_key: str) -> str:
            url = str(getattr(entry, "base_url", None) or "").rstrip("/")
            return "" if url in ("", NO_URL) else api_key

        def resolve_api_key_secret(self) -> tuple[str, str] | None:
            try:
                url = services.secrets.get("CODEX_LB_NATIVE_BASE_URL")
            except RuntimeError:  # no profile bound to this call: leave it to Hermes
                return None
            return None if (url or "").strip() else ("", "")

        def missing_credentials_hint(self) -> str:
            return "CODEX_LB_NATIVE_BASE_URL is also required. Restart Hermes after setting them."

        def account_usage_policy(self) -> dict[str, Any]:
            return {
                "display_mode": "persistent", "fetch_mode": "background", "precision": 0, "summary_label": _POOL_TITLE,
            }

        def fetch_account_usage(
            self, *, base_url: str | None = None, api_key: str | None = None
        ) -> AccountUsage | None:
            try:
                url = (base_url or services.secrets.get("CODEX_LB_NATIVE_BASE_URL") or "").strip()
                key = (api_key or services.secrets.get("CODEX_LB_NATIVE_API_KEY") or "").strip()
            except RuntimeError:  # no profile bound to this call: leave it to Hermes
                return None
            if not key or url.rstrip("/") in ("", NO_URL):
                return None
            reply, reason = _get_json(url, key, "usage", _USAGE_TIMEOUT, _MAX_USAGE_BODY)
            windows = _pool_windows(reply)
            if not windows:
                reason = reason or "codex-lb reported no pool usage for this key"
            return AccountUsage(provider=self.name, title=_POOL_TITLE, fetched_at=time.time(), windows=windows,
                                unavailable_reason=reason)

        def get_model_context_length(self, model: str) -> int | None:
            # Hermes doesn't read model_capabilities for this. It finds Astra's window itself.
            if model in (FAST, LARGE):
                return 900_000
            if model == MODEL:
                return None
            entry = _catalog(services)
            return entry[0].get(_real(model), {}).get("context") if entry is not None else None

        def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
            # Hermes picks these by model id before the plugin restores the real one, and lowers "max" for ids
            # it doesn't know. The gateway's list decides, except that it never mentions "none" (thinking off),
            # and "ultra" and "persistent" are client modes, not values to send.
            entry = _catalog(services)
            return _supported_efforts(model, entry[0] if entry is not None else None)

        def build_api_kwargs_extras(
            self, *, reasoning_config: dict[str, Any] | None = None, **context: Any
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            # Titles, compaction summaries and image descriptions skip the plugin's middleware, and Hermes
            # doesn't always strip "-900k" there, so the real id goes in here. Overriding this
            # hook turns off Hermes' own reasoning field: add it back. Hermes then lowers the effort by model id alone,
            # so pick one that both the gateway's list and Hermes accept, or send none.
            from agent.reasoning_effort import (
                clamp_reasoning_config,
                codex_supported_efforts,
                generic_nested_reasoning,
            )

            model, url = context.get("model"), str(context.get("base_url") or "").strip().rstrip("/")
            real = _real(model)
            if reasoning_config and isinstance(reasoning_config, dict):  # {} sends nothing
                configured = _configured(services)
                if configured is not None and (not url or url == configured[0]):
                    entry = _catalog(services, configured)
                    efforts = _supported_efforts(real, entry[0] if entry is not None else None)
                else:
                    efforts = None
                if efforts is not None:
                    efforts = [effort for effort in efforts if effort in codex_supported_efforts(real)]
                    if reasoning_config.get("enabled") is not False:
                        asked = {**reasoning_config, "effort": reasoning_config.get("effort") or "medium"}
                        reasoning_config = clamp_reasoning_config(asked, efforts) if set(efforts) - {"none"} else None
                    elif "none" not in efforts:
                        reasoning_config = None
            return generic_nested_reasoning(reasoning_config), {"model": real} if real != model else {}

    return Native(
        name="codex-lb-native",
        display_name="codex-lb (native)",
        description="Your own codex-lb gateway over the Responses API",
        api_mode="codex_responses",
        env_vars=("CODEX_LB_NATIVE_API_KEY", "CODEX_LB_NATIVE_BASE_URL"),
        base_url=NO_URL,
        # A key in the environment must not make this the automatic or auxiliary provider.
        ambient_credentials=True,
    )


plugin = Plugin()
plugin.model_provider(native)
