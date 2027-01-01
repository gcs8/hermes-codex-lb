"""codex-lb as its own Hermes inference provider, used only when it's selected by name."""

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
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
        return None, f"codex-lb answered HTTP {exc.code}"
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


def _parse_models(reply: Any) -> dict[str, dict[str, Any]]:
    """{id: facts} from codex-lb's ``/v1/models``. A fact the reply doesn't state is left out, never guessed."""
    from hermes_cli.chat_catalog import chat_catalog_ids

    rows = reply.get("data") if isinstance(reply, Mapping) else None
    rows = [row for row in rows if isinstance(row, Mapping)] if isinstance(rows, list) else []
    chat = {mid for mid in chat_catalog_ids([dict(row) for row in rows]) if isinstance(mid, str) and mid}
    models: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row.get("id"), str) or row["id"] not in chat:
            continue
        meta = row["metadata"] if isinstance(row.get("metadata"), Mapping) else {}
        facts: dict[str, Any] = {}
        if type(window := meta.get("context_window")) is int and window > 0:
            facts["context"] = window
        if isinstance(inputs := meta.get("input_modalities"), list):
            facts["vision"] = "image" in inputs
        if isinstance(levels := meta.get("supported_reasoning_levels"), list):
            efforts = [level.get("effort") for level in levels if isinstance(level, Mapping)]
            if efforts or row.get("supports_reasoning") is False:
                facts["efforts"] = [effort for effort in efforts if isinstance(effort, str)]
        if isinstance(tiers := meta.get("service_tiers"), list):
            ids = [tier.get("id") for tier in tiers if isinstance(tier, Mapping)]
            facts["tiers"] = [tier for tier in ids if isinstance(tier, str)]
        models[row["id"]] = facts
    return models


def _catalog_path() -> Path:
    from hermes_constants import get_hermes_home

    return Path(get_hermes_home()) / "cache" / "codex-lb-native-models.json"


_catalogs: dict[Path, tuple[tuple[int, int], dict[str, dict[str, Any]]]] = {}


def _catalog() -> dict[str, dict[str, Any]]:
    """The model list this Hermes profile last got from the gateway; {} before the first. On disk because chats
    run in processes that never fetch it. Called on every request, so it never uses the network."""
    try:
        path = _catalog_path()
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        if (cached := _catalogs.get(path)) is None or cached[0] != stamp:
            models = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(models, dict) or not all(isinstance(facts, dict) for facts in models.values()):
                return {}
            cached = _catalogs[path] = (stamp, models)
        return cached[1]
    except (OSError, ValueError):
        return {}


def _save_catalog(models: dict[str, dict[str, Any]]) -> None:
    from hermes_constants import mkdir_under_hermes_home

    try:
        path = _catalog_path()
        mkdir_under_hermes_home(path.parent)
        part = path.with_suffix(f".{os.getpid()}.{time.monotonic_ns()}.tmp")
        part.write_text(json.dumps(models), encoding="utf-8")
        part.replace(path)
    except OSError:  # the picker still gets its list; capabilities stay as they were
        pass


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
            if real == model and variant in declared and variant not in models
            and (tier is None or tier in facts.get("tiers", ()))
        ]
    return listed


def native(services: ModelServices) -> ProviderProfile:
    class Native(ProviderProfile):
        # Hermes reads these two fields when it needs them, so they can follow the gateway's model list.
        # ProviderProfile's constructor also assigns them, which the setters ignore.
        @property
        def fallback_models(self) -> tuple[str, ...]:
            return tuple(_listed(_catalog())) or (MODEL, FAST, LARGE)

        @fallback_models.setter
        def fallback_models(self, _value: Any) -> None:
            pass

        @property
        def model_capabilities(self) -> dict[str, dict[str, Any]]:
            models = _catalog()
            known = {  # what Astra has before the first model list
                model: {"context_window": 900_000, "supports_tools": True, "supports_vision": True,
                        "supports_reasoning": True}
                for model in (MODEL, FAST, LARGE)
            }
            for model in (*models, *VARIANTS):
                facts = models.get(_real(model), {})
                found = {"context_window": self.get_model_context_length(model) or facts.get("context"),
                         "supports_vision": facts.get("vision"),
                         "supports_reasoning": bool(facts["efforts"]) if "efforts" in facts else None}
                found = {name: value for name, value in found.items() if value is not None}
                if model == MODEL:  # its window here stays as it was
                    found.pop("context_window", None)
                if found or model in known:
                    known[model] = {**known.get(model, {}), **found}
            return known

        @model_capabilities.setter
        def model_capabilities(self, _value: Any) -> None:
            pass

        def fetch_models(
            self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0
        ) -> list[str] | None:
            url = (base_url or "").strip().rstrip("/")
            if not api_key or url in ("", NO_URL):
                return None
            models = _parse_models(_get_json(url, api_key, "models", timeout, _MAX_MODELS_BODY)[0])
            if not models:
                return None
            _save_catalog(models)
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
            # Hermes doesn't read model_capabilities for this. It finds real ids' windows itself.
            if model in (FAST, LARGE):
                return 900_000
            return _catalog().get(_real(model), {}).get("context") if model in VARIANTS else None

        def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
            # Hermes picks these by model id before the plugin restores the real one, and lowers "max" for ids
            # it doesn't know. The gateway's list decides, except that it never mentions "none" (thinking off),
            # and "ultra" and "persistent" are client modes, not values to send.
            from agent.reasoning_effort import OPENAI_COMPAT_WIRE_EFFORTS, codex_supported_efforts

            real = _real(model)
            known = codex_supported_efforts(real)
            listed = _catalog().get(real, {}).get("efforts") if isinstance(real, str) else None
            if listed is None:
                return known if model in VARIANTS else None
            if not listed:
                return ()
            levels = tuple(level for level in listed if level in OPENAI_COMPAT_WIRE_EFFORTS)
            return (("none",) if "none" in known and "none" not in levels else ()) + levels if levels else None

        def build_api_kwargs_extras(
            self, *, reasoning_config: dict[str, Any] | None = None, **context: Any
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            # Titles, compaction summaries and image descriptions skip the plugin's middleware, and Hermes
            # doesn't always strip "-900k" there, so the real id goes in here. Overriding this
            # hook turns off Hermes' own reasoning field: add it back.
            from agent.reasoning_effort import generic_nested_reasoning

            model = context.get("model")
            real = {"model": _real(model)} if _real(model) != model else {}
            return generic_nested_reasoning(reasoning_config), real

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
