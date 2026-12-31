"""codex-lb as its own Hermes inference provider, used only when it's selected by name."""

import http.client
import json
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

from hermes_sdk import ModelServices, Plugin
from hermes_sdk.models import AccountUsage, UsageWindow
from hermes_sdk.providers import ProviderProfile

# There is no default gateway. The hooks below refuse a missing URL locally. Callers that supply
# their own key skip those hooks, so the default is also a reserved name (RFC 2606).
NO_URL = "https://set-codex-lb-native-base-url.invalid/v1"
_USAGE_TIMEOUT = 8.0  # Hermes gives this hook 10 s; time out here first, with a reason
_MAX_USAGE_BODY = 1 << 20
_POOL_TITLE = "codex-lb account pool"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect could carry the key to another host, so a 3xx reply is an error."""

    def redirect_request(self, *args: Any) -> None:
        return None


def _get_usage(base_url: str, key: str) -> tuple[Any, str]:
    """The parsed ``/usage`` reply and "", or None and a reason naming neither the URL nor the key."""
    if not base_url.lower().startswith(("http://", "https://")):
        return None, "the base URL is not http or https"
    try:
        request = urllib.request.Request(  # noqa: S310 - scheme checked above
            f"{base_url.rstrip('/')}/usage",
            headers={"Authorization": f"Bearer {key}", "User-Agent": "hermes-codex-lb"},
        )
        with urllib.request.build_opener(_NoRedirect()).open(request, timeout=_USAGE_TIMEOUT) as reply:
            body = reply.read(_MAX_USAGE_BODY + 1)
        if len(body) > _MAX_USAGE_BODY:
            return None, "the usage reply is too large"
        return json.loads(body), ""
    except urllib.error.HTTPError as exc:
        exc.close()
        return None, f"codex-lb answered HTTP {exc.code}"
    except (OSError, ValueError, RecursionError, http.client.HTTPException):
        return None, "codex-lb did not return a usage reply"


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
# Not real models: Hermes Desktop folds these ids into MODEL's row as its Fast and 900K switches.
# There is no "-900k-fast": Desktop has no switch for it, so the two can't be on together.
FAST, LARGE = f"{MODEL}-fast", f"{MODEL}-900k"


def native(services: ModelServices) -> ProviderProfile:
    class Native(ProviderProfile):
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
            reply, reason = _get_usage(url, key)
            windows = _pool_windows(reply)
            if not windows:
                reason = reason or "codex-lb reported no pool usage for this key"
            return AccountUsage(provider=self.name, title=_POOL_TITLE, fetched_at=time.time(), windows=windows,
                                unavailable_reason=reason)

        def get_model_context_length(self, model: str) -> int | None:
            # Hermes doesn't read model_capabilities for this. MODEL keeps the window it already had.
            return 900_000 if model in (FAST, LARGE) else None

        def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
            # Hermes picks these by model id before the plugin restores the real one. It doesn't know FAST,
            # and would lower "max".
            from agent.reasoning_effort import codex_supported_efforts

            return codex_supported_efforts(MODEL) if model == FAST else None

        def build_api_kwargs_extras(
            self, *, reasoning_config: dict[str, Any] | None = None, **context: Any
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            # Titles, compaction summaries and image descriptions skip the plugin's middleware, and Hermes
            # doesn't always strip "-900k" there, so the real id goes in here. Overriding this
            # hook turns off Hermes' own reasoning field: add it back.
            from agent.reasoning_effort import generic_nested_reasoning

            real = {"model": MODEL} if context.get("model") in (FAST, LARGE) else {}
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
        fallback_models=(MODEL, FAST, LARGE),
        # Exact ids only: other models keep Hermes' own metadata.
        model_capabilities={
            model: {
                "context_window": 900_000,
                "supports_tools": True,
                "supports_vision": True,
                "supports_reasoning": True,
            }
            for model in (MODEL, FAST, LARGE)
        },
    )


plugin = Plugin()
plugin.model_provider(native)
