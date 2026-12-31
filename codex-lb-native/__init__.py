"""codex-lb as its own Hermes inference provider, used only when it's selected by name."""

from typing import Any

from hermes_sdk import ModelServices, Plugin
from hermes_sdk.providers import ProviderProfile

# There is no default gateway. The hooks below refuse a missing URL locally. Callers that supply
# their own key skip those hooks, so the default is also a reserved name (RFC 2606).
NO_URL = "https://set-codex-lb-native-base-url.invalid/v1"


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

    return Native(
        name="codex-lb-native",
        display_name="codex-lb (native)",
        description="Your own codex-lb gateway over the Responses API",
        api_mode="codex_responses",
        env_vars=("CODEX_LB_NATIVE_API_KEY", "CODEX_LB_NATIVE_BASE_URL"),
        base_url=NO_URL,
        # A key in the environment must not make this the automatic or auxiliary provider.
        ambient_credentials=True,
        fallback_models=("gpt-6.3-astra",),
        # Exact ids only: other models keep Hermes' own metadata.
        model_capabilities={
            "gpt-6.3-astra": {
                "context_window": 900_000,
                "supports_tools": True,
                "supports_vision": True,
                "supports_reasoning": True,
            }
        },
    )


plugin = Plugin()
plugin.model_provider(native)
