# hermes-codex-lb design

Status: shipped (v0.1.0, pre-release).

## Goal

Make a [codex-lb](https://github.com/Soju06/codex-lb) gateway visible and controllable from Hermes:

1. Choose fast mode (OpenAI priority tier) per session for requests routed to codex-lb.
2. Show what codex-lb reported: requested vs reported tier, key totals, and cache share.
3. Show pool health in the desktop app: 5h / weekly window usage, resets, credits.

Hermes core deliberately sends `service_tier` only to first-party endpoints
(NousResearch/hermes-agent#78097, closed not planned). A plugin is the supported
way for a user to opt their own gateway in.

## Surfaces used (Hermes >= 0.23.6)

Hermes passes `session_id` directly to the `/lbfast` command handler. If the caller omits
it or supplies a blank ID, the command returns before reading or writing session state.
The plugin uses these interfaces without patching Hermes core (catalog rule 9).

| Need | Surface | Notes |
|---|---|---|
| Add `service_tier: priority` to codex-lb requests | `ctx.register_middleware("llm_request", ...)` | Receives `request`, `provider`, `base_url`, `session_id`; returns `{"request": {...}}`. Only touches requests whose `base_url` matches a configured codex-lb URL. |
| Give each subagent its own cache key | same `llm_request` middleware | Acts when `platform` is `subagent`. The key is a hash of the shared key and the subagent's session ID, so it stays the same for the subagent's whole session. |
| Leave out images from earlier turns | same `llm_request` middleware | Acts when `image_retention` is `turn`, `provider` is `codex-lb-native` and `api_mode` is `codex_responses`. Keeps one small in-memory entry per turn; see Behaviour notes. |
| Read the tier the response reported | `ctx.register_middleware("llm_execution", ...)` | Wraps the provider call; reads `service_tier` off the returned response. The `post_api_request` hook payload doesn't carry the reported tier (raw usage is stripped), so the execution wrapper is the public way to see it. Verified on v0.22.0: docs/probes/. |
| Per-session switch | `ctx.register_command("lbfast", ...)` | `/lbfast on\|off\|auto\|status`. Under turn isolation the command runs in the parent process and requests run in the compute-host child, so state lives in `plugin_db("codex-lb", "state.db")` (SQLite) keyed by the active session ID. |
| Usage numbers | codex-lb `GET /v1/usage` with a proxy API key | Totals, credit limits, primary/secondary pool windows (queried against `base_urls[0]`). |
| Per-account / error detail | codex-lb `GET /v1/lb/summary` | Doesn't exist yet: gcs8/codex-lb#1 (read-only, key-scoped, off by default). |
| Desktop UI | `desktop/plugin.js` via `@hermes/plugin-sdk` | Status-bar chip (5h/weekly pool remaining % with status dot and fast-request count tooltip) and a Codex-LB page. Data comes from the plugin's Python backend (`ctx.rest`), so the API key never reaches the renderer. |

## Package layout (one install, both halves)

Per the Desktop plugin SDK's "one package, both SDKs" pattern:

```
hermes-codex-lb/
├── plugin.yaml            # agent half: middleware, /lbfast, config_schema
├── __init__.py            # middleware and /lbfast slash command
├── lbcore.py              # shared config, SQLite state, and codex-lb HTTP client
├── dashboard/
│   ├── manifest.json      # { "name": "codex-lb", "api": "plugin_api.py" }
│   └── plugin_api.py      # backend routes /api/plugins/codex-lb/*; holds the API key
└── desktop/
    └── plugin.js          # page + sidebar nav and status-bar chip
```

The renderer never sees the key; it calls `ctx.rest(...)` and the Python backend talks to codex-lb.

## Desktop UI

- **Page** (`ROUTES_AREA` + `SIDEBAR_NAV_AREA` row "Codex-LB"): pool windows, banked reset
  credits, key totals, requested vs reported tier counts, and (v2) per-account detail, errors,
  and model mix. The goal is that you don't need to open the codex-lb dashboard for day-to-day stats.
- **Status-bar chip**: 5h and weekly pool remaining % (with status dot), tooltip with
  priority-request count, and click-to-open navigation to the Codex-LB page.
- **Settings** live in Settings → Plugins → codex-lb via `plugin.yaml`'s `config_schema`
  (no separate preferences pane).
- Built from the SDK UI kit (`Button`, `Badge`, `StatusDot`, `ConfirmDialog`, ...), styled with
  theme variables only, data via the shared React Query client.

## Modes: read-only and read/write

`mode: read_only | read_write`, default `read_only`.

| | read_only | read_write |
|---|---|---|
| Pool usage, credits, reported tier, stats page | yes | yes |
| List banked reset credits (`GET /v1/reset-credit`) | yes | yes |
| Redeem a reset credit (`POST /v1/reset-credit`) | no | yes, human-confirmed |
| Fast-tier toggle | yes | yes |

Rules for write actions:

- Only a person triggers them: a button behind a `ConfirmDialog`, or a slash command.
  They are **not** exposed as model tools, so the agent can't spend a banked reset on its
  own (catalog rule 12, approvals).
- The confirm dialog names the account (masked email or alias), the credit's expiry, and
  that it can't be undone.
- Every write is logged to the plugin's own storage (time, account alias, result).

**Enforcement.** Upstream codex-lb lets any API key that can read usage also redeem
reset credits (`validate_usage_api_key` guards both routes), so against upstream `read_only`
in the plugin is a client-side promise only. gcs8/codex-lb added the key-level permission
(gcs8/codex-lb#2, shipped 2026-10-16 as `allow_reset_credit_redeem`, off by default for new
keys): there, a key without it gets 403 `reset_credit_redeem_forbidden` on
`POST /v1/reset-credit`, and `read_write` needs a key with it on. The README says which
applies to which build.

## Config

```yaml
plugins:
  enabled: [codex-lb]
  entries:
    codex-lb:
      settings:
        base_urls: ["http://codex-lb.example:2455/v1"]   # which providers count as codex-lb
        default_fast: off        # off | on | auto
        subagent_cache_keys: separate  # separate | shared
        image_retention: history  # history | turn (codex-lb-native only)
        mode: read_only          # read_only | read_write
```

The API key for `/v1/usage` is a `config_schema` secret read with
`agent.secret_scope.get_secret(...)` (catalog rule 11). The plugin never reads
Hermes's provider `key_cmd`, `.env` or `auth.json`.

## Behaviour notes

- **Billing.** The priority tier costs more quota. The plugin only sends it when
  the user turns it on, and the README says so.
- **Reported tier is not proof.** The ChatGPT subscription backend reports
  `service_tier: default` on `priority` requests even when Fast is applied: on
  2026-10-16, `priority` ran about 32-36% faster than no tier while every
  response said `default` (gcs8/codex-lb#3, Soju06/codex-lb#1454). The counter
  shows what responses reported, split into priority / another tier / none, and
  never calls a reported `default` a downgrade (#17, #12).
- **Prompt caching.** `service_tier` is a per-request parameter; it doesn't change
  the prompt prefix, so toggling it shouldn't break the cache.
- **Where a turn starts.** Hermes adds steers, nudges and corrections to a turn as user messages,
  and marks them only in its own history, not in the request. Counting model replies doesn't work
  either, because a reasoning-only reply can leave no trace. On a turn's first call the last user
  message is the user's own, apart from corrections and notices that are recognised by their text. The
  plugin records that message's index and text length, one salted hash of its text and of the images up to
  it (position, message type and role, tool call ID, and image URL or file ID), and whether it asked for
  `[keep-images]`. It keeps this under the `turn_id` and
  `task_id`, in memory only and for at most 256 turns. (Side questions in one turn share a `turn_id`.)
  Later calls must match that hash at the same index. If they don't, or there is no record, the request
  goes out unchanged. So an image is only left out if the turn's first call already had it in the same
  place. Checked against Hermes 1.1.2.
- **Unattended runs.** No prompts, no blocking calls on the request path. Usage
  polling runs off the request path and fails quietly.

## Out of scope

- Managing codex-lb accounts, keys or settings (that's the codex-lb dashboard).
- Steering (that's a Hermes core fix, not a plugin concern).
