# hermes-codex-lb

A [Hermes Agent](https://github.com/NousResearch/hermes-agent) plugin for people who route
Hermes through a [codex-lb](https://github.com/Soju06/codex-lb) gateway.

**Status: v0.1.1, pre-release.** Requires Hermes 0.23.6 or later. Earlier middleware probes
used Hermes's fake Responses server; live codex-lb acceptance is still pending.

## What it does

- **`/lbfast on|off|auto|status`**: asks codex-lb for the priority (fast) tier for the
  current session. Hermes core only sends that tier to first-party OpenAI endpoints
  (NousResearch/hermes-agent#78097), so this is an explicit opt-in for your own gateway.
  `auto` keeps fast on for the first 60 seconds of each user turn.
- **Separate cache keys for subagents**: Hermes gives all subagents of one parent the same
  prompt cache key. codex-lb keeps a key on one account, so parallel subagents spill onto
  others and lose their cache. The plugin gives each subagent its own key. Subagents that run
  one after another gain nothing and may re-read the shared start of the prompt.
- **Requested vs reported tier**: every response from codex-lb is checked for the tier it
  reports, and `/lbfast status` and the desktop page show the counts. The ChatGPT
  subscription backend reports `default` even when a priority request is applied, so a
  reported `default` is not proof that fast didn't run (gcs8/codex-lb#3).
- **Codex-LB page in Hermes Desktop** (sidebar entry + status-bar chip): pool remaining for
  the 5-hour and weekly windows, request/token/cost totals for the plugin's key, reported-tier
  counts, and banked reset credits.
- **Read-only or read/write**: in `read_write` mode the page can redeem a banked reset credit,
  after a confirmation dialog. It's never available to the model as a tool.

## Install

```bash
hermes plugins install https://github.com/gcs8/hermes-codex-lb
hermes plugins enable codex-lb
```

Then in Hermes Desktop, **Settings → Plugins → codex-lb**:

| Setting | What to put |
|---|---|
| codex-lb base URLs | The `/v1` URL(s) your Hermes provider uses for codex-lb, e.g. `http://codex-lb.example:2455/v1`. Middleware matches all listed URLs; `base_urls[0]` is used for management API calls (`/v1/usage`, `/v1/reset-credit`). |
| Default fast mode | `off` (default), `on` or `auto` for sessions that haven't used `/lbfast`. |
| Subagent cache keys | `separate` (default) or `shared`. See below. |
| Native session affinity | Off by default. Turn on for `codex-lb-native` to help the gateway reuse a cached prefix across text and image requests. |
| Images from earlier turns | `history` (default) or `turn`. Only for `codex-lb-native`. [See below](#optional-leave-out-images-from-earlier-turns). |
| Access mode | `read_only` (default) or `read_write`. |
| codex-lb API key | A codex-lb proxy API key, stored as `CODEX_LB_PLUGIN_API_KEY`. |

Give the plugin its own codex-lb key. It only needs `GET /v1/usage` and `/v1/reset-credit`,
so you can lock its allowed models to a name that doesn't exist and it can't run inference.

On [gcs8/codex-lb](https://github.com/gcs8/codex-lb) (fork builds from 2026-10-16 on) a key
also carries **Allow reset-credit redemption**. Leave it off for `read_only` (the default for
new keys) and codex-lb refuses redeems from the key with 403, whatever the plugin is set to.
Turn it on for `read_write`, otherwise the Redeem button always fails. Keys created before
that build were backfilled with the permission on; check them. Upstream Soju06/codex-lb has
no such permission yet.

The same settings live in `config.yaml` under `plugins.entries.codex-lb.settings`.

## Optional: the `codex-lb-native` provider

Tested only on Hermes 1.1.2. On Hermes 1.0.8 and 0.23.6 the plugin loaded without it.

The plugin also registers `codex-lb-native`, a provider that sends model requests to your
gateway over the Responses API. It knows that `gpt-6.3-astra` has a 900,000-token context,
tools and native image input. The only supported use is selecting it for a session.

1. In your Hermes profile's `.env`, set a codex-lb key that has inference access, and the URL.
   Then restart Hermes.

   ```bash
   CODEX_LB_NATIVE_API_KEY=...
   CODEX_LB_NATIVE_BASE_URL=https://codex-lb.example/v1
   ```

   Use HTTPS when the gateway supports it. Plain HTTP sends the inference key, conversation,
   images and tool results unencrypted to the gateway and any proxy on the path.

2. Put the same URL in the plugin's **codex-lb base URLs** if you want `/lbfast`, separate cache
   keys and tier counts on this route.
3. In a session, run `/model gpt-6.3-astra --provider codex-lb-native --session`.

When both variables are set, the Hermes model picker also shows the remaining account pool for
`CODEX_LB_NATIVE_API_KEY` on the `codex-lb-native` row, fetched in the background from
`GET {CODEX_LB_NATIVE_BASE_URL}/usage`. It uses that inference key, never `CODEX_LB_PLUGIN_API_KEY`.

**Switch back before removing the plugin or its settings.** In every session you plan to
resume, run `/model <previous-model> --provider <previous-provider> --session`. Confirm the
provider and try a harmless prompt before removing the two variables. If you can't verify a
session, leave it closed and start a new one. In a Hermes 1.1.2 test, removing the plugin first
silently sent the resumed conversation through another provider on the same URL, using that
provider's key.

**Don't make it your default.** If `model.provider` is `codex-lb-native` and `model.base_url` is
also the URL of an entry under `providers:`, Hermes sends that entry's key instead of
`CODEX_LB_NATIVE_API_KEY`. The plugin can't prevent this. `hermes model` and `/model --global`
can save that combination. If it's already your default:

1. Run `hermes model` and pick your previous provider and model.
2. In `config.yaml`, check that `model.provider` is that provider and that `model.base_url` is its
   URL or absent.
3. Start a new session and select `codex-lb-native` with `--session` as above.

### What each model can do

The provider reads the gateway's `/v1/models` each time Hermes loads the model list, and keeps the last copy in
`cache/codex-lb-native-models.json` in your Hermes profile. From it Hermes learns each model's context size, whether
it takes images and which reasoning efforts it accepts. Models added to the gateway later work the same way. The
copy is used only with the gateway URL and key it came from, and stays in use while that gateway is down. After
installing or updating the plugin, or changing the URL or key, choose **Refresh models** once in the model picker.
Until then only `gpt-6.3-astra` and its switches from `config.yaml` are listed.

- **Audio needs a config line.** Hermes reads audio support only from `config.yaml` for this provider. Without
  `supports_audio: true`, it doesn't send a recording itself to the model. Add it only for models that list `audio`.
- **Key in the two variables.** With a key from `hermes auth add` or another `model.base_url`, the plugin can't tell
  which list applies and uses none.
- **`plugins.isolation: host`:** Hermes reads image support and the offline list without your key there, so those stay
  as they are before the first refresh.
- **Removed models.** When the gateway answers with an empty list, 401 or 403, the plugin drops what it knew at once.
  Hermes 1.1.2 can still show the old names after that first refresh. Close and reopen the picker, or refresh again.
- **Ultra** is sent on your own turns as the highest effort the model lists, up to `max`. Titles, compaction summaries
  and image descriptions are also held to Hermes' own limit for the model: `xhigh` at most for `gpt-6-astra` and
  models Hermes doesn't know. **Persistent** isn't available on this
  provider yet ([NousResearch/hermes-agent#175015](https://github.com/NousResearch/hermes-agent/issues/175015)).

### Optional: audio, and Fast and 900K switches in the model picker

Ids ending in `-fast` and `-900k` show up in Hermes Desktop as **Fast** and **900K** switches on the base
model's row. `gpt-6.2-sol-ultrafast` gets its own row. All are off until you pick them. They aren't real models:
the plugin or Hermes puts the real id back before sending. An id is listed only if it's in `config.yaml` and the
gateway lists the model with that tier. Keep the lines you want:

```yaml
providers:
  codex-lb-native:
    models:            # only this key: no URL or API key here
      gpt-6.3-astra: {supports_audio: true}
      gpt-6.3-astra-fast: {supports_audio: true}
      gpt-6.3-astra-900k: {supports_audio: true}
      gpt-6.2-astra-fast: {}
      gpt-6.2-sol-fast: {}
      gpt-6.2-sol-ultrafast: {}   # costs far more quota than Fast
      gpt-6.1-sol-fast: {}
      gpt-6-astra-fast: {}
      gpt-5.6-sol-fast: {}
      gpt-5.6-terra-fast: {}
      gpt-5.6-luna-fast: {}
compression:
  model_thresholds:
    "codex-lb-native:gpt-6.3-astra": 0.27        # about 243K, also used with Fast on
    "codex-lb-native:gpt-6.3-astra-900k": 0.85   # about 765K
```

- **One at a time.** Fast and 900K can't both be on.
- **Other models** with a priority tier have no switch. Use `/lbfast on` for those.
- **Fast** asks for the priority tier (**Ultrafast** for the `ultrafast` tier) on the conversation and on subagents that use its model, not on
  subagents set to their own model, titles, compaction summaries or image descriptions. It wins over `/lbfast off` and `auto`. After a switch,
  `/lbfast status` may show the old state until your next message.
- **Set the effort after switching.** Hermes puts it back to your default when Fast or 900K changes.
- **"Model option update failed"** may appear in Desktop 1.1.2 when you turn Fast on. Fast still works;
  [NousResearch/hermes-agent#180603](https://github.com/NousResearch/hermes-agent/pull/180603) removes the message.
- **900K** only changes when Hermes compacts. Without the second threshold line it compacts like the base model.
- **Switching** changes the model name in the system prompt, so the cached prefix isn't reused until you
  switch back. Turning Fast on or off also leaves out encrypted reasoning made under the other id.
- **Your gateway must accept the suffixed ids.** The final summary Hermes asks for at its step limit
  skips the plugin and sends that name. For Astra 6.3, codex-lb needs
  [gcs8/codex-lb#117](https://github.com/gcs8/codex-lb/pull/117) for this, or that summary fails.

### Optional: leave out images from earlier turns

In our tests on Dec 30, 2026, requests that contained a PNG reported 0 cached tokens, and so did every
later text message while the PNG was still in the chat. Set **Images from earlier turns** to `turn`
to leave old images out of later requests. That lets text prompts reuse a cached prefix again when
the provider supports it. It doesn't guarantee a cache hit or lower latency.

- **Sent unchanged:** images in your latest message, and images that tools return while Hermes works on
  it. All text, attachment paths and tool calls stay too, in the same order.
- **Left out:** images from earlier messages and tool results. A short note takes each one's place. It
  tells the model to open your local attachment again with `vision_analyze`, or to ask you for it.
- **Not touched:** your saved chat, your files, other providers (even on the same URL), and any
  request where the plugin can't be sure when your turn began. That usually includes the rest of a turn
  after Hermes compacts the chat, changes or drops an earlier image, or after the plugin restarts.

**To send every image again for one turn,** start your message with `[keep-images]`, followed by a
space or a new line. It covers that message, its tool calls and any turn Hermes starts by itself,
until your next message. Send it in a new message, not a mid-turn steer or correction.
The plugin recognizes Hermes 1.1.2 timestamps and the usual model-switch notes. A sender name,
a joined background notice, or a note that a model override ended or was cleared can hide the
marker. If that happens, send it again as a separate message.

What to expect:

- `[keep-images]` can only send what Hermes still has in the chat. After a restart that is at
  most the newest few images (`vision.replay_recent_images`, default 3), and it was none when we tested an
  image attached through the Desktop gateway. Compaction can remove images too.
- Opening an image again needs the `vision_analyze` tool and the attachment's file. Hermes 1.1.2 deletes
  files in its media cache after about 24 hours, even if the chat still shows the path. This
  setting doesn't change how long Hermes keeps files. If the file is gone, attach the image again.
- The note doesn't suggest opening web addresses. For an image that came from a link or a tool, such as a
  screenshot, use `[keep-images]` or get the image again.
- The model may answer from what it said about an image earlier. If the pixels matter, use `[keep-images]`.
- Once Hermes has answered your message, a turn it starts by itself, for example when a background task
  finishes, leaves that message's images out too. They stay if the answer failed, was stopped or was still
  running, if another provider answered, or if your message started with `[keep-images]`. A plugin or
  scheduled message that looks like ordinary text counts as a new message.
- `/btw`-style side questions count as a new message. The final summary Hermes asks for when it hits
  its step limit doesn't pass through plugins, so it includes all images.

### Other limits

- **No URL set:** Hermes reports missing credentials before sending a model request. If a key is passed directly,
  for example with `--api-key`, Hermes skips that check and tries
  `https://set-codex-lb-native-base-url.invalid/v1`. That name is reserved and shouldn't resolve, but
  your DNS server or proxy sees it, and a proxy or DNS server that answers for it could receive the
  connection.
- **Name:** don't give an entry called `codex-lb-native` under `providers:` a URL. Hermes would use that entry.
- **Context:** 900,000 is what Hermes plans for. Your gateway and account must allow it.

## What it does on your machine (disclosure)

- **Network, plugin page:** HTTP requests to `base_urls[0]` (the first configured codex-lb base
  URL) for `/v1/usage` and `/v1/reset-credit`, with the plugin's API key.
  Management requests honor standard environment proxy variables (`HTTP_PROXY`, `HTTPS_PROXY`,
  `NO_PROXY`). Plain `http://` base URLs routed through a configured proxy send the request
  (including the `Authorization: Bearer` header) to that proxy; `https://` base URLs tunnel
  end-to-end via HTTP `CONNECT` through an HTTP proxy; an `https://` proxy to an `https://`
  base URL is rejected. Set `NO_PROXY` (or unset proxy vars) to bypass proxies.
- **Network, `codex-lb-native`:** when you select it, Hermes sends your conversation, including
  images and tool results, to `CODEX_LB_NATIVE_BASE_URL` with `CODEX_LB_NATIVE_API_KEY`. Once both
  are set, Hermes may also request that URL's `/models` list and `/usage` pool remaining percentages
  for the model picker and `/usage`. Audio is sent only for models you give `supports_audio: true`.
- **Model requests:** adds `service_tier: "priority"` to requests bound for any configured URL in
  `base_urls`, only while fast mode is on for that session, and to `codex-lb-native` requests while the
  model picker's Fast switch is on. If you add `gpt-6.2-sol-ultrafast` to `config.yaml` and pick it, requests carry
  `service_tier: "ultrafast"` instead. Both tiers use more of your subscription quota, Ultrafast far more.
- **Native session affinity:** `native_session_affinity: true` sends a stable `session-id` on
  text and image requests to configured `codex-lb-native` URLs. The UUID derives from the gateway URL
  and Hermes session ID. Requests sharing a session ID share this tag. A new ID starts a new session.
  The plugin defers to session and thread headers on the request or in the current Hermes config.
  Restart clients after changing those defaults. The relay can pin a session more strictly than a
  prompt cache key, which may limit failover. Cache hits are not guaranteed. This setting does not
  change image retention, subagent requests or the service tier.
- **Cache keys:** replaces `prompt_cache_key` on subagent requests bound for those URLs, unless
  you set `shared`.
- **Images:** with `image_retention: turn`, replaces images from earlier turns with a short note in
  `codex-lb-native` requests. It reads and writes no files for this and doesn't log image contents.
- **Writes upstream:** redeeming a reset credit (`POST /v1/reset-credit`), only in
  `read_write` mode and only after you confirm in the dialog. Redeems are logged locally.
- **Local storage:** `plugin-data/codex-lb/state.db` in your Hermes profile: per-session fast
  mode, reported-tier counts and the redeem log. No prompts or responses are stored.
  `cache/codex-lb-native-models.json`: model ids, context sizes, image support, efforts and tiers from the gateway,
  with an HMAC-SHA256 tag of the gateway URL, keyed by the API key. Neither value is stored in the catalog.
- **Read-only is enforced by codex-lb only on gcs8/codex-lb.** There, a key without
  "Allow reset-credit redemption" cannot redeem (gcs8/codex-lb#2 shipped 2026-10-16).
  Upstream codex-lb lets any key that can read usage also redeem, so against upstream use a
  key whose account pool you're comfortable with.
- No telemetry, no shell commands, no background processes. While Hermes Desktop is open, the
  status-bar chip polls the plugin's backend (`/status` and `/usage`) every 60 seconds; opening
  the Codex-LB page also polls `/reset-credits` every 60 seconds.

## Known limits

- `/lbfast` uses only the `session_id` passed by Hermes. If it is missing or blank,
  the command returns “No active session.” without reading or changing session state.
- The built-in `/fast` doesn't drive this; use `/lbfast`. The model picker's Fast switch works only on
  `codex-lb-native`.
  If you had `agent.service_tier` set, it does nothing on a codex-lb provider anyway.
- Per-account detail and error breakdowns need a summary endpoint in codex-lb
  (gcs8/codex-lb#1).

## Development

```bash
HERMES_SRC=/path/to/hermes-agent tests/run.sh        # unit + backend route tests
HERMES_SRC=/path/to/hermes-agent tests/e2e/run.sh    # real Hermes processes, incl. turn isolation
hermes plugins validate . --install-deps              # catalog admission checks
```

`HERMES_SRC` is a Hermes checkout with its test environment built
(`python -m pm.build_env --source . --out .venv --group dev --group test`).
Design notes: [docs/DESIGN.md](docs/DESIGN.md). Hook verification: [docs/probes/](docs/probes/).

`tests/run.sh` also requires Node.js 22 or newer and runs the desktop component tests.
They load the complete uncompiled module with synthetic SDK and React hook doubles,
covering weekly-only pools, zero remaining capacity, backend errors, cached-token labels
and reported-tier wording. These tests do not exercise real React rendering, CSS,
React Query scheduling or a live Hermes Desktop. Catalog screenshots and live acceptance
remain separate checks. To run just that synthetic component suite:

```bash
node --experimental-vm-modules --test tests/desktop/test_plugin.mjs
```

The unit runner keeps its HOME, TMPDIR and Hermes runtime directory inside its disposable
scratch copy. Set TMPDIR before invoking it to choose the scratch parent.

## License

MIT