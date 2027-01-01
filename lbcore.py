"""Shared state and codex-lb client for the codex-lb plugin.

Loaded by both halves: the agent half (``__init__.py``: middleware and ``/lbfast``) and the
dashboard backend (``dashboard/plugin_api.py``). Under ``dashboard.turn_isolation`` slash
commands run in the parent gateway process while model requests run in the compute-host
child, so nothing here may live only in memory: per-session state goes through
``plugin_db`` (SQLite, WAL) under the active profile's ``plugin-data/codex-lb/``.
"""

from __future__ import annotations

import base64
import collections
import contextlib
import contextvars
import copy
import hashlib
import http.client
import inspect
import ipaddress
import json
import logging
import math
import os
import re
import socket
import sqlite3
import ssl
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Literal

log = logging.getLogger(__name__)

PLUGIN_ID = "codex-lb"
SECRET_NAME = "CODEX_LB_PLUGIN_API_KEY"  # noqa: S105 - setting name
FAST_MODES = ("off", "on", "auto")
AUTO_WINDOW_SECONDS = 60
PRIORITY = "priority"
UNKNOWN_TIER = "unknown"  # what record_tier stores when the response carried no service_tier
_LITERAL_PREFIX = "literal:"  # bijective escape for literal served tiers colliding with UNKNOWN_TIER or the prefix
_MAX_REDEEM_HISTORY = 500
_HTTP_TIMEOUT = 10.0
_MAX_BODY = 1 << 20
_READ_CACHE_TTL = 5.0
_READ_CACHE_MAX_ENTRIES = 64
_POOL_MAX_IDLE_PER_HOST = 4
_POOL_MAX_HOSTS = 8
_POOL_IDLE_TTL = 60.0
MAX_CREDIT_ID_LENGTH = 256
_SETTINGS_CACHE_MAX = 32
_DB_INIT_CACHE_MAX = 32
_TURN_WINDOW_PRUNE_AGE = AUTO_WINDOW_SECONDS * 10
_TURN_WINDOW_PRUNE_BATCH = 256
_MAX_TURN_WINDOW_ROWS = 10_000
_ENV_REF_RE = re.compile(r"\$\{([^}]+)\}")
_NON_ENV_SOURCE_RE = re.compile(r"^[a-z][a-z0-9_-]*:")
_ACTIVE_CFG: contextvars.ContextVar[Mapping[str, Any] | None] = contextvars.ContextVar("codex_lb_cfg", default=None)
NATIVE_PROVIDER = "codex-lb-native"
OMITTED_IMAGE = (
    "[An earlier image was here and is not included in this request. If the user's message lists it as a local "
    "attachment, vision_analyze can open that path. Otherwise ask the user to start a message with [keep-images] "
    "or to attach the image again.]"
)
# What Hermes puts before the user's own words: gateway timestamps and model-switch notes.
_ADDED_BEFORE_RE = re.compile(
    r"(?:\s*\[(?:(?:[A-Z][a-z]{2} )?\d{4}-\d{2}-\d{2}[T ][^\]\n]+\]"
    r"|Note: model was just switched from [^\n]*? Adjust your self-identification accordingly\.\]"
    r"|System: The active model for this chat has changed to [^\n]*? what model/provider is active\.\]))*\s*"
)
_KEEP_IMAGES_RE = re.compile(r"\[keep-images\](?:\s|\Z)")
# Background notices Hermes writes as user messages to start a turn by itself.
_NOTICE_RE = re.compile(
    r"\[(?:ASYNC DELEGATION|Background process |kanban\] "
    r"|IMPORTANT: (?:Background process |Shell hook wake|\d+ background "
    r"|Watch patterns disabled |Watch-pattern ))"
)
# Mid-turn steers, corrections, nudges and recovery notes Hermes writes as user messages.
_MID_TURN_USER_RE = re.compile(
    r"(?:\[(?:OUT-OF-BAND USER MESSAGE|System(?: note)?:|Context from the interrupted assistant response\])"
    r"|Your previous turn indicated a tool call but none was included\."
    r"|You just executed tool calls but returned an empty response\.)"
)
_COMPACTION_USER_RE = re.compile(
    r"(?:\[(?:CONTEXT COMPACTION|CONTEXT SUMMARY\]:|PRIOR CONTEXT)"
    r"|Continue from the compressed conversation context above\.)"
)
_TURN_STARTS_MAX = 256
_turn_starts_lock = threading.Lock()
# (turn_id, task_id) -> index and text length of the user message that began the turn, a salted hash of that text
# and the images up to it, and whether it asked for [keep-images]. A turn's calls share one process; side questions
# share a turn_id but not a task_id.
_turn_starts: collections.OrderedDict[tuple[str, Any], tuple[int, int, int, bool]] = collections.OrderedDict()
_redeem_lock = threading.Lock()
_redeem_in_flight: set[tuple[Any, str, str]] = set()


# ── config ──────────────────────────────────────────────────────────────────────

_SETTINGS_CACHE_LOCK = threading.Lock()
# resolved_config_path -> (user_sig, managed_sig, loader_obj, env_snapshot, parsed_settings)
_SETTINGS_CACHE: dict[str, tuple[Any, Any, Any, tuple[tuple[str, str | None], ...], dict[str, Any]]] = {}


def _env_ref_var_name(ref: str) -> str | None:
    """Env-var name referenced by a ``${VAR}`` or ``${env:VAR}`` token, or ``None``."""
    ref = ref.strip()
    if ref.startswith("env:"):
        return ref[4:].strip() or None
    if ":" in ref and _NON_ENV_SOURCE_RE.match(ref):
        return None
    return ref or None


def _env_ref_lookup(name: str) -> str | None:
    """Resolve an env-expansion variable using the same secret-scope rules as Hermes config."""
    try:
        from agent.secret_scope import current_secret_scope
        from agent.secret_scope import get_secret as _get_secret

        if current_secret_scope() is None:
            return os.environ.get(name)
        return _get_secret(name)
    except (ImportError, AttributeError):
        return os.environ.get(name)


def _load_yaml_document(text: str) -> Any:
    """Parse a raw YAML document with Hermes's safe loader (or PyYAML fallback)."""
    try:
        from hermes_yaml import safe_load
    except ImportError:
        from yaml import safe_load
    return safe_load(text)


def _collect_env_ref_names(doc: Any, names: set[str]) -> None:
    """Recursively collect ``${VAR}`` / ``${env:VAR}`` names from parsed YAML keys and values."""
    stack: list[Any] = [doc]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            for raw_ref in _ENV_REF_RE.findall(node):
                var_name = _env_ref_var_name(raw_ref)
                if var_name is not None:
                    names.add(var_name)
        elif isinstance(node, Mapping):
            node_id = id(node)
            if node_id in seen:
                continue
            seen.add(node_id)
            for key, val in node.items():
                stack.append(key)
                stack.append(val)
        elif isinstance(node, (list, tuple, set, frozenset)):
            node_id = id(node)
            if node_id in seen:
                continue
            seen.add(node_id)
            stack.extend(node)


def _extract_env_refs(*paths: str | None) -> tuple[str, ...] | None:
    """Return sorted env-var names referenced via ``${...}`` in parsed YAML *paths*, or ``None`` to bypass cache."""
    names: set[str] = set()
    for path in paths:
        if not path:
            continue
        try:
            with open(path, encoding="utf-8-sig") as f:
                text = f.read()
        except (OSError, UnicodeDecodeError):
            return None
        try:
            doc = _load_yaml_document(text)
        except Exception:
            return None
        if doc is None:
            continue
        if not isinstance(doc, Mapping):
            return None
        _collect_env_ref_names(doc, names)
    return tuple(sorted(names))


def _env_snapshot(names: tuple[str, ...]) -> tuple[tuple[str, str | None], ...]:
    return tuple((name, _env_ref_lookup(name)) for name in names)


def _env_snapshot_matches(snapshot: tuple[tuple[str, str | None], ...]) -> bool:
    return all(_env_ref_lookup(name) == expected for name, expected in snapshot)


def _managed_config_stat() -> tuple[str, tuple[int, int, int, int, int] | None] | None:
    """Return ``(managed_path, stat_sig_or_None)`` for the active managed overlay, or ``None`` to bypass cache."""
    # Hermes loads the effective settings; this path only invalidates our file cache.
    managed_dir = os.environ.get("HERMES_MANAGED_DIR", "").strip() or "/etc/hermes"
    managed_path = os.path.abspath(os.path.join(managed_dir, "config.yaml"))
    try:
        mst = os.stat(managed_path)
    except FileNotFoundError:
        return (managed_path, None)
    except OSError:
        return None
    return (managed_path, (mst.st_dev, mst.st_ino, mst.st_mtime_ns, mst.st_ctime_ns, mst.st_size))


def _config_cache_sig() -> (
    tuple[str, tuple[int, int, int, int, int], tuple[str, tuple[int, int, int, int, int] | None]] | None
):
    """Return ``(config_path, user_stat_sig, managed_stat_sig)`` for the active profile,
    or ``None`` when caching must be bypassed (missing file, non-file backend, frozen worker snapshot)."""
    backend_env = os.environ.get("HERMES_CONFIG_BACKEND", "").strip().lower()
    if backend_env and backend_env != "file":
        return None
    swp = sys.modules.get("agent.safe_worker_policy")
    if swp is not None:
        snapshot_fn = getattr(swp, "worker_config_snapshot", None)
        if callable(snapshot_fn) and snapshot_fn() is not None:
            return None
    try:
        from hermes_constants import get_hermes_home

        resolved = os.path.abspath(os.path.join(get_hermes_home(), "config.yaml"))
        st = os.stat(resolved)
    except (ImportError, OSError):
        return None
    managed_sig = _managed_config_stat()
    if managed_sig is None:
        return None
    user_sig = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)
    return (resolved, user_sig, managed_sig)


def settings(*, bypass_cache: bool = False) -> dict[str, Any]:
    """``plugins.entries.codex-lb.settings`` from the active profile (read-only view)."""
    from hermes_cli.config import load_config_readonly

    cache_sig = None if bypass_cache else _config_cache_sig()
    if cache_sig is not None:
        resolved, user_sig, managed_sig = cache_sig
        with _SETTINGS_CACHE_LOCK:
            cached = _SETTINGS_CACHE.get(resolved)
            if (
                cached is not None
                and cached[0] == user_sig
                and cached[1] == managed_sig
                and cached[2] is load_config_readonly
                and _env_snapshot_matches(cached[3])
            ):
                return copy.deepcopy(cached[4])

    env_snapshot: tuple[tuple[str, str | None], ...] | None = None
    if cache_sig is not None:
        resolved, _, managed_sig = cache_sig
        managed_path = managed_sig[0] if managed_sig[1] is not None else None
        ref_names = _extract_env_refs(resolved, managed_path)
        if ref_names is not None:
            env_snapshot = _env_snapshot(ref_names)

    config = load_config_readonly()
    plugins = config.get("plugins") if isinstance(config, Mapping) else None
    entries = plugins.get("entries") if isinstance(plugins, Mapping) else None
    entry = entries.get(PLUGIN_ID) if isinstance(entries, Mapping) else None
    value = entry.get("settings") if isinstance(entry, Mapping) else None
    parsed = copy.deepcopy(dict(value)) if isinstance(value, Mapping) else {}

    if (
        cache_sig is not None
        and env_snapshot is not None
        and type(config).__name__ != "FailedConfigRead"
        and _env_snapshot_matches(env_snapshot)
        and _config_cache_sig() == cache_sig
    ):
        resolved, user_sig, managed_sig = cache_sig
        with _SETTINGS_CACHE_LOCK:
            if len(_SETTINGS_CACHE) >= _SETTINGS_CACHE_MAX and resolved not in _SETTINGS_CACHE:
                _SETTINGS_CACHE.pop(next(iter(_SETTINGS_CACHE)), None)
            _SETTINGS_CACHE[resolved] = (user_sig, managed_sig, load_config_readonly, env_snapshot, parsed)
    return copy.deepcopy(parsed)


_DEFAULT_SETTINGS = settings


def _current_settings(cfg: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
    if cfg is not None:
        return cfg
    scoped = _ACTIVE_CFG.get()
    return scoped if scoped is not None else settings()


@contextmanager
def using_settings(cfg: Mapping[str, Any]) -> Iterator[None]:
    """Bind a pre-loaded settings mapping for the current request/context."""
    token = _ACTIVE_CFG.set(cfg)
    try:
        yield
    finally:
        _ACTIVE_CFG.reset(token)


def _norm_url(url: Any) -> str:
    if not isinstance(url, str):
        return ""
    url = url.strip(" ")
    if any(c.isspace() or not c.isprintable() or c in "?#\\" for c in url):
        return ""
    try:
        parts = urllib.parse.urlsplit(url)
        host, port = parts.hostname, parts.port
        if parts.scheme not in ("http", "https") or not host or "@" in parts.netloc or parts.netloc.endswith(":"):
            return ""
        if parts.netloc.startswith("["):
            if not re.fullmatch(r"\[[0-9a-fA-F:.]+(?:%25[\w.~-]+)?\](?::[0-9]+)?", parts.netloc, re.ASCII):
                return ""
            host = f"[{ipaddress.ip_address(host)}]"
        else:
            name = host.removesuffix(".")
            if len(name) > 253 or not all(
                re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in name.split(".")
            ):
                return ""
    except ValueError:
        return ""
    if port is not None and port != (443 if parts.scheme == "https" else 80):
        host = f"{host}:{port}"
    return urllib.parse.urlunsplit((parts.scheme, host, parts.path.rstrip("/"), "", ""))


def base_urls(cfg: Mapping[str, Any] | None = None) -> list[str]:
    raw = _current_settings(cfg).get("base_urls")
    if isinstance(raw, str):
        raw = [raw]
    elif not isinstance(raw, (list, tuple, set)):
        return []
    return [u for u in (_norm_url(x) for x in raw) if u]


def is_codex_lb_url(url: Any, cfg: Mapping[str, Any] | None = None) -> bool:
    target = _norm_url(url)
    return bool(target) and target in base_urls(cfg)


def separate_subagent_keys(cfg: Mapping[str, Any] | None = None) -> bool:
    return str(_current_settings(cfg).get("subagent_cache_keys") or "separate").strip().lower() != "shared"


def subagent_cache_key(shared_key: Any, session_id: Any) -> str | None:
    """A cache key for one subagent, derived from the one Hermes gives all of its parent's subagents.

    codex-lb keeps a key on one account and one upstream socket. Parallel subagents on one key
    spill onto other accounts and lose their cache. None when there is nothing to split.
    """
    if not (isinstance(shared_key, str) and shared_key and isinstance(session_id, str) and session_id):
        return None
    return "pck_" + hashlib.sha256(f"{shared_key}|{session_id}".encode("utf-8", "surrogatepass")).hexdigest()[:24]


def image_retention(cfg: Mapping[str, Any] | None = None) -> str:
    value = _current_settings(cfg).get("image_retention")
    return "turn" if isinstance(value, str) and value.strip().lower() == "turn" else "history"


def _user_message(item: Mapping[str, Any]) -> tuple[str, bool] | None:
    """The text the user wrote and whether anything is attached, or None for any other item."""
    if item.get("role") != "user" or item.get("type") not in (None, "message"):
        return None
    content = item.get("content")
    parts = content if isinstance(content, list) else [{"type": "input_text", "text": content}]
    texts = [part["text"] for part in parts if isinstance(part, Mapping) and isinstance(part.get("text"), str)]
    attached = any(isinstance(part, Mapping) and part.get("type") != "input_text" for part in parts)
    return _ADDED_BEFORE_RE.sub("", "\n".join(texts), count=1), attached


def _start_digest(items: list[dict[str, Any]], text: str) -> int:
    """Salted hash of the text and of every image in ``items``: which it is and where."""
    images = []
    for index, item in enumerate(items):
        parts = item.get("output" if item.get("type") == "function_call_output" else "content")
        for position, part in enumerate(parts if isinstance(parts, list) else ()):
            if isinstance(part, Mapping) and part.get("type") == "input_image":
                # A fresh tool call can return the same pixels in the same slot after compaction.
                carrier = (item.get("type"), item.get("role"), item.get("call_id"))
                images.append((index, position, carrier, part.get("image_url"), part.get("file_id")))
    return hash((text, *images))


def _answered(items: list[dict[str, Any]]) -> bool:
    """Whether ``items`` ends with a finished model reply. A pending tool call or a steer would come after it.

    Hermes replays a model's own message with its status. Text Hermes writes itself to close a failed or
    interrupted turn, and a partly streamed answer, has none, so the images stay.
    """
    last = items[-1] if items else {}
    return (
        last.get("role") == "assistant" and last.get("status") == "completed" and last.get("phase") != "commentary"
    )


def _find_turn_start(items: list[dict[str, Any]]) -> tuple[int, int, int, bool] | None:
    """Locate the boundary message for a turn's first API call, or None when the boundary is unclear."""
    notices: list[tuple[int, str]] = []
    for index in range(len(items) - 1, -1, -1):
        if items[index].get("type") == "compaction":
            return None
        text, attached = _user_message(items[index]) or ("", False)
        if not text and not attached or _MID_TURN_USER_RE.match(text):
            continue
        if not attached and _COMPACTION_USER_RE.match(text):
            return None
        if attached or not _NOTICE_RE.match(text):
            break
        notices.append((index, text))
    else:
        return None
    keep = _KEEP_IMAGES_RE.match(text) is not None
    # Step forward so consecutive notices keep the same prefix even if a later notice stalls.
    for notice, notice_text in () if keep else reversed(notices):
        if _answered(items[index + 1 : notice]):
            index, text = notice, notice_text
    return index, len(text), _start_digest(items[: index + 1], text), keep


def _turn_start(items: list[dict[str, Any]], api_call_count: int, key: tuple[str, Any]) -> tuple[int, bool] | None:
    """Index of the user message that began the turn and whether it asked for [keep-images], or None if unknown.

    Hermes adds steers, nudges and corrections as user messages mid-turn and the wire doesn't mark them,
    so only the turn's first call shows which message is the user's. Later calls append to that history.
    If the message or any image up to it changed or moved, Hermes rewrote the history and the start is
    unknown. So an image can only be left out if the turn's first call already had it in that place.
    """
    with _turn_starts_lock:
        start = _turn_starts.get(key)
        if start is None:
            if api_call_count != 1:
                return None
            start = _find_turn_start(items)
            if start is None:
                return None
        _turn_starts[key] = start
        _turn_starts.move_to_end(key)
        if len(_turn_starts) > _TURN_STARTS_MAX:
            _turn_starts.popitem(last=False)
    index, length, digest, keep = start
    if index >= len(items) or (message := _user_message(items[index])) is None:
        return None
    # Hermes can append a reminder to the message for one request, so compare only the original length.
    return (index, keep) if _start_digest(items[: index + 1], message[0][:length]) == digest else None


def omit_earlier_images(
    request: Mapping[str, Any], api_call_count: Any, turn_id: Any, task_id: Any = None
) -> list[dict[str, Any]] | None:
    """A copy of the request's input without images from before the current turn, or None to send it as it is."""
    items, extra = request.get("input"), request.get("extra_body") or {}
    if type(api_call_count) is not int or api_call_count < 1 or not isinstance(extra, Mapping):
        return None
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        return None
    # Only a request that carries its whole history can be split into turns.
    partial = ("previous_response_id", "conversation")
    if "input" in extra or any(source.get(key) for source in (request, extra) for key in partial):
        return None
    if not isinstance(turn_id, str) or not turn_id:
        return None
    found = _turn_start(items, api_call_count, (turn_id, task_id))
    if found is None or found[1]:
        return None
    start = found[0]
    result, omitted = list(items), False
    for index, item in enumerate(items[:start]):
        field = "output" if item.get("type") == "function_call_output" else "content"
        parts = item.get(field)
        if (field == "content" and item.get("role") != "user") or not isinstance(parts, list):
            continue
        images = [isinstance(part, Mapping) and part.get("type") == "input_image" for part in parts]
        if any(images):
            note = {"type": "input_text", "text": OMITTED_IMAGE}
            result[index] = {**item, field: [dict(note) if im else p for p, im in zip(parts, images, strict=True)]}
            omitted = True
    return result if omitted else None


def default_fast(cfg: Mapping[str, Any] | None = None) -> str:
    value = str(_current_settings(cfg).get("default_fast") or "off").strip().lower()
    return value if value in FAST_MODES else "off"


def mode(cfg: Mapping[str, Any] | None = None) -> str:
    value = str(_current_settings(cfg).get("mode") or "read_only").strip().lower()
    return "read_write" if value == "read_write" else "read_only"


def api_key() -> str:
    from agent.secret_scope import get_secret

    return str(get_secret(SECRET_NAME) or "").strip()


# ── per-session state (shared across the parent/child process split) ───────────────

_SCHEMA = """
CREATE TABLE IF NOT EXISTS fast_mode (
    session_id TEXT PRIMARY KEY, mode TEXT NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS tier_counts (
    session_id TEXT NOT NULL, requested TEXT NOT NULL, served TEXT NOT NULL,
    n INTEGER NOT NULL DEFAULT 0, last_at REAL NOT NULL,
    PRIMARY KEY (session_id, requested, served));
CREATE INDEX IF NOT EXISTS idx_tier_counts_last_at ON tier_counts(last_at DESC);
CREATE TABLE IF NOT EXISTS turn_window (
    session_id TEXT PRIMARY KEY, opened_at REAL NOT NULL, turn_id TEXT NOT NULL DEFAULT '');
CREATE INDEX IF NOT EXISTS idx_turn_window_opened_at ON turn_window(opened_at);
CREATE TABLE IF NOT EXISTS redeem_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, account_alias TEXT NOT NULL,
    ok INTEGER NOT NULL, detail TEXT NOT NULL);
"""


_SCHEMA_VERSION = 1
_EXPECTED_SCHEMA_OBJECT_COUNT = 6
_SCHEMA_OBJECTS_PRESENT_SQL = (
    "SELECT COUNT(*) FROM sqlite_master "
    "WHERE (type = 'table' AND name IN ('fast_mode', 'tier_counts', 'turn_window', 'redeem_log')) "
    "OR (type = 'index' AND name IN ('idx_tier_counts_last_at', 'idx_turn_window_opened_at'))"
)

_DB_INIT_LOCK = threading.Lock()
_INITIALIZED_DBS: dict[tuple[str, int, int, int], bool] = {}


def _has_turn_id_column(conn: Any) -> bool:
    return any(row[1] == "turn_id" for row in conn.execute("PRAGMA table_info(turn_window)"))


def _schema_objects_present(conn: Any) -> bool:
    """Return ``True`` when every expected table, index, column, and schema version exists on *conn*."""
    try:
        row = conn.execute(_SCHEMA_OBJECTS_PRESENT_SQL).fetchone()
        if not row or int(row[0]) != _EXPECTED_SCHEMA_OBJECT_COUNT:
            return False
        uv_row = conn.execute("PRAGMA user_version").fetchone()
        if not uv_row or int(uv_row[0]) < _SCHEMA_VERSION:
            return False
        return _has_turn_id_column(conn)
    except Exception:
        return False


def _db_identity(conn: Any) -> tuple[str, int, int, int] | None:
    """Return ``(resolved_path, st_dev, st_ino, schema_version)`` for a non-empty file-backed
    ``main`` DB (``schema_version > 0``), or ``None`` for in-memory/uninitialized DBs."""
    try:
        rows = conn.execute("PRAGMA database_list").fetchall()
        ver_row = conn.execute("PRAGMA schema_version").fetchone()
    except Exception:
        return None
    if not ver_row:
        return None
    schema_ver = int(ver_row[0])
    if schema_ver <= 0:
        return None
    db_file = ""
    for row in rows:
        if len(row) >= 3 and row[1] == "main":
            db_file = str(row[2] or "")
            break
    if not db_file or db_file == ":memory:":
        return None
    try:
        resolved = os.path.abspath(db_file)
        st = os.stat(resolved)
    except OSError:
        return None
    if st.st_size == 0:
        return None
    return (resolved, st.st_dev, st.st_ino, schema_ver)


def _migrate_db(conn) -> None:
    needs_turn_id = not _has_turn_id_column(conn)
    needs_version = conn.execute("PRAGMA user_version").fetchone()[0] < _SCHEMA_VERSION
    if not needs_turn_id and not needs_version:
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        if not _has_turn_id_column(conn):  # Another process may have migrated while we waited.
            conn.execute("ALTER TABLE turn_window ADD COLUMN turn_id TEXT NOT NULL DEFAULT ''")
        if conn.execute("PRAGMA user_version").fetchone()[0] < _SCHEMA_VERSION:
            rows = conn.execute("SELECT session_id, requested, served, n, last_at FROM tier_counts")
            legacy_rows = [
                (sid, req, served, n, last_at)
                for sid, req, served, n, last_at in rows
                if isinstance(served, str) and served.strip().lower().startswith(_LITERAL_PREFIX)
            ]
            for sid, req, served, _n, _last_at in legacy_rows:
                conn.execute(
                    "DELETE FROM tier_counts WHERE session_id = ? AND requested = ? AND served = ?",
                    (sid, req, served),
                )
            for sid, req, served, n, last_at in legacy_rows:
                new_served = _LITERAL_PREFIX + served.strip().lower()
                conn.execute(
                    "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(session_id, requested, served) DO UPDATE "
                    "SET n = tier_counts.n + excluded.n, last_at = MAX(tier_counts.last_at, excluded.last_at)",
                    (sid, req, new_served, n, last_at),
                )
            conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
        conn.commit()
    except BaseException:
        if conn.in_transaction:
            conn.rollback()
        raise


def _db():
    from plugins.plugin_storage import plugin_db

    conn = plugin_db(PLUGIN_ID, "state.db")
    ident = _db_identity(conn)
    if ident is not None:
        with _DB_INIT_LOCK:
            cached = ident in _INITIALIZED_DBS
        if cached and _schema_objects_present(conn):
            return conn
    try:
        conn.executescript(_SCHEMA)
        _migrate_db(conn)
    except BaseException:
        conn.close()
        raise
    post_ident = _db_identity(conn)
    if post_ident is not None:
        with _DB_INIT_LOCK:
            stale = [k for k in _INITIALIZED_DBS if k[0] == post_ident[0] and k != post_ident]
            for k in stale:
                _INITIALIZED_DBS.pop(k, None)
            if len(_INITIALIZED_DBS) >= _DB_INIT_CACHE_MAX and post_ident not in _INITIALIZED_DBS:
                _INITIALIZED_DBS.pop(next(iter(_INITIALIZED_DBS)), None)
            _INITIALIZED_DBS[post_ident] = True
    return conn


def _read_fast(conn: Any, session_id: str, cfg: Mapping[str, Any] | None = None) -> str:
    row = conn.execute("SELECT mode FROM fast_mode WHERE session_id = ?", (session_id,)).fetchone()
    return row[0] if row and row[0] in FAST_MODES else default_fast(cfg)


def get_fast(session_id: str, cfg: Mapping[str, Any] | None = None) -> str:
    if not session_id:
        return default_fast(cfg)
    conn = _db()
    try:
        return _read_fast(conn, session_id, cfg)
    finally:
        conn.close()


_DEFAULT_GET_FAST = get_fast

# Ids only Hermes knows, listed by codex-lb-native for the model picker: {id: (real model, service tier)}.
# codex-lb-native/__init__.py says which models are here. Hermes turns ``-900k`` back into the real id itself
# on a chat's own requests.
NATIVE_TIER_MODELS = {
    **{f"{model}-fast": (model, PRIORITY) for model in (
        "gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-sol", "gpt-6-astra", "gpt-5.6-sol",
        "gpt-5.6-terra", "gpt-5.6-luna")},
    "gpt-6.2-sol-ultrafast": ("gpt-6.2-sol", "ultrafast"),
}


def picker_tier(session_id: str) -> str | None:
    """The tier the model picked for this session asks for, "" if none, from the model Hermes saved for it.

    None if Hermes hasn't saved it yet, as in a new session before its first message.
    """
    try:
        from hermes_constants import get_hermes_home

        uri = (Path(get_hermes_home()) / "state.db").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=1)) as conn:
            row = conn.execute("SELECT billing_provider, model FROM sessions WHERE id = ?", (session_id,)).fetchone()
    except Exception:  # no saved sessions yet, or a Hermes that stores them differently
        return None
    if not row or not all(row):
        return None
    return NATIVE_TIER_MODELS.get(row[1], ("", ""))[1] if row[0] == NATIVE_PROVIDER else ""


def set_fast(session_id: str, value: str) -> None:
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a non-empty string")
    if value not in FAST_MODES:
        raise ValueError(f"fast mode must be one of {', '.join(FAST_MODES)}")
    conn = _db()
    try:
        with conn:
            conn.execute(
                "INSERT INTO fast_mode(session_id, mode, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET mode = excluded.mode, updated_at = excluded.updated_at",
                (session_id, value, time.time()),
            )
            if value == "off":
                conn.execute("DELETE FROM turn_window WHERE session_id = ?", (session_id,))
    finally:
        conn.close()


def _is_first_call(api_call_count: Any) -> bool:
    return isinstance(api_call_count, int) and not isinstance(api_call_count, bool) and api_call_count == 1


def _prune_turn_windows(conn: Any, now: float, keep_session_id: str | None = None) -> None:
    """Bound ``turn_window`` growth without time-evicting ``turn_id`` rows below cap.

    - Rule A: prune expired anonymous rows (``turn_id = ''``) older than
      ``_TURN_WINDOW_PRUNE_AGE`` in bounded ``_TURN_WINDOW_PRUNE_BATCH`` batches.
    - Rule B: only when total rows exceed ``_MAX_TURN_WINDOW_ROWS``, evict the
      oldest expired ``turn_id != ''`` rows (``opened_at < now - AUTO_WINDOW_SECONDS``)
      up to ``min(excess, remaining_batch)``, excluding ``keep_session_id``.
    """
    batch = max(0, int(_TURN_WINDOW_PRUNE_BATCH))
    if batch == 0:
        return

    cur = conn.execute(
        "DELETE FROM turn_window WHERE session_id IN ("
        "SELECT session_id FROM turn_window "
        "WHERE turn_id = '' AND opened_at < ? AND (? IS NULL OR session_id != ?) "
        "ORDER BY opened_at LIMIT ?)",
        (now - _TURN_WINDOW_PRUNE_AGE, keep_session_id, keep_session_id, batch),
    )

    remaining_batch = batch - max(0, cur.rowcount)
    if remaining_batch <= 0:
        return

    max_rows = max(0, int(_MAX_TURN_WINDOW_ROWS))
    excess_row = conn.execute(
        "SELECT COUNT(*) FROM (SELECT 1 FROM turn_window LIMIT ? OFFSET ?)",
        (remaining_batch, max_rows),
    ).fetchone()
    to_evict = int(excess_row[0]) if excess_row else 0
    if to_evict <= 0:
        return

    conn.execute(
        "DELETE FROM turn_window WHERE session_id IN ("
        "SELECT session_id FROM turn_window "
        "WHERE turn_id != '' AND opened_at < ? AND (? IS NULL OR session_id != ?) "
        "ORDER BY opened_at LIMIT ?)",
        (now - AUTO_WINDOW_SECONDS, keep_session_id, keep_session_id, to_evict),
    )


def _auto_window_open(
    session_id: str,
    api_call_count: Any,
    now: float,
    turn_id: Any = None,
    conn: Any = None,
) -> bool:
    """Keep the current turn's original opening time. Without a turn ID, call one
    can start a new window after expiry, but cannot extend a recent window."""
    turn = turn_id if isinstance(turn_id, str) else ""
    first_call = _is_first_call(api_call_count)
    owned = conn is None
    if owned:
        conn = _db()

    def window_state():
        row = conn.execute("SELECT opened_at, turn_id FROM turn_window WHERE session_id = ?", (session_id,)).fetchone()
        elapsed = now - row[0] if row else None
        active = elapsed is not None and 0 <= elapsed < AUTO_WINDOW_SECONDS
        if turn:
            should_open = first_call if row is None else row[1] != turn
        else:
            should_open = first_call and (elapsed is None or elapsed >= AUTO_WINDOW_SECONDS)
        return active, should_open

    try:
        active, should_open = window_state()
        if not should_open:
            return active
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            # The command can switch modes between get_fast() and acquiring the lock.
            mode_row = conn.execute("SELECT mode FROM fast_mode WHERE session_id = ?", (session_id,)).fetchone()
            if mode_row and mode_row[0] in ("off", "on"):
                return mode_row[0] == "on"
            active, should_open = window_state()
            if not should_open:
                return active
            conn.execute(
                "INSERT INTO turn_window(session_id, opened_at, turn_id) VALUES (?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET opened_at = excluded.opened_at, turn_id = excluded.turn_id",
                (session_id, now, turn),
            )
            _prune_turn_windows(conn, now, keep_session_id=session_id)
            return True
    finally:
        if owned:
            conn.close()


def wants_priority(
    session_id: str,
    api_call_count: Any = None,
    now: float | None = None,
    *,
    turn_id: Any = None,
    cfg: Mapping[str, Any] | None = None,
) -> bool:
    if get_fast is not _DEFAULT_GET_FAST:
        current = get_fast(session_id)
        if current == "on":
            return True
        if current == "auto" and session_id:
            return _auto_window_open(session_id, api_call_count, time.time() if now is None else now, turn_id)
        return False
    if not session_id:
        return default_fast(cfg) == "on"
    conn = _db()
    try:
        current = _read_fast(conn, session_id, cfg)
        if current == "on":
            return True
        if current == "auto":
            return _auto_window_open(
                session_id,
                api_call_count,
                time.time() if now is None else now,
                turn_id,
                conn=conn,
            )
        return False
    finally:
        conn.close()


def _norm_requested(value: Any) -> str:
    if not isinstance(value, str):
        return "none"
    norm = value.strip().lower()
    return norm or "none"


def _encode_served(value: Any) -> str:
    if not isinstance(value, str):
        return UNKNOWN_TIER
    norm = value.strip().lower()
    if not norm:
        return UNKNOWN_TIER
    if norm == UNKNOWN_TIER or norm.startswith(_LITERAL_PREFIX):
        return _LITERAL_PREFIX + norm
    return norm


def _norm_stored_served(value: Any) -> str:
    if not isinstance(value, str):
        return UNKNOWN_TIER
    if value == UNKNOWN_TIER:
        return UNKNOWN_TIER
    norm = value.strip().lower()
    if not norm:
        return UNKNOWN_TIER
    if norm.startswith(_LITERAL_PREFIX):
        return norm
    return _encode_served(norm)


def format_served_tier(tier: str) -> str:
    """Human-readable label for a stored ``served`` tier token."""
    if tier == UNKNOWN_TIER:
        return "none"
    if tier.startswith(_LITERAL_PREFIX):
        return tier[len(_LITERAL_PREFIX) :]
    return tier


def record_tier(session_id: str, requested: Any, served: Any) -> None:
    sid = session_id if isinstance(session_id, str) else ""
    req_tier = _norm_requested(requested)
    served_tier = _encode_served(served)
    conn = _db()
    try:
        with conn:
            conn.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, 1, ?) "
                "ON CONFLICT(session_id, requested, served) DO UPDATE SET n = n + 1, last_at = excluded.last_at",
                (sid, req_tier, served_tier, time.time()),
            )
    finally:
        conn.close()


def tier_summary(session_id: str | None = None) -> dict[str, Any]:
    """Counts by (requested, served); per session when ``session_id`` is given, else totals.

    ``served`` is the tier the response *reported*, not proof of what ran: the ChatGPT subscription
    backend reports ``default`` even when a ``priority`` request is applied (gcs8/codex-lb#3, #17).
    Priority requests are split by what was reported: ``priority``, another tier, or no tier (#12)."""
    conn = _db()
    try:
        if session_id is not None:
            rows = conn.execute(
                "SELECT requested, served, n, last_at FROM tier_counts WHERE session_id = ?", (session_id,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT requested, served, SUM(n), MAX(last_at) FROM tier_counts GROUP BY requested, served"
            ).fetchall()
    finally:
        conn.close()
    buckets: dict[tuple[str, str], list[Any]] = {}
    for raw_req, raw_served, n, last_at in rows:
        key = (_norm_requested(raw_req), _norm_stored_served(raw_served))
        count = int(n)
        ts = float(last_at)
        if key in buckets:
            buckets[key][0] += count
            if ts > buckets[key][1]:
                buckets[key][1] = ts
        else:
            buckets[key] = [count, ts]
    counts = [{"requested": r, "served": s, "n": n} for (r, s), (n, _) in buckets.items()]
    last_item = max(buckets.items(), key=lambda item: (item[1][1], item[0][0], item[0][1])) if buckets else None
    asked = [c for c in counts if c["requested"] == PRIORITY]
    reported = sum(c["n"] for c in asked if c["served"] == PRIORITY)
    unreported = sum(c["n"] for c in asked if c["served"] == UNKNOWN_TIER)
    return {
        "counts": counts,
        "priority_requested": sum(c["n"] for c in asked),
        "priority_reported": reported,
        "priority_reported_other": sum(c["n"] for c in asked) - reported - unreported,
        "priority_unreported": unreported,
        "priority_reported_by_tier": {
            s: sum(c["n"] for c in asked if c["served"] == s) for s in sorted({c["served"] for c in asked})
        },
        "last": (
            {"requested": last_item[0][0], "served": last_item[0][1], "at": last_item[1][1]} if last_item else None
        ),
    }


def log_redeem(account_alias: str, ok: bool, detail: str) -> None:
    conn = _db()
    try:
        with conn:
            conn.execute(
                "INSERT INTO redeem_log(at, account_alias, ok, detail) VALUES (?, ?, ?, ?)",
                (time.time(), account_alias, 1 if ok else 0, detail[:500]),
            )
    finally:
        conn.close()


def redeem_history(limit: int = 20) -> list[dict[str, Any]]:
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError("limit must be an int")
    if limit <= 0:
        return []
    capped = min(limit, _MAX_REDEEM_HISTORY)
    conn = _db()
    try:
        rows = conn.execute(
            "SELECT at, account_alias, ok, detail FROM redeem_log ORDER BY id DESC LIMIT ?", (capped,)
        ).fetchall()
    finally:
        conn.close()
    history = []
    for at, account, ok, detail in rows:
        if ok:
            try:
                result = json.loads(detail)
            except ValueError:
                result = {}
            detail = json.dumps(_redeem_result(result))
        history.append({"at": at, "account": account, "ok": bool(ok), "detail": detail})
    return history


# ── codex-lb client ─────────────────────────────────────────────────────────────


class CodexLbError(RuntimeError):
    """An error from the plugin or a status returned by the upstream server."""

    def __init__(self, message: str, status: int = 502, *, source: Literal["local", "upstream"] = "upstream") -> None:
        super().__init__(message)
        self.status = status
        self.source = source


class CodexLbTimeout(CodexLbError):
    def __init__(self) -> None:
        super().__init__("Upstream request timed out", 504)


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


class _InFlight:
    __slots__ = ("event", "value", "error", "generation", "waiters")

    def __init__(self, generation: int) -> None:
        self.event = threading.Event()
        self.value: Any = None
        self.error: BaseException | None = None
        self.generation = generation
        self.waiters = 0


class _ProxyConfig:
    __slots__ = ("url", "scheme", "host", "port", "auth")

    def __init__(self, url: str, scheme: str, host: str, port: int, auth: str | None) -> None:
        self.url = url
        self.scheme = scheme
        self.host = host
        self.port = port
        self.auth = auth


_RETRYABLE_KEEPALIVE_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    http.client.CannotSendRequest,
    http.client.ResponseNotReady,
    BrokenPipeError,
    ConnectionResetError,
)

_ssl_context_lock = threading.Lock()
_ssl_context: ssl.SSLContext | None = None

_pool_lock = threading.Lock()
_http_pool: dict[tuple[str, str, int, str], collections.deque[tuple[http.client.HTTPConnection, float]]] = {}

_cache_lock = threading.Lock()
_read_cache: dict[tuple[str, str, str], tuple[float, Any]] = {}
_in_flight: dict[tuple[str, str, str], _InFlight] = {}
_cache_generation = 0


def _get_ssl_context() -> ssl.SSLContext:
    global _ssl_context
    if _ssl_context is None:
        with _ssl_context_lock:
            if _ssl_context is None:
                _ssl_context = ssl.create_default_context()
    return _ssl_context


def _close_quietly(conn: http.client.HTTPConnection) -> None:
    with contextlib.suppress(Exception):
        conn.close()


class _HTTPConnection(http.client.HTTPConnection):
    def connect(self) -> None:
        super().connect()
        if self.sock is not None:
            with contextlib.suppress(OSError):
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class _HTTPSConnection(http.client.HTTPSConnection):
    def connect(self) -> None:
        super().connect()
        if self.sock is not None:
            with contextlib.suppress(OSError):
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


def _key_fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _resolve_proxy(scheme: str, host: str, port: int) -> _ProxyConfig | None:
    proxies = urllib.request.getproxies()
    orig_proxy = proxies.get(scheme) or ""
    if not orig_proxy:
        return None
    host_port = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    if urllib.request.proxy_bypass(host_port) or urllib.request.proxy_bypass(host):
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in orig_proxy):
        raise CodexLbError("codex-lb unreachable: InvalidURL")
    raw_proxy = orig_proxy.strip()
    if not raw_proxy:
        return None
    proxy_str = raw_proxy if "://" in raw_proxy else f"http://{raw_proxy}"
    try:
        parsed = urllib.parse.urlsplit(proxy_str)
        proxy_scheme = parsed.scheme.lower()
        proxy_host = parsed.hostname
        raw_port = parsed.port
    except ValueError:
        raise CodexLbError("codex-lb unreachable: ValueError") from None
    if proxy_scheme not in ("http", "https"):
        raise CodexLbError(f"Unsupported proxy URL scheme: {proxy_scheme or 'none'}")
    if proxy_scheme == "https" and scheme == "https":
        raise CodexLbError("Unsupported proxy configuration: HTTPS proxy for HTTPS target is not supported")
    if not proxy_host:
        raise CodexLbError("Invalid proxy URL: missing host")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in proxy_host):
        raise CodexLbError("codex-lb unreachable: InvalidURL")
    proxy_port = (443 if proxy_scheme == "https" else 80) if raw_port is None else raw_port
    proxy_auth: str | None = None
    if parsed.username is not None:
        user = urllib.parse.unquote(parsed.username)
        password = urllib.parse.unquote(parsed.password or "")
        token = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
        proxy_auth = f"Basic {token}"
    proxy_host_fmt = f"[{proxy_host}]" if ":" in proxy_host else proxy_host
    auth_tag = f"{_key_fingerprint(proxy_auth)}@" if proxy_auth else ""
    canonical_url = f"{proxy_scheme}://{auth_tag}{proxy_host_fmt}:{proxy_port}"
    return _ProxyConfig(canonical_url, proxy_scheme, proxy_host, proxy_port, proxy_auth)


def _new_connection(
    scheme: str, host: str, port: int, proxy: _ProxyConfig | None = None
) -> http.client.HTTPConnection:
    if proxy is not None:
        if scheme == "https":
            if proxy.scheme == "https":
                raise CodexLbError("Unsupported proxy configuration: HTTPS proxy for HTTPS target is not supported")
            conn = _HTTPSConnection(proxy.host, proxy.port, timeout=_HTTP_TIMEOUT, context=_get_ssl_context())
            tunnel_headers = {"Proxy-Authorization": proxy.auth} if proxy.auth else None
            conn.set_tunnel(host, port, headers=tunnel_headers)
            return conn
        if proxy.scheme == "https":
            return _HTTPSConnection(proxy.host, proxy.port, timeout=_HTTP_TIMEOUT, context=_get_ssl_context())
        return _HTTPConnection(proxy.host, proxy.port, timeout=_HTTP_TIMEOUT)
    if scheme == "https":
        return _HTTPSConnection(host, port, timeout=_HTTP_TIMEOUT, context=_get_ssl_context())
    return _HTTPConnection(host, port, timeout=_HTTP_TIMEOUT)


def _acquire_connection(
    pool_key: tuple[str, str, int, str], proxy: _ProxyConfig | None = None
) -> tuple[http.client.HTTPConnection, bool]:
    now = time.monotonic()
    stale: list[http.client.HTTPConnection] = []
    chosen: http.client.HTTPConnection | None = None
    with _pool_lock:
        bucket = _http_pool.get(pool_key)
        while bucket:
            conn, last_used = bucket.pop()
            if now - last_used <= _POOL_IDLE_TTL and conn.sock is not None:
                chosen = conn
                break
            stale.append(conn)
        if bucket is not None and not bucket:
            _http_pool.pop(pool_key, None)
    for conn in stale:
        _close_quietly(conn)
    if chosen is not None:
        return chosen, True
    scheme, host, port, _ = pool_key
    return _new_connection(scheme, host, port, proxy=proxy), False


def _release_connection(pool_key: tuple[str, str, int, str], conn: http.client.HTTPConnection) -> None:
    if conn.sock is None:
        _close_quietly(conn)
        return
    now = time.monotonic()
    evicted: list[http.client.HTTPConnection] = []
    with _pool_lock:
        bucket = _http_pool.get(pool_key)
        if bucket is None:
            while len(_http_pool) >= _POOL_MAX_HOSTS:
                old_key = next(iter(_http_pool))
                evicted.extend(c for c, _ in _http_pool.pop(old_key))
            bucket = collections.deque()
            _http_pool[pool_key] = bucket
        while len(bucket) >= _POOL_MAX_IDLE_PER_HOST:
            old_conn, _ = bucket.popleft()
            evicted.append(old_conn)
        bucket.append((conn, now))
    for old_conn in evicted:
        _close_quietly(old_conn)


def _close_http_pool() -> None:
    conns: list[http.client.HTTPConnection] = []
    with _pool_lock:
        for bucket in _http_pool.values():
            conns.extend(c for c, _ in bucket)
        _http_pool.clear()
    for conn in conns:
        _close_quietly(conn)


def _clear_read_cache() -> None:
    global _cache_generation
    with _cache_lock:
        _cache_generation += 1
        _read_cache.clear()
        _in_flight.clear()


def clear_caches() -> None:
    """Clear read coalescing caches and close all idle pooled HTTP connections."""
    _clear_read_cache()
    _close_http_pool()


def _prune_read_cache_locked(now: float) -> None:
    expired = [k for k, (expires_at, _) in _read_cache.items() if expires_at <= now]
    for k in expired:
        _read_cache.pop(k, None)
    while len(_read_cache) >= _READ_CACHE_MAX_ENTRIES:
        oldest_key = min(_read_cache, key=lambda k: _read_cache[k][0])
        _read_cache.pop(oldest_key, None)


def _endpoint_credentials(cfg: Mapping[str, Any] | None = None) -> tuple[str, str]:
    urls = base_urls(cfg)
    if not urls:
        raise CodexLbError(
            "No codex-lb base URL configured (plugins.entries.codex-lb.settings.base_urls)", 503, source="local"
        )
    key = api_key()
    if not key:
        raise CodexLbError(f"No API key: set {SECRET_NAME} in the plugin's settings", 503, source="local")
    return urls[0], key


def _parse_target(base_url: str, path: str) -> tuple[str, str, int, str]:
    try:
        parsed = urllib.parse.urlsplit(base_url + path)
        scheme = parsed.scheme.lower()
        host = parsed.hostname
        raw_port = parsed.port
    except ValueError:
        raise CodexLbError("codex-lb unreachable: ValueError") from None
    if scheme not in ("http", "https"):
        raise CodexLbError(f"Unsupported codex-lb URL scheme: {scheme or 'none'}")
    if not host:
        raise CodexLbError("Invalid codex-lb base URL: missing host")
    port = (443 if scheme == "https" else 80) if raw_port is None else raw_port
    target = parsed.path or "/"
    if parsed.query:
        target = f"{target}?{parsed.query}"
    return scheme, host, port, target


def _request(
    method: str,
    path: str,
    body: dict | None = None,
    *,
    cfg: Mapping[str, Any] | None = None,
    base_url: str | None = None,
    key: str | None = None,
) -> Any:
    if base_url is None or key is None:
        resolved_url, resolved_key = _endpoint_credentials(cfg)
        base_url = base_url if base_url is not None else resolved_url
        key = key if key is not None else resolved_key
    scheme, host, port, target = _parse_target(base_url, path)
    proxy = _resolve_proxy(scheme, host, port)
    pool_key = (scheme, host, port, proxy.url if proxy is not None else "")
    data = json.dumps(body).encode() if body is not None else None
    headers = {
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
        "Connection": "keep-alive",
        **({"Content-Type": "application/json"} if data is not None else {}),
    }
    if proxy is not None and scheme == "http":
        host_fmt = f"[{host}]" if ":" in host else host
        authority = host_fmt if port == 80 else f"{host_fmt}:{port}"
        request_target = f"http://{authority}{target}"
        if proxy.auth:
            headers["Proxy-Authorization"] = proxy.auth
    else:
        request_target = target
    for attempt in range(2):
        conn: http.client.HTTPConnection | None = None
        resp: http.client.HTTPResponse | None = None
        reused = False
        keep = False
        try:
            if attempt == 0:
                conn, reused = _acquire_connection(pool_key, proxy=proxy)
            else:
                conn, reused = _new_connection(scheme, host, port, proxy=proxy), False
            conn.request(method, request_target, body=data, headers=headers)
            resp = conn.getresponse()
            status = resp.status
            if status < 200 or status >= 300:
                raise CodexLbError(f"codex-lb answered HTTP {status} for {path}", status)
            declared_length = None if resp.chunked else resp.length
            if declared_length is not None and declared_length > _MAX_BODY:
                raise CodexLbError("codex-lb response too large")
            raw = resp.read(_MAX_BODY + 1)
            if len(raw) > _MAX_BODY:
                raise CodexLbError("codex-lb response too large")
            if declared_length is not None and len(raw) < declared_length:
                raise CodexLbError("codex-lb unreachable: IncompleteRead")
            try:
                parsed = json.loads(raw or b"null", parse_constant=_finite_float, parse_float=_finite_float)
            except RecursionError:
                raise CodexLbError("codex-lb unreachable: RecursionError", source="upstream") from None
            except ValueError:
                raise CodexLbError(f"Invalid upstream response for {path}") from None
            keep = not resp.will_close and resp.isclosed() and conn.sock is not None
            return parsed
        except CodexLbError:
            keep = False
            raise
        except _RETRYABLE_KEEPALIVE_ERRORS as exc:
            keep = False
            if attempt == 0 and reused and method == "GET":
                continue
            raise CodexLbError(f"codex-lb unreachable: {type(exc).__name__}") from None
        except TimeoutError:
            keep = False
            raise CodexLbTimeout() from None
        except (http.client.HTTPException, OSError, ValueError) as exc:
            keep = False
            raise CodexLbError(f"codex-lb unreachable: {type(exc).__name__}") from None
        finally:
            if resp is not None and not keep:
                with contextlib.suppress(Exception):
                    resp.close()
            if conn is not None:
                if keep:
                    _release_connection(pool_key, conn)
                else:
                    _close_quietly(conn)
    raise CodexLbError("codex-lb unreachable: retry exhausted")


_DEFAULT_REQUEST = _request


def _cached_read(
    endpoint: str,
    fetcher: Callable[[str, str], Any],
    *,
    bypass_cache: bool = False,
    cfg: Mapping[str, Any] | None = None,
) -> Any:
    base_url, key = _endpoint_credentials(cfg)
    if bypass_cache:
        return copy.deepcopy(fetcher(base_url, key))

    cache_key = (endpoint, base_url, _key_fingerprint(key))
    now = time.monotonic()
    flight: _InFlight | None = None
    is_leader = False

    with _cache_lock:
        cached = _read_cache.get(cache_key)
        if cached is not None:
            expires_at, value = cached
            if now < expires_at:
                return copy.deepcopy(value)
            _read_cache.pop(cache_key, None)

        flight = _in_flight.get(cache_key)
        if flight is None:
            flight = _InFlight(_cache_generation)
            _in_flight[cache_key] = flight
            is_leader = True
        else:
            flight.waiters += 1

    if not is_leader:
        flight.event.wait()
        if flight.error is not None:
            if isinstance(flight.error, CodexLbTimeout):
                raise CodexLbTimeout() from None
            if isinstance(flight.error, CodexLbError):
                raise CodexLbError(str(flight.error), flight.error.status, source=flight.error.source) from None
            raise flight.error
        return copy.deepcopy(flight.value)

    try:
        result = fetcher(base_url, key)
        stored = copy.deepcopy(result)
        returned = copy.deepcopy(stored)
        with _cache_lock:
            finish_now = time.monotonic()
            if flight.generation == _cache_generation and _READ_CACHE_TTL > 0:
                _prune_read_cache_locked(finish_now)
                _read_cache[cache_key] = (finish_now + _READ_CACHE_TTL, stored)
            flight.value = stored
            if _in_flight.get(cache_key) is flight:
                _in_flight.pop(cache_key, None)
        return returned
    except BaseException as exc:
        flight.error = exc
        with _cache_lock:
            if _in_flight.get(cache_key) is flight:
                _in_flight.pop(cache_key, None)
        raise
    finally:
        flight.event.set()


# Paths below are relative to the configured base URL, which ends in ``/v1`` (the model
# endpoint Hermes already uses), so ``/usage`` is codex-lb's ``GET /v1/usage``.


def _number(value: Any) -> int | float | None:
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return value
    return None


def _timestamp(value: Any) -> bool:
    pattern = r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-9]{2})?"
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def _usage_limit(entry: Mapping) -> dict:
    limit = {
        key: n
        for key in ("max_value", "current_value", "remaining_value")
        if (n := _number(entry.get(key))) is not None
    }
    for key, choices in (
        ("limit_type", ("credits", "total_tokens", "input_tokens", "output_tokens", "cost_usd")),
        ("limit_window", ("5h", "7d", "daily", "weekly", "monthly")),
        ("source", ("api_key_limit", "aggregate")),
    ):
        if entry.get(key) in choices:
            limit[key] = entry[key]
    if _timestamp(entry.get("reset_at")):
        limit["reset_at"] = entry["reset_at"]
    return limit


def _fetch_usage(base_url: str, key: str) -> dict[str, Any]:
    raw = (
        _request("GET", "/usage", base_url=base_url, key=key)
        if _request is _DEFAULT_REQUEST
        else _request("GET", "/usage")
    )
    if not isinstance(raw, Mapping):
        raise CodexLbError("unexpected /v1/usage response")
    pool = raw.get("account_pool_usage")
    if pool is None:
        pool = {}
    if not isinstance(pool, Mapping):
        raise CodexLbError("unexpected account_pool_usage in /v1/usage response")
    entries = raw.get("upstream_limits")
    if entries is None or entries == []:
        entries = raw.get("limits")
    if entries is None:
        entries = []
    if not isinstance(entries, list):
        raise CodexLbError("unexpected limits in /v1/usage response")
    limits = [limit for entry in entries if isinstance(entry, Mapping) and (limit := _usage_limit(entry))]
    return {
        "requests": _number(raw.get("request_count")),
        "total_tokens": _number(raw.get("total_tokens")),
        "cached_input_tokens": _number(raw.get("cached_input_tokens")),
        "cost_usd": _number(raw.get("total_cost_usd")),
        "pool_remaining_percent": {key: _number(pool.get(key)) for key in ("primary", "secondary")},
        "limits": limits,
    }


def usage(bypass_cache: bool = False, *, cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return _cached_read("usage", _fetch_usage, bypass_cache=bypass_cache, cfg=cfg)


def mask_email(email: Any) -> str:
    text = str(email or "")
    name, _, domain = text.partition("@")
    if not domain:
        return "account"
    return f"{name[:2]}…@{domain}"


def _credit_expiry(value: Any) -> int | float | str | None:
    if not isinstance(value, str):
        return _number(value)
    value = value.strip()
    if _timestamp(value):
        return value
    numeric = re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value)
    return value if numeric and math.isfinite(float(value)) else None


def _fetch_reset_credits(base_url: str, key: str) -> list[dict[str, Any]]:
    raw = (
        _request("GET", "/reset-credit", base_url=base_url, key=key)
        if _request is _DEFAULT_REQUEST
        else _request("GET", "/reset-credit")
    )
    if not isinstance(raw, list):
        raise CodexLbError("unexpected /v1/reset-credit response")
    credits = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        account_id = _credit_id(entry.get("account_id"))
        redeem_id = _credit_id(entry.get("redeem_id"))
        if account_id and redeem_id:
            expiry = entry.get("expiredAt")
            if expiry is None:
                expiry = entry.get("expired_at")
            credits.append(
                {
                    "account_id": account_id,
                    "redeem_id": redeem_id,
                    "account": mask_email(entry.get("email")),
                    "expires_at": _credit_expiry(expiry),
                }
            )
    return credits


def reset_credits(bypass_cache: bool = False, *, cfg: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    return _cached_read("reset_credits", _fetch_reset_credits, bypass_cache=bypass_cache, cfg=cfg)


_DEFAULT_RESET_CREDITS = reset_credits


def _credit_id(value: Any) -> str:
    if type(value) is int:
        value = str(value)
    return value.strip() if isinstance(value, str) and len(value) <= MAX_CREDIT_ID_LENGTH else ""


def _redeem_result(raw: Any) -> dict:
    if not isinstance(raw, Mapping):
        return {}
    result = {key: raw[key] for key in ("ok", "redeemed") if isinstance(raw.get(key), bool)}
    if type(raw.get("windows_reset")) is int:
        result["windows_reset"] = raw["windows_reset"]
    if "redeemed_at" in raw and (raw["redeemed_at"] is None or _timestamp(raw["redeemed_at"])):
        result["redeemed_at"] = raw["redeemed_at"]
    for key in ("status", "code"):
        if raw.get(key) in ("ok", "success", "reset", "redeemed", "already_redeemed"):
            result[key] = raw[key]
    return result


@contextmanager
def _claim_credit(account_id: str, redeem_id: str):
    from hermes_constants import get_hermes_home

    key = (get_hermes_home().resolve(), account_id, redeem_id)
    with _redeem_lock:
        if key in _redeem_in_flight:
            raise CodexLbError("That reset credit is already being redeemed", 409, source="local")
        _redeem_in_flight.add(key)
    try:
        yield
    finally:
        with _redeem_lock:
            _redeem_in_flight.remove(key)


def _fresh_settings() -> dict[str, Any]:
    return settings(bypass_cache=True) if settings is _DEFAULT_SETTINGS else settings()


def _redeem_lookup_credits(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    if reset_credits is _DEFAULT_RESET_CREDITS:
        return reset_credits(bypass_cache=True, cfg=cfg)
    try:
        inspect.signature(reset_credits).bind(bypass_cache=True, cfg=cfg)
    except (TypeError, ValueError):
        return reset_credits()
    return reset_credits(bypass_cache=True, cfg=cfg)


def _require_write_mode(cfg: Mapping[str, Any] | None = None) -> None:
    if mode(cfg) != "read_write":
        raise CodexLbError("Redeeming reset credits needs mode: read_write", 403, source="local")


def _redemption_confirmed(result: Any) -> bool:
    if not isinstance(result, Mapping):
        return False
    flags = [result[key] is True for key in ("ok", "redeemed") if key in result]
    if "code" in result:
        flags.append(result["code"] in ("reset", "ok"))
    return bool(flags) and all(flags)


def redeem(account_id: str, redeem_id: str) -> dict[str, Any]:
    """Spend one available reset credit in the active profile."""
    account_id, redeem_id = _credit_id(account_id), _credit_id(redeem_id)
    if not account_id or not redeem_id:
        raise CodexLbError("A bounded account ID and redeem ID are required", 400, source="local")
    cfg = _fresh_settings()
    _require_write_mode(cfg)
    with _claim_credit(account_id, redeem_id):
        _clear_read_cache()
        try:
            credits = _redeem_lookup_credits(cfg)
            match = next(
                (c for c in credits if c["account_id"] == account_id and c["redeem_id"] == redeem_id), None
            )
            if match is None:
                raise CodexLbError("That reset credit is not available any more", 404, source="local")
            cfg = _fresh_settings()
            _require_write_mode(cfg)
            try:
                body = {"account_id": account_id, "redeem_id": redeem_id}
                raw = (
                    _request("POST", "/reset-credit", body, cfg=cfg)
                    if _request is _DEFAULT_REQUEST
                    else _request("POST", "/reset-credit", body)
                )
                if not _redemption_confirmed(raw):
                    raise CodexLbError("Upstream response did not confirm reset credit redemption")
            except CodexLbError as exc:
                try:
                    log_redeem(match["account"], False, str(exc))
                except Exception:
                    log.warning("Could not log the unsuccessful redemption attempt")
                raise
        finally:
            _clear_read_cache()
        result = _redeem_result(raw)
        response = {"account": match["account"], "result": result}
        try:
            log_redeem(match["account"], True, json.dumps(result))
        except Exception:
            warning = "Reset credit redeemed upstream, but local audit logging failed"
            log.warning(warning)
            return {**response, "audit_logged": False, "audit_warning": warning}
        return {**response, "audit_logged": True}
