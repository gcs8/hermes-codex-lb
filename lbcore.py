"""Shared state and codex-lb client for the codex-lb plugin.

Loaded by both halves: the agent half (``__init__.py``: middleware and ``/lbfast``) and the
dashboard backend (``dashboard/plugin_api.py``). Under ``dashboard.turn_isolation`` slash
commands run in the parent gateway process while model requests run in the compute-host
child, so nothing here may live only in memory: per-session state goes through
``plugin_db`` (SQLite, WAL) under the active profile's ``plugin-data/codex-lb/``.
"""

from __future__ import annotations

import copy
import http.client
import ipaddress
import json
import logging
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from contextlib import contextmanager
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
MAX_CREDIT_ID_LENGTH = 256
_SETTINGS_CACHE_MAX = 32
_DB_INIT_CACHE_MAX = 32
_TURN_WINDOW_PRUNE_AGE = AUTO_WINDOW_SECONDS * 10
_TURN_WINDOW_PRUNE_BATCH = 256
_MAX_TURN_WINDOW_ROWS = 10_000
_ENV_REF_RE = re.compile(r"\$\{([^}]+)\}")
_NON_ENV_SOURCE_RE = re.compile(r"^[a-z][a-z0-9_-]*:")
_redeem_lock = threading.Lock()
_in_flight = set()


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
    try:
        from hermes_cli import managed_scope

        managed_dir = managed_scope.get_managed_dir()
    except ImportError:
        override = os.environ.get("HERMES_MANAGED_DIR", "").strip()
        if override:
            managed_dir = override if os.path.isdir(override) else None
        elif "PYTEST_CURRENT_TEST" in os.environ:
            managed_dir = None
        else:
            managed_dir = "/etc/hermes" if os.path.isdir("/etc/hermes") else None
    except Exception:
        return None
    if managed_dir is None:
        return ("", None)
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
    raw = (cfg if cfg is not None else settings()).get("base_urls")
    if isinstance(raw, str):
        raw = [raw]
    elif not isinstance(raw, (list, tuple, set)):
        return []
    return [u for u in (_norm_url(x) for x in raw) if u]


def is_codex_lb_url(url: Any, cfg: Mapping[str, Any] | None = None) -> bool:
    target = _norm_url(url)
    return bool(target) and target in base_urls(cfg)


def default_fast(cfg: Mapping[str, Any] | None = None) -> str:
    value = str((cfg if cfg is not None else settings()).get("default_fast") or "off").strip().lower()
    return value if value in FAST_MODES else "off"


def mode(cfg: Mapping[str, Any] | None = None) -> str:
    value = str((cfg if cfg is not None else settings()).get("mode") or "read_only").strip().lower()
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
            rows = conn.execute("SELECT session_id, requested, served, n, last_at FROM tier_counts").fetchall()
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


class _RejectRedirects(urllib.request.HTTPRedirectHandler, urllib.request.HTTPErrorProcessor):
    """Dispatch HTTP status codes and finish redirects at the original response."""

    def http_error_302(self, req, fp, code, msg, headers):
        fp.close()
        raise CodexLbError(f"codex-lb answered HTTP {code}", code)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return self.http_error_302(req, fp, code, msg, headers)


_HTTP_OPENER = urllib.request.OpenerDirector()
_HTTP_OPENER.add_handler(urllib.request.HTTPHandler())
_HTTP_OPENER.add_handler(urllib.request.HTTPSHandler())
_HTTP_OPENER.add_handler(urllib.request.HTTPDefaultErrorHandler())
_HTTP_OPENER.add_handler(_RejectRedirects())


def _request(method: str, path: str, body: dict | None = None, cfg: Mapping[str, Any] | None = None) -> Any:
    urls = base_urls(cfg)
    if not urls:
        raise CodexLbError(
            "No codex-lb base URL configured (plugins.entries.codex-lb.settings.base_urls)", 503, source="local"
        )
    key = api_key()
    if not key:
        raise CodexLbError(f"No API key: set {SECRET_NAME} in the plugin's settings", 503, source="local")
    data = json.dumps(body).encode() if body is not None else None
    try:
        req = urllib.request.Request(  # noqa: S310 - base_urls selects HTTP(S) and the opener handles only HTTP(S)
            urls[0] + path,
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {key}",
                "Accept": "application/json",
                **({"Content-Type": "application/json"} if data is not None else {}),
            },
        )
        with _HTTP_OPENER.open(req, timeout=_HTTP_TIMEOUT) as resp:
            raw = resp.read(_MAX_BODY + 1)
            if len(raw) > _MAX_BODY:
                raise CodexLbError("codex-lb response too large")
            try:
                return json.loads(raw or b"null", parse_constant=_finite_float, parse_float=_finite_float)
            except ValueError:
                raise CodexLbError(f"Invalid upstream response for {path}") from None
    except urllib.error.HTTPError as exc:
        try:
            raise CodexLbError(f"codex-lb answered HTTP {exc.code} for {path}", exc.code) from None
        finally:
            exc.close()
    except TimeoutError:
        raise CodexLbTimeout() from None
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise CodexLbTimeout() from None
        raise CodexLbError("codex-lb unreachable: URLError") from None
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise CodexLbError(f"codex-lb unreachable: {type(exc).__name__}") from None


_DEFAULT_REQUEST = _request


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


def usage() -> dict[str, Any]:
    raw = _request("GET", "/usage")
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


def mask_email(email: Any) -> str:
    text = str(email or "")
    name, _, domain = text.partition("@")
    if not domain:
        return "account"
    return f"{name[:2]}…@{domain}"


def _reset_credits(cfg: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    raw = (
        _request("GET", "/reset-credit", cfg=cfg)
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
            expiry = entry.get("expiredAt") or entry.get("expired_at")
            credits.append(
                {
                    "account_id": account_id,
                    "redeem_id": redeem_id,
                    "account": mask_email(entry.get("email")),
                    "expires_at": expiry if _timestamp(expiry) else None,
                }
            )
    return credits


def reset_credits() -> list[dict[str, Any]]:
    return _reset_credits()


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
        if key in _in_flight:
            raise CodexLbError("That reset credit is already being redeemed", 409, source="local")
        _in_flight.add(key)
    try:
        yield
    finally:
        with _redeem_lock:
            _in_flight.remove(key)


def _fresh_settings() -> dict[str, Any]:
    return settings(bypass_cache=True) if settings is _DEFAULT_SETTINGS else settings()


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
        credits = _reset_credits(cfg) if reset_credits is _DEFAULT_RESET_CREDITS else reset_credits()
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
        result = _redeem_result(raw)
        response = {"account": match["account"], "result": result}
        try:
            log_redeem(match["account"], True, json.dumps(result))
        except Exception:
            warning = "Reset credit redeemed upstream, but local audit logging failed"
            log.warning(warning)
            return {**response, "audit_logged": False, "audit_warning": warning}
        return {**response, "audit_logged": True}
