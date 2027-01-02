"""Run standalone with tests/run.sh [pytest args], or use a Hermes checkout:

HERMES_SRC=/path/to/hermes-agent tests/run.sh [pytest args]
"""

from __future__ import annotations

import base64
import copy
import http.client
import importlib.util
import io
import json
import os
import shutil
import socket
import sqlite3
import ssl
import subprocess
import sys
import threading
import time
import types
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(os.environ.get("CODEX_LB_PLUGIN_DIR") or Path(__file__).resolve().parents[1])
BASE = "http://lb.test:2455/v1"


def _load_package():
    spec = importlib.util.spec_from_file_location(
        "codexlb_under_test", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["codexlb_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    mod = _load_package()
    core = mod.lbcore
    cfg = {"base_urls": [BASE], "default_fast": "off", "mode": "read_only"}
    monkeypatch.setattr(core, "settings", lambda: dict(cfg))
    monkeypatch.setattr(core, "api_key", lambda: "test-key")
    yield types.SimpleNamespace(mod=mod, core=core, cfg=cfg)
    core.clear_caches()
    for name in [k for k in sys.modules if k == "codexlb_under_test" or k.startswith("codexlb_under_test.")]:
        sys.modules.pop(name, None)


def _request():
    return {"model": "gpt-x", "input": [], "stream": True}


def test_request_untouched_when_fast_off(plugin):
    assert plugin.mod._on_llm_request(request=_request(), base_url=BASE, session_id="s1", api_call_count=1) is None


def test_fast_on_adds_priority_only_for_codex_lb(plugin):
    plugin.core.set_fast("s1", "on")
    out = plugin.mod._on_llm_request(request=_request(), base_url=BASE + "/", session_id="s1", api_call_count=1)
    assert out["request"]["service_tier"] == "priority"
    assert (
        plugin.mod._on_llm_request(
            request=_request(), base_url="https://api.openai.com/v1", session_id="s1", api_call_count=1
        )
        is None
    )


def test_picker_fast_id_becomes_the_real_model_at_the_priority_tier(plugin):
    def send(request, provider="codex-lb-native", url="http://native.test/v1", platform="desktop"):
        out = plugin.mod._on_llm_request(
            request=request, provider=provider, base_url=url, session_id="s1", platform=platform)
        return out and out["request"]

    fast = {**_request(), "model": "gpt-6.3-astra-fast", "prompt_cache_key": "pck_a"}
    assert send(fast) == {**fast, "model": "gpt-6.3-astra", "service_tier": "priority"}
    assert fast["model"] == "gpt-6.3-astra-fast"  # a copy, not an edit
    ultra = send({**fast, "model": "gpt-6.2-sol-ultrafast"})
    assert (ultra["model"], ultra["service_tier"]) == ("gpt-6.2-sol", "ultrafast")  # never lowered to priority
    assert send({**fast, "service_tier": "flex"})["service_tier"] == "flex"
    assert "service_tier" not in send({**fast, "extra_body": {"service_tier": "flex"}})
    for model in ("gpt-6.3-astra", "gpt-6.3-astra-900k", "gpt-x-fast", "gpt-6.3-astra-ultrafast", None,
                  ["gpt-6.3-astra-fast"]):
        assert send({**fast, "model": model}) is None
    assert send(fast, provider="openai-codex") is None and send(None) is None
    # A subagent pointed at the gateway by URL. Another provider's own chat on that URL isn't ours to change.
    assert send(fast, provider="custom", url=BASE, platform="subagent") == {
        **send(fast), "prompt_cache_key": plugin.core.subagent_cache_key("pck_a", "s1"),
    }
    assert send(fast, provider="custom", url=BASE) is None
    assert send(fast, provider="custom", url="http://other.test/v1", platform="subagent") is None

    # One llm_request callback handles the picker tier before subagent cache keys and image retention.
    ctx = Mock()
    plugin.mod.register(ctx)
    chain = [call.args[1] for call in ctx.register_middleware.call_args_list if call.args[0] == "llm_request"]
    assert chain == [plugin.mod._on_llm_request]
    child = plugin.mod._on_llm_request(fast, BASE, "child", platform="subagent", provider="codex-lb-native")
    assert child["request"]["model"] == "gpt-6.3-astra" and child["request"]["service_tier"] == "priority"
    assert child["request"]["prompt_cache_key"] == plugin.core.subagent_cache_key("pck_a", "child")

    plugin.cfg["image_retention"] = "turn"
    images = {**fast, "input": [*_image_history(), _user("second")]}
    out = _image_call(plugin, images["input"], request=images)["request"]
    assert out["model"] == "gpt-6.3-astra" and out["service_tier"] == "priority"
    assert _images(out["input"]) == []


def test_lbfast_reports_the_pickers_fast_switch(plugin):
    def status():
        return plugin.mod._lbfast("status", session_id="s1")

    unknown = "codex-lb fast mode: off\nIf this new session's model ends in -fast"
    assert status().startswith(unknown)
    with closing(sqlite3.connect(Path(os.environ["HERMES_HOME"]) / "state.db")) as conn, conn:
        conn.execute("CREATE TABLE sessions (id TEXT, billing_provider TEXT, model TEXT)")
        conn.execute("INSERT INTO sessions VALUES ('s1', NULL, 'gpt-6.3-astra-fast')")
    assert status().startswith(unknown)  # a row without its provider says nothing yet
    with closing(sqlite3.connect(Path(os.environ["HERMES_HOME"]) / "state.db")) as conn, conn:
        conn.execute("UPDATE sessions SET billing_provider = 'codex-lb-native'")
    assert status().startswith("codex-lb fast mode: on (Fast switch in the model picker)\n/lbfast: off, unused")
    assert "Fast stays on" in plugin.mod._lbfast("off", session_id="s1")
    for provider, model in (("codex-lb-native", "gpt-6.3-astra"), ("other", "gpt-6.3-astra-fast")):
        with closing(sqlite3.connect(Path(os.environ["HERMES_HOME"]) / "state.db")) as conn, conn:
            conn.execute("UPDATE sessions SET billing_provider = ?, model = ?", (provider, model))
        assert status().splitlines()[0] == "codex-lb fast mode: off" and "-fast" not in status()


def test_existing_tier_is_respected(plugin):
    plugin.core.set_fast("s1", "on")
    req = {**_request(), "service_tier": "flex"}
    assert plugin.mod._on_llm_request(request=req, base_url=BASE, session_id="s1", api_call_count=1) is None


def test_each_subagent_gets_its_own_stable_cache_key(plugin, monkeypatch):
    def key(session_id, **changes):
        call = {"request": {**_request(), "prompt_cache_key": "pck_shared"}, "base_url": BASE, "platform": "subagent"}
        out = plugin.mod._on_llm_request(**{**call, "session_id": session_id, **changes})
        return out and out["request"]["prompt_cache_key"]

    assert key("child-1") == key("child-1") != key("child-2")
    assert key("child-2") not in (None, "pck_shared")
    extra = {"prompt_cache_key": "pck_shared", "other": 1}
    out = plugin.mod._on_llm_request({**_request(), "extra_body": extra}, BASE, "child-1", platform="subagent")
    assert out["request"]["extra_body"] == {"prompt_cache_key": key("child-1"), "other": 1}
    assert extra["prompt_cache_key"] == "pck_shared"
    for changes in ({"platform": "cli"}, {"base_url": "https://api.openai.com/v1"}, {"request": _request()}):
        assert key("child-1", **changes) is None
    plugin.core.set_fast("child-1", "on")
    request = {**_request(), "prompt_cache_key": "pck_shared"}
    both = plugin.mod._on_llm_request(request, BASE, "child-1", platform="subagent")["request"]
    assert both["service_tier"] == "priority" and both["prompt_cache_key"] == key("child-1")
    monkeypatch.setattr(plugin.core, "settings", lambda: {"base_urls": [BASE], "subagent_cache_keys": "shared"})
    assert key("child-2") is None


PNG = {"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "high"}


def _user(text, *images):
    return {"role": "user", "content": [{"type": "input_text", "text": text}, *images] if images else text}


def _tool_round(call_id, *images):
    output = [{"type": "input_text", "text": f"result {call_id}"}, *images] if images else f"result {call_id}"
    return [
        {"type": "reasoning", "encrypted_content": "opaque", "summary": []},
        {"type": "function_call", "call_id": call_id, "name": "vision_analyze", "arguments": "{}"},
        {"type": "function_call_output", "call_id": call_id, "output": output},
    ]


def _assistant_msg(text, **extra):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}], **extra}


def _answer(text):
    """A finished model reply, as Hermes replays it. Text Hermes writes itself has no status."""
    return _assistant_msg(text, status="completed", phase="final_answer")


def _image_history():
    """A finished turn holding one attached and one tool image."""
    return [
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "system"}]},
        _user("first\n\n[Image attached at: /media/a.png]", PNG),
        *_tool_round("call_1", PNG),
        {"role": "assistant", "content": "done"},
    ]


def _image_call(plugin, items, call=1, request=None, **changes):
    plugin.cfg.setdefault("image_retention", "turn")
    context = {"base_url": BASE, "provider": "codex-lb-native", "api_mode": "codex_responses", "session_id": "s1"}
    request = {**_request(), "input": items, **(request or {})}
    return plugin.mod._on_llm_request(request, api_call_count=call, **{**context, "turn_id": "t1", **changes})


def _sent_images(plugin, items, call=1, **changes):
    """Indexes of the items that go out with an image."""
    out = _image_call(plugin, items, call=call, **changes)
    return _images(out["request"]["input"] if out else items)


def _images(items):
    return [i for i, item in enumerate(items) if PNG in list(item.get("content") or item.get("output") or [])]


def test_native_affinity_links_text_and_images_but_not_other_chats(plugin, monkeypatch):
    from hermes_cli import config

    client = {}
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"model": client})
    monkeypatch.setattr(config, "get_custom_provider_extra_headers", lambda url, config: {}, raising=False)
    assert _image_call(plugin, [_user("first")]) is None
    plugin.cfg["native_session_affinity"] = True
    first = _image_call(plugin, [_user("first")])["request"]["extra_headers"]["session-id"]
    items = [_user("second", PNG)]
    null_headers = _image_call(plugin, items, request={"extra_headers": None})
    assert null_headers["request"]["extra_headers"]["session-id"] == first
    extra = {"x-trace": "abc"}
    sent = _image_call(plugin, items, base_url=BASE + "/", request={"extra_headers": extra})["request"]
    assert sent["extra_headers"] == {"session-id": first, "x-trace": "abc"} and "session-id" not in extra
    other = "https://other.example/v1"
    plugin.cfg["base_urls"].append(other)
    assert _image_call(plugin, items, base_url=other)["request"]["extra_headers"]["session-id"] != first
    assert _image_call(plugin, items, session_id="s2")["request"]["extra_headers"]["session-id"] != first
    for key in ("Session-Id", "session_id", "Thread-Id"):
        assert _image_call(plugin, items, request={"extra_headers": {key: "existing"}}) is None
    assert _image_call(plugin, items, provider="other") is None
    assert _image_call(plugin, items, platform="subagent") is None
    client["default_headers"] = {"Session-Id": "configured"}
    assert _image_call(plugin, items) is None


def test_turn_retention_omits_only_images_from_earlier_turns(plugin):
    items = [*_image_history(), _user("second", PNG), *_tool_round("call_2", PNG)]
    before = copy.deepcopy(items)
    plugin.core.set_fast("s1", "on")
    assert _sent_images(plugin, items[:7]) == [6]
    extra = {"prompt_cache_key": "pck_shared", "store": False}
    out = _image_call(plugin, items, call=2, request=extra, platform="subagent")["request"]

    assert items == before  # the middleware edits a copy
    sent = out["input"]
    assert _images(sent) == [6, 9]
    note = sent[1]["content"][1]
    assert note["type"] == "input_text" and "vision_analyze" in note["text"]
    for index, field in ((1, "content"), (4, "output")):
        assert sent[index][field] == [before[index][field][0], note]
        assert {**sent[index], field: None} == {**before[index], field: None}
    assert [item for i, item in enumerate(sent) if i not in (1, 4)] == [
        item for i, item in enumerate(before) if i not in (1, 4)
    ]
    assert out["service_tier"] == "priority" and out["prompt_cache_key"] not in (None, "pck_shared")
    assert out["store"] is False


@pytest.mark.parametrize(
    ("setting", "changes"),
    [
        (None, {}),
        ("history", {}),
        (["turn"], {}),
        ("turn", {"provider": "other"}),
        ("turn", {"api_mode": "chat_completions"}),
        ("turn", {"base_url": "http://elsewhere.test/v1"}),
        ("turn", {"turn_id": None}),
        ("turn", {"call": 2}),  # the plugin didn't see this turn start
        ("turn", {"request": {"extra_body": {"previous_response_id": "resp_1"}}}),
        ("turn", {"request": {"input": [*_image_history(), "unknown", _user("second")]}}),
    ],
)
def test_images_are_kept_unless_turn_retention_clearly_applies(plugin, setting, changes):
    plugin.cfg["image_retention"] = setting
    assert _image_call(plugin, [*_image_history(), _user("second")], **changes) is None


def test_keep_images_marker_covers_its_own_turn_only(plugin):
    kept = [*_image_history(), _user("[keep-images] compare them")]
    assert _image_call(plugin, kept) is None
    assert _image_call(plugin, [*kept, *_tool_round("call_2")], call=2) is None
    later = [*kept, {"role": "assistant", "content": "same"}, _user("thanks")]
    assert _sent_images(plugin, later, turn_id="t2") == []
    lookalike = [*_image_history(), _user("[keep-images]please")]
    assert _sent_images(plugin, lookalike, turn_id="t3") == []


@pytest.mark.parametrize(
    ("call", "added"),
    [
        (2, [*_tool_round("call_2"), _user("[OUT-OF-BAND USER MESSAGE - ...]\nfaster")]),
        (2, [{"role": "assistant", "content": "done?"}, _user("Run the checks before you finish.")]),
        # The first reply was reasoning only and left no trace, so three calls show as one run of text.
        (
            4,
            [
                {"role": "assistant", "content": "commentary 1"},
                {"role": "assistant", "content": "commentary 2"},
                _user("[System: Your previous response contained only internal reasoning]"),
            ],
        ),
        # Hermes doesn't count the call that a correction interrupts.
        (
            1,
            [
                {"role": "assistant", "content": "partial"},
                _user("[Context from the interrupted assistant response]\n\nuse blue"),
            ],
        ),
    ],
    ids=["steer", "nudge", "lost-reply", "correction"],
)
def test_messages_hermes_adds_do_not_move_the_turn_start(plugin, call, added):
    kept = [*_image_history(), _user("[keep-images] compare"), {"role": "assistant", "content": "same"}]
    items = [*kept, _user("look", PNG)]
    assert _sent_images(plugin, items) == [8]
    assert _sent_images(plugin, [*items, *added], call=call) == [8]


def test_keep_images_covers_following_notice_turns(plugin):
    items = [*_image_history(), _user("[keep-images] second", PNG)]
    assert _sent_images(plugin, items) == [1, 4, 6]
    notice_1 = [*items, _answer("started"), _user("[IMPORTANT: Background process p1 exited]")]
    assert _sent_images(plugin, notice_1, turn_id="t2") == [1, 4, 6]
    assert _sent_images(plugin, [*notice_1, *_tool_round("call_2")], call=2, turn_id="t2") == [1, 4, 6]
    notice_2 = [*notice_1, _answer("checked"), _user("[ASYNC DELEGATION COMPLETE — d1]")]
    assert _sent_images(plugin, notice_2, turn_id="t3") == [1, 4, 6]
    after_user = [*notice_2, _answer("done"), _user("thanks")]
    assert _sent_images(plugin, after_user, turn_id="t4") == []
    # [keep-images] without its own attachment still keeps earlier images across following notices.
    no_attach = [
        *_image_history(),
        _user("[keep-images] watch the build"),
        _answer("started"),
        _user("[IMPORTANT: Background process p2 exited]"),
    ]
    assert _sent_images(plugin, no_attach, turn_id="t5") == [1, 4]


@pytest.mark.parametrize(
    "notice",
    [
        "[IMPORTANT: Background process p1 completed normally (exit code 0).\nOutput:\nok]",
        '[IMPORTANT: Background process p1 matched watch pattern "READY".\nMatched output:\nREADY]',
        "[IMPORTANT: 2 background processes completed. Treat these results as one batch]",
        "[IMPORTANT: 3 background process results arrived while this session was busy.]",
        "[IMPORTANT: 2 background subagent delegations completed for this session.]",
        "[IMPORTANT: Shell hook wake. Output abc123. The async_rewake hook exited 2.]",
        "[IMPORTANT: Watch patterns disabled for process p1 — reached cap.]",
        "[IMPORTANT: Watch-pattern overflow: >10 notifications in 60s.]",
        "[IMPORTANT: Watch-pattern notifications resumed. 2 match event(s) were suppressed.]",
        "[Background process p1 heartbeat #1 — still running after 30s]",
        "[ASYNC DELEGATION COMPLETE — d1]",
        "[ASYNC DELEGATION BATCH COMPLETE — d1]",
        "[ASYNC DELEGATION TASK FAILED — d1, task 1/2]",
        "[kanban] Task t-1 completed.\nTitle: build",
        "[kanban] 任务 t-1 已完成。",
    ],
)
def test_notice_after_completed_answer_omits_answered_images(plugin, notice):
    items = [_user("check this", PNG), *_tool_round("call_1", PNG)]
    assert _sent_images(plugin, items[:1], turn_id="t1") == [0]
    assert _sent_images(plugin, items, call=2, turn_id="t1") == [0, 3]
    assert _sent_images(plugin, [*items, _user(notice)], turn_id="t1_early") == [0, 3]
    final_reply = {
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "phase": "final_answer",
        "content": [{"type": "output_text", "text": "Started the background job."}],
    }
    after = [*items, final_reply, _user(notice)]
    assert _sent_images(plugin, after, turn_id="t2") == []
    # Default history retention stays untouched.
    plugin.cfg["image_retention"] = "history"
    assert _image_call(plugin, after, turn_id="t3") is None


def test_consecutive_notice_turns_keep_a_stable_prefix_and_keep_own_tool_images(plugin):
    base = [_user("look", PNG), _answer("started two jobs")]
    n1 = [*base, _user("[IMPORTANT: Background process p1 exited]")]
    out_n1_c1 = _image_call(plugin, n1, turn_id="t2")["request"]["input"]
    assert _images(out_n1_c1) == []
    # A tool image read during the notice turn stays for that turn, and the prefix before it does not change.
    n1_tool = [*n1, *_tool_round("call_2", PNG)]
    out_n1_c2 = _image_call(plugin, n1_tool, call=2, turn_id="t2")["request"]["input"]
    assert _images(out_n1_c2) == [5]
    assert out_n1_c2[: len(out_n1_c1)] == out_n1_c1

    # Once the notice turn answers, the next notice omits that tool image too, and later notices share the prefix.
    n2 = [*n1_tool, _answer("job 1 ok"), _user("[IMPORTANT: Background process p2 exited]")]
    out_n2 = _image_call(plugin, n2, turn_id="t3")["request"]["input"]
    assert _images(out_n2) == []
    n3 = [*n2, _answer("job 2 ok"), _user("[ASYNC DELEGATION COMPLETE — d1]")]
    out_n3 = _image_call(plugin, n3, turn_id="t4")["request"]["input"]
    assert _images(out_n3) == []
    assert out_n3[: len(out_n2)] == out_n2

    # If a notice turn is interrupted before the next notice, the earlier answered image stays omitted.
    incomplete = {
        "type": "message",
        "role": "assistant",
        "status": "incomplete",
        "content": [{"type": "output_text", "text": "half"}],
    }
    interrupted_n2 = [*n2, *_tool_round("call_3", PNG), incomplete, _user("[IMPORTANT: Background process p3 exited]")]
    out_n4 = _image_call(plugin, interrupted_n2, turn_id="t5")["request"]["input"]
    assert _images(out_n4) == [10]
    assert out_n4[: len(out_n2)] == out_n2


def test_mid_turn_steer_and_correction_keep_images_until_answered(plugin):
    notice = _user("[IMPORTANT: Background process p1 exited]")
    steer = _user("[OUT-OF-BAND USER MESSAGE — direct message]\nfocus on the left side")
    correction = _user("[Context from the interrupted assistant response]\n\nuse blue")
    auto_continue = _user("[System note: Your previous turn was interrupted mid-run]")

    for i, suffix in enumerate(
        (
            [*_tool_round("call_1"), steer],
            [{"role": "assistant", "content": "working"}, steer],
            [{"role": "assistant", "content": "partial"}, correction],
            [{"role": "assistant", "content": "partial"}, auto_continue],
        )
    ):
        items = [_user("look", PNG), *suffix]
        assert _sent_images(plugin, items, turn_id=f"t_mid_{i}") == [0]
        assert _sent_images(plugin, [*items, notice], turn_id=f"t_early_{i}") == [0]
        answered = [*items, _answer("done"), notice]
        assert _sent_images(plugin, answered, turn_id=f"t_done_{i}") == []


@pytest.mark.parametrize(
    "between",
    [
        [],
        [{"type": "function_call", "call_id": "call_1", "name": "bash", "arguments": "{}"}],
        [
            {"role": "assistant", "content": "running"},
            {"type": "function_call", "call_id": "call_1", "name": "bash", "arguments": "{}"},
        ],
        _tool_round("call_1"),
        [_assistant_msg("half", status="incomplete")],
        [_assistant_msg("half", status="in_progress")],
        [_assistant_msg("Let me inspect this.", status="completed", phase="commentary")],
        [{"type": "reasoning", "encrypted_content": "opaque", "summary": []}],
        [
            {"type": "reasoning", "encrypted_content": "opaque", "summary": []},
            {"type": "message", "role": "assistant", "content": " "},
        ],
        [{"type": "message", "role": "assistant", "content": "[interrupt: no assistant output for this turn]"}],
        [{"type": "message", "role": "assistant", "content": "[response interrupted]"}],
        [{"type": "message", "role": "assistant", "content": "Operation interrupted."}],
        [
            {
                "type": "message",
                "role": "assistant",
                "content": "Operation interrupted: waiting for model response (4.2s elapsed).",
            }
        ],
        [
            {
                "type": "message",
                "role": "assistant",
                "content": "[the reply degenerated into a repetition loop and was interrupted]",
            }
        ],
        [
            {"role": "assistant", "content": "step 1"},
            {"type": "reasoning", "encrypted_content": "opaque", "summary": []},
        ],
    ],
    ids=[
        "no-reply-yet",
        "pending-tool",
        "text-then-pending-tool",
        "tool-output-no-final",
        "status-incomplete",
        "status-in-progress",
        "commentary-only",
        "reasoning-only",
        "reasoning-space-follower",
        "interrupt-placeholder",
        "legacy-interrupt-placeholder",
        "operation-interrupted",
        "operation-interrupted-waiting",
        "repetition-interrupted",
        "trailing-reasoning",
    ],
)
def test_uncompleted_and_interrupted_answers_keep_images_before_notice(plugin, between):
    notice = _user("[IMPORTANT: Background process p1 exited]")
    unfinished = [*_image_history(), _user("second", PNG), *between, notice]
    assert _sent_images(plugin, unfinished, turn_id="t_unfinished") == [6]
    # Once a completed final answer lands, a later notice omits that turn's image too.
    completed = [*_image_history(), _user("second", PNG), _answer("done"), notice]
    assert _sent_images(plugin, completed, turn_id="t_completed") == []


@pytest.mark.parametrize(
    "unclear",
    [
        [
            *_image_history(),
            _user("second", PNG),
            {"type": "compaction", "encrypted_content": "opaque"},
            _user("[IMPORTANT: Background process p1 exited]"),
        ],
        [
            *_image_history(),
            _user("[CONTEXT COMPACTION — REFERENCE ONLY] summary"),
            _answer("ok"),
            _user("[IMPORTANT: Background process p1 exited]"),
        ],
    ],
    ids=["native-compaction", "summary-compaction"],
)
def test_unclear_notice_boundaries_send_complete_request(plugin, unclear):
    assert _image_call(plugin, unclear, turn_id="t_unclear") is None
    notice = _user("[IMPORTANT: Background process p1 exited]")
    clear = [*_image_history(), _user("second", PNG), _answer("done"), notice]
    assert _sent_images(plugin, clear, turn_id="t_clear") == []


@pytest.mark.parametrize(
    "closing",
    [
        "Your request was not processed. Send it again if you still want me to carry it out.",
        "This turn did not complete. Some actions may already have run; verify their effects before retrying.",
        "An earlier request in this chat was interrupted before Hermes finished it.",
        "Operation interrupted: retrying API call after error (retry 1/3).",
        "Operation interrupted during retry (timeout, attempt 2/3).",
        "The model's action arrived cut off partway through, so Hermes didn't run it. Nothing was changed.",
        "The image shows a red",  # the user pressed Stop while the answer was streaming
    ],
)
def test_text_without_a_completed_status_is_not_an_answer(plugin, closing):
    """Hermes closes a failed or stopped turn with assistant text of its own, which has no status."""
    notice = _user("[IMPORTANT: Background process p1 exited]")
    history = _image_history()
    items = [*history, _user("second", PNG), *_tool_round("call_1"), _assistant_msg(closing), notice]
    assert _sent_images(plugin, items, turn_id="t_failed") == [len(history)]
    assert _sent_images(plugin, [*items, _answer("done"), notice], turn_id="t_answered") == []


def test_rewritten_history_during_notice_turn_sends_complete_request(plugin):
    notice = _user("[IMPORTANT: Background process p1 exited]")
    items = [*_image_history(), _user("second", PNG), _answer("started"), notice]
    assert _sent_images(plugin, items, turn_id="t2") == []
    rewritten = [_user("summary", PNG), *items[-2:], *_tool_round("call_2")]
    assert _image_call(plugin, rewritten, call=2, turn_id="t2") is None


GATEWAY_SWITCH = "[Note: model was just switched from a to b via lb. Adjust your self-identification accordingly.]"
TUI_SWITCH = (
    "[System: The active model for this chat has changed to b via provider lb. From this point forward, use this "
    "runtime metadata when answering questions about what model/provider is active.]"
)


@pytest.mark.parametrize(
    ("texts", "keep"),
    [
        (["", " \n", "[Wed 2026-12-30 21:00:00 EST] ", "[keep-images] compare"], True),
        ([f"{GATEWAY_SWITCH}\n\n[keep-images] compare"], True),
        ([TUI_SWITCH, "[keep-images] compare"], True),
        ([f"{GATEWAY_SWITCH}\n\ncompare"], False),
        ([TUI_SWITCH, "compare"], False),
        ([TUI_SWITCH], False),
        ([], False),
    ],
    ids=["split-marker", "gateway-marker", "tui-marker", "gateway", "tui", "tui-image-only", "image-only"],
)
def test_the_users_own_message_is_found_behind_what_hermes_puts_before_it(plugin, texts, keep):
    before = _user("look" if keep else "[keep-images] look")  # reaching back to it would give the wrong answer
    content = [*({"type": "input_text", "text": text} for text in texts), PNG]
    items = [*_image_history(), before, {"role": "assistant", "content": "same"}, {"role": "user", "content": content}]
    sent = [1, 4, 8] if keep else [8]
    assert _sent_images(plugin, items) == sent
    # Hermes can add a reminder to the message for one request.
    items[8] = {"role": "user", "content": [*content, {"type": "input_text", "text": "\n\nreminder"}]}
    assert _sent_images(plugin, items, call=2) == sent


def test_side_questions_in_one_turn_are_told_apart_by_task(plugin):
    items = _image_history()
    assert _sent_images(plugin, [*items, _user("why?")], turn_id="t1:side", task_id="q1") == []
    items += _tool_round("call_2")
    assert _sent_images(plugin, [*items, _user("how?")], turn_id="t1:side", task_id="q2") == []


def test_back_to_back_turns_with_parallel_tool_calls(plugin):
    first, second = _tool_round("call_a", PNG), _tool_round("call_b", PNG)
    parallel = [*first[:2], second[1], first[2], second[2]]
    items = [_user("one", PNG)]
    assert _sent_images(plugin, items, turn_id="t1") == [0]
    items += [*parallel, {"role": "assistant", "content": "next"}]
    assert _sent_images(plugin, items, call=2, turn_id="t1") == [0, 4, 5]
    items += [_user("one", PNG)]  # the same text again is still a new turn
    assert _sent_images(plugin, items, turn_id="t2") == [7]
    items += parallel
    assert _sent_images(plugin, items, call=2, turn_id="t2") == [7, 11, 12]
    items += [{"role": "assistant", "content": "done"}, _user("thanks")]
    assert _sent_images(plugin, items, turn_id="t3") == []


def test_history_rewritten_during_a_turn_is_sent_unchanged(plugin):
    items = [*_image_history(), _user("second", PNG)]
    assert _sent_images(plugin, items) == [6]
    compacted = [_user("summary", PNG), *items[-1:], *_tool_round("call_2"), *_tool_round("call_3")]
    assert _sent_images(plugin, compacted, call=3) == [0, 1]
    # A message without text is compared by its image.
    assert _sent_images(plugin, [*_image_history(), {"role": "user", "content": [PNG]}], turn_id="t2") == [6]
    other = {"role": "user", "content": [{**PNG, "image_url": "data:image/png;base64,BBBB"}, PNG]}
    assert _sent_images(plugin, [*_image_history(), other], call=2, turn_id="t2") == [1, 4, 6]
    # The history moved up and a later message sits where the user's was, starting with the same words.
    done, later = {"role": "assistant", "content": "done"}, _user("look at the next column")
    assert _sent_images(plugin, [_user("old", PNG), done, _user("look", PNG)], turn_id="t3") == [2]
    assert _sent_images(plugin, [_user("look", PNG), done, later], call=2, turn_id="t3") == [0]
    assert _sent_images(plugin, [*_image_history(), _user("look")], turn_id="t4") == []
    moved = [_user("look"), *_tool_round("call_2", PNG), done, done, later]
    assert _sent_images(plugin, moved, call=2, turn_id="t4") == [3]
    # Reopening the same file can put identical pixels at the old position under a new tool call.
    first = [_user("old"), *_tool_round("call_1", PNG), done, done, _user("look")]
    assert _sent_images(plugin, first, turn_id="t5") == []
    assert _sent_images(plugin, [*first, *_tool_round("call_2", PNG)], call=2, turn_id="t5") == [9]
    assert _sent_images(plugin, moved, call=3, turn_id="t5") == [3]


def test_fast_state_is_per_session(plugin):
    plugin.core.set_fast("s1", "on")
    assert plugin.mod._on_llm_request(request=_request(), base_url=BASE, session_id="s2", api_call_count=1) is None


def test_auto_opens_on_first_call_and_expires(plugin):
    core = plugin.core
    core.set_fast("s1", "auto")
    assert core.wants_priority("s1", api_call_count=2, now=1000.0) is False  # no window yet
    assert core.wants_priority("s1", api_call_count=1, now=1000.0) is True
    assert core.wants_priority("s1", api_call_count=3, now=1000.0 + core.AUTO_WINDOW_SECONDS - 1) is True
    assert core.wants_priority("s1", api_call_count=4, now=1000.0 + core.AUTO_WINDOW_SECONDS + 1) is False


def test_default_fast_applies_to_sessions_without_a_choice(plugin):
    plugin.cfg["default_fast"] = "on"
    assert plugin.core.wants_priority("fresh") is True
    plugin.core.set_fast("fresh", "off")
    assert plugin.core.wants_priority("fresh") is False


@pytest.mark.parametrize("new_count", [1, 4])
def test_auto_window_follows_turn_identity(plugin, monkeypatch, new_count):
    plugin.core.set_fast("s1", "auto")
    clock = Mock(side_effect=[1000, 1061, 1110, 1122, 1130])
    monkeypatch.setattr(plugin.core, "time", types.SimpleNamespace(time=clock))
    calls = [("a", 1), ("a", 1), ("a", 2), ("a", 3), ("b", new_count)]
    tiers = []
    for turn, count in calls:
        result = plugin.mod._on_llm_request(_request(), BASE, "s1", count, turn_id=turn)
        tiers.append(result and result["request"]["service_tier"])
    assert tiers == ["priority", None, None, None, "priority"]


def test_auto_window_clock_and_mode_changes(plugin):
    core = plugin.core
    core.set_fast("s1", "auto")
    assert core.wants_priority("s1", 1, now=1000)
    assert not core.wants_priority("s1", 2, now=999)
    core.set_fast("s1", "off")
    core.set_fast("s1", "auto")
    assert not core.wants_priority("s1", 2, now=1001)


@pytest.mark.parametrize("turn_id", [None, ""])
def test_auto_without_turn_identity(plugin, turn_id):
    core = plugin.core
    core.set_fast("s1", "auto")
    assert not core.wants_priority("s1", True, now=1000, turn_id=turn_id)
    assert core.wants_priority("s1", 1, now=1000, turn_id=turn_id)
    assert core.wants_priority("s1", 1, now=1059, turn_id=turn_id)
    assert not core.wants_priority("s1", 2, now=1060, turn_id=turn_id)
    assert core.wants_priority("s1", 1, now=1061, turn_id=turn_id)


def test_existing_turn_window_migrates(plugin):
    from plugins.plugin_storage import plugin_db

    with closing(plugin_db(plugin.core.PLUGIN_ID, "state.db")) as conn, conn:
        conn.execute("CREATE TABLE turn_window (session_id TEXT PRIMARY KEY, opened_at REAL NOT NULL)")
        conn.execute("INSERT INTO turn_window VALUES ('s1', 1000)")
    with closing(plugin.core._db()) as conn:
        assert conn.execute("SELECT opened_at, turn_id FROM turn_window").fetchone() == (1000, "")
    plugin.core.set_fast("s1", "auto")
    assert plugin.core.wants_priority("s1", 2, now=1059)
    assert plugin.core.wants_priority("s1", 2, now=1061, turn_id="new")


def test_current_turn_can_be_checked_with_a_read_only_connection(plugin, monkeypatch):
    core = plugin.core
    core.set_fast("s1", "auto")
    assert core.wants_priority("s1", 1, now=1000, turn_id="a")
    open_db = core._db

    def read_only_db():
        conn = open_db()
        conn.execute("PRAGMA query_only=ON")
        return conn

    monkeypatch.setattr(core, "_db", read_only_db)
    assert core.wants_priority("s1", 1, now=1059, turn_id="a")
    assert not core.wants_priority("s1", 1, now=1060, turn_id="a")


def test_disabling_fast_during_request_clears_window(plugin, monkeypatch):
    core = plugin.core
    core.set_fast("s1", "auto")
    get_fast = core.get_fast

    def disable_after_read(session_id):
        previous = get_fast(session_id)
        core.set_fast(session_id, "off")
        return previous

    with monkeypatch.context() as patch:
        patch.setattr(core, "get_fast", disable_after_read)
        assert not core.wants_priority("s1", 1, now=1000, turn_id="a")
    core.set_fast("s1", "auto")
    assert not core.wants_priority("s1", 2, now=1001)


def test_execution_records_served_tier(plugin):
    served = types.SimpleNamespace(service_tier="default")
    req = {**_request(), "service_tier": "priority"}
    result = plugin.mod._on_llm_execution(request=req, next_call=lambda r: served, base_url=BASE, session_id="s1")
    assert result is served
    summary = plugin.core.tier_summary("s1")
    assert summary["priority_requested"] == 1 and summary["priority_reported"] == 0
    assert summary["priority_reported_other"] == 1 and summary["priority_unreported"] == 0
    assert "downgraded" not in summary
    assert summary["last"]["served"] == "default"


def test_tier_summary_separates_other_tier_from_missing_tier(plugin):
    core = plugin.core
    core.record_tier("s1", "priority", "priority")
    core.record_tier("s1", "priority", "default")
    core.record_tier("s1", "priority", "default")
    core.record_tier("s1", "priority", None)  # response carried no tier
    core.record_tier("s1", None, "default")  # fast off: not counted
    summary = core.tier_summary("s1")
    assert summary["priority_requested"] == 4
    assert summary["priority_reported"] == 1
    assert summary["priority_reported_other"] == 2
    assert summary["priority_unreported"] == 1


def test_status_text_does_not_call_reported_default_a_failure(plugin):
    plugin.core.set_fast("s1", "on")
    plugin.core.record_tier("s1", "priority", "default")
    plugin.core.record_tier("s1", "priority", None)
    text = plugin.mod._status_text("s1")
    assert "downgraded" not in text and "served every priority request" not in text
    assert "reported tier for 2 priority request(s): 1 default, 1 none" in text
    assert "reports default even when fast is applied" in text


def test_execution_ignores_other_providers(plugin):
    plugin.mod._on_llm_execution(
        request=_request(), next_call=lambda r: object(), base_url="https://x/v1", session_id="s1"
    )
    assert plugin.core.tier_summary()["counts"] == []


def test_execution_never_fails_the_call_when_recording_breaks(plugin, monkeypatch):
    monkeypatch.setattr(plugin.core, "record_tier", lambda *a: (_ for _ in ()).throw(RuntimeError("db gone")))
    sentinel = object()
    assert plugin.mod._on_llm_execution(request=_request(), next_call=lambda r: sentinel, base_url=BASE) is sentinel


def test_lbfast_command(plugin):
    assert "on for this session" in plugin.mod._lbfast("on", session_id="s9")
    assert plugin.core.get_fast("s9") == "on"
    assert "fast mode: on" in plugin.mod._lbfast("status", session_id="s9")
    assert plugin.mod._lbfast("bogus", session_id="s9").startswith("Usage:")


@pytest.mark.parametrize("failure", [sqlite3.OperationalError, OSError])
@pytest.mark.parametrize("source", ["settings", "_db"])
def test_middleware_preserves_request_and_result_on_error(plugin, monkeypatch, failure, source):
    broken = Mock(side_effect=failure())
    monkeypatch.setattr(plugin.core, source, broken)
    req = _request()
    assert plugin.mod._on_llm_request(req, BASE, "s1") is None
    next_call = Mock()
    assert plugin.mod._on_llm_execution(req, next_call, BASE, "s1") is next_call.return_value
    next_call.assert_called_once_with(req)
    assert broken.call_count == 2


@pytest.mark.parametrize("config", [
    "bad",
    {"plugins": "bad"},
    {"plugins": {"entries": {"codex-lb": {"settings": {"base_urls": True}}}}},
])
def test_malformed_config_leaves_provider_alone(config, monkeypatch, tmp_path):
    from hermes_cli import config as config_module

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(config_module, "load_config_readonly", lambda: config)
    mod = _load_package()
    try:
        assert mod.lbcore.base_urls() == []
        req = _request()
        next_call = Mock()
        assert mod._on_llm_request(req, BASE, "s1") is None
        assert mod._on_llm_execution(req, next_call, BASE, "s1") is next_call.return_value
        next_call.assert_called_once_with(req)
        assert mod.lbcore.tier_summary("s1")["counts"] == []
    finally:
        for name in [k for k in sys.modules if k == "codexlb_under_test" or k.startswith("codexlb_under_test.")]:
            sys.modules.pop(name, None)


@pytest.mark.parametrize("value", [True, 1, {BASE: True}])
def test_base_urls_rejects_invalid_shapes(plugin, value):
    assert plugin.core.base_urls({"base_urls": value}) == []


@pytest.mark.parametrize(("top", "extra", "expected"), [
    (None, {"service_tier": "flex"}, "flex"),
    ("priority", types.MappingProxyType({"service_tier": "flex"}), "flex"),
    ("flex", {"service_tier": None}, "none"),
    ("flex", "unused", "flex"),
])
def test_middleware_respects_requested_tier(plugin, top, extra, expected):
    plugin.core.set_fast("s1", "on")
    req = {**_request(), "service_tier": top, "extra_body": extra}
    assert plugin.mod._on_llm_request(req, BASE, "s1") is None
    plugin.mod._on_llm_execution(req, lambda r: object(), BASE, "s1")
    assert plugin.core.tier_summary("s1")["last"]["requested"] == expected


def test_lbfast_default_and_unavailable_storage(plugin, monkeypatch):
    assert "fast mode: off" in plugin.mod._lbfast(session_id="s1")
    assert plugin.mod._lbfast(17, session_id="s1").startswith("Usage:")
    monkeypatch.setattr(plugin.core, "_db", Mock(side_effect=sqlite3.OperationalError()))
    assert "unavailable" in plugin.mod._lbfast(session_id="s1")
    assert "unavailable" in plugin.mod._lbfast("on", session_id="s1")


# ── codex-lb client against a local fake ─────────────────────────────────────────


class _Fake:
    def __init__(self):
        self.calls = []
        self.usage_status = 200
        self.usage_payload = {
            "request_count": 3,
            "total_tokens": 100,
            "cached_input_tokens": 80,
            "total_cost_usd": 1.5,
            "limits": [],
            "upstream_limits": [],
            "account_pool_usage": {"primary": 72.0, "secondary": 40.5},
        }
        self.usage_raw = None
        self.credits_status = 200
        self.credits = [
            {
                "account_id": "acc1",
                "email": "someone@example.test",
                "redeem_id": "r1",
                "expiredAt": "2026-10-20T00:00:00Z",
            }
        ]
        self.post_status = 200
        self.post_payload = {"code": "ok", "windows_reset": 1, "redeemed_at": None}


def _serve(fake):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send_bytes(self, code, body):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send(self, code, payload):
            self._send_bytes(code, json.dumps(payload).encode())

        def do_GET(self):
            fake.calls.append(("GET", self.path, self.headers.get("Authorization")))
            if self.path == "/v1/usage":
                if fake.usage_raw is not None:
                    return self._send_bytes(fake.usage_status, fake.usage_raw)
                return self._send(fake.usage_status, fake.usage_payload)
            if self.path == "/v1/reset-credit":
                return self._send(fake.credits_status, fake.credits)
            self._send(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.calls.append(("POST", self.path, body))
            self._send(fake.post_status, fake.post_payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, thread


@pytest.fixture
def lb(plugin):
    fake = _Fake()
    srv, thread = _serve(fake)
    plugin.cfg["base_urls"] = [f"http://127.0.0.1:{srv.server_address[1]}/v1"]
    yield types.SimpleNamespace(fake=fake, core=plugin.core, cfg=plugin.cfg)
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=5)


def test_usage_maps_pool_and_sends_key(lb):
    u = lb.core.usage()
    assert u["pool_remaining_percent"] == {"primary": 72.0, "secondary": 40.5}
    assert u["requests"] == 3
    assert lb.fake.calls[0][2] == "Bearer test-key"


def test_reset_credits_mask_email(lb):
    credits = lb.core.reset_credits()
    assert credits[0]["account"] == "so…@example.test"
    assert "someone" not in json.dumps(credits)


def test_usage_maps_decoder_recursion_to_upstream_error(lb, monkeypatch):
    monkeypatch.setattr(lb.core, "json", Mock(wraps=json))
    lb.core.json.loads.side_effect = RecursionError
    with pytest.raises(lb.core.CodexLbError, match="^codex-lb unreachable: RecursionError$") as err:
        lb.core.usage()
    assert (err.value.source, err.value.status) == ("upstream", 502)


@pytest.mark.parametrize(("fields", "expected"), [
    ({"expiredAt": 0, "expired_at": 1792454400}, 0),
    ({"expired_at": 0}, 0),
    ({"expiredAt": None, "expired_at": "0"}, "0"),
    ({"expiredAt": "0"}, "0"),
    ({"expiredAt": 1792454400}, 1792454400),
    ({"expiredAt": 1792454400.5}, 1792454400.5),
    ({"expiredAt": "1792454400000"}, "1792454400000"),
    ({"expiredAt": "2026-10-20T00:00:00Z"}, "2026-10-20T00:00:00Z"),
    ({"expiredAt": True}, None),
    ({"expiredAt": False, "expired_at": 1792454400}, None),
    ({"expiredAt": float("inf")}, None),
    ({"expiredAt": float("-inf")}, None),
    ({"expiredAt": float("nan")}, None),
    ({"expiredAt": "NaN"}, None),
    ({"expiredAt": "1e400"}, None),
    ({"expiredAt": "account@example.test"}, None),
    ({"expiredAt": "soon"}, None),
])
def test_reset_credits_expiry(plugin, monkeypatch, fields, expected):
    rows = [{"account_id": "a", "redeem_id": "r", **fields}]
    monkeypatch.setattr(plugin.core, "_request", lambda *args: rows)
    expiry = plugin.core.reset_credits()[0]["expires_at"]
    assert type(expiry) is type(expected)
    assert expiry == expected


def test_redeem_refused_in_read_only(lb):
    with pytest.raises(lb.core.CodexLbError) as err:
        lb.core.redeem("acc1", "r1")
    assert err.value.status == 403
    assert not [c for c in lb.fake.calls if c[0] == "POST"]


def test_redeem_in_read_write_posts_and_logs(lb):
    lb.cfg["mode"] = "read_write"
    out = lb.core.redeem("acc1", "r1")
    assert out["audit_logged"] is True
    assert out["account"] == "so…@example.test"
    assert ("POST", "/v1/reset-credit", {"account_id": "acc1", "redeem_id": "r1"}) in lb.fake.calls
    assert lb.core.redeem_history()[0]["ok"] is True


def test_redeem_unknown_credit_is_refused(lb):
    lb.cfg["mode"] = "read_write"
    with pytest.raises(lb.core.CodexLbError) as err:
        lb.core.redeem("acc1", "nope")
    assert err.value.status == 404


def test_missing_configuration_is_a_clear_error(plugin):
    plugin.cfg["base_urls"] = []
    with pytest.raises(plugin.core.CodexLbError, match="base URL"):
        plugin.core.usage()


@pytest.mark.parametrize(("configured", "canonical"), [
    ("HTTPS://LB.Example/TeamA/v1///", "https://lb.example/TeamA/v1"),
    ("https://lb.test:443/v1", "https://lb.test/v1"),
    ("http://lb.test:80/v1", "http://lb.test/v1"),
    ("http://[0:0:0:0:0:0:0:1]:2455/v1", "http://[::1]:2455/v1"),
])
def test_base_url_matches_equivalent_authority(plugin, configured, canonical):
    assert plugin.core.base_urls({"base_urls": configured}) == [canonical]
    assert plugin.core.is_codex_lb_url(configured, {"base_urls": [canonical]})


def test_base_url_matches_exact_path_case(plugin):
    cfg = {"base_urls": "https://LB.Example/TeamA/v1"}
    assert plugin.core.is_codex_lb_url("https://lb.example/TeamA/v1", cfg)
    assert not plugin.core.is_codex_lb_url("https://lb.example/teama/v1", cfg)


@pytest.mark.parametrize("url", [
    "file:///v1", "ftp://lb.test/v1", "data:,example", "https:///v1",
    "https://name@lb.test/v1", "http://lb.test/v1?", "http://lb.test/v1#",
    "http://lb.test/v1?q=1", "http://lb.test/v1#here", "http://lb.test:/v1",
    "http://lb.test:abc/v1", "http://lb.test:65536/v1", "http://[::1/v1",
    "http://[::1]extra/v1", "http://bad host.test/v1", "http://lb..test/v1",
    "http://lb.\ntest/v1", None,
])
def test_only_valid_http_bases_are_selected(plugin, url):
    plugin.cfg["base_urls"] = [url]
    assert plugin.core.base_urls() == []
    assert not plugin.core.is_codex_lb_url(url, plugin.cfg)
    with pytest.raises(plugin.core.CodexLbError, match="base URL"):
        plugin.core.usage()
    plugin.cfg["base_urls"].append(BASE)
    assert plugin.core.base_urls() == [BASE]


def test_requests_finish_at_the_configured_path(plugin):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            calls.append((self.command, self.path, self.headers.get("Authorization")))
            self.send_response(status if self.path == "/TeamA/v1/usage" else 204)
            self.send_header("Location", "/next")
            self.end_headers()

        do_POST = do_GET

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        plugin.cfg["base_urls"] = [f"http://127.0.0.1:{server.server_port}/TeamA/v1"]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for status in (300, 301, 302, 303, 307, 308):
                for method in ("GET", "POST"):
                    calls.clear()
                    body = {} if method == "POST" else None
                    with pytest.raises(plugin.core.CodexLbError) as err:
                        plugin.core._request(method, "/usage", body)
                    assert err.value.status == status
                    assert calls == [(method, "/TeamA/v1/usage", "Bearer test-key")]
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("size", [7, 8, 9])
def test_response_size_boundary(plugin, monkeypatch, size):
    stream = io.BytesIO(b"1".ljust(size))
    read = Mock(wraps=stream.read)
    resp = types.SimpleNamespace(
        status=200,
        chunked=True,
        length=None,
        will_close=True,
        read=read,
        isclosed=lambda: stream.closed,
        close=stream.close,
    )
    monkeypatch.setattr(plugin.core, "_MAX_BODY", 8)
    monkeypatch.setattr(http.client.HTTPConnection, "request", Mock())
    monkeypatch.setattr(http.client.HTTPConnection, "getresponse", Mock(return_value=resp))
    if size <= 8:
        assert plugin.core._request("GET", "/usage") == 1
    else:
        with pytest.raises(plugin.core.CodexLbError, match="^codex-lb response too large$"):
            plugin.core._request("GET", "/usage")
    read.assert_called_once_with(9)
    assert stream.closed
    assert not plugin.core._http_pool


def test_transport_opens_only_http_and_https(plugin, monkeypatch):
    assert plugin.core._parse_target("http://lb.test:2455/v1", "/usage") == ("http", "lb.test", 2455, "/v1/usage")
    assert plugin.core._parse_target("https://lb.test/v1", "/usage") == ("https", "lb.test", 443, "/v1/usage")
    for bad_url in ("file:///v1", "ftp://lb.test/v1", "data:,example", "gopher://lb.test/v1", "lb.test/v1"):
        with pytest.raises(plugin.core.CodexLbError, match="Unsupported codex-lb URL scheme"):
            plugin.core._request("GET", "/usage", base_url=bad_url, key="test-key")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    for bad_proxy in ("socks5://127.0.0.1:1080", "ftp://127.0.0.1:21", "file:///tmp/proxy"):
        monkeypatch.setenv("http_proxy", bad_proxy)
        with pytest.raises(plugin.core.CodexLbError, match="Unsupported proxy URL scheme"):
            plugin.core._resolve_proxy("http", "lb.test", 80)


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirect_response_closes_at_headers(plugin, monkeypatch, status):
    response = Mock()
    response.status = status
    response.will_close = False
    response.chunked = False
    response.length = 100
    monkeypatch.setattr(http.client.HTTPConnection, "request", Mock())
    monkeypatch.setattr(http.client.HTTPConnection, "getresponse", Mock(return_value=response))
    with pytest.raises(plugin.core.CodexLbError) as err:
        plugin.core._request("GET", "/usage")
    assert err.value.status == status
    assert err.value.source == "upstream"
    response.close.assert_called_once_with()
    response.read.assert_not_called()
    assert not plugin.core._http_pool


@pytest.mark.parametrize("error", [http.client.IncompleteRead(b""), http.client.BadStatusLine("status")])
def test_protocol_errors_use_client_error(plugin, monkeypatch, error):
    monkeypatch.setattr(http.client.HTTPConnection, "request", Mock())
    monkeypatch.setattr(http.client.HTTPConnection, "getresponse", Mock(side_effect=error))
    with pytest.raises(plugin.core.CodexLbError, match=type(error).__name__):
        plugin.core.usage()


def test_request_construction_uses_client_error(plugin, monkeypatch):
    monkeypatch.setattr(http.client.HTTPConnection, "request", Mock(side_effect=ValueError))
    with pytest.raises(plugin.core.CodexLbError, match="ValueError"):
        plugin.core.usage()


def test_http_error_closes_response(plugin, monkeypatch):
    stream = io.BytesIO()
    response = Mock()
    response.status = 403
    response.will_close = False
    response.chunked = False
    response.length = 0
    response.close.side_effect = stream.close
    monkeypatch.setattr(http.client.HTTPConnection, "request", Mock())
    monkeypatch.setattr(http.client.HTTPConnection, "getresponse", Mock(return_value=response))
    with pytest.raises(plugin.core.CodexLbError) as err:
        plugin.core.usage()
    assert err.value.status == 403
    assert stream.closed
    response.read.assert_not_called()
    assert not plugin.core._http_pool


def test_empty_session_has_its_own_summary(plugin, monkeypatch):
    core = plugin.core
    core.record_tier("s1", "priority", "priority")
    assert core.tier_summary("")["counts"] == []
    assert core.tier_summary("")["last"] is None
    assert core.tier_summary()["priority_requested"] == 1
    monkeypatch.setattr(plugin.mod, "_status_text", lambda *_: pytest.fail("status needs an active session"))
    for command in ("", "status"):
        assert plugin.mod._lbfast(command) == "No active session."


def test_lbfast_requires_the_dispatcher_session(plugin, monkeypatch):
    from hermes_cli.plugin_command_dispatch import invoke_plugin_command

    monkeypatch.setenv("HERMES_SESSION_ID", "process-session")
    context = types.SimpleNamespace(bound_session_env=lambda _: "bound-session", get_session_env=os.environ.get)
    monkeypatch.setitem(sys.modules, "gateway.session_context", context)
    command = plugin.mod._lbfast
    for arg in ("status", "on"):
        assert command(arg) == "No active session."
        assert command(arg, session_id=" ") == "No active session."
    assert not (Path(os.environ["HERMES_HOME"]) / "plugin-data").exists()

    assert "on for this session" in invoke_plugin_command(command, "on", session_id=" explicit-session ")
    assert "fast mode: on" in command("status", session_id="explicit-session")
    assert plugin.core.get_fast("process-session") == "off"
    assert plugin.core.get_fast("bound-session") == "off"


def test_listed_credits_have_complete_identifiers(plugin, monkeypatch):
    rows = [
        {"account_id": 0, "redeem_id": " r "},
        {"account_id": " a ", "redeem_id": 0},
        {},
        {"redeem_id": "r"},
        {"account_id": "a"},
        {"account_id": None, "redeem_id": "r"},
        {"account_id": "a", "redeem_id": "  "},
    ]
    monkeypatch.setattr(plugin.core, "_request", lambda *args: rows)
    assert [(c["account_id"], c["redeem_id"]) for c in plugin.core.reset_credits()] == [("0", "r"), ("a", "0")]


@pytest.mark.parametrize(("account", "credit"), [(" ", "r"), ("a", ""), ("a" * 257, "r"), ("a", "r" * 257)])
def test_core_redeem_requires_valid_identifiers(plugin, monkeypatch, account, credit):
    plugin.cfg["mode"] = "read_write"
    monkeypatch.setattr(plugin.core, "_request", lambda *args: pytest.fail("validation must precede lookup"))
    with pytest.raises(plugin.core.CodexLbError) as err:
        plugin.core.redeem(account, credit)
    assert err.value.status == 400


def test_redeem_checks_current_mode_and_releases_credit(plugin, monkeypatch):
    core = plugin.core
    plugin.cfg["mode"] = "read_write"
    rows = [{"account_id": "a", "redeem_id": "r"}]

    def lookup(*args):
        assert args == ("GET", "/reset-credit")
        plugin.cfg["mode"] = "read_only"
        return rows

    monkeypatch.setattr(core, "_request", lookup)
    with pytest.raises(core.CodexLbError) as err:
        core.redeem("a", "r")
    assert err.value.status == 403

    plugin.cfg["mode"] = "read_write"
    monkeypatch.setattr(core, "_request", lambda method, *args: rows if method == "GET" else {"redeemed": True})
    assert core.redeem("a", "r")["result"] == {"redeemed": True}


@pytest.mark.parametrize("field", ["upstream_limits", "limits"])
def test_usage_returns_public_limit_fields(plugin, monkeypatch, field):
    public = {
        "limit_type": "credits",
        "limit_window": "5h",
        "max_value": 10,
        "current_value": 4,
        "remaining_value": 6,
        "source": "aggregate",
        "reset_at": "2026-01-01T00:00:00Z",
    }
    private = "alice@sample.test"
    entries = [
        {**public, "email": private, "model_filter": private},
        private,
        {},
        {"source": private, "limit_window": [private], "max_value": private},
    ]
    monkeypatch.setattr(plugin.core, "_request", lambda *args: {field: entries})
    assert plugin.core.usage()["limits"] == [public]


@pytest.mark.parametrize("error", [OSError(), sqlite3.OperationalError()])
def test_redeem_preserves_success_when_audit_is_unavailable(lb, monkeypatch, error, caplog):
    lb.cfg["mode"] = "read_write"
    monkeypatch.setattr(lb.core, "log_redeem", Mock(side_effect=error))
    out = lb.core.redeem("acc1", "r1")
    assert out == {
        "account": "so…@example.test",
        "result": {"code": "ok", "windows_reset": 1, "redeemed_at": None},
        "audit_logged": False,
        "audit_warning": "Reset credit redeemed upstream, but local audit logging failed",
    }
    assert out["audit_warning"] in caplog.text
    assert [method for method, *_ in lb.fake.calls] == ["GET", "POST"]


def _state_db_path(core) -> Path:
    db_path = Path(os.environ["HERMES_HOME"]) / "plugin-data" / core.PLUGIN_ID / "state.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return db_path


def test_db_closes_connection_when_schema_init_fails(plugin, monkeypatch):
    import plugins.plugin_storage as plugin_storage

    class _BoomConn:
        def __init__(self):
            self.closed = False

        def executescript(self, _sql):
            raise RuntimeError("schema boom")

        def close(self):
            self.closed = True

    conn = _BoomConn()
    monkeypatch.setattr(plugin_storage, "plugin_db", lambda *_a, **_k: conn)
    with pytest.raises(RuntimeError, match="schema boom"):
        plugin.core._db()
    assert conn.closed is True


def test_set_fast_rejects_blank_session_and_invalid_mode(plugin):
    for bad_sid in ("", "   ", "\t\n", None):
        with pytest.raises(ValueError, match="session_id"):
            plugin.core.set_fast(bad_sid, "on")
    with pytest.raises(ValueError, match="fast mode"):
        plugin.core.set_fast("s1", "turbo")


def test_record_tier_normalizes_scalars_avoids_unknown_collision_and_handles_non_scalars(plugin):
    core = plugin.core
    core.record_tier("s1", " Priority ", " PRIORITY ")
    core.record_tier("s1", "priority", " unknown ")  # literal "unknown" must not collide with unreported
    core.record_tier("s1", "priority", None)
    core.record_tier("s1", "priority", "   ")
    core.record_tier("s1", "priority", {"nested": "obj"})
    core.record_tier("s1", ["not", "scalar"], object())
    summary = core.tier_summary("s1")
    assert summary["priority_requested"] == 5
    assert summary["priority_reported"] == 1
    assert summary["priority_reported_other"] == 1
    assert summary["priority_unreported"] == 3
    assert summary["priority_reported_by_tier"][f"{core._LITERAL_PREFIX}{core.UNKNOWN_TIER}"] == 1
    assert summary["priority_reported_by_tier"][core.UNKNOWN_TIER] == 3
    assert summary["last"]["requested"] == "none"
    assert summary["last"]["served"] == core.UNKNOWN_TIER


def test_record_tier_bijective_literal_escaping_and_lbfast_status_rendering(plugin, monkeypatch):
    core = plugin.core
    ticks = iter([10.0, 20.0, 30.0])
    monkeypatch.setattr(core.time, "time", lambda: next(ticks))

    core.record_tier("s-esc", "priority", None)
    core.record_tier("s-esc", "priority", "unknown")
    core.record_tier("s-esc", "priority", "literal:unknown")

    summary = core.tier_summary("s-esc")
    assert len(summary["counts"]) == 3
    assert summary["priority_requested"] == 3
    assert summary["priority_reported"] == 0
    assert summary["priority_unreported"] == 1
    assert summary["priority_reported_other"] == 2
    assert summary["priority_reported_by_tier"] == {
        "literal:literal:unknown": 1,
        "literal:unknown": 1,
        "unknown": 1,
    }

    status = plugin.mod._lbfast("status", session_id="s-esc")
    assert "reported tier for 3 priority request(s): 1 literal:unknown, 1 unknown, 1 none" in status
    assert "last request: asked priority, reported literal:unknown" in status

    assert plugin.mod._tier_word("unknown") == "none"
    assert plugin.mod._tier_word("literal:unknown") == "unknown"
    assert plugin.mod._tier_word("literal:literal:unknown") == "literal:unknown"


def test_fresh_db_initializes_schema_user_version(plugin):
    conn = plugin.core._db()
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == plugin.core._SCHEMA_VERSION
    finally:
        conn.close()


def test_legacy_db_migrates_literal_served_tiers_without_collision(plugin, monkeypatch):
    core = plugin.core
    db_path = _state_db_path(core)
    raw = sqlite3.connect(db_path)
    try:
        raw.executescript(core._SCHEMA)
        with raw:
            raw.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s1", "priority", "literal:unknown", 1, 10.0),
            )
            raw.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s1", "priority", "literal:literal:unknown", 1, 9.0),
            )
            raw.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s2", "priority", "literal:unknown", 1, 10.0),
            )
        assert raw.execute("PRAGMA user_version").fetchone()[0] == 0
    finally:
        raw.close()

    ticks = iter([20.0, 21.0])
    monkeypatch.setattr(core.time, "time", lambda: next(ticks))
    core.record_tier("s1", "priority", "unknown")
    core.record_tier("s2", "priority", "unknown")

    check = sqlite3.connect(db_path)
    try:
        assert check.execute("PRAGMA user_version").fetchone()[0] == 1
        s1_rows = check.execute(
            "SELECT served, n FROM tier_counts WHERE session_id = 's1' ORDER BY served"
        ).fetchall()
        s2_rows = check.execute(
            "SELECT served, n FROM tier_counts WHERE session_id = 's2' ORDER BY served"
        ).fetchall()
    finally:
        check.close()

    assert s1_rows == [
        ("literal:literal:literal:unknown", 1),
        ("literal:literal:unknown", 1),
        ("literal:unknown", 1),
    ]
    assert s2_rows == [
        ("literal:literal:unknown", 1),
        ("literal:unknown", 1),
    ]

    s1_status = plugin.mod._lbfast("status", session_id="s1")
    assert (
        "reported tier for 3 priority request(s): 1 literal:literal:unknown, 1 literal:unknown, 1 unknown" in s1_status
    )
    assert "last request: asked priority, reported unknown" in s1_status

    s2_status = plugin.mod._lbfast("status", session_id="s2")
    assert "reported tier for 2 priority request(s): 1 literal:unknown, 1 unknown" in s2_status
    assert "last request: asked priority, reported unknown" in s2_status

    # Reopening after migration is idempotent and does not re-escape rows.
    assert core.tier_summary("s1")["priority_reported_by_tier"] == {
        "literal:literal:literal:unknown": 1,
        "literal:literal:unknown": 1,
        "literal:unknown": 1,
    }


def test_legacy_db_migrates_turn_window_and_literal_served_tiers_together(plugin):
    core = plugin.core
    db_path = _state_db_path(core)
    raw = sqlite3.connect(db_path)
    try:
        with raw:
            raw.execute("CREATE TABLE turn_window (session_id TEXT PRIMARY KEY, opened_at REAL NOT NULL)")
            raw.execute("INSERT INTO turn_window VALUES ('s1', 1000.0)")
            raw.execute(
                "CREATE TABLE tier_counts ("
                "session_id TEXT NOT NULL, requested TEXT NOT NULL, served TEXT NOT NULL, "
                "n INTEGER NOT NULL DEFAULT 0, last_at REAL NOT NULL, "
                "PRIMARY KEY (session_id, requested, served))"
            )
            raw.execute("INSERT INTO tier_counts VALUES ('s1', 'priority', 'literal:unknown', 2, 10.0)")
        assert raw.execute("PRAGMA user_version").fetchone()[0] == 0
    finally:
        raw.close()

    with closing(core._db()) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == core._SCHEMA_VERSION
        assert conn.execute("SELECT opened_at, turn_id FROM turn_window WHERE session_id = 's1'").fetchone() == (
            1000.0,
            "",
        )
        assert conn.execute("SELECT served, n FROM tier_counts WHERE session_id = 's1'").fetchall() == [
            ("literal:literal:unknown", 2)
        ]


def test_legacy_db_migrates_mixed_case_and_padded_literal_served_tiers(plugin, monkeypatch):
    core = plugin.core
    db_path = _state_db_path(core)
    raw = sqlite3.connect(db_path)
    try:
        raw.executescript(core._SCHEMA)
        with raw:
            raw.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s1", "priority", "literal:Unknown", 1, 10.0),
            )
            raw.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s2", "priority", "literal:Unknown", 1, 10.0),
            )
            raw.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s2", "priority", "literal:unknown", 1, 15.0),
            )
            raw.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s3", "priority", "LITERAL:unknown", 2, 12.0),
            )
            raw.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s3", "priority", " literal:Unknown ", 3, 18.0),
            )
        assert raw.execute("PRAGMA user_version").fetchone()[0] == 0
    finally:
        raw.close()

    monkeypatch.setattr(core.time, "time", lambda: 20.0)
    core.record_tier("s1", "priority", "literal:Unknown")

    check = sqlite3.connect(db_path)
    try:
        assert check.execute("PRAGMA user_version").fetchone()[0] == 1
        s1_rows = check.execute(
            "SELECT session_id, requested, served, n, last_at FROM tier_counts WHERE session_id = 's1'"
        ).fetchall()
        s2_rows = check.execute(
            "SELECT session_id, requested, served, n, last_at FROM tier_counts WHERE session_id = 's2'"
        ).fetchall()
        s3_rows = check.execute(
            "SELECT session_id, requested, served, n, last_at FROM tier_counts WHERE session_id = 's3'"
        ).fetchall()
    finally:
        check.close()

    assert s1_rows == [("s1", "priority", "literal:literal:unknown", 2, 20.0)]
    assert s2_rows == [("s2", "priority", "literal:literal:unknown", 2, 15.0)]
    assert s3_rows == [("s3", "priority", "literal:literal:unknown", 5, 18.0)]

    s1_status = plugin.mod._lbfast("status", session_id="s1")
    assert "reported tier for 2 priority request(s): 2 literal:unknown" in s1_status
    assert "literal:Unknown" not in s1_status
    assert "last request: asked priority, reported literal:unknown" in s1_status

    s2_summary = core.tier_summary("s2")
    assert s2_summary["priority_reported_by_tier"] == {"literal:literal:unknown": 2}
    assert s2_summary["last"] == {"requested": "priority", "served": "literal:literal:unknown", "at": 15.0}

    s3_summary = core.tier_summary("s3")
    assert s3_summary["priority_reported_by_tier"] == {"literal:literal:unknown": 5}
    assert s3_summary["last"] == {"requested": "priority", "served": "literal:literal:unknown", "at": 18.0}


def test_tier_summary_case_folds_remaining_mixed_case_served_rows(plugin):
    core = plugin.core
    conn = core._db()
    try:
        with conn:
            conn.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s1", "priority", "literal:literal:Unknown", 1, 10.0),
            )
            conn.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s1", "priority", "literal:literal:unknown", 1, 15.0),
            )
            conn.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s1", "priority", " Default ", 2, 12.0),
            )
            conn.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s1", "priority", "default", 1, 11.0),
            )
    finally:
        conn.close()

    summary = core.tier_summary("s1")
    assert summary["priority_requested"] == 5
    assert summary["priority_reported_other"] == 5
    assert summary["priority_unreported"] == 0
    assert summary["priority_reported_by_tier"] == {"default": 3, "literal:literal:unknown": 2}
    assert summary["last"] == {"requested": "priority", "served": "literal:literal:unknown", "at": 15.0}

    status = plugin.mod._lbfast("status", session_id="s1")
    assert "reported tier for 5 priority request(s): 3 default, 2 literal:unknown" in status
    assert "literal:Unknown" not in status


def test_desktop_tier_section_decodes_escaped_served_tiers():
    node = shutil.which("node")
    assert node is not None, "node is required to verify desktop/plugin.js"
    js_harness = r"""
import fs from 'node:fs'
import vm from 'node:vm'

const pluginPath = process.argv[1]
const source = fs.readFileSync(pluginPath, 'utf8')
let activeTiers = null

const sdkStub = new vm.SyntheticModule(
  [
    'Badge', 'Button', 'ConfirmDialog', 'EmptyState', 'host', 'relativeTime',
    'ROUTES_AREA', 'SIDEBAR_NAV_AREA', 'STATUSBAR_AREAS', 'StatusDot', 'Tip',
    'useMutation', 'useQuery', 'useQueryClient',
  ],
  function () {
    const pass = props => props
    for (const name of ['Badge', 'Button', 'ConfirmDialog', 'EmptyState', 'StatusDot', 'Tip']) {
      this.setExport(name, pass)
    }
    this.setExport('host', { notify() {}, navigate() {} })
    this.setExport('relativeTime', String)
    this.setExport('ROUTES_AREA', 'routes')
    this.setExport('SIDEBAR_NAV_AREA', 'sidebar')
    this.setExport('STATUSBAR_AREAS', { right: 'statusbar-right' })
    this.setExport('useMutation', () => ({ mutateAsync: async () => {} }))
    this.setExport('useQueryClient', () => ({ invalidateQueries() {} }))
    this.setExport('useQuery', ({ queryKey }) => {
      if (queryKey[1] === 'status') {
        return {
          isLoading: false,
          refetch() {},
          data: { configured: true, mode: 'read_only', tiers: activeTiers },
        }
      }
      return { isLoading: false, isError: false, refetch() {}, data: {} }
    })
  }
)

const reactStub = new vm.SyntheticModule(['useEffect', 'useRef', 'useState'], function () {
  this.setExport('useEffect', () => {})
  this.setExport('useRef', init => ({ current: init }))
  this.setExport('useState', init => [init, () => {}])
})

const jsxStub = new vm.SyntheticModule(['jsx', 'jsxs'], function () {
  const mk = (type, props) => ({ type, props })
  this.setExport('jsx', mk)
  this.setExport('jsxs', mk)
})

const mod = new vm.SourceTextModule(source, { identifier: pluginPath })
await mod.link(specifier => {
  if (specifier === '@hermes/plugin-sdk') return sdkStub
  if (specifier === 'react') return reactStub
  if (specifier === 'react/jsx-runtime') return jsxStub
  throw new Error(`Unexpected import: ${specifier}`)
})
await mod.evaluate()

const registered = new Map()
mod.namespace.default.register({
  rest: async () => ({}),
  registerMany(items) {
    for (const item of items) registered.set(item.id, item)
  },
})

function collectRows(node, out = []) {
  if (node == null || typeof node !== 'object') return out
  if (Array.isArray(node)) {
    for (const item of node) collectRows(item, out)
    return out
  }
  if (typeof node.type === 'function') {
    if (node.type.name === 'Row') out.push({ label: node.props.label, value: node.props.value })
    return collectRows(node.type(node.props || {}), out)
  }
  return collectRows(node.props?.children, out)
}

const cases = [
  ['literal:literal:unknown', 'asked priority, reported literal:unknown'],
  ['literal:unknown', 'asked priority, reported unknown'],
  ['unknown', 'asked priority, reported none'],
  ['default', 'asked priority, reported default'],
]

for (const [served, expected] of cases) {
  activeTiers = {
    priority_requested: 1,
    priority_reported: 0,
    priority_reported_other: served === 'unknown' ? 0 : 1,
    priority_unreported: served === 'unknown' ? 1 : 0,
    last: { requested: 'priority', served, at: 10.0 },
  }
  const rows = collectRows(registered.get('page').render())
  const lastRow = rows.find(r => r.label === 'Last request')
  if (!lastRow || lastRow.value !== expected) {
    throw new Error(`For served=${served}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(lastRow?.value)}`)
  }
}
"""
    proc = subprocess.run(  # noqa: S603 - fixed local node binary verifying desktop/plugin.js
        [
            node,
            "--experimental-vm-modules",
            "--input-type=module",
            "-e",
            js_harness,
            str(ROOT / "desktop" / "plugin.js"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node check failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_tier_summary_merges_legacy_mixed_case_rows_with_normalized_rows(plugin, monkeypatch):
    core = plugin.core
    conn = core._db()
    try:
        with conn:
            conn.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                ("s1", "Priority", "priority", 1, 10.0),
            )
    finally:
        conn.close()

    monkeypatch.setattr(core.time, "time", lambda: 20.0)
    core.record_tier("s1", "priority", "priority")

    summary = core.tier_summary("s1")
    assert summary["priority_requested"] == 2
    assert summary["priority_reported"] == 2
    assert summary["priority_reported_other"] == 0
    assert summary["priority_unreported"] == 0
    assert summary["priority_reported_by_tier"] == {"priority": 2}
    assert summary["counts"] == [{"requested": "priority", "served": "priority", "n": 2}]
    assert summary["last"] == {"requested": "priority", "served": "priority", "at": 20.0}

    total = core.tier_summary(None)
    assert total["priority_requested"] == 2
    assert total["priority_reported"] == 2


def test_tier_summary_distinguishes_empty_session_and_aggregates_multi_session(plugin, monkeypatch):
    core = plugin.core
    ticks = iter([100.0, 200.0, 300.0])
    monkeypatch.setattr(core.time, "time", lambda: next(ticks))
    core.record_tier("s1", "priority", "default")
    core.record_tier("s2", "priority", "priority")
    core.record_tier("s2", None, "default")

    s1 = core.tier_summary("s1")
    assert s1["priority_requested"] == 1
    assert s1["last"] == {"requested": "priority", "served": "default", "at": 100.0}

    empty = core.tier_summary("")
    assert empty["counts"] == []
    assert empty["priority_requested"] == 0
    assert empty["last"] is None

    total = core.tier_summary(None)
    assert total["priority_requested"] == 2
    assert total["priority_reported"] == 1
    assert total["priority_reported_other"] == 1
    assert total["last"] == {"requested": "none", "served": "default", "at": 300.0}


def test_settings_and_api_key_read_hermes_sources(tmp_path, monkeypatch):
    import hermes_cli.config as hermes_config

    try:
        import agent.secret_scope as secret_scope
    except ImportError:
        agent_pkg = types.ModuleType("agent")
        secret_scope = types.ModuleType("agent.secret_scope")
        agent_pkg.secret_scope = secret_scope
        monkeypatch.setitem(sys.modules, "agent", agent_pkg)
        monkeypatch.setitem(sys.modules, "agent.secret_scope", secret_scope)

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    mod = _load_package()
    try:
        core = mod.lbcore
        monkeypatch.setattr(
            hermes_config,
            "load_config_readonly",
            lambda: {"plugins": {"entries": {"codex-lb": {"settings": {"mode": "read_write"}}}}},
        )
        assert core.settings() == {"mode": "read_write"}

        bad_configs = (
            None,
            {},
            {"plugins": None},
            {"plugins": {"entries": []}},
            {"plugins": {"entries": {"codex-lb": "x"}}},
        )
        for raw in bad_configs:
            monkeypatch.setattr(hermes_config, "load_config_readonly", lambda r=raw: r)
            assert core.settings() == {}

        monkeypatch.setattr(
            secret_scope,
            "get_secret",
            lambda name: "  tok-value  " if name == core.SECRET_NAME else "",
            raising=False,
        )
        assert core.api_key() == "tok-value"

        monkeypatch.setattr(secret_scope, "get_secret", lambda _name: None, raising=False)
        assert core.api_key() == ""
    finally:
        for name in [k for k in sys.modules if k == "codexlb_under_test" or k.startswith("codexlb_under_test.")]:
            sys.modules.pop(name, None)


def test_register_wires_middleware_and_command(plugin):
    middleware = []
    commands = []

    class _Ctx:
        def register_middleware(self, hook, fn):
            middleware.append((hook, fn))

        def register_command(self, name, fn, **kw):
            commands.append((name, fn, kw))

    plugin.mod.register(_Ctx())
    assert middleware == [
        ("llm_request", plugin.mod._on_llm_request),
        ("llm_execution", plugin.mod._on_llm_execution),
    ]
    assert len(commands) == 1
    assert commands[0][0] == "lbfast"
    assert commands[0][1] is plugin.mod._lbfast
    assert commands[0][2]["args_hint"] == "on|off|auto|status"


def test_lbfast_auto_off_status_and_no_session(plugin):
    auto_out = plugin.mod._lbfast("auto", session_id="s10")
    assert "auto for this session" in auto_out and "subscription quota" in auto_out
    assert plugin.core.get_fast("s10") == "auto"

    off_out = plugin.mod._lbfast("off", session_id="s10")
    assert "off for this session" in off_out and "subscription quota" not in off_out
    assert plugin.core.get_fast("s10") == "off"

    plugin.cfg["base_urls"] = []
    status_out = plugin.mod._lbfast("", session_id="s10")
    assert "fast mode: off" in status_out
    assert "No codex-lb base URL configured" in status_out

    assert plugin.mod._lbfast("on") == "No active session."


def test_mask_email_edge_cases(plugin):
    mask = plugin.core.mask_email
    assert mask("someone@example.com") == "so…@example.com"
    assert mask("a@example.com") == "a…@example.com"
    assert mask("@example.com") == "…@example.com"
    assert mask("plain-alias") == "account"
    assert mask("") == "account"
    assert mask(None) == "account"
    assert mask(12345) == "account"


def test_client_errors_missing_key_http_url_and_bad_shapes(lb, monkeypatch):
    # Missing API key
    monkeypatch.setattr(lb.core, "api_key", lambda: "")
    with pytest.raises(lb.core.CodexLbError, match="CODEX_LB_PLUGIN_API_KEY"):
        lb.core.usage()
    monkeypatch.setattr(lb.core, "api_key", lambda: "test-key")

    # Upstream HTTP error
    lb.fake.usage_status = 500
    with pytest.raises(lb.core.CodexLbError, match="HTTP 500") as err:
        lb.core.usage()
    assert err.value.status == 500
    lb.fake.usage_status = 200

    # Malformed JSON response
    lb.fake.usage_raw = b"{not-json"
    with pytest.raises(lb.core.CodexLbError, match="Invalid upstream response"):
        lb.core.usage()
    lb.fake.usage_raw = None

    # Unexpected payload shapes
    lb.fake.usage_payload = ["not", "a", "mapping"]
    with pytest.raises(lb.core.CodexLbError, match="unexpected /v1/usage"):
        lb.core.usage()
    lb.fake.credits = {"not": "a list"}
    with pytest.raises(lb.core.CodexLbError, match="unexpected /v1/reset-credit"):
        lb.core.reset_credits()

    # Network error
    def fail_request(*_a, **_k):
        raise ConnectionRefusedError("connection refused")

    monkeypatch.setattr(http.client.HTTPConnection, "request", fail_request)
    with pytest.raises(lb.core.CodexLbError, match="unreachable: ConnectionRefusedError"):
        lb.core.usage()


def test_redeem_upstream_error_logs_failure_and_raises(lb):
    lb.cfg["mode"] = "read_write"
    lb.fake.post_status = 502
    with pytest.raises(lb.core.CodexLbError, match="HTTP 502") as err:
        lb.core.redeem("acc1", "r1")
    assert err.value.status == 502
    history = lb.core.redeem_history()
    assert len(history) == 1
    assert history[0]["ok"] is False
    assert history[0]["account"] == "so…@example.test"
    assert "HTTP 502" in history[0]["detail"]


def test_redeem_history_ordering_truncation_and_limit_guards(plugin, monkeypatch):
    core = plugin.core
    core.log_redeem("a1", True, json.dumps({"code": "ok"}))
    core.log_redeem("a2", False, "x" * 700)
    core.log_redeem("a3", True, json.dumps({"code": "reset"}))

    hist = core.redeem_history(2)
    assert [h["account"] for h in hist] == ["a3", "a2"]
    assert hist[0]["ok"] is True and json.loads(hist[0]["detail"]) == {"code": "reset"}
    assert hist[1]["ok"] is False and len(hist[1]["detail"]) == 500

    assert core.redeem_history(0) == []
    assert core.redeem_history(-1) == []
    assert len(core.redeem_history(10_000)) == 3
    monkeypatch.setattr(core, "_MAX_REDEEM_HISTORY", 2)
    assert len(core.redeem_history(10_000)) == 2
    for bad_limit in (True, False, 1.5, "10", None):
        with pytest.raises(TypeError):
            core.redeem_history(bad_limit)


# ── settings cache, SQLite schema memoization & bounded turn_window ──────────────


def _unload_package() -> None:
    for name in [k for k in sys.modules if k == "codexlb_under_test" or k.startswith("codexlb_under_test.")]:
        sys.modules.pop(name, None)


def _install_file_config_loader(hcfg, monkeypatch):
    """Return a file-backed config loader for settings-cache tests.

    Uses Hermes's real ``load_config_readonly`` under ``HERMES_SRC``; in standalone
    ``tests/run.sh`` (whose shim always returns ``{}``), installs a PyYAML-backed
    loader with managed overlay, env expansion, and ``FailedConfigRead`` fallback.
    """
    if hasattr(hcfg, "load_config"):
        return hcfg.load_config_readonly

    import re

    import yaml

    env_re = re.compile(r"\$\{([^}]+)\}")
    last_good: dict[str, dict] = {}

    class FailedConfigRead(dict):
        pass

    def _deep_merge(base: dict, overlay: dict) -> dict:
        out = dict(base)
        for k, v in overlay.items():
            if isinstance(out.get(k), dict) and isinstance(v, dict):
                out[k] = _deep_merge(out[k], v)
            else:
                out[k] = v
        return out

    def _expand(obj):
        if isinstance(obj, str):

            def _sub(match):
                ref = match.group(1).strip()
                name = ref[4:].strip() if ref.startswith("env:") else ref
                return os.environ.get(name, match.group(0))

            return env_re.sub(_sub, obj)
        if isinstance(obj, list):
            return [_expand(v) for v in obj]
        if isinstance(obj, dict):
            return {k: _expand(v) for k, v in obj.items()}
        return obj

    def _loader():
        home = os.environ.get("HERMES_HOME", "")
        cfg_path = os.path.abspath(os.path.join(home, "config.yaml"))
        try:
            with open(cfg_path, encoding="utf-8-sig") as f:
                data = yaml.safe_load(f.read()) or {}
            if not isinstance(data, dict):
                data = {}
        except FileNotFoundError:
            return {}
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            return FailedConfigRead(last_good.get(cfg_path, {}))
        managed_dir = os.environ.get("HERMES_MANAGED_DIR", "").strip()
        if managed_dir:
            managed_path = os.path.join(managed_dir, "config.yaml")
            if os.path.isfile(managed_path):
                with open(managed_path, encoding="utf-8-sig") as f:
                    overlay = yaml.safe_load(f.read()) or {}
                if isinstance(overlay, dict):
                    data = _deep_merge(data, overlay)
        expanded = _expand(data)
        last_good[cfg_path] = expanded
        return expanded

    monkeypatch.setattr(hcfg, "load_config_readonly", _loader)
    return _loader


class _CountingConn:
    def __init__(self, conn, on_executescript):
        self._conn = conn
        self._on_executescript = on_executescript

    def executescript(self, sql):
        self._on_executescript()
        return self._conn.executescript(sql)

    def execute(self, *a, **kw):
        return self._conn.execute(*a, **kw)

    def close(self):
        return self._conn.close()

    def __enter__(self):
        self._conn.__enter__()
        return self

    def __exit__(self, *exc):
        return self._conn.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self._conn, name)


def _write_config(hermes_home: Path, *, base_url: str = BASE, default_fast: str = "off", mode: str = "read_only"):
    hermes_home.mkdir(parents=True, exist_ok=True)
    cfg_path = hermes_home / "config.yaml"
    cfg_path.write_text(
        "plugins:\n"
        "  entries:\n"
        "    codex-lb:\n"
        "      settings:\n"
        "        base_urls:\n"
        f"          - {base_url}\n"
        f'        default_fast: "{default_fast}"\n'
        f'        mode: "{mode}"\n',
        encoding="utf-8",
    )
    return cfg_path


def test_settings_cache_hits_and_returns_defensive_copy(tmp_path, monkeypatch):
    import hermes_cli.config as hcfg

    home = tmp_path / "profile-a"
    _write_config(home, default_fast="off")
    monkeypatch.setenv("HERMES_HOME", str(home))

    calls = 0
    orig_loader = _install_file_config_loader(hcfg, monkeypatch)

    def counting_loader():
        nonlocal calls
        calls += 1
        return orig_loader()

    monkeypatch.setattr(hcfg, "load_config_readonly", counting_loader)
    mod = _load_package()
    try:
        first = mod.lbcore.settings()
        first["default_fast"] = "mutated"
        second = mod.lbcore.settings()
        assert calls == 1
        assert second["default_fast"] == "off"
    finally:
        _unload_package()


def test_settings_cache_invalidates_on_mtime_size_profile_and_monkeypatch(tmp_path, monkeypatch):
    import hermes_cli.config as hcfg

    _install_file_config_loader(hcfg, monkeypatch)
    profile_a = tmp_path / "profile-a"
    profile_b = tmp_path / "profile-b"
    cfg_a = _write_config(profile_a, default_fast="off", mode="read_only")
    _write_config(profile_b, base_url="http://lb-b.test:2455/v1", default_fast="on", mode="read_write")
    monkeypatch.setenv("HERMES_HOME", str(profile_a))

    mod = _load_package()
    try:
        core = mod.lbcore
        assert core.settings()["default_fast"] == "off"

        # 1) Size change invalidates immediately
        _write_config(profile_a, default_fast="auto", mode="read_write")
        assert core.settings()["default_fast"] == "auto"
        assert core.settings()["mode"] == "read_write"

        # 2) Same-size edit with bumped mtime_ns invalidates immediately
        before_stat = cfg_a.stat()
        new_text = cfg_a.read_text(encoding="utf-8").replace('default_fast: "auto"', 'default_fast: "on"  ')
        assert len(new_text.encode("utf-8")) == before_stat.st_size
        cfg_a.write_text(new_text, encoding="utf-8")
        os.utime(cfg_a, ns=(before_stat.st_atime_ns, before_stat.st_mtime_ns + 5_000_000_000))
        assert core.settings()["default_fast"] == "on"

        # 3) Switching HERMES_HOME immediately serves the other profile
        monkeypatch.setenv("HERMES_HOME", str(profile_b))
        b_settings = core.settings()
        assert b_settings["base_urls"] == ["http://lb-b.test:2455/v1"]
        assert b_settings["default_fast"] == "on"

        # 4) Monkeypatching load_config_readonly invalidates immediately
        monkeypatch.setattr(
            hcfg,
            "load_config_readonly",
            lambda: {"plugins": {"entries": {"codex-lb": {"settings": {"default_fast": "off"}}}}},
        )
        assert core.settings() == {"default_fast": "off"}

        monkeypatch.setattr(
            hcfg,
            "load_config_readonly",
            lambda: {"plugins": {"entries": {"codex-lb": {"settings": {"default_fast": "auto"}}}}},
        )
        assert core.settings() == {"default_fast": "auto"}
    finally:
        _unload_package()


def test_settings_cache_bypasses_when_config_missing(tmp_path, monkeypatch):
    import hermes_cli.config as hcfg

    home = tmp_path / "empty-profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    calls = 0

    def dynamic_loader():
        nonlocal calls
        calls += 1
        return {"plugins": {"entries": {"codex-lb": {"settings": {"default_fast": "on" if calls > 1 else "off"}}}}}

    monkeypatch.setattr(hcfg, "load_config_readonly", dynamic_loader)
    mod = _load_package()
    try:
        assert mod.lbcore.settings()["default_fast"] == "off"
        assert mod.lbcore.settings()["default_fast"] == "on"
        assert calls == 2
    finally:
        _unload_package()


def test_internal_operations_thread_cfg_once(lb, monkeypatch):
    calls = 0
    orig_settings = lb.core.settings

    def counting_settings():
        nonlocal calls
        calls += 1
        return orig_settings()

    monkeypatch.setattr(lb.core, "settings", counting_settings)
    lb.cfg["mode"] = "read_write"

    # redeem() reads fresh settings twice (pre-claim check + GET, then pre-POST recheck + POST)
    # rather than four redundant reads without cfg threading.
    calls = 0
    lb.core.redeem("acc1", "r1")
    assert calls == 2


def test_agent_hooks_thread_cfg_once(plugin, monkeypatch):
    calls = 0
    orig_settings = plugin.core.settings

    def counting_settings():
        nonlocal calls
        calls += 1
        return orig_settings()

    monkeypatch.setattr(plugin.core, "settings", counting_settings)
    plugin.cfg["default_fast"] = "on"

    calls = 0
    out = plugin.mod._on_llm_request(request=_request(), base_url=BASE, session_id="s1", api_call_count=1)
    assert out is not None and out["request"]["service_tier"] == "priority"
    assert calls == 1

    calls = 0
    served = types.SimpleNamespace(service_tier="priority")
    res = plugin.mod._on_llm_execution(
        request={**_request(), "service_tier": "priority"},
        next_call=lambda _r: served,
        base_url=BASE,
        session_id="s1",
    )
    assert res is served
    assert calls == 1

    calls = 0
    text = plugin.mod._status_text("s1")
    assert "codex-lb fast mode: on" in text
    assert calls == 1


def test_db_schema_memoizes_and_reinitializes_on_recreate_profile_and_memory(tmp_path, monkeypatch):
    import plugins.plugin_storage as pstorage

    profile_a = tmp_path / "home-a"
    profile_b = tmp_path / "home-b"
    profile_a.mkdir()
    profile_b.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(profile_a))

    ddl_runs = 0
    orig_plugin_db = pstorage.plugin_db

    def _bump():
        nonlocal ddl_runs
        ddl_runs += 1

    monkeypatch.setattr(
        pstorage, "plugin_db", lambda name, fn="data.db": _CountingConn(orig_plugin_db(name, fn), _bump)
    )

    mod = _load_package()
    try:
        core = mod.lbcore
        core.set_fast("s1", "on")
        assert ddl_runs == 1

        # Subsequent open on same DB inode skips schema init
        assert core.get_fast("s1") == "on"
        assert ddl_runs == 1

        # Verify expected indexes exist
        conn = core._db()
        try:
            indexes = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'").fetchall()
            }
            assert "idx_tier_counts_last_at" in indexes
            assert "idx_turn_window_opened_at" in indexes
        finally:
            conn.close()
        assert ddl_runs == 1

        # Delete state.db (and sidecars) -> recreate gets new inode and re-initializes schema
        db_dir = profile_a / "plugin-data" / core.PLUGIN_ID
        for p in db_dir.glob("state.db*"):
            p.unlink()
        core.set_fast("s2", "auto")
        assert ddl_runs == 2
        assert core.get_fast("s2") == "auto"
        assert ddl_runs == 2

        # Switch HERMES_HOME to profile B -> initializes new profile DB cleanly
        monkeypatch.setenv("HERMES_HOME", str(profile_b))
        core.set_fast("s3", "on")
        assert ddl_runs == 3
        assert core.get_fast("s2") == "off"
        assert core.get_fast("s3") == "on"
        assert ddl_runs == 3

        # In-memory DB always runs schema init cleanly
        monkeypatch.setattr(
            pstorage,
            "plugin_db",
            lambda name, fn="data.db": _CountingConn(sqlite3.connect(":memory:"), _bump),
        )
        c1 = core._db()
        c2 = core._db()
        try:
            assert ddl_runs == 5
            assert c1.execute("SELECT COUNT(*) FROM fast_mode").fetchone()[0] == 0
            assert c2.execute("SELECT COUNT(*) FROM tier_counts").fetchone()[0] == 0
        finally:
            c1.close()
            c2.close()
    finally:
        _unload_package()


def test_wants_priority_auto_opens_sqlite_once_and_prunes_expired_windows(plugin, monkeypatch):
    import plugins.plugin_storage as pstorage

    core = plugin.core
    core.set_fast("s-expired", "auto")
    core.set_fast("s-active", "auto")
    core.set_fast("s-new", "auto")

    opens = 0
    orig_plugin_db = pstorage.plugin_db

    def counting_plugin_db(name, fn="data.db"):
        nonlocal opens
        opens += 1
        return orig_plugin_db(name, fn)

    monkeypatch.setattr(pstorage, "plugin_db", counting_plugin_db)

    # Open expired window at t=100, active window at t=1000
    opens = 0
    assert core.wants_priority("s-expired", api_call_count=1, now=100.0) is True
    assert opens == 1

    opens = 0
    assert core.wants_priority("s-active", api_call_count=1, now=1000.0) is True
    assert opens == 1

    # Read path in auto mode also opens SQLite exactly once
    opens = 0
    assert core.wants_priority("s-active", api_call_count=2, now=1010.0) is True
    assert opens == 1

    # New turn at t=1020 prunes s-expired (100 < 1020 - 600) while preserving s-active (1000)
    opens = 0
    assert core.wants_priority("s-new", api_call_count=1, now=1020.0) is True
    assert opens == 1

    conn = core._db()
    try:
        remaining = {row[0] for row in conn.execute("SELECT session_id FROM turn_window").fetchall()}
    finally:
        conn.close()
    assert remaining == {"s-active", "s-new"}
    assert core.wants_priority("s-active", api_call_count=3, now=1025.0) is True


def test_tier_summary_single_session_and_global_parity(plugin, monkeypatch):
    core = plugin.core
    assert core.tier_summary() == {
        "counts": [],
        "priority_requested": 0,
        "priority_reported": 0,
        "priority_reported_other": 0,
        "priority_unreported": 0,
        "priority_reported_by_tier": {},
        "last": None,
    }

    conn = core._db()
    try:
        with conn:
            conn.executemany(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                [
                    ("s1", "priority", "priority", 2, 100.0),
                    ("s1", "priority", "default", 3, 250.0),
                    ("s1", "none", "default", 1, 150.0),
                    ("s2", "priority", "default", 4, 200.0),
                    ("s2", "priority", "unknown", 5, 300.0),
                    ("s2", "priority", "flex", 1, 175.0),
                ],
            )
    finally:
        conn.close()

    select_count = 0
    orig_db = core._db

    class _SelectCounter:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, sql, *a, **kw):
            nonlocal select_count
            if sql.lstrip().upper().startswith("SELECT"):
                select_count += 1
            return self._inner.execute(sql, *a, **kw)

        def close(self):
            return self._inner.close()

    monkeypatch.setattr(core, "_db", lambda: _SelectCounter(orig_db()))

    s1 = core.tier_summary("s1")
    assert select_count == 1
    assert s1["priority_requested"] == 5
    assert s1["priority_reported"] == 2
    assert s1["priority_reported_other"] == 3
    assert s1["priority_unreported"] == 0
    assert s1["priority_reported_by_tier"] == {"default": 3, "priority": 2}
    assert s1["last"] == {"requested": "priority", "served": "default", "at": 250.0}
    assert sorted(s1["counts"], key=lambda c: (c["requested"], c["served"])) == [
        {"requested": "none", "served": "default", "n": 1},
        {"requested": "priority", "served": "default", "n": 3},
        {"requested": "priority", "served": "priority", "n": 2},
    ]

    select_count = 0
    glob = core.tier_summary()
    assert select_count == 1
    assert glob["priority_requested"] == 15
    assert glob["priority_reported"] == 2
    assert glob["priority_reported_other"] == 8
    assert glob["priority_unreported"] == 5
    assert glob["priority_reported_by_tier"] == {"default": 7, "flex": 1, "priority": 2, "unknown": 5}
    assert glob["last"] == {"requested": "priority", "served": "unknown", "at": 300.0}
    assert sorted(glob["counts"], key=lambda c: (c["requested"], c["served"])) == [
        {"requested": "none", "served": "default", "n": 1},
        {"requested": "priority", "served": "default", "n": 7},
        {"requested": "priority", "served": "flex", "n": 1},
        {"requested": "priority", "served": "priority", "n": 2},
        {"requested": "priority", "served": "unknown", "n": 5},
    ]


def test_settings_cache_honors_managed_overlay_env_expansion_deepcopy_and_redeem_bypass(tmp_path, monkeypatch):
    import hermes_cli.config as hcfg

    home = tmp_path / "profile-policy"
    managed_dir = tmp_path / "managed"
    managed_dir.mkdir()
    _write_config(home, base_url=BASE, default_fast="off", mode="read_only")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed_dir))

    calls = 0
    orig_loader = _install_file_config_loader(hcfg, monkeypatch)

    def counting_loader():
        nonlocal calls
        calls += 1
        return orig_loader()

    monkeypatch.setattr(hcfg, "load_config_readonly", counting_loader)
    mod = _load_package()
    try:
        core = mod.lbcore

        # 1) Deep-copy isolation: mutating nested base_urls list must not poison cached settings
        first = core.settings()
        first["base_urls"].append("http://mutated.test:9999/v1")
        first["default_fast"] = "mutated"
        second = core.settings()
        assert calls == 1
        assert second["base_urls"] == [BASE]
        assert second["default_fast"] == "off"

        # 2) Managed policy overlay creation, edit, and deletion invalidate immediately
        managed_cfg = managed_dir / "config.yaml"
        managed_cfg.write_text(
            "plugins:\n"
            "  entries:\n"
            "    codex-lb:\n"
            "      settings:\n"
            '        default_fast: "on"\n'
            '        mode: "read_write"\n',
            encoding="utf-8",
        )
        overlaid = core.settings()
        assert calls == 2
        assert overlaid["default_fast"] == "on"
        assert overlaid["mode"] == "read_write"

        managed_cfg.write_text(
            "plugins:\n"
            "  entries:\n"
            "    codex-lb:\n"
            "      settings:\n"
            '        default_fast: "auto"\n'
            '        mode: "read_only"\n',
            encoding="utf-8",
        )
        updated_overlay = core.settings()
        assert calls == 3
        assert updated_overlay["default_fast"] == "auto"
        assert updated_overlay["mode"] == "read_only"

        managed_cfg.unlink()
        after_unlink = core.settings()
        assert calls == 4
        assert after_unlink["default_fast"] == "off"
        assert after_unlink["mode"] == "read_only"

        # 3) Env-expanded settings (${VAR} and ${env:VAR}) invalidate immediately on env changes
        monkeypatch.setenv("TEST_CODEX_LB_URL", "http://lb1.test:2455/v1")
        monkeypatch.setenv("TEST_CODEX_LB_FAST", "off")
        (home / "config.yaml").write_text(
            "plugins:\n"
            "  entries:\n"
            "    codex-lb:\n"
            "      settings:\n"
            "        base_urls:\n"
            '          - "${TEST_CODEX_LB_URL}"\n'
            '        default_fast: "${env:TEST_CODEX_LB_FAST}"\n'
            '        mode: "read_only"\n',
            encoding="utf-8",
        )
        calls = 0
        env_first = core.settings()
        env_hit = core.settings()
        assert calls == 1
        assert env_first == env_hit
        assert env_first["base_urls"] == ["http://lb1.test:2455/v1"]
        assert env_first["default_fast"] == "off"

        monkeypatch.setenv("TEST_CODEX_LB_URL", "http://lb2.test:2455/v1")
        monkeypatch.setenv("TEST_CODEX_LB_FAST", "on")
        env_updated = core.settings()
        assert calls == 2
        assert env_updated["base_urls"] == ["http://lb2.test:2455/v1"]
        assert env_updated["default_fast"] == "on"

        # 4) redeem() always bypasses the settings cache for security-sensitive mode checks
        calls = 0
        assert core.settings()["mode"] == "read_only"
        assert calls == 0  # warm cache hit
        with pytest.raises(core.CodexLbError) as err:
            core.redeem("acc1", "r1")
        assert err.value.status == 403
        assert calls == 1  # bypassed cache and called load_config_readonly fresh

        # Even if a loader flips from read_write to read_only without touching file stat, redeem() sees it
        dynamic_mode = {"value": "read_write"}

        def flipping_loader():
            return {
                "plugins": {
                    "entries": {
                        "codex-lb": {
                            "settings": {"base_urls": [BASE], "mode": dynamic_mode["value"]},
                        }
                    }
                }
            }

        monkeypatch.setattr(hcfg, "load_config_readonly", flipping_loader)
        assert core.settings()["mode"] == "read_write"  # primes cache with read_write
        dynamic_mode["value"] = "read_only"
        with pytest.raises(core.CodexLbError) as err2:
            core.redeem("acc1", "r1")
        assert err2.value.status == 403
    finally:
        _unload_package()


def test_db_schema_heals_on_dropped_table_and_same_inode_wal_recreate(tmp_path, monkeypatch):
    import plugins.plugin_storage as pstorage

    home = tmp_path / "home-heal"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    ddl_runs = 0
    orig_plugin_db = pstorage.plugin_db

    def _bump():
        nonlocal ddl_runs
        ddl_runs += 1

    monkeypatch.setattr(
        pstorage, "plugin_db", lambda name, fn="data.db": _CountingConn(orig_plugin_db(name, fn), _bump)
    )

    mod = _load_package()
    try:
        core = mod.lbcore
        core.set_fast("s1", "on")
        assert ddl_runs == 1
        assert core.get_fast("s1") == "on"
        assert ddl_runs == 1

        db_path = home / "plugin-data" / core.PLUGIN_ID / "state.db"

        # 1) Dropping fast_mode increments PRAGMA schema_version -> next get_fast() self-heals
        raw = sqlite3.connect(db_path)
        try:
            raw.execute("DROP TABLE fast_mode")
            raw.commit()
        finally:
            raw.close()

        assert core.get_fast("s1") == "off"
        assert ddl_runs == 2
        assert core.get_fast("s1") == "off"
        assert ddl_runs == 2

        # 2) Truncating and recreating a non-empty WAL DB on the exact same inode self-heals
        orig_ino = db_path.stat().st_ino
        with open(db_path, "wb"):
            pass
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(db_path) + suffix)
            if sidecar.exists():
                sidecar.unlink()
        wal_init = sqlite3.connect(db_path)
        try:
            wal_init.execute("PRAGMA journal_mode=WAL")
            assert wal_init.execute("PRAGMA schema_version").fetchone()[0] == 0
        finally:
            wal_init.close()

        assert db_path.stat().st_ino == orig_ino
        assert db_path.stat().st_size > 0

        assert core.get_fast("s1") == "off"
        assert ddl_runs == 3
        core.set_fast("s2", "auto")
        assert core.get_fast("s2") == "auto"
        assert ddl_runs == 3
    finally:
        _unload_package()


def test_tier_summary_global_last_tie_breaking_matches_origin_main(plugin):
    core = plugin.core

    def _expected_last(rows, session_filter=None):
        buckets = {}
        for sid, raw_req, raw_served, _n, last_at in rows:
            if session_filter is not None and sid != session_filter:
                continue
            key = (core._norm_requested(raw_req), core._norm_stored_served(raw_served))
            ts = float(last_at)
            if key in buckets:
                buckets[key] = max(buckets[key], ts)
            else:
                buckets[key] = ts
        if not buckets:
            return None
        (req, srv), ts = max(buckets.items(), key=lambda item: (item[1], item[0][0], item[0][1]))
        return {"requested": req, "served": srv, "at": ts}

    cases = [
        [("s1", "priority", "priority", 1, 10.0), ("s2", "none", "default", 1, 10.0)],
        [("s2", "none", "default", 1, 10.0), ("s1", "priority", "priority", 1, 10.0)],
        [
            ("s0", "priority", "priority", 1, 5.0),
            ("s3", "priority", "priority", 1, 10.0),
            ("s2", "none", "default", 1, 10.0),
        ],
        [
            ("s0", "priority", "priority", 1, 5.0),
            ("s2", "none", "default", 1, 10.0),
            ("s3", "priority", "priority", 1, 10.0),
        ],
        [("s1", "priority", "priority", 1, 10.0), ("s1", "none", "default", 1, 10.0)],
        [("s1", "none", "default", 1, 10.0), ("s1", "priority", "priority", 1, 10.0)],
        [("s1", "none", "default", 1, 10.0), ("s1", "PRIORITY", "PRIORITY", 1, 10.0)],
    ]
    for rows in cases:
        conn = core._db()
        try:
            with conn:
                conn.execute("DELETE FROM tier_counts")
                conn.executemany(
                    "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
                    rows,
                )
        finally:
            conn.close()

        assert core.tier_summary()["last"] == _expected_last(rows)
        assert core.tier_summary("s1")["last"] == _expected_last(rows, session_filter="s1")


def test_middleware_empty_base_url_short_circuits_before_settings(tmp_path, monkeypatch):
    import hermes_cli.config as hcfg

    home = tmp_path / "profile-empty-url"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    calls = 0

    def failing_loader():
        nonlocal calls
        calls += 1
        raise OSError("config unavailable")

    monkeypatch.setattr(hcfg, "load_config_readonly", failing_loader)
    mod = _load_package()
    try:
        for empty_url in (None, "", "   ", "/"):
            assert mod._on_llm_request(request={}, base_url=empty_url, session_id="s1", api_call_count=1) is None
            sentinel = object()
            assert (
                mod._on_llm_execution(
                    request={}, next_call=lambda r, s=sentinel: s, base_url=empty_url, session_id="s1"
                )
                is sentinel
            )
        assert calls == 0
    finally:
        _unload_package()


def test_turn_window_prune_is_bounded_per_write_and_keeps_active_windows(plugin):
    core = plugin.core
    batch = core._TURN_WINDOW_PRUNE_BATCH
    extra_expired = 100
    total_expired = batch + extra_expired

    conn = core._db()
    try:
        with conn:
            conn.executemany(
                "INSERT INTO turn_window(session_id, opened_at) VALUES (?, ?)",
                [
                    *[(f"exp-{i:04d}", 1.0 + i * 0.001) for i in range(total_expired)],
                    ("active-1", 1000.0),
                    ("active-2", 1005.0),
                ],
            )
    finally:
        conn.close()

    core.set_fast("trigger-1", "auto")
    core.set_fast("trigger-2", "auto")

    # First turn-start write prunes at most `batch` oldest expired rows
    assert core.wants_priority("trigger-1", api_call_count=1, now=1020.0) is True
    conn = core._db()
    try:
        rows = conn.execute("SELECT session_id FROM turn_window").fetchall()
    finally:
        conn.close()
    remaining = {row[0] for row in rows}
    assert len(remaining) == extra_expired + 3  # 100 remaining expired + 2 active + trigger-1
    assert {"active-1", "active-2", "trigger-1"} <= remaining
    assert "exp-0000" not in remaining
    assert f"exp-{batch - 1:04d}" not in remaining
    assert f"exp-{batch:04d}" in remaining

    # Active windows remain usable
    assert core.wants_priority("trigger-1", api_call_count=2, now=1025.0) is True

    # Second turn-start write drains the remaining expired rows while keeping active windows
    assert core.wants_priority("trigger-2", api_call_count=1, now=1026.0) is True
    conn = core._db()
    try:
        remaining_after = {row[0] for row in conn.execute("SELECT session_id FROM turn_window").fetchall()}
    finally:
        conn.close()
    assert remaining_after == {"active-1", "active-2", "trigger-1", "trigger-2"}


def test_settings_cache_bypasses_invalid_utf8_and_preserves_fallback(tmp_path, monkeypatch):
    import hermes_cli.config as hcfg

    home = tmp_path / "profile-bad-utf8"
    cfg_path = _write_config(home, base_url=BASE, default_fast="on", mode="read_only")
    monkeypatch.setenv("HERMES_HOME", str(home))

    calls = 0
    orig_loader = _install_file_config_loader(hcfg, monkeypatch)

    def counting_loader():
        nonlocal calls
        calls += 1
        return orig_loader()

    monkeypatch.setattr(hcfg, "load_config_readonly", counting_loader)
    mod = _load_package()
    try:
        core = mod.lbcore

        # Warm both lbcore's cache and Hermes's last-known-good fallback
        assert core.settings()["default_fast"] == "on"
        assert core.settings()["default_fast"] == "on"
        assert calls == 1

        # Corrupt config.yaml with invalid UTF-8 bytes -> must not raise UnicodeDecodeError
        cfg_path.write_bytes(b"plugins:\n  bad: \xff\xfe\n")
        fallback_first = core.settings()
        assert calls == 2
        assert fallback_first["default_fast"] == "on"

        # Repeated reads while still invalid UTF-8 continue bypassing cache cleanly
        fallback_second = core.settings()
        assert calls == 3
        assert fallback_second["default_fast"] == "on"

        # Restoring valid UTF-8 resumes normal caching
        _write_config(home, base_url=BASE, default_fast="auto", mode="read_only")
        recovered = core.settings()
        assert calls == 4
        assert recovered["default_fast"] == "auto"
        assert core.settings()["default_fast"] == "auto"
        assert calls == 4
    finally:
        _unload_package()


def test_settings_cache_tracks_yaml_line_continued_and_escaped_env_refs(tmp_path, monkeypatch):
    import hermes_cli.config as hcfg

    home = tmp_path / "profile-yaml-escapes"
    home.mkdir()
    cfg_path = home / "config.yaml"
    monkeypatch.setenv("HERMES_HOME", str(home))

    calls = 0
    orig_loader = _install_file_config_loader(hcfg, monkeypatch)

    def counting_loader():
        nonlocal calls
        calls += 1
        return orig_loader()

    monkeypatch.setattr(hcfg, "load_config_readonly", counting_loader)
    mod = _load_package()
    try:
        core = mod.lbcore
        yaml_loads = 0
        orig_load_yaml = core._load_yaml_document

        def counting_yaml_load(text):
            nonlocal yaml_loads
            yaml_loads += 1
            return orig_load_yaml(text)

        monkeypatch.setattr(core, "_load_yaml_document", counting_yaml_load)

        # 1) Double-quoted line-continued ${VAR} and escaped opening brace $\x7bVAR}
        monkeypatch.setenv("TEST_LB_FAST_CONT", "on")
        monkeypatch.setenv("TEST_LB_MODE_ESC", "read_only")
        raw_yaml_cont = (
            "plugins:\n"
            "  entries:\n"
            "    codex-lb:\n"
            "      settings:\n"
            "        base_urls:\n"
            f"          - {BASE}\n"
            '        default_fast: "$\\\n'
            '          {TEST_LB_FAST_CONT}"\n'
            '        mode: "$\\x7bTEST_LB_MODE_ESC}"\n'
        )
        assert "${TEST_LB_FAST_CONT}" not in raw_yaml_cont
        assert "${TEST_LB_MODE_ESC}" not in raw_yaml_cont
        cfg_path.write_text(raw_yaml_cont, encoding="utf-8")

        assert core.settings()["default_fast"] == "on"
        assert core.settings()["mode"] == "read_only"
        assert calls == 1  # second call was a cache hit
        assert yaml_loads == 1  # zero YAML parsing on cache hits

        monkeypatch.setenv("TEST_LB_FAST_CONT", "off")
        assert core.settings()["default_fast"] == "off"
        assert calls == 2

        monkeypatch.setenv("TEST_LB_MODE_ESC", "read_write")
        assert core.settings()["mode"] == "read_write"
        assert calls == 3

        # 2) Escaped opening brace directly on default_fast flipping "on" -> "off"
        monkeypatch.setenv("TEST_LB_FAST_ESC", "on")
        raw_yaml_esc = (
            "plugins:\n"
            "  entries:\n"
            "    codex-lb:\n"
            "      settings:\n"
            "        base_urls:\n"
            f"          - {BASE}\n"
            '        default_fast: "$\\x7bTEST_LB_FAST_ESC}"\n'
            '        mode: "read_only"\n'
        )
        assert "${TEST_LB_FAST_ESC}" not in raw_yaml_esc
        cfg_path.write_text(raw_yaml_esc, encoding="utf-8")

        calls = 0
        yaml_loads = 0
        assert core.settings()["default_fast"] == "on"
        assert core.settings()["default_fast"] == "on"
        assert calls == 1
        assert yaml_loads == 1

        monkeypatch.setenv("TEST_LB_FAST_ESC", "off")
        assert core.settings()["default_fast"] == "off"
        assert calls == 2
    finally:
        _unload_package()


def test_db_schema_heals_restored_wal_db_reusing_cached_schema_version(tmp_path, monkeypatch):
    import plugins.plugin_storage as pstorage

    home = tmp_path / "home-same-schema-ver"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    ddl_runs = 0
    orig_plugin_db = pstorage.plugin_db

    def _bump():
        nonlocal ddl_runs
        ddl_runs += 1

    monkeypatch.setattr(
        pstorage, "plugin_db", lambda name, fn="data.db": _CountingConn(orig_plugin_db(name, fn), _bump)
    )

    mod = _load_package()
    try:
        core = mod.lbcore
        core.set_fast("s1", "on")
        assert ddl_runs == 1

        db_path = home / "plugin-data" / core.PLUGIN_ID / "state.db"
        orig_st = db_path.stat()
        orig_ino = orig_st.st_ino

        probe = sqlite3.connect(db_path)
        try:
            cached_ver = int(probe.execute("PRAGMA schema_version").fetchone()[0])
        finally:
            probe.close()
        assert cached_ver > 0
        assert (os.path.abspath(db_path), orig_st.st_dev, orig_ino, cached_ver) in core._INITIALIZED_DBS

        # 1) Recreate a non-empty WAL DB on the exact same inode whose schema_version matches
        # the cached value while fast_mode is absent.
        with open(db_path, "wb"):
            pass
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(db_path) + suffix)
            if sidecar.exists():
                sidecar.unlink()

        rebuilt = sqlite3.connect(db_path)
        try:
            rebuilt.execute("PRAGMA journal_mode=WAL")
            i = 0
            while int(rebuilt.execute("PRAGMA schema_version").fetchone()[0]) < cached_ver:
                rebuilt.execute(f"CREATE TABLE unrelated_{i} (id INTEGER)")
                i += 1
            rebuilt.commit()
            assert int(rebuilt.execute("PRAGMA schema_version").fetchone()[0]) == cached_ver
            tables = {
                row[0] for row in rebuilt.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
            }
            assert "fast_mode" not in tables
        finally:
            rebuilt.close()

        assert db_path.stat().st_ino == orig_ino
        assert db_path.stat().st_size > 0

        # Cached identity matches, yet sqlite_master check detects missing tables and heals immediately
        assert core.get_fast("s1") == "off"
        assert ddl_runs == 2

        # Subsequent operations hit the healed cache without re-running DDL
        core.set_fast("s2", "auto")
        assert core.get_fast("s2") == "auto"
        assert ddl_runs == 2

        # 2) Restored legacy DB with all 6 schema objects and matching schema_version,
        # but user_version == 0 and missing turn_id column -> heals and runs _migrate_db() cleanly.
        probe2 = sqlite3.connect(db_path)
        try:
            healed_ver = int(probe2.execute("PRAGMA schema_version").fetchone()[0])
        finally:
            probe2.close()
        assert (os.path.abspath(db_path), orig_st.st_dev, orig_ino, healed_ver) in core._INITIALIZED_DBS

        with open(db_path, "wb"):
            pass
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(db_path) + suffix)
            if sidecar.exists():
                sidecar.unlink()

        legacy = sqlite3.connect(db_path)
        try:
            legacy.execute("PRAGMA journal_mode=WAL")
            legacy.executescript(
                "CREATE TABLE fast_mode (session_id TEXT PRIMARY KEY, mode TEXT NOT NULL, updated_at REAL NOT NULL);"
                "CREATE TABLE tier_counts ("
                "session_id TEXT NOT NULL, requested TEXT NOT NULL, served TEXT NOT NULL, "
                "n INTEGER NOT NULL DEFAULT 0, last_at REAL NOT NULL, "
                "PRIMARY KEY (session_id, requested, served));"
                "CREATE INDEX idx_tier_counts_last_at ON tier_counts(last_at DESC);"
                "CREATE TABLE turn_window (session_id TEXT PRIMARY KEY, opened_at REAL NOT NULL);"
                "CREATE INDEX idx_turn_window_opened_at ON turn_window(opened_at);"
                "CREATE TABLE redeem_log ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, account_alias TEXT NOT NULL, "
                "ok INTEGER NOT NULL, detail TEXT NOT NULL);"
            )
            legacy.execute("INSERT INTO turn_window(session_id, opened_at) VALUES ('s-leg', 1000.0)")
            legacy.execute(
                "INSERT INTO tier_counts(session_id, requested, served, n, last_at) "
                "VALUES ('s-leg', 'priority', 'literal:unknown', 1, 10.0)"
            )
            j = 0
            while int(legacy.execute("PRAGMA schema_version").fetchone()[0]) < healed_ver:
                legacy.execute(f"CREATE TABLE pad_{j} (id INTEGER)")
                j += 1
            legacy.commit()
            assert int(legacy.execute("PRAGMA user_version").fetchone()[0]) == 0
        finally:
            legacy.close()

        assert db_path.stat().st_ino == orig_ino
        with closing(core._db()) as healed_conn:
            assert healed_conn.execute("PRAGMA user_version").fetchone()[0] == core._SCHEMA_VERSION
            turn_row = healed_conn.execute(
                "SELECT opened_at, turn_id FROM turn_window WHERE session_id = 's-leg'"
            ).fetchone()
            assert turn_row == (1000.0, "")
            assert healed_conn.execute(
                "SELECT served FROM tier_counts WHERE session_id = 's-leg'"
            ).fetchone() == ("literal:literal:unknown",)
        assert ddl_runs == 3
    finally:
        _unload_package()


def test_turn_window_pruning_preserves_turn_id_and_guards_missing_mid_turn_row(plugin):
    core = plugin.core
    core.set_fast("s-long", "auto")
    core.set_fast("s-anon", "auto")
    core.set_fast("s-other", "auto")
    core.set_fast("s-missing", "auto")

    # Missing row with turn_id never opens a window mid-turn (api_call_count != 1)
    assert core.wants_priority("s-missing", api_call_count=3, now=1000.0, turn_id="t-mid") is False
    assert core.wants_priority("s-missing", api_call_count=True, now=1000.0, turn_id="t-mid") is False

    # Turn A opens at t=1000 and expires at t=1061; anonymous session also opened at t=900
    assert core.wants_priority("s-anon", api_call_count=1, now=900.0) is True
    assert core.wants_priority("s-long", api_call_count=1, now=1000.0, turn_id="tA") is True
    assert core.wants_priority("s-long", api_call_count=2, now=1061.0, turn_id="tA") is False

    # Another session opens at t=1601 (> 600s after t=1000): expired anonymous row is pruned,
    # while s-long's turn_id="tA" row is preserved below _MAX_TURN_WINDOW_ROWS.
    assert core.wants_priority("s-other", api_call_count=1, now=1601.0, turn_id="tOther") is True
    with closing(core._db()) as conn:
        rows = dict(conn.execute("SELECT session_id, turn_id FROM turn_window").fetchall())
    assert "s-anon" not in rows
    assert rows["s-long"] == "tA"
    assert rows["s-other"] == "tOther"

    # At t=1602, neither a mid-turn call (3) nor a call-1 retry reopens tA's priority window
    assert core.wants_priority("s-long", api_call_count=3, now=1602.0, turn_id="tA") is False
    assert core.wants_priority("s-long", api_call_count=1, now=1602.0, turn_id="tA") is False

    # Even 25 hours later (t=91000), another session write does NOT time-evict s-long below cap
    assert core.wants_priority("s-other", api_call_count=1, now=91000.0, turn_id="tOther2") is True
    with closing(core._db()) as conn:
        rows_25h = dict(conn.execute("SELECT session_id, turn_id FROM turn_window").fetchall())
    assert rows_25h["s-long"] == "tA"
    assert rows_25h["s-other"] == "tOther2"

    # Both call 3 (t=91001) and call 1 retry (t=91002) for turn_id="tA" still return False
    assert core.wants_priority("s-long", api_call_count=3, now=91001.0, turn_id="tA") is False
    assert core.wants_priority("s-long", api_call_count=1, now=91002.0, turn_id="tA") is False

    # A new turn_id on s-long opens a fresh priority window as expected
    assert core.wants_priority("s-long", api_call_count=1, now=91003.0, turn_id="tB") is True


def test_turn_window_evicts_excess_expired_turn_id_rows_above_cap_in_bounded_batches(plugin, monkeypatch):
    core = plugin.core
    monkeypatch.setattr(core, "_MAX_TURN_WINDOW_ROWS", 5)

    batch = core._TURN_WINDOW_PRUNE_BATCH
    extra = 40
    total_old = batch + extra
    now = 200_000.0
    old_base = 1000.0
    recent_expired_ts = now - core.AUTO_WINDOW_SECONDS - 10.0

    with closing(core._db()) as conn, conn:
        conn.executemany(
            "INSERT INTO turn_window(session_id, opened_at, turn_id) VALUES (?, ?, ?)",
            [
                *[(f"old-turn-{i:04d}", old_base + i * 0.01, f"t-{i}") for i in range(total_old)],
                ("recent-expired", recent_expired_ts, "t-recent-expired"),
                ("active-1", now - 20.0, "t-active-1"),
                ("active-2", now - 10.0, "t-active-2"),
            ],
        )

    for sid in ("trig-a", "trig-b", "trig-c", "trig-d", "old-turn-0000"):
        core.set_fast(sid, "auto")

    # First write: excess > batch, so exactly `batch` oldest expired turn_id rows are evicted
    assert core.wants_priority("trig-a", api_call_count=1, now=now, turn_id="t-trig-a") is True
    with closing(core._db()) as conn:
        remaining = {row[0] for row in conn.execute("SELECT session_id FROM turn_window").fetchall()}
    assert len(remaining) == extra + 4  # 40 remaining old + recent-expired + 2 active + trig-a
    assert {"recent-expired", "active-1", "active-2", "trig-a"} <= remaining
    assert "old-turn-0000" not in remaining
    assert f"old-turn-{batch - 1:04d}" not in remaining
    assert f"old-turn-{batch:04d}" in remaining

    # Evicted row still guards mid-turn calls (api_call_count != 1)
    assert core.wants_priority("old-turn-0000", api_call_count=3, now=now + 0.5, turn_id="t-0") is False

    # Second write: excess is 40 (<= batch), draining old-turn-* down to exactly _MAX_TURN_WINDOW_ROWS (5)
    # while preserving active windows AND the most-recent expired turn_id row up to the cap.
    assert core.wants_priority("trig-b", api_call_count=1, now=now + 1.0, turn_id="t-trig-b") is True
    with closing(core._db()) as conn:
        remaining_after = {row[0] for row in conn.execute("SELECT session_id FROM turn_window").fetchall()}
    assert remaining_after == {"recent-expired", "active-1", "active-2", "trig-a", "trig-b"}

    # Third write: recent-expired is now excess (6 > 5) and expired, so it is evicted leaving 5 active rows
    assert core.wants_priority("trig-c", api_call_count=1, now=now + 2.0, turn_id="t-trig-c") is True
    with closing(core._db()) as conn:
        remaining_active_cap = {row[0] for row in conn.execute("SELECT session_id FROM turn_window").fetchall()}
    assert remaining_active_cap == {"active-1", "active-2", "trig-a", "trig-b", "trig-c"}

    # Fourth write: all 6 rows are active, so none are evicted even above _MAX_TURN_WINDOW_ROWS
    assert core.wants_priority("trig-d", api_call_count=1, now=now + 3.0, turn_id="t-trig-d") is True
    with closing(core._db()) as conn:
        remaining_all_active = {row[0] for row in conn.execute("SELECT session_id FROM turn_window").fetchall()}
    assert remaining_all_active == {"active-1", "active-2", "trig-a", "trig-b", "trig-c", "trig-d"}


def test_turn_window_prunes_anonymous_before_named_within_combined_batch_budget(plugin, monkeypatch):
    core = plugin.core
    monkeypatch.setattr(core, "_MAX_TURN_WINDOW_ROWS", 5)

    batch = core._TURN_WINDOW_PRUNE_BATCH
    now = 200_000.0
    anon_old_count = batch - 10
    named_old_count = 20

    with closing(core._db()) as conn, conn:
        conn.executemany(
            "INSERT INTO turn_window(session_id, opened_at, turn_id) VALUES (?, ?, ?)",
            [
                *[(f"anon-{i:04d}", 100.0 + i * 0.01, "") for i in range(anon_old_count)],
                *[(f"named-{i:04d}", 200.0 + i * 0.01, f"t-{i}") for i in range(named_old_count)],
            ],
        )

    core.set_fast("trig-mix", "auto")
    assert core.wants_priority("trig-mix", api_call_count=1, now=now, turn_id="t-mix") is True

    with closing(core._db()) as conn:
        remaining = {row[0] for row in conn.execute("SELECT session_id FROM turn_window").fetchall()}
    # Total deleted in one write is bounded by batch: all (batch - 10) anon rows + 10 oldest named rows
    assert all(f"anon-{i:04d}" not in remaining for i in range(anon_old_count))
    assert all(f"named-{i:04d}" not in remaining for i in range(10))
    assert all(f"named-{i:04d}" in remaining for i in range(10, named_old_count))
    assert "trig-mix" in remaining
    assert len(remaining) == (named_old_count - 10) + 1


def test_tier_summary_tied_timestamp_prefers_priority_over_none_for_session_and_global(plugin):
    core = plugin.core
    with closing(core._db()) as conn, conn:
        conn.executemany(
            "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
            [
                ("s1", "none", "default", 1, 100.0),
                ("s1", "priority", "priority", 1, 100.0),
            ],
        )

    expected = {"requested": "priority", "served": "priority", "at": 100.0}
    assert core.tier_summary("s1")["last"] == expected
    assert core.tier_summary()["last"] == expected

    with closing(core._db()) as conn, conn:
        conn.execute("DELETE FROM tier_counts")
        conn.executemany(
            "INSERT INTO tier_counts(session_id, requested, served, n, last_at) VALUES (?, ?, ?, ?, ?)",
            [
                ("s1", "none", "default", 1, 200.0),
                ("s2", "priority", "priority", 1, 200.0),
            ],
        )

    assert core.tier_summary()["last"] == {"requested": "priority", "served": "priority", "at": 200.0}
    assert core.tier_summary("s1")["last"] == {"requested": "none", "served": "default", "at": 200.0}
    assert core.tier_summary("s2")["last"] == {"requested": "priority", "served": "priority", "at": 200.0}


# ── poll coalescing, cache isolation & HTTP keep-alive ───────────────────────────


class _KeepAliveServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address, handler_cls):
        self.tcp_connections = 0
        self._conn_lock = threading.Lock()
        super().__init__(server_address, handler_cls)

    def get_request(self):
        sock, addr = super().get_request()
        with self._conn_lock:
            self.tcp_connections += 1
        return sock, addr


def _serve_keepalive(state):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, *a):
            pass

        def _send(self, code, payload, extra_headers=None):
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            auth = self.headers.get("Authorization")
            with state["lock"]:
                state["calls"].append(("GET", self.path, auth))
                drop = state.get("drop_next_get", False)
                if drop:
                    state["drop_next_get"] = False
                fail_once = state.get("fail_next_get_status")
                if fail_once is not None:
                    state["fail_next_get_status"] = None
                redirect = state.get("redirect_get", False)
                oversize = state.get("oversize_get", False)
                enter_ev = state.get("on_get_enter")
                release_ev = state.get("on_get_release")
                usage_count = state.get("usage_count_by_auth", {}).get(auth, 3)
            if drop:
                self.close_connection = True
                return
            if enter_ev is not None:
                enter_ev.set()
            if release_ev is not None:
                release_ev.wait(timeout=5.0)
            if redirect:
                return self._send(302, {"redirect": True}, {"Location": "/v1/other"})
            if fail_once is not None:
                return self._send(fail_once, {"error": "upstream error"})
            if oversize:
                return self._send(200, b'{"pad":"' + (b"x" * 256) + b'"}')
            if self.path == "/v1/usage":
                return self._send(
                    200,
                    {
                        "request_count": usage_count,
                        "total_tokens": 100,
                        "cached_input_tokens": 80,
                        "total_cost_usd": 1.5,
                        "limits": [{"limit_type": "credits", "limit_window": "5h", "remaining_value": 10}],
                        "upstream_limits": [{"limit_type": "credits", "limit_window": "5h", "remaining_value": 10}],
                        "account_pool_usage": {"primary": 72.0, "secondary": 40.5},
                    },
                )
            if self.path == "/v1/reset-credit":
                return self._send(200, list(state["credits"]))
            return self._send(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            with state["lock"]:
                state["calls"].append(("POST", self.path, body))
                drop = state.get("drop_next_post", False)
                if drop:
                    state["drop_next_post"] = False
            if drop:
                self.close_connection = True
                return
            return self._send(200, {"code": "ok", "windows_reset": 1, "redeemed_at": None})

    srv = _KeepAliveServer(("127.0.0.1", 0), H)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, thread


def _stop_server(srv, thread) -> None:
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=5)


def _make_keepalive_state():
    return {
        "lock": threading.Lock(),
        "calls": [],
        "credits": [
            {
                "account_id": "acc1",
                "email": "someone@example.com",
                "redeem_id": "r1",
                "expiredAt": "2026-10-20T00:00:00Z",
            }
        ],
    }


def _wait_for_inflight_waiters(core, expected: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with core._cache_lock:
            if any(flight.waiters >= expected for flight in core._in_flight.values()):
                return
        time.sleep(0.001)
    raise AssertionError(f"timed out waiting for {expected} in-flight waiters")


def test_usage_coalesces_concurrent_requests_and_returns_copies(plugin):
    state = _make_keepalive_state()
    entered = threading.Event()
    release = threading.Event()
    state["on_get_enter"] = entered
    state["on_get_release"] = release
    srv, thread = _serve_keepalive(state)
    try:
        plugin.cfg["base_urls"] = [f"http://127.0.0.1:{srv.server_address[1]}/v1"]
        results = []
        errors = []
        barrier = threading.Barrier(8)

        def worker():
            try:
                barrier.wait()
                results.append(plugin.core.usage())
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        assert entered.wait(timeout=5.0)
        _wait_for_inflight_waiters(plugin.core, 7)
        release.set()
        for t in threads:
            t.join(timeout=5.0)

        assert not errors
        assert len(results) == 8
        assert len(state["calls"]) == 1
        assert srv.tcp_connections == 1
        assert all(r["requests"] == 3 for r in results)

        # Mutating one caller's returned dict/list must not poison cached data.
        results[0]["pool_remaining_percent"]["primary"] = -1.0
        results[0]["limits"].append({"limit_type": "mutated"})
        fresh = plugin.core.usage()
        assert fresh["pool_remaining_percent"]["primary"] == 72.0
        assert len(fresh["limits"]) == 1
        assert len(state["calls"]) == 1
    finally:
        plugin.core.clear_caches()
        _stop_server(srv, thread)


def test_read_cache_ttl_expiry_and_isolation_by_key_and_url(plugin, monkeypatch):
    state1 = _make_keepalive_state()
    state1["usage_count_by_auth"] = {"Bearer key-alpha": 10, "Bearer key-beta": 20}
    state2 = _make_keepalive_state()
    state2["usage_count_by_auth"] = {"Bearer key-beta": 99}
    srv1, thread1 = _serve_keepalive(state1)
    srv2, thread2 = _serve_keepalive(state2)
    try:
        url1 = f"http://127.0.0.1:{srv1.server_address[1]}/v1"
        url2 = f"http://127.0.0.1:{srv2.server_address[1]}/v1"
        current_key = {"v": "key-alpha"}
        clock = {"t": 100.0}
        monkeypatch.setattr(plugin.core, "api_key", lambda: current_key["v"])
        monkeypatch.setattr(plugin.core.time, "monotonic", lambda: clock["t"])

        plugin.cfg["base_urls"] = [url1]
        assert plugin.core.usage()["requests"] == 10
        assert plugin.core.usage()["requests"] == 10
        assert len(state1["calls"]) == 1

        # Switching API key isolates cache completely.
        current_key["v"] = "key-beta"
        assert plugin.core.usage()["requests"] == 20
        assert len(state1["calls"]) == 2

        # Switching base URL isolates cache completely.
        plugin.cfg["base_urls"] = [url2]
        assert plugin.core.usage()["requests"] == 99
        assert len(state2["calls"]) == 1

        # Returning to key-alpha on url1 still hits key-alpha's isolated entry.
        plugin.cfg["base_urls"] = [url1]
        current_key["v"] = "key-alpha"
        assert plugin.core.usage()["requests"] == 10
        assert len(state1["calls"]) == 2

        # Advancing past TTL triggers a fresh upstream fetch.
        clock["t"] += plugin.core._READ_CACHE_TTL + 1.0
        assert plugin.core.usage()["requests"] == 10
        assert len(state1["calls"]) == 3
    finally:
        plugin.core.clear_caches()
        _stop_server(srv1, thread1)
        _stop_server(srv2, thread2)


def test_redeem_bypasses_cache_for_precheck_and_invalidates_reads(plugin):
    state = _make_keepalive_state()
    srv, thread = _serve_keepalive(state)
    try:
        plugin.cfg["base_urls"] = [f"http://127.0.0.1:{srv.server_address[1]}/v1"]
        plugin.cfg["mode"] = "read_write"

        # Warm both usage and reset_credits caches.
        assert plugin.core.usage()["requests"] == 3
        assert len(plugin.core.reset_credits()) == 1
        assert len(state["calls"]) == 2

        # Credit disappears upstream while still cached locally: redeem MUST bypass cache and see 404.
        state["credits"] = []
        with pytest.raises(plugin.core.CodexLbError) as err:
            plugin.core.redeem("acc1", "r1")
        assert err.value.status == 404
        assert [c[:2] for c in state["calls"]] == [
            ("GET", "/v1/usage"),
            ("GET", "/v1/reset-credit"),
            ("GET", "/v1/reset-credit"),
        ]

        # Restore credit, warm caches again, then redeem: post-redeem reads MUST hit upstream.
        state["credits"] = [
            {
                "account_id": "acc1",
                "email": "someone@example.com",
                "redeem_id": "r1",
                "expiredAt": "2026-10-20T00:00:00Z",
            }
        ]
        plugin.core.usage()
        plugin.core.reset_credits()
        calls_before_redeem = len(state["calls"])
        out = plugin.core.redeem("acc1", "r1")
        assert out["account"] == "so…@example.com"
        # Pre-check GET + POST happened inside redeem.
        assert len(state["calls"]) == calls_before_redeem + 2

        # Subsequent reads must not return stale pre-redeem cached values.
        plugin.core.usage()
        plugin.core.reset_credits()
        assert len(state["calls"]) == calls_before_redeem + 4
    finally:
        plugin.core.clear_caches()
        _stop_server(srv, thread)


def test_upstream_errors_are_not_cached(plugin):
    state = _make_keepalive_state()
    entered = threading.Event()
    release = threading.Event()
    state["fail_next_get_status"] = 500
    state["on_get_enter"] = entered
    state["on_get_release"] = release
    srv, thread = _serve_keepalive(state)
    try:
        plugin.cfg["base_urls"] = [f"http://127.0.0.1:{srv.server_address[1]}/v1"]
        errs = []
        barrier = threading.Barrier(4)

        def worker():
            barrier.wait()
            try:
                plugin.core.usage()
            except plugin.core.CodexLbError as exc:
                errs.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        assert entered.wait(timeout=5.0)
        _wait_for_inflight_waiters(plugin.core, 3)
        release.set()
        for t in threads:
            t.join(timeout=5.0)

        assert len(errs) == 4
        assert all(e.status == 500 for e in errs)
        assert len(state["calls"]) == 1

        # Immediate retry must hit upstream and succeed.
        state["on_get_enter"] = None
        state["on_get_release"] = None
        assert plugin.core.usage()["requests"] == 3
        assert len(state["calls"]) == 2
    finally:
        plugin.core.clear_caches()
        _stop_server(srv, thread)


def test_coalesced_waiters_preserve_timeout_error_type(plugin, monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    def slow_timeout(*_args, **_kwargs):
        entered.set()
        release.wait(timeout=5.0)
        raise TimeoutError("timed out")

    monkeypatch.setattr(http.client.HTTPConnection, "request", slow_timeout)
    errs = []
    barrier = threading.Barrier(3)

    def worker():
        barrier.wait()
        try:
            plugin.core.usage()
        except plugin.core.CodexLbError as exc:
            errs.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    assert entered.wait(timeout=5.0)
    _wait_for_inflight_waiters(plugin.core, 2)
    release.set()
    for t in threads:
        t.join(timeout=5.0)

    assert len(errs) == 3
    assert all(isinstance(exc, plugin.core.CodexLbTimeout) and exc.status == 504 for exc in errs)


def test_inflight_read_invalidated_by_redeem_does_not_poison_cache(plugin):
    state = _make_keepalive_state()
    entered = threading.Event()
    release = threading.Event()
    state["usage_count_by_auth"] = {"Bearer test-key": 10}
    state["on_get_enter"] = entered
    state["on_get_release"] = release
    srv, thread = _serve_keepalive(state)
    try:
        plugin.cfg["base_urls"] = [f"http://127.0.0.1:{srv.server_address[1]}/v1"]
        plugin.cfg["mode"] = "read_write"

        stale_out = []

        def slow_usage():
            stale_out.append(plugin.core.usage())

        t = threading.Thread(target=slow_usage)
        t.start()
        assert entered.wait(timeout=5.0)

        # While slow_usage is in-flight, allow redeem to run and complete with updated state.
        state["on_get_enter"] = None
        state["on_get_release"] = None
        plugin.core.redeem("acc1", "r1")
        state["usage_count_by_auth"] = {"Bearer test-key": 11}

        # Now let the pre-redeem slow_usage return; its stale result must NOT be cached.
        release.set()
        t.join(timeout=5.0)
        assert stale_out and stale_out[0]["requests"] == 10

        # Next usage() call must fetch fresh post-redeem value (11), not stale 10.
        assert plugin.core.usage()["requests"] == 11
    finally:
        plugin.core.clear_caches()
        _stop_server(srv, thread)


def test_keepalive_reuses_connection_reconnects_get_and_never_retries_post(plugin):
    state = _make_keepalive_state()
    srv, thread = _serve_keepalive(state)
    try:
        plugin.cfg["base_urls"] = [f"http://127.0.0.1:{srv.server_address[1]}/v1"]

        # Sequential cold GETs reuse a single TCP keep-alive connection.
        assert plugin.core.usage(bypass_cache=True)["requests"] == 3
        assert len(plugin.core.reset_credits(bypass_cache=True)) == 1
        assert plugin.core.usage(bypass_cache=True)["requests"] == 3
        assert srv.tcp_connections == 1
        assert len(state["calls"]) == 3

        # Dropped keep-alive socket on GET reconnects cleanly once and succeeds.
        state["drop_next_get"] = True
        assert plugin.core.usage(bypass_cache=True)["requests"] == 3
        assert srv.tcp_connections == 2
        assert len(state["calls"]) == 5  # dropped attempt + clean retry

        # Dropped keep-alive socket on POST MUST NOT auto-retry.
        calls_before_post = len(state["calls"])
        conns_before_post = srv.tcp_connections
        state["drop_next_post"] = True
        with pytest.raises(plugin.core.CodexLbError, match="unreachable"):
            plugin.core._request("POST", "/reset-credit", {"account_id": "acc1", "redeem_id": "r1"})
        assert len(state["calls"]) == calls_before_post + 1
        assert srv.tcp_connections == conns_before_post
    finally:
        plugin.core.clear_caches()
        _stop_server(srv, thread)


def test_http_rejects_redirects_and_oversized_bodies(plugin, monkeypatch):
    state = _make_keepalive_state()
    srv, thread = _serve_keepalive(state)
    try:
        plugin.cfg["base_urls"] = [f"http://127.0.0.1:{srv.server_address[1]}/v1"]

        state["redirect_get"] = True
        with pytest.raises(plugin.core.CodexLbError) as err:
            plugin.core.usage(bypass_cache=True)
        assert err.value.status == 302
        assert len(state["calls"]) == 1  # redirect was never followed

        state["redirect_get"] = False
        state["oversize_get"] = True
        monkeypatch.setattr(plugin.core, "_MAX_BODY", 64)
        with pytest.raises(plugin.core.CodexLbError, match="too large"):
            plugin.core.usage(bypass_cache=True)
    finally:
        plugin.core.clear_caches()
        _stop_server(srv, thread)


def test_truncated_content_length_raises_and_does_not_pool_connection(plugin):
    valid_payload = json.dumps(
        {
            "request_count": 7,
            "total_tokens": 100,
            "cached_input_tokens": 50,
            "total_cost_usd": 1.0,
            "limits": [],
            "upstream_limits": [],
            "account_pool_usage": {"primary": 80.0, "secondary": 60.0},
        }
    ).encode()
    partial_valid_json = b'{"request_count":1,"account_pool_usage":{}}'
    responses = [
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 50\r\nConnection: keep-alive\r\n\r\n",
        (
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100\r\n"
            b"Connection: keep-alive\r\n\r\n" + partial_valid_json
        ),
        (
            f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(valid_payload)}\r\n"
            "Connection: keep-alive\r\n\r\n"
        ).encode()
        + valid_payload,
    ]
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)
    port = listener.getsockname()[1]

    def serve():
        for raw_resp in responses:
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(5.0)
                buf = b""
                while b"\r\n\r\n" not in buf:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                conn.sendall(raw_resp)

    server_thread = threading.Thread(target=serve, daemon=True)
    server_thread.start()
    try:
        plugin.cfg["base_urls"] = [f"http://127.0.0.1:{port}/v1"]

        # 0-byte body with Content-Length > 0 must raise IncompleteRead and never pool.
        with pytest.raises(plugin.core.CodexLbError, match="IncompleteRead"):
            plugin.core.usage(bypass_cache=True)
        assert not plugin.core._http_pool

        # Partial valid JSON shorter than declared Content-Length must raise IncompleteRead and never pool.
        with pytest.raises(plugin.core.CodexLbError, match="IncompleteRead"):
            plugin.core.usage(bypass_cache=True)
        assert not plugin.core._http_pool

        # Subsequent full response on a clean socket succeeds cleanly.
        assert plugin.core.usage(bypass_cache=True)["requests"] == 7
    finally:
        plugin.core.clear_caches()
        server_thread.join(timeout=5.0)
        listener.close()


def test_deepcopy_failure_in_leader_wakes_waiters_without_poisoning(plugin, monkeypatch):
    state = _make_keepalive_state()
    entered = threading.Event()
    release = threading.Event()
    state["on_get_enter"] = entered
    state["on_get_release"] = release
    srv, thread = _serve_keepalive(state)
    real_deepcopy = copy.deepcopy
    fail_once = {"armed": True}

    def flaky_deepcopy(obj, memo=None):
        if fail_once["armed"]:
            fail_once["armed"] = False
            raise RecursionError("simulated copy depth exceeded")
        return real_deepcopy(obj, memo)

    try:
        plugin.cfg["base_urls"] = [f"http://127.0.0.1:{srv.server_address[1]}/v1"]
        monkeypatch.setattr(plugin.core.copy, "deepcopy", flaky_deepcopy)
        errs = []
        barrier = threading.Barrier(4)

        def worker():
            barrier.wait()
            try:
                plugin.core.usage()
            except BaseException as exc:
                errs.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        assert entered.wait(timeout=5.0)
        _wait_for_inflight_waiters(plugin.core, 3)
        release.set()
        for t in threads:
            t.join(timeout=5.0)

        assert all(not t.is_alive() for t in threads)
        assert len(errs) == 4
        assert all(isinstance(exc, RecursionError) for exc in errs)
        assert not plugin.core._in_flight
        assert not plugin.core._read_cache

        # Next call fetches cleanly without stale in-flight or cache state.
        state["on_get_enter"] = None
        state["on_get_release"] = None
        assert plugin.core.usage()["requests"] == 3
        assert len(state["calls"]) == 2
    finally:
        plugin.core.clear_caches()
        _stop_server(srv, thread)


def test_http_proxy_routes_requests_and_respects_no_proxy(plugin, monkeypatch):
    direct_state = _make_keepalive_state()
    direct_state["usage_count_by_auth"] = {"Bearer test-key": 19}
    direct_srv, direct_thread = _serve_keepalive(direct_state)

    proxy_calls = []

    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            proxy_calls.append(
                (
                    self.path,
                    self.headers.get("Host"),
                    self.headers.get("Authorization"),
                    self.headers.get("Proxy-Authorization"),
                )
            )
            body = json.dumps(
                {
                    "request_count": 42,
                    "total_tokens": 200,
                    "cached_input_tokens": 100,
                    "total_cost_usd": 2.5,
                    "limits": [],
                    "upstream_limits": [],
                    "account_pool_usage": {"primary": 88.0, "secondary": 77.0},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)

    proxy_srv = _KeepAliveServer(("127.0.0.1", 0), ProxyHandler)
    proxy_thread = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
    proxy_thread.start()
    try:
        target_port = direct_srv.server_address[1]
        proxy_port = proxy_srv.server_address[1]
        plugin.cfg["base_urls"] = [f"http://127.0.0.1:{target_port}/v1"]

        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.setenv("http_proxy", f"http://proxyuser:proxypass@127.0.0.1:{proxy_port}")

        proxied = plugin.core.usage(bypass_cache=True)
        assert proxied["requests"] == 42
        assert len(direct_state["calls"]) == 0
        expected_auth = "Basic " + base64.b64encode(b"proxyuser:proxypass").decode("ascii")
        assert proxy_calls == [
            (f"http://127.0.0.1:{target_port}/v1/usage", f"127.0.0.1:{target_port}", "Bearer test-key", expected_auth)
        ]
        proxied_keys = list(plugin.core._http_pool.keys())
        assert len(proxied_keys) == 1
        assert proxied_keys[0][:3] == ("http", "127.0.0.1", target_port)
        assert proxied_keys[0][3] != ""
        assert "proxypass" not in proxied_keys[0][3]

        # Enabling no_proxy for 127.0.0.1 bypasses the proxy and uses a separate direct pool key.
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        direct = plugin.core.usage(bypass_cache=True)
        assert direct["requests"] == 19
        assert len(proxy_calls) == 1
        assert len(direct_state["calls"]) == 1
        assert ("http", "127.0.0.1", target_port, "") in plugin.core._http_pool
        assert len(plugin.core._http_pool) == 2
    finally:
        plugin.core.clear_caches()
        _stop_server(proxy_srv, proxy_thread)
        _stop_server(direct_srv, direct_thread)


def test_https_proxy_configures_connect_tunnel_and_respects_no_proxy(plugin, monkeypatch):
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.setenv("https_proxy", "http://proxyuser:proxypass@127.0.0.1:3128")

    proxy = plugin.core._resolve_proxy("https", "lb.example", 443)
    assert proxy is not None
    conn = plugin.core._new_connection("https", "lb.example", 443, proxy=proxy)
    try:
        assert conn.host == "127.0.0.1"
        assert conn.port == 3128
        assert conn._tunnel_host == "lb.example"
        assert conn._tunnel_port == 443
        expected_auth = "Basic " + base64.b64encode(b"proxyuser:proxypass").decode("ascii")
        assert conn._tunnel_headers.get("Proxy-Authorization") == expected_auth
    finally:
        conn.close()

    monkeypatch.setenv("no_proxy", "lb.example")
    assert plugin.core._resolve_proxy("https", "lb.example", 443) is None


def test_http_upstream_via_https_proxy_uses_https_connection_and_distinct_pool_key(plugin, monkeypatch):
    proxy_calls = []

    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            proxy_calls.append(
                (
                    self.path,
                    self.headers.get("Host"),
                    self.headers.get("Authorization"),
                    self.headers.get("Proxy-Authorization"),
                )
            )
            body = json.dumps(
                {
                    "request_count": 77,
                    "total_tokens": 300,
                    "cached_input_tokens": 120,
                    "total_cost_usd": 3.0,
                    "limits": [],
                    "upstream_limits": [],
                    "account_pool_usage": {"primary": 91.0, "secondary": 84.0},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)

    created_https = []
    created_conns = []
    orig_https_cls = plugin.core._HTTPSConnection

    class RecordingHTTPSConnection(orig_https_cls):
        def __init__(self, host, port=None, **kwargs):
            created_https.append((host, port, kwargs.get("timeout"), kwargs.get("context")))
            super().__init__(host, port, **kwargs)
            created_conns.append(self)

        def connect(self):
            # Speak plain TCP to the loopback test server while verifying real HTTPSConnection
            # instantiation, SSLContext configuration, absolute-form request framing, and pooling.
            http.client.HTTPConnection.connect(self)

    proxy_srv = _KeepAliveServer(("127.0.0.1", 0), ProxyHandler)
    proxy_thread = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
    proxy_thread.start()
    try:
        proxy_port = proxy_srv.server_address[1]
        plugin.cfg["base_urls"] = ["http://198.51.100.10:2455/v1"]

        monkeypatch.setattr(plugin.core, "_HTTPSConnection", RecordingHTTPSConnection)
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.setenv("http_proxy", f"https://proxyuser:proxypass@127.0.0.1:{proxy_port}")

        proxied = plugin.core.usage(bypass_cache=True)
        assert proxied["requests"] == 77
        assert len(created_https) == 1
        host, port, timeout, ctx = created_https[0]
        assert host == "127.0.0.1"
        assert port == proxy_port
        assert timeout == plugin.core._HTTP_TIMEOUT
        assert isinstance(ctx, ssl.SSLContext)
        assert ctx.check_hostname is True
        assert ctx.verify_mode == ssl.CERT_REQUIRED
        assert created_conns[0]._tunnel_host is None

        expected_auth = "Basic " + base64.b64encode(b"proxyuser:proxypass").decode("ascii")
        assert proxy_calls == [
            (
                "http://198.51.100.10:2455/v1/usage",
                "198.51.100.10:2455",
                "Bearer test-key",
                expected_auth,
            )
        ]

        https_pool_keys = list(plugin.core._http_pool.keys())
        assert len(https_pool_keys) == 1
        assert https_pool_keys[0][:3] == ("http", "198.51.100.10", 2455)
        assert https_pool_keys[0][3].startswith("https://")
        assert "proxypass" not in https_pool_keys[0][3]

        # Switching to http:// on the same proxy host/port uses a separate pool key and HTTPConnection.
        monkeypatch.setenv("http_proxy", f"http://proxyuser:proxypass@127.0.0.1:{proxy_port}")
        via_http_proxy = plugin.core.usage(bypass_cache=True)
        assert via_http_proxy["requests"] == 77
        assert len(created_https) == 1
        assert len(plugin.core._http_pool) == 2
        schemes = {k[3].split("://", 1)[0] for k in plugin.core._http_pool}
        assert schemes == {"http", "https"}

        # Default proxy ports match scheme when omitted.
        monkeypatch.setenv("http_proxy", "https://proxy.example")
        resolved_https = plugin.core._resolve_proxy("http", "lb.example", 80)
        assert resolved_https is not None
        assert resolved_https.scheme == "https"
        assert resolved_https.port == 443
        assert resolved_https.url == "https://proxy.example:443"

        monkeypatch.setenv("http_proxy", "http://proxy.example")
        resolved_http = plugin.core._resolve_proxy("http", "lb.example", 80)
        assert resolved_http is not None
        assert resolved_http.scheme == "http"
        assert resolved_http.port == 80
        assert resolved_http.url == "http://proxy.example:80"

        # HTTPS proxy for HTTPS upstream fails closed rather than downgrading CONNECT to plaintext.
        monkeypatch.setenv("https_proxy", "https://proxy.example:8443")
        with pytest.raises(plugin.core.CodexLbError):
            plugin.core._resolve_proxy("https", "lb.example", 443)
    finally:
        plugin.core.clear_caches()
        _stop_server(proxy_srv, proxy_thread)


def test_malformed_proxy_url_raises_codex_lb_error(plugin, monkeypatch):
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    plugin.cfg["base_urls"] = ["http://lb.test:2455/v1"]

    for bad_proxy in (
        "http://[::1",
        "https://[::1",
        "http://proxy.example:notaport",
        "http://proxy.example:99999",
    ):
        monkeypatch.setenv("http_proxy", bad_proxy)
        with pytest.raises(plugin.core.CodexLbError, match="codex-lb unreachable: ValueError"):
            plugin.core.usage(bypass_cache=True)

    # Strict base_urls filters malformed URLs, and _parse_target defends directly too.
    monkeypatch.delenv("http_proxy", raising=False)
    plugin.cfg["base_urls"] = ["http://[::1/v1"]
    assert plugin.core.base_urls() == []
    with pytest.raises(plugin.core.CodexLbError, match="codex-lb unreachable: ValueError"):
        plugin.core._request("GET", "/usage", base_url="http://[::1/v1", key="test-key")


def test_invalid_hostname_and_acquire_connection_error_raise_codex_lb_error(plugin, monkeypatch):
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    plugin.cfg["base_urls"] = ["http://lb.test:2455/v1"]

    for bad_proxy in (
        "http://bad host:8080",
        "http://bad\nhost:8080",
        "http://proxy\x7f.example:8080",
    ):
        monkeypatch.setenv("http_proxy", bad_proxy)
        with pytest.raises(plugin.core.CodexLbError, match="codex-lb unreachable: InvalidURL"):
            plugin.core.usage(bypass_cache=True)

    # Target URL with whitespace hostname is rejected by base_urls and by _acquire_connection() directly.
    monkeypatch.delenv("http_proxy", raising=False)
    plugin.cfg["base_urls"] = ["http://bad host:2455/v1"]
    assert plugin.core.base_urls() == []
    with pytest.raises(plugin.core.CodexLbError, match="codex-lb unreachable: InvalidURL"):
        plugin.core._request("GET", "/usage", base_url="http://bad host:2455/v1", key="test-key")

    # Defense-in-depth: InvalidURL raised directly by _acquire_connection() is translated cleanly.
    plugin.cfg["base_urls"] = ["http://lb.test:2455/v1"]

    def fail_acquire(pool_key, proxy=None):
        raise http.client.InvalidURL("invalid host")

    monkeypatch.setattr(plugin.core, "_acquire_connection", fail_acquire)
    with pytest.raises(plugin.core.CodexLbError, match="codex-lb unreachable: InvalidURL"):
        plugin.core.usage(bypass_cache=True)


def test_resolve_proxy_rejects_raw_control_chars_and_ignores_space_only(plugin, monkeypatch):
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("HTTP_PROXY", raising=False)

    # Space-only proxy values are treated as unconfigured.
    monkeypatch.setenv("http_proxy", "   ")
    assert plugin.core._resolve_proxy("http", "lb.test", 80) is None

    # Leading, embedded, trailing, or standalone control characters fail closed.
    for bad_proxy in (
        "http://127.0.0.1:8080\n",
        "\thttp://127.0.0.1:8080",
        "\n",
        "  \t  ",
    ):
        monkeypatch.setenv("http_proxy", bad_proxy)
        with pytest.raises(plugin.core.CodexLbError, match="codex-lb unreachable: InvalidURL"):
            plugin.core._resolve_proxy("http", "lb.test", 80)

    # proxy_bypass still takes precedence over control-character rejection.
    monkeypatch.setenv("no_proxy", "lb.test")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:8080\n")
    assert plugin.core._resolve_proxy("http", "lb.test", 80) is None


def test_failed_redeem_precheck_still_invalidates_read_cache(plugin, monkeypatch):
    state = _make_keepalive_state()
    state["usage_count_by_auth"] = {"Bearer test-key": 10}
    state["credits"] = []
    srv, thread = _serve_keepalive(state)
    try:
        plugin.cfg["base_urls"] = [f"http://127.0.0.1:{srv.server_address[1]}/v1"]
        plugin.cfg["mode"] = "read_write"

        real_reset_credits = plugin.core.reset_credits

        def repopulate_during_precheck(bypass_cache=False, *, cfg=None):
            # Simulate a concurrent reader refilling the cache while redeem() runs its pre-check.
            plugin.core.usage(cfg=cfg)
            assert plugin.core._read_cache
            return real_reset_credits(bypass_cache=bypass_cache, cfg=cfg)

        monkeypatch.setattr(plugin.core, "reset_credits", repopulate_during_precheck)

        # Case 1: missing credit (404) during pre-check must still clear cache in finally.
        with pytest.raises(plugin.core.CodexLbError) as err:
            plugin.core.redeem("acc1", "r1")
        assert err.value.status == 404
        assert not plugin.core._read_cache
        state["usage_count_by_auth"] = {"Bearer test-key": 11}
        assert plugin.core.usage()["requests"] == 11

        # Case 2: upstream 500 error during pre-check must also clear cache in finally.
        def failing_precheck(bypass_cache=False, *, cfg=None):
            plugin.core.usage(cfg=cfg)
            assert plugin.core._read_cache
            raise plugin.core.CodexLbError("codex-lb answered HTTP 500 for /reset-credit", 500)

        monkeypatch.setattr(plugin.core, "reset_credits", failing_precheck)
        with pytest.raises(plugin.core.CodexLbError) as err:
            plugin.core.redeem("acc1", "r1")
        assert err.value.status == 500
        assert not plugin.core._read_cache
        state["usage_count_by_auth"] = {"Bearer test-key": 12}
        assert plugin.core.usage()["requests"] == 12
    finally:
        plugin.core.clear_caches()
        _stop_server(srv, thread)


def test_desktop_plugin_404_after_configured_disables_usage_and_credits_polling():
    node = shutil.which("node")
    assert node is not None, "node is required to verify desktop/plugin.js"
    plugin_js = ROOT / "desktop" / "plugin.js"
    script = r"""
import assert from 'node:assert/strict'
import fs from 'node:fs'
import vm from 'node:vm'

const source = fs.readFileSync(process.argv[1], 'utf8')
const calls = []
let currentStatus = null

function collectTree(node) {
  if (!node || typeof node !== 'object') return
  if (typeof node.type === 'function') {
    collectTree(node.type(node.props || {}))
    return
  }
  const children = node.props?.children
  if (Array.isArray(children)) {
    for (const child of children) collectTree(child)
  } else if (children) {
    collectTree(children)
  }
}

const sdkExports = {
  Badge: () => null,
  Button: () => null,
  ConfirmDialog: () => null,
  EmptyState: () => null,
  host: { navigate: () => {}, notify: () => {} },
  relativeTime: () => 'soon',
  ROUTES_AREA: 'routes',
  SIDEBAR_NAV_AREA: 'sidebar',
  STATUSBAR_AREAS: { right: 'right' },
  StatusDot: () => null,
  Tip: ({ children }) => children || null,
  useMutation: () => ({ mutateAsync: async () => ({}) }),
  useQueryClient: () => ({ invalidateQueries: () => {} }),
  useQuery(opts) {
    calls.push(opts)
    const key = opts.queryKey?.[1]
    if (key === 'status') return currentStatus
    if (key === 'usage') {
      return {
        data: { pool_remaining_percent: { primary: 50, secondary: 40 } },
        isError: false,
        refetch: () => {}
      }
    }
    if (key === 'credits') return { data: { credits: [] }, isError: false, isLoading: false }
    return { data: null, isError: false }
  }
}

const reactExports = {
  useEffect: () => {},
  useRef: init => ({ current: init }),
  useState: init => [init, () => {}]
}

const jsxExports = {
  jsx: (type, props) => ({ type, props }),
  jsxs: (type, props) => ({ type, props })
}

const mod = new vm.SourceTextModule(source, { identifier: 'desktop/plugin.js' })
await mod.link(async specifier => {
  const table = {
    '@hermes/plugin-sdk': sdkExports,
    'react': reactExports,
    'react/jsx-runtime': jsxExports
  }[specifier]
  if (!table) throw new Error(`unexpected import: ${specifier}`)
  const synth = new vm.SyntheticModule(Object.keys(table), function () {
    for (const [k, v] of Object.entries(table)) this.setExport(k, v)
  })
  return synth
})
await mod.evaluate()

const registered = {}
mod.namespace.default.register({
  rest: async () => ({}),
  registerMany(items) {
    for (const item of items) registered[item.id] = item
  }
})

function renderChip() {
  const el = registered.chip.render()
  return typeof el?.type === 'function' ? el.type(el.props || {}) : el
}

// 1. Configured status without error enables usage and credits polling.
calls.length = 0
currentStatus = {
  data: { configured: true, mode: 'read_write', tiers: {} },
  error: null,
  isLoading: false,
  refetch: () => {}
}
collectTree(registered.page.render())
const chipOk = renderChip()
assert.notEqual(chipOk, null)
const okUsage = calls.filter(c => c.queryKey?.[1] === 'usage')
const okCredits = calls.filter(c => c.queryKey?.[1] === 'credits')
assert.equal(okUsage.length, 2)
assert.ok(okUsage.every(c => c.enabled === true))
assert.equal(okCredits.length, 1)
assert.equal(okCredits[0].enabled, true)

// 2. Cached {configured: true} + 404 error disables usage and credits polling and hides chip.
calls.length = 0
const err404 = Object.assign(new Error('404 Not Found'), { status: 404 })
currentStatus = {
  data: { configured: true, mode: 'read_write', tiers: {} },
  error: err404,
  isLoading: false,
  refetch: () => {}
}
collectTree(registered.page.render())
const chip404 = renderChip()
assert.equal(chip404, null)
const disabledUsage = calls.filter(c => c.queryKey?.[1] === 'usage')
const disabledCredits = calls.filter(c => c.queryKey?.[1] === 'credits')
const statusOpts = calls.find(c => c.queryKey?.[1] === 'status')
assert.equal(disabledUsage.length, 2)
assert.ok(disabledUsage.every(c => c.enabled === false))
assert.equal(disabledCredits.length, 1)
assert.equal(disabledCredits[0].enabled, false)
assert.equal(statusOpts.refetchInterval({ state: { data: { configured: true }, error: err404 } }), false)
assert.equal(disabledUsage[0].refetchInterval({ state: { error: err404 } }), false)
assert.equal(disabledCredits[0].refetchInterval({ state: { error: err404 } }), false)

// 3. Cached {configured: true} + non-404 error (502) keeps usage and credits polling enabled.
calls.length = 0
const err502 = Object.assign(new Error('502 Bad Gateway'), { status: 502 })
currentStatus = {
  data: { configured: true, mode: 'read_only', tiers: {} },
  error: err502,
  isLoading: false,
  refetch: () => {}
}
collectTree(registered.page.render())
const chip502 = renderChip()
assert.notEqual(chip502, null)
const retryUsage = calls.filter(c => c.queryKey?.[1] === 'usage')
const retryCredits = calls.filter(c => c.queryKey?.[1] === 'credits')
assert.equal(retryUsage.length, 2)
assert.ok(retryUsage.every(c => c.enabled === true))
assert.equal(retryCredits.length, 1)
assert.equal(retryCredits[0].enabled, true)
"""
    proc = subprocess.run(  # noqa: S603 - fixed local node binary verifying desktop/plugin.js
        [node, "--experimental-vm-modules", "--input-type=module", "-e", script, str(plugin_js)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node verification failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
