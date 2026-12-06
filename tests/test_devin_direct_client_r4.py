"""Hardening, replay, GC, and performance regression tests for ``hermes_plugin/devin-direct/client.py``.

Covers Lane 2 + Lane 3 (Astra r4) findings:
1. Closed clients reject new sync/async/stream requests without registering or spawning ACP,
   and concurrent close/cancel during session startup closes the session and raises 499.
2. Parked continuation requires exact match against ``advertised_call_ids`` (rejecting foreign,
   missing, or duplicate ``tool_call_id`` values while tolerating late unadvertised calls).
3. ``max_sessions`` never evicts parked tool-waiting sessions; overflow requests run as bounded
   ephemeral sessions and close cleanly upon completion.
4. Fresh-session history replay (``build_fresh_prompt_blocks``) preserves ACP ``image`` blocks
   across earlier ``user`` messages AND ``role: "tool"`` results in order.
5. Empty ``args=[]`` / ``acp_args=[]`` falls back to ``_resolve_args()`` (``["acp"]`` or env).
6. ``weakref.finalize`` terminates live subprocesses when an unclosed client is garbage-collected.
7. ``build_tool_manifest()`` runs once per request and ``json.dumps(tools)`` is skipped when
   ``HERMES_DEVIN_DIRECT_STATS`` is unset.
8. Stats path rejection logs at ``WARNING`` level without leaking untrusted path or body text.
"""

from __future__ import annotations

import asyncio
import gc
import importlib.util
import json
import logging
import os
import sys
import threading
import time
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DIRECT_PLUGIN_DIR = REPO_ROOT / "hermes_plugin" / "devin-direct"
FAKE_DEVIN_DIRECT = Path(__file__).resolve().parent / "fake_devin_direct.py"


def _load_direct_plugin(module_name: str = "devin_direct_r4_under_test"):
    spec = importlib.util.spec_from_file_location(
        module_name,
        DIRECT_PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(DIRECT_PLUGIN_DIR)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def direct_module(monkeypatch):
    from tests.conftest import StrictProviderProfile

    registered = []
    providers = types.ModuleType("providers")
    providers.register_provider = registered.append
    providers_base = types.ModuleType("providers.base")

    class DirectStandInProfile(StrictProviderProfile):
        def __init__(self, **settings):
            classify = settings.pop("classify_api_error", None)
            super().__init__(**settings)
            self.classify_api_error = classify

    providers_base.ProviderProfile = DirectStandInProfile
    agent = types.ModuleType("agent")
    acp_client = types.ModuleType("agent.acp_client")
    acp_client._build_subprocess_env = lambda: {k: v for k, v in os.environ.items() if k != "GH_TOKEN"}
    monkeypatch.setitem(sys.modules, "providers", providers)
    monkeypatch.setitem(sys.modules, "providers.base", providers_base)
    monkeypatch.setitem(sys.modules, "agent", agent)
    monkeypatch.setitem(sys.modules, "agent.acp_client", acp_client)
    for var in (
        "HERMES_DEVIN_DIRECT_COMMAND",
        "HERMES_DEVIN_ACP_COMMAND",
        "DEVIN_CLI_PATH",
        "HERMES_DEVIN_DIRECT_ARGS",
        "HERMES_DEVIN_DIRECT_STATS",
    ):
        monkeypatch.delenv(var, raising=False)
    for mod in [k for k in list(sys.modules) if k.startswith("devin_direct_r4_under_test")]:
        sys.modules.pop(mod, None)
    module = _load_direct_plugin()
    module.registered_profiles = registered
    yield module
    for mod in [k for k in list(sys.modules) if k.startswith("devin_direct_r4_under_test")]:
        sys.modules.pop(mod, None)


@pytest.fixture
def client_mod(direct_module):
    return sys.modules["devin_direct_r4_under_test.client"]


@pytest.fixture
def fake_direct_devin(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "fake-devin-direct.log"
    script = bin_dir / "devin"
    script.write_text(f'#!/usr/bin/env bash\nexec "{sys.executable}" "{FAKE_DEVIN_DIRECT}" "$@"\n')
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("FAKE_DEVIN_LOG", str(log))
    monkeypatch.setenv("FAKE_DEVIN_LOGGED_IN", "1")
    for var in ("HERMES_DEVIN_DIRECT_COMMAND", "HERMES_DEVIN_ACP_COMMAND", "DEVIN_CLI_PATH", "HERMES_DEVIN_DIRECT_ARGS"):
        monkeypatch.delenv(var, raising=False)
    return types.SimpleNamespace(path=script, log=log)


def _sample_tool(name: str = "terminal") -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "Execute a command in Hermes.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }


def _events(log_path: Path) -> list[dict]:
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- 1. Closed client rejection & cancellable startup (Astra Medium #2) ------------------


def test_closed_client_rejects_sync_stream_and_async_create_without_spawning(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    client.close()
    assert client.is_closed is True

    # Sync stream=True must reject immediately before registering or spawning.
    with pytest.raises(direct_module.DevinProcessError, match="closed") as exc_stream:
        client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "after close stream"}],
            stream=True,
            timeout=10,
        )
    assert exc_stream.value.status_code == 502
    assert len(client._requests) == 0
    assert client.active_sessions() == []

    # Sync non-streaming must reject immediately.
    with pytest.raises(direct_module.DevinProcessError, match="closed") as exc_sync:
        client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "after close sync"}],
            timeout=10,
        )
    assert exc_sync.value.status_code == 502
    assert len(client._requests) == 0

    # Async create (both stream=True and stream=False) must reject immediately.
    async def _run_async():
        with pytest.raises(direct_module.DevinProcessError, match="closed"):
            await client.chat.completions.create(
                model="swe-2-1-medium",
                messages=[{"role": "user", "content": "after close async stream"}],
                stream=True,
                timeout=10,
            )
        with pytest.raises(direct_module.DevinProcessError, match="closed"):
            await client.chat.completions.create(
                model="swe-2-1-medium",
                messages=[{"role": "user", "content": "after close async"}],
                timeout=10,
            )

    asyncio.run(_run_async())
    assert len(client._requests) == 0
    assert client.active_sessions() == []
    assert _events(fake_direct_devin.log) == []


@pytest.mark.parametrize("hermes_auxiliary", [False, True])
def test_close_during_session_startup_closes_session_and_raises_cancelled(
    direct_module, client_mod, monkeypatch, hermes_auxiliary
):
    spawn_entered = threading.Event()
    allow_return = threading.Event()
    captured: dict[str, object] = {}

    class _FakeSession:
        def __init__(self, *, cancel_event=None, ephemeral=False, **kwargs):
            self.ephemeral = ephemeral
            self.in_use = False
            self.last_used = time.monotonic()
            self.closed = False
            self.mcp_server = None
            self.native_tool_calls = []
            self.synced_history = []
            captured["cancel_event"] = cancel_event
            captured["session"] = self
            spawn_entered.set()
            allow_return.wait(timeout=5.0)

        def alive(self) -> bool:
            return not self.closed

        def send_cancel_best_effort(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(client_mod, "DevinSession", _FakeSession)
    client = direct_module.devin_direct.create_client(command="fake-devin")
    errors: list[BaseException] = []

    def _run():
        try:
            client.chat.completions.create(
                model="swe-2-1-medium",
                messages=[{"role": "user", "content": "hello"}],
                hermes_auxiliary=hermes_auxiliary,
                timeout=10,
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=_run)
    t.start()
    assert spawn_entered.wait(timeout=5.0)
    assert isinstance(captured["cancel_event"], threading.Event)

    # Close client mid-startup, then let _FakeSession.__init__ finish returning.
    client.close()
    assert captured["cancel_event"].is_set()
    allow_return.set()
    t.join(timeout=5.0)
    assert not t.is_alive()

    assert len(errors) == 1
    assert isinstance(errors[0], direct_module.DevinCancelledError)
    assert errors[0].status_code == 499
    assert captured["session"].closed is True
    assert len(client._sessions) == 0
    assert len(client._requests) == 0


# --- 2. Strict advertised batch matching for parked continuations (Astra High #1) --------


def test_parked_continuation_rejects_foreign_and_duplicate_tool_call_ids(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        tools = [_sample_tool("terminal")]
        msgs = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": 'CALL_TOOL:terminal:{"command":"date"}'},
        ]

        # 2a. Duplicate tool_call_id must NOT reuse the parked session.
        r1 = client.chat.completions.create(
            model="swe-2-1-medium", messages=msgs, tools=tools, hermes_session_id="sess-strict-dup", timeout=15
        )
        assert r1.choices[0].finish_reason == "tool_calls"
        tc1 = r1.choices[0].message.tool_calls[0]
        sess_dup = next(s for s in client.active_sessions() if s.hermes_session_id == "sess-strict-dup")
        pid_dup = sess_dup.pid
        assert sess_dup.is_parked is True

        r_dup = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[
                *msgs,
                {"role": "assistant", "content": r1.choices[0].message.content, "tool_calls": [tc1.model_dump()]},
                {"role": "tool", "tool_call_id": tc1.id, "content": "first"},
                {"role": "tool", "tool_call_id": tc1.id, "content": "duplicate"},
            ],
            tools=tools,
            hermes_session_id="sess-strict-dup",
            timeout=15,
        )
        # Replayed fresh instead of resuming parked turn (which would have returned "tool_output=first").
        assert r_dup.choices[0].message.content != "tool_output=first"
        assert all(s.pid != pid_dup for s in client.active_sessions())
        assert not _pid_alive(pid_dup)

        # 2b. Foreign extra tool_call_id alongside the real ID must NOT reuse the parked session.
        r2 = client.chat.completions.create(
            model="swe-2-1-medium", messages=msgs, tools=tools, hermes_session_id="sess-strict-foreign", timeout=15
        )
        assert r2.choices[0].finish_reason == "tool_calls"
        tc2 = r2.choices[0].message.tool_calls[0]
        sess_foreign = next(s for s in client.active_sessions() if s.hermes_session_id == "sess-strict-foreign")
        pid_foreign = sess_foreign.pid
        assert sess_foreign.is_parked is True

        r_foreign = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[
                *msgs,
                {"role": "assistant", "content": r2.choices[0].message.content, "tool_calls": [tc2.model_dump()]},
                {"role": "tool", "tool_call_id": tc2.id, "content": "real"},
                {"role": "tool", "tool_call_id": "call_foreign_extra", "content": "injected"},
            ],
            tools=tools,
            hermes_session_id="sess-strict-foreign",
            timeout=15,
        )
        assert r_foreign.choices[0].message.content != "tool_output=real"
        assert all(s.pid != pid_foreign for s in client.active_sessions())
        assert not _pid_alive(pid_foreign)
    finally:
        client.close()


def test_parked_continuation_matches_exact_advertised_batch_despite_late_unseen_call(
    direct_module, client_mod
):
    """Exact match against ``advertised_call_ids`` succeeds even if a late unseen call sits in ``_parked_calls``."""
    client = direct_module.devin_direct.create_client(command="unused-devin")
    try:
        tools = [_sample_tool("terminal")]
        manifest, _h2m, mcp_to_hermes, tools_sig = client_mod.build_tool_manifest(tools)
        u1 = {"role": "user", "content": "run terminal"}
        a1 = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_adv_1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}],
        }
        sys_prompt, base_canon, _ = client_mod.extract_system_and_history([u1, a1])

        fake_sess = types.SimpleNamespace(
            in_use=False,
            ephemeral=False,
            hermes_session_id="sess-adv",
            model="swe-2-1-medium",
            system_prompt=sys_prompt,
            tools_signature=tools_sig,
            synced_history=list(base_canon),
            is_parked=True,
            parked_call_ids={"call_adv_1", "call_late_unseen"},
            advertised_call_ids=frozenset({"call_adv_1"}),
            last_used=time.monotonic(),
            mcp_server=None,
            native_tool_calls=[],
            alive=lambda: True,
            close=lambda: None,
            send_cancel_best_effort=lambda: None,
        )
        client._sessions.append(fake_sess)

        # Case 1: Supplying exact advertised_call_ids ("call_adv_1") matches the parked session!
        msgs_exact = [u1, a1, {"role": "tool", "tool_call_id": "call_adv_1", "content": "ok"}]
        _, canon_exact, raw_exact = client_mod.extract_system_and_history(msgs_exact)
        req1 = client._register_request()
        try:
            sess, mode, d_canon, _d_raw = client._acquire_session(
                model="swe-2-1-medium",
                system_prompt=sys_prompt,
                canonical_history=canon_exact,
                raw_history=raw_exact,
                tools_manifest=manifest,
                mcp_to_hermes=mcp_to_hermes,
                tools_signature=tools_sig,
                hermes_session_id="sess-adv",
                ephemeral=False,
                timeout=15.0,
                request=req1,
            )
            assert sess is fake_sess
            assert mode == "parked"
            assert len(d_canon) == 1 and d_canon[0][1] == "call_adv_1"
        finally:
            req1.finalize(keep_session=True)

        # Case 2: Supplying duplicate call_adv_1 is rejected (falls through to fresh spawn, which we trap).
        spawned: list[bool] = []

        def _trap_spawn(**_kw):
            spawned.append(True)
            raise RuntimeError("fresh-spawn-triggered")

        client._spawn_session = _trap_spawn
        msgs_dup = [
            u1,
            a1,
            {"role": "tool", "tool_call_id": "call_adv_1", "content": "ok"},
            {"role": "tool", "tool_call_id": "call_adv_1", "content": "dup"},
        ]
        # Switch fake_sess to hermes_session_id=None so divergence doesn't remove it between checks.
        fake_sess.hermes_session_id = None
        for bad_msgs in (
            msgs_dup,
            # Supplying the unadvertised late call ID as well -> rejected!
            [
                u1,
                a1,
                {"role": "tool", "tool_call_id": "call_adv_1", "content": "ok"},
                {"role": "tool", "tool_call_id": "call_late_unseen", "content": "late"},
            ],
            # Supplying only a foreign ID -> rejected!
            [u1, a1, {"role": "tool", "tool_call_id": "call_foreign", "content": "nope"}],
        ):
            spawned.clear()
            _, bad_canon, bad_raw = client_mod.extract_system_and_history(bad_msgs)
            req_bad = client._register_request()
            try:
                with pytest.raises(RuntimeError, match="fresh-spawn-triggered"):
                    client._acquire_session(
                        model="swe-2-1-medium",
                        system_prompt=sys_prompt,
                        canonical_history=bad_canon,
                        raw_history=bad_raw,
                        tools_manifest=manifest,
                        mcp_to_hermes=mcp_to_hermes,
                        tools_signature=tools_sig,
                        hermes_session_id=None,
                        ephemeral=False,
                        timeout=15.0,
                        request=req_bad,
                    )
                assert spawned == [True]
            finally:
                req_bad.finalize(keep_session=False)

        # Case 3: Empty advertised_call_ids is rejected even when parked_call_ids is non-empty.
        fake_sess.advertised_call_ids = frozenset()
        spawned.clear()
        req_empty = client._register_request()
        try:
            with pytest.raises(RuntimeError, match="fresh-spawn-triggered"):
                client._acquire_session(
                    model="swe-2-1-medium",
                    system_prompt=sys_prompt,
                    canonical_history=canon_exact,
                    raw_history=raw_exact,
                    tools_manifest=manifest,
                    mcp_to_hermes=mcp_to_hermes,
                    tools_signature=tools_sig,
                    hermes_session_id=None,
                    ephemeral=False,
                    timeout=15.0,
                    request=req_empty,
                )
            assert spawned == [True]
        finally:
            req_empty.finalize(keep_session=False)
    finally:
        client.close()


# --- 3. Never evict parked sessions at max_sessions capacity (Astra #5) ------------------


def test_max_sessions_never_evicts_parked_sessions_and_runs_overflow_ephemerally(
    direct_module, fake_direct_devin
):
    client = direct_module.devin_direct.create_client(
        command=str(fake_direct_devin.path), idle_timeout=60.0, max_sessions=2
    )
    try:
        tools = [_sample_tool("terminal")]
        park_msgs_a = [{"role": "user", "content": 'CALL_TOOL:terminal:{"command":"echo A"}'}]
        park_msgs_b = [{"role": "user", "content": 'CALL_TOOL:terminal:{"command":"echo B"}'}]

        # Park two persistent conversations filling max_sessions=2.
        r_a1 = client.chat.completions.create(
            model="swe-2-1-medium", messages=park_msgs_a, tools=tools, hermes_session_id="park-A", timeout=15
        )
        r_b1 = client.chat.completions.create(
            model="swe-2-1-medium", messages=park_msgs_b, tools=tools, hermes_session_id="park-B", timeout=15
        )
        assert r_a1.choices[0].finish_reason == "tool_calls"
        assert r_b1.choices[0].finish_reason == "tool_calls"
        tc_a = r_a1.choices[0].message.tool_calls[0]
        tc_b = r_b1.choices[0].message.tool_calls[0]

        sess_a = next(s for s in client.active_sessions() if s.hermes_session_id == "park-A")
        sess_b = next(s for s in client.active_sessions() if s.hermes_session_id == "park-B")
        pid_a, pid_b = sess_a.pid, sess_b.pid
        assert len(client.active_sessions()) == 2

        # 3rd new conversation arrives while both slots are parked -> MUST NOT kill either parked session;
        # must run as a bounded ephemeral session and close cleanly on completion.
        r_c = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "third overflow conversation"}],
            hermes_session_id="overflow-C",
            timeout=15,
        )
        assert r_c.choices[0].finish_reason == "stop"
        pid_c = int(r_c.choices[0].message.content.split("pid=", 1)[1].split()[0])
        assert pid_c not in (pid_a, pid_b)
        assert not _pid_alive(pid_c)

        # Even an overflow conversation that emits tool_calls must close ephemerally without killing A or B.
        r_d = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": 'CALL_TOOL:terminal:{"command":"echo D"}'}],
            tools=tools,
            hermes_session_id="overflow-D",
            timeout=15,
        )
        assert r_d.choices[0].finish_reason == "tool_calls"

        # Exactly the 2 parked sessions remain alive and unharmed.
        active = client.active_sessions()
        assert {s.pid for s in active} == {pid_a, pid_b}
        assert sess_a.alive() and sess_a.is_parked
        assert sess_b.alive() and sess_b.is_parked

        # Both parked sessions STILL resume cleanly on their exact original processes!
        r_a2 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[
                *park_msgs_a,
                {"role": "assistant", "content": r_a1.choices[0].message.content, "tool_calls": [tc_a.model_dump()]},
                {"role": "tool", "tool_call_id": tc_a.id, "content": "RES_A"},
            ],
            tools=tools,
            hermes_session_id="park-A",
            timeout=15,
        )
        assert r_a2.choices[0].finish_reason == "stop"
        assert r_a2.choices[0].message.content == "tool_output=RES_A"
        assert sess_a.pid == pid_a and sess_a.turn_count == 1

        r_b2 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[
                *park_msgs_b,
                {"role": "assistant", "content": r_b1.choices[0].message.content, "tool_calls": [tc_b.model_dump()]},
                {"role": "tool", "tool_call_id": tc_b.id, "content": "RES_B"},
            ],
            tools=tools,
            hermes_session_id="park-B",
            timeout=15,
        )
        assert r_b2.choices[0].finish_reason == "stop"
        assert r_b2.choices[0].message.content == "tool_output=RES_B"
        assert sess_b.pid == pid_b and sess_b.turn_count == 1
    finally:
        client.close()


# --- 4. Fresh replay preserves images across user AND tool messages (Astra Medium #3) ----


def test_fresh_replay_preserves_images_in_earlier_user_and_tool_messages(client_mod):
    raw_history = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Here is the first mockup"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,USER_IMG_1=="}},
            ],
        },
        {
            "role": "assistant",
            "content": "Taking a screenshot now.",
            "tool_calls": [
                {"id": "call_snap_1", "type": "function", "function": {"name": "screenshot", "arguments": "{}"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_snap_1",
            "content": [
                {"type": "text", "text": "Captured viewport"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,TOOL_IMG_2=="}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare with this updated draft"},
                {"type": "image_url", "image_url": {"url": "data:image/webp;base64,USER_IMG_3=="}},
            ],
        },
    ]

    blocks = client_mod.build_fresh_prompt_blocks("SYS_PROMPT", raw_history, [], None)
    images = [(idx, b) for idx, b in enumerate(blocks) if b.get("type") == "image"]
    assert [b["data"] for _, b in images] == ["USER_IMG_1==", "TOOL_IMG_2==", "USER_IMG_3=="]
    assert [b["mimeType"] for _, b in images] == ["image/png", "image/jpeg", "image/webp"]

    # Each image must be immediately preceded by its enclosing User / Tool result text block.
    idx1, idx2, idx3 = (idx for idx, _ in images)
    assert "User:\nHere is the first mockup" in blocks[idx1 - 1]["text"]
    assert "Tool result (call_snap_1):\nCaptured viewport" in blocks[idx2 - 1]["text"]
    assert "User:\nCompare with this updated draft" in blocks[idx3 - 1]["text"]
    assert "</conversation_history>" in blocks[-1]["text"]
    assert "Continue the conversation" in blocks[-1]["text"]


def test_fresh_replay_ending_in_image_bearing_tool_result_preserves_images(
    direct_module, client_mod, fake_direct_devin
):
    raw_history = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,EARLY_USER_IMG=="}},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_end_img", "type": "function", "function": {"name": "camera", "arguments": "{}"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_end_img",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,FINAL_TOOL_IMG=="}},
            ],
        },
    ]

    blocks = client_mod.build_fresh_prompt_blocks("", raw_history, [], None)
    images = [(idx, b) for idx, b in enumerate(blocks) if b.get("type") == "image"]
    assert [b["data"] for _, b in images] == ["EARLY_USER_IMG==", "FINAL_TOOL_IMG=="]
    idx_u, idx_t = (idx for idx, _ in images)
    assert blocks[idx_u - 1]["text"].endswith("User:")
    assert "Tool result (call_end_img):" in blocks[idx_t - 1]["text"]
    assert "</conversation_history>" in blocks[-1]["text"]

    # End-to-end check via fake_devin_direct: fresh session receives both ACP image blocks.
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        resp = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=raw_history,
            hermes_session_id="sess-replay-tool-img",
            timeout=15,
        )
        assert "imgs=2" in resp.choices[0].message.content
        prompts = [e for e in _events(fake_direct_devin.log) if e.get("event") == "prompt"]
        assert len(prompts) == 1
        assert prompts[0]["image_count"] == 2
    finally:
        client.close()


def test_fresh_replay_text_only_and_single_turn_stay_compact(client_mod):
    # Text-only multi-turn collapses into a single text block.
    blocks = client_mod.build_fresh_prompt_blocks(
        "SYS",
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "next"},
        ],
        [],
        None,
    )
    assert len(blocks) == 1
    assert blocks[0]["type"] == "text"
    assert "<system_instructions>\nSYS\n</system_instructions>" in blocks[0]["text"]
    assert "<conversation_history>\nUser:\nhi\n\nAssistant:\nhello\n\nUser:\nnext\n</conversation_history>" in blocks[0]["text"]


# --- 5. Empty args=[] fallback (Astra Medium #4) -----------------------------------------


def test_empty_args_falls_back_to_default_or_env_args(client_mod, monkeypatch):
    monkeypatch.delenv("HERMES_DEVIN_DIRECT_ARGS", raising=False)
    c1 = client_mod.DevinDirectClient(args=[])
    c2 = client_mod.DevinDirectClient(args=())
    c3 = client_mod.DevinDirectClient(acp_args=[])
    try:
        assert c1._base_args == ["acp"]
        assert c2._base_args == ["acp"]
        assert c3._base_args == ["acp"]
    finally:
        c1.close()
        c2.close()
        c3.close()

    monkeypatch.setenv("HERMES_DEVIN_DIRECT_ARGS", "acp --cloud")
    c_env = client_mod.DevinDirectClient(args=[])
    c_acp_empty_args_set = client_mod.DevinDirectClient(acp_args=[], args=["acp", "--custom"])
    c_explicit = client_mod.DevinDirectClient(args=["acp", "--explicit"])
    try:
        assert c_env._base_args == ["acp", "--cloud"]
        assert c_acp_empty_args_set._base_args == ["acp", "--custom"]
        assert c_explicit._base_args == ["acp", "--explicit"]
    finally:
        c_env.close()
        c_acp_empty_args_set.close()
        c_explicit.close()


# --- 6. weakref.finalize terminates live sessions on GC (Lane 2 H4) ----------------------


def test_weakref_finalize_terminates_live_sessions_on_gc(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path), idle_timeout=300.0)
    tools = [_sample_tool("terminal")]

    # Spawn one idle persistent session and one parked persistent session (both alive under the reaper).
    r1 = client.chat.completions.create(
        model="swe-2-1-medium",
        messages=[{"role": "user", "content": "stay alive"}],
        hermes_session_id="gc-idle",
        timeout=15,
    )
    assert r1.choices[0].finish_reason == "stop"
    r2 = client.chat.completions.create(
        model="swe-2-1-medium",
        messages=[{"role": "user", "content": 'CALL_TOOL:terminal:{"command":"date"}'}],
        tools=tools,
        hermes_session_id="gc-parked",
        timeout=15,
    )
    assert r2.choices[0].finish_reason == "tool_calls"

    pids = [s.pid for s in client.active_sessions()]
    assert len(pids) == 2
    assert all(_pid_alive(pid) for pid in pids)
    reaper_thread = client._reaper_thread
    assert reaper_thread is not None and reaper_thread.is_alive()

    # Abandon client without calling close() — simulate Hermes switch_model() dropping reference.
    del r1, r2, client
    gc.collect()

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and any(_pid_alive(pid) for pid in pids):
        time.sleep(0.05)

    assert all(not _pid_alive(pid) for pid in pids)
    reaper_thread.join(timeout=2.0)
    assert not reaper_thread.is_alive()


# --- 7. Single build_tool_manifest & skip json.dumps(tools) when stats disabled ----------


def test_single_build_tool_manifest_and_skip_tools_json_dumps_when_stats_disabled(
    direct_module, client_mod, fake_direct_devin, tmp_path, monkeypatch
):
    manifest_calls = 0
    orig_build = client_mod.build_tool_manifest

    def _counting_build(tools):
        nonlocal manifest_calls
        manifest_calls += 1
        return orig_build(tools)

    tools_bytes_calls = 0
    orig_tools_bytes = client_mod._compute_tools_json_bytes

    def _counting_tools_bytes(tools):
        nonlocal tools_bytes_calls
        tools_bytes_calls += 1
        return orig_tools_bytes(tools)

    tools = [_sample_tool("terminal"), _sample_tool("read_file")]
    dumps_of_tools = 0
    orig_dumps = client_mod.json.dumps

    def _spy_dumps(obj, *args, **kwargs):
        nonlocal dumps_of_tools
        if isinstance(obj, list) and obj and isinstance(obj[0], dict) and obj[0].get("type") == "function":
            dumps_of_tools += 1
        return orig_dumps(obj, *args, **kwargs)

    monkeypatch.setattr(client_mod, "build_tool_manifest", _counting_build)
    monkeypatch.setattr(client_mod, "_compute_tools_json_bytes", _counting_tools_bytes)
    monkeypatch.setattr(client_mod.json, "dumps", _spy_dumps)

    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        # 7a. Stats disabled: sync create -> 1 build_tool_manifest, 0 tools json.dumps.
        monkeypatch.delenv("HERMES_DEVIN_DIRECT_STATS", raising=False)
        r_sync = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "system", "content": "SYS"}, {"role": "user", "content": "hello"}],
            tools=tools,
            hermes_session_id="perf-sync",
            timeout=15,
        )
        assert r_sync.choices[0].finish_reason == "stop"
        assert manifest_calls == 1
        assert tools_bytes_calls == 0
        assert dumps_of_tools == 0

        # 7b. Stats disabled: streaming create -> 1 build_tool_manifest, 0 tools json.dumps.
        manifest_calls = 0
        stream = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "STREAM_CHUNKS"}],
            tools=tools,
            stream=True,
            hermes_session_id="perf-stream",
            timeout=15,
        )
        list(stream)
        stream.close()
        assert manifest_calls == 1
        assert tools_bytes_calls == 0
        assert dumps_of_tools == 0

        # 7c. Stats disabled: async create -> 1 build_tool_manifest, 0 tools json.dumps.
        manifest_calls = 0

        async def _run_async():
            return await client.chat.completions.create(
                model="swe-2-1-medium",
                messages=[{"role": "user", "content": "async hi"}],
                tools=tools,
                hermes_session_id="perf-async",
                timeout=15,
            )

        r_async = asyncio.run(_run_async())
        assert r_async.choices[0].finish_reason == "stop"
        assert manifest_calls == 1
        assert tools_bytes_calls == 0
        assert dumps_of_tools == 0

        # 7d. Stats enabled: STILL only 1 build_tool_manifest, and 1 tools json.dumps!
        stats_file = tmp_path / "perf-enabled-stats.jsonl"
        monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(stats_file))
        manifest_calls = 0
        tools_bytes_calls = 0
        dumps_of_tools = 0
        r_stats = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "system", "content": "SYS_STATS"}, {"role": "user", "content": "with stats"}],
            tools=tools,
            hermes_session_id="perf-stats-on",
            timeout=15,
        )
        assert r_stats.choices[0].finish_reason == "stop"
        assert manifest_calls == 1
        assert tools_bytes_calls == 1
        assert dumps_of_tools == 1
        rows = _read_jsonl(stats_file)
        assert len(rows) == 1
        assert rows[0]["tool_names"] == ["terminal", "read_file"]
        assert rows[0]["tools_json_bytes"] == len(orig_dumps(tools, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        assert rows[0]["system_prompt_chars"] == len("SYS_STATS")
    finally:
        client.close()


# --- 8. STATS rejection visibility (Lane 2) ----------------------------------------------


def test_stats_rejection_logs_warning_without_leaking_path_or_body(client_mod, tmp_path, monkeypatch, caplog):
    secret_path_token = "UNTRUSTED_PATH_SENTINEL_9944"
    secret_body_token = "SENSITIVE_BODY_SENTINEL_8833"

    # 8a. '..' traversal rejection logs at WARNING without leaking path or body.
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", f"{tmp_path}/{secret_path_token}/../escaped.jsonl")
    with caplog.at_level(logging.WARNING, logger=client_mod.logger.name):
        client_mod._append_stats_record({"tool_count": 1, "note": secret_body_token})

    warnings = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING]
    assert any("HERMES_DEVIN_DIRECT_STATS" in msg for msg in warnings)
    assert all(secret_path_token not in msg for msg in warnings)
    assert all(secret_body_token not in msg for msg in warnings)

    # 8b. POSIX symlink rejection (OSError / ELOOP) also logs at WARNING without leaking path.
    if os.name != "nt":
        caplog.clear()
        victim = tmp_path / f"victim_{secret_path_token}.txt"
        victim.write_text("KEEP\n", encoding="utf-8")
        sym = tmp_path / f"link_{secret_path_token}.jsonl"
        os.symlink(victim, sym)
        monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(sym))
        with caplog.at_level(logging.WARNING, logger=client_mod.logger.name):
            client_mod._append_stats_record({"tool_count": 1, "note": secret_body_token})

        sym_warnings = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING]
        assert any("HERMES_DEVIN_DIRECT_STATS" in msg for msg in sym_warnings)
        assert all(secret_path_token not in msg for msg in sym_warnings)
        assert all(secret_body_token not in msg for msg in sym_warnings)


# --- 9. Astra follow-ups: abandoned stream GC, reaper race, linear replay ----------------


def test_abandoned_unstarted_streams_are_finalized_on_gc(direct_module, fake_direct_devin, monkeypatch):
    monkeypatch.delenv("HERMES_DEVIN_DIRECT_STATS", raising=False)
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        for idx in range(4):
            s = client.chat.completions.create(
                model="swe-2-1-medium",
                messages=[{"role": "user", "content": ("X" * 100_000) + str(idx)}],
                tools=[_sample_tool("terminal")],
                stream=True,
                timeout=15,
            )
            del s
        gc.collect()
        assert len(client._requests) == 0
    finally:
        client.close()


def test_reaper_clears_thread_ref_under_lock_so_next_session_restarts_reaper(
    direct_module, fake_direct_devin
):
    def _wait_until(predicate, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.02)
        return bool(predicate())

    client = direct_module.devin_direct.create_client(
        command=str(fake_direct_devin.path),
        idle_timeout=0.1,
    )
    try:
        r1 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "first"}],
            hermes_session_id="sess-reap-1",
            timeout=15,
        )
        assert r1.choices[0].finish_reason == "stop"
        first_reaper = client._reaper_thread
        assert first_reaper is not None

        # Wait for the idle session to be reaped and the reaper thread to exit cleanly.
        assert _wait_until(lambda: not first_reaper.is_alive() and client._reaper_thread is None, timeout=3.0)

        # Spawn a new session; _ensure_reaper must start a fresh reaper that reaps it too.
        r2 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "second"}],
            hermes_session_id="sess-reap-2",
            timeout=15,
        )
        assert r2.choices[0].finish_reason == "stop"
        assert client._reaper_thread is not None
        assert client._reaper_thread is not first_reaper
        assert _wait_until(lambda: len(client.active_sessions()) == 0, timeout=3.0)
    finally:
        client.close()


def test_fresh_text_replay_scales_linearly_for_large_history(client_mod):
    chunk = "A" * 1024
    raw_history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"{i}:{chunk}"} for i in range(1500)]
    t0 = time.monotonic()
    blocks = client_mod.build_fresh_prompt_blocks("SYS", raw_history, [], None)
    elapsed = time.monotonic() - t0
    assert len(blocks) == 1
    assert blocks[0]["type"] == "text"
    assert "0:" + chunk in blocks[0]["text"]
    assert "1499:" + chunk in blocks[0]["text"]
    # Linear join easily finishes in tens of milliseconds (vs hundreds of ms for quadratic copying).
    assert elapsed < 0.5
