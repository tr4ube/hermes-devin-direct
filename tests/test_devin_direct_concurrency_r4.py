"""Regression tests for Astra r4 concurrency, process-tree, and lazy MCP fixes."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DIRECT_PLUGIN_DIR = REPO_ROOT / "hermes_plugin" / "devin-direct"
FAKE_DEVIN_DIRECT = Path(__file__).resolve().parent / "fake_devin_direct.py"


def _load_direct_plugin(module_name: str = "devin_direct_r4_concurrency_test"):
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
        "FAKE_DEVIN_MCP_HANDSHAKE_DELAY",
        "FAKE_DEVIN_SKIP_MCP_HANDSHAKE",
        "FAKE_DEVIN_EXIT_AFTER_SESSION_NEW",
    ):
        monkeypatch.delenv(var, raising=False)
    for mod in [k for k in list(sys.modules) if k.startswith("devin_direct_r4_concurrency_test")]:
        sys.modules.pop(mod, None)
    module = _load_direct_plugin()
    yield module
    for mod in [k for k in list(sys.modules) if k.startswith("devin_direct_r4_concurrency_test")]:
        sys.modules.pop(mod, None)


@pytest.fixture
def session_mod(direct_module):
    return sys.modules["devin_direct_r4_concurrency_test.session"]


@pytest.fixture
def mcp_mod(direct_module):
    return sys.modules["devin_direct_r4_concurrency_test.mcp_server"]


@pytest.fixture
def process_tree_mod(direct_module):
    return sys.modules["devin_direct_r4_concurrency_test.process_tree"]


@pytest.fixture
def errors_mod(direct_module):
    return sys.modules["devin_direct_r4_concurrency_test.errors"]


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
    for var in (
        "HERMES_DEVIN_DIRECT_COMMAND",
        "HERMES_DEVIN_ACP_COMMAND",
        "DEVIN_CLI_PATH",
        "HERMES_DEVIN_DIRECT_ARGS",
        "FAKE_DEVIN_MCP_HANDSHAKE_DELAY",
        "FAKE_DEVIN_SKIP_MCP_HANDSHAKE",
        "FAKE_DEVIN_EXIT_AFTER_SESSION_NEW",
    ):
        monkeypatch.delenv(var, raising=False)
    return types.SimpleNamespace(path=script, log=log)


def _events(log_path: Path) -> list[dict[str, Any]]:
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


def _wait_until(predicate, *, timeout: float = 3.0, step: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return bool(predicate())


def _sample_tool(name: str = "terminal", description: str = "Run a command.") -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Shell command."}},
                "required": ["command"],
            },
        },
    }


def _post_json(url: str, payload: dict[str, Any], *, timeout: float = 5.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


# --- 1. Astra High #1: Advertised parked tool-call batch snapshot ---------------------------


def test_late_parallel_tool_call_after_drain_does_not_corrupt_advertised_batch(
    session_mod, mcp_mod, fake_direct_devin
):
    manifest, _h2m, mcp_to_hermes, sig = mcp_mod.build_tool_manifest([_sample_tool()])
    sess = session_mod.DevinSession(
        command="devin",
        base_args=["acp"],
        model="swe-2-1",
        system_prompt="",
        tools_manifest=manifest,
        mcp_to_hermes=mcp_to_hermes,
        tools_signature=sig,
        startup_timeout=10.0,
    )
    try:
        call1 = mcp_mod.ParkedToolCall(
            call_id="call_batch_1",
            hermes_name="terminal",
            mcp_name="terminal",
            arguments={"command": "echo 1"},
        )
        call2 = mcp_mod.ParkedToolCall(
            call_id="call_late_2",
            hermes_name="terminal",
            mcp_name="terminal",
            arguments={"command": "echo 2"},
        )

        # First call arrives and is drained/advertised to Hermes.
        sess._on_mcp_tool_call(call1)
        kind, first = sess.next_turn_event(deadline=time.monotonic() + 2.0, cancelled=threading.Event())
        assert kind == "tool_call" and first is call1

        batch, updates = sess.drain_concurrent_tool_calls(first, settle_seconds=0.01)
        assert [c.call_id for c in batch] == ["call_batch_1"]
        assert updates == []
        assert sess.advertised_call_ids == frozenset({"call_batch_1"})
        assert sess.parked_call_ids == frozenset({"call_batch_1"})

        # A late parallel MCP tools/call arrives AFTER drain_concurrent_tool_calls returned.
        sess._on_mcp_tool_call(call2)
        assert sess.is_parked
        assert sess.advertised_call_ids == frozenset({"call_batch_1"})
        assert sess.parked_call_ids == frozenset({"call_batch_1"})

        # Deliver tool results: even if caller passes extra IDs, ONLY advertised batch resolves.
        sess.deliver_tool_results(
            {
                "call_batch_1": ([{"type": "text", "text": "res1"}], False),
                "call_late_2": ([{"type": "text", "text": "must_not_resolve_yet"}], False),
            }
        )
        assert call1.done_event.is_set()
        assert call1.result_content == [{"type": "text", "text": "res1"}]
        assert not call1.is_error
        assert not call2.done_event.is_set()
        assert sess.is_parked
        assert sess.advertised_call_ids == frozenset()

        # The resumed turn immediately pops the late call from _turn_events and advertises it.
        kind2, second = sess.next_turn_event(deadline=time.monotonic() + 2.0, cancelled=threading.Event())
        assert kind2 == "tool_call" and second is call2
        batch2, _ = sess.drain_concurrent_tool_calls(second, settle_seconds=0.01)
        assert [c.call_id for c in batch2] == ["call_late_2"]
        assert sess.advertised_call_ids == frozenset({"call_late_2"})
        assert sess.parked_call_ids == frozenset({"call_late_2"})

        sess.deliver_tool_results({"call_late_2": ([{"type": "text", "text": "res2"}], False)})
        assert call2.done_event.is_set()
        assert call2.result_content == [{"type": "text", "text": "res2"}]
        assert not sess.is_parked
        assert sess.advertised_call_ids == frozenset()
        assert sess.parked_call_ids == frozenset()
    finally:
        sess.close()


def test_session_close_aborts_both_advertised_and_late_unadvertised_calls(
    session_mod, mcp_mod, fake_direct_devin
):
    manifest, _h2m, mcp_to_hermes, sig = mcp_mod.build_tool_manifest([_sample_tool()])
    sess = session_mod.DevinSession(
        command="devin",
        base_args=["acp"],
        model="swe-2-1",
        system_prompt="",
        tools_manifest=manifest,
        mcp_to_hermes=mcp_to_hermes,
        tools_signature=sig,
        startup_timeout=10.0,
    )
    call1 = mcp_mod.ParkedToolCall(
        call_id="call_adv_1",
        hermes_name="terminal",
        mcp_name="terminal",
        arguments={"command": "echo 1"},
    )
    call2 = mcp_mod.ParkedToolCall(
        call_id="call_unadv_2",
        hermes_name="terminal",
        mcp_name="terminal",
        arguments={"command": "echo 2"},
    )
    sess._on_mcp_tool_call(call1)
    kind, first = sess.next_turn_event(deadline=time.monotonic() + 2.0, cancelled=threading.Event())
    assert kind == "tool_call"
    sess.drain_concurrent_tool_calls(first, settle_seconds=0.01)
    sess._on_mcp_tool_call(call2)

    sess.close()
    assert call1.done_event.is_set() and call1.is_error
    assert call2.done_event.is_set() and call2.is_error
    assert not sess.is_parked
    assert sess.advertised_call_ids == frozenset()
    assert sess.parked_call_ids == frozenset()


# --- 2. Astra High #2: Single-owner reaping on leader-first exit ----------------------------


@pytest.mark.skipif(os.name == "nt", reason="POSIX waitid/killpg process-group reaping semantics")
def test_leader_first_exit_does_not_reap_early_and_kill_process_tree_kills_descendant(
    process_tree_mod, tmp_path
):
    pid_file = tmp_path / "descendant.pid"
    leader_code = (
        "import os, signal, subprocess, sys\n"
        "child = subprocess.Popen(\n"
        "    [sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)']\n"
        ")\n"
        f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
        "os._exit(0)\n"
    )
    leader = subprocess.Popen(
        [sys.executable, "-c", leader_code],
        **process_tree_mod.own_process_group(),
    )
    child_pid: int | None = None
    try:
        assert _wait_until(lambda: pid_file.exists() and pid_file.read_text().strip().isdigit(), timeout=5.0)
        child_pid = int(pid_file.read_text().strip())

        # Wait until leader has exited (becomes zombie) WITHOUT reaping it.
        assert _wait_until(lambda: not process_tree_mod.is_process_alive(leader), timeout=5.0)

        # Leader is dead, NOT reaped, returncode is still None, and descendant is still alive!
        assert not process_tree_mod.is_process_alive(leader)
        assert leader.returncode is None
        assert process_tree_mod.unreaped(leader)
        assert process_tree_mod.peek_returncode(leader) == 0
        assert leader.returncode is None
        assert process_tree_mod.unreaped(leader)
        assert _pid_alive(child_pid)

        # Single-owner kill_process_tree kills the SIGTERM-ignoring descendant via SIGKILL and reaps leader.
        process_tree_mod.kill_process_tree(leader)
        assert leader.returncode == 0
        assert not process_tree_mod.unreaped(leader)
        assert not process_tree_mod.is_process_alive(leader)
        assert _wait_until(lambda: not _pid_alive(child_pid), timeout=3.0)
    finally:
        if child_pid is not None and _pid_alive(child_pid):
            try:
                os.kill(child_pid, 9)
            except OSError:
                pass
        process_tree_mod.kill_process_tree(leader)


@pytest.mark.skipif(os.name == "nt", reason="POSIX waitid/killpg process-group reaping semantics")
def test_session_stdout_eof_and_alive_do_not_reap_before_close_kills_descendant(
    session_mod, process_tree_mod, tmp_path
):
    pid_file = tmp_path / "grandchild.pid"
    fake_script = tmp_path / "leader_exit_devin"
    fake_script.write_text(
        f"""#!{sys.executable}
import json, os, subprocess, sys

for raw in sys.stdin:
    msg = json.loads(raw)
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": req_id, "result": {{"protocolVersion": 1}}}}) + "\\n")
        sys.stdout.flush()
    elif method == "session/new":
        sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": req_id, "result": {{"sessionId": "s1"}}}}) + "\\n")
        sys.stdout.flush()
    elif method == "session/prompt":
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        open({str(pid_file)!r}, "w").write(str(child.pid))
        os._exit(0)
""",
        encoding="utf-8",
    )
    fake_script.chmod(0o755)

    sess = session_mod.DevinSession(
        command=str(fake_script),
        base_args=["acp"],
        model="swe-2-1",
        system_prompt="",
        tools_manifest=[],
        mcp_to_hermes={},
        tools_signature="empty",
        startup_timeout=10.0,
    )
    grandchild_pid: int | None = None
    try:
        sess.start_prompt([{"type": "text", "text": "go"}])
        kind, _ = sess.next_turn_event(deadline=time.monotonic() + 5.0, cancelled=threading.Event())
        assert kind == "eof"
        assert _wait_until(lambda: pid_file.exists() and pid_file.read_text().strip().isdigit(), timeout=3.0)
        grandchild_pid = int(pid_file.read_text().strip())

        # Wait until leader exits; alive() must report False WITHOUT reaping it!
        assert _wait_until(lambda: not sess.alive(), timeout=3.0)
        assert sess.process is not None
        assert sess.process.returncode is None
        assert process_tree_mod.unreaped(sess.process)
        assert _pid_alive(grandchild_pid)

        # close() owns the single reap and kills the surviving grandchild in the process group.
        sess.close()
        assert sess.process.returncode == 0
        assert not process_tree_mod.unreaped(sess.process)
        assert _wait_until(lambda: not _pid_alive(grandchild_pid), timeout=3.0)
    finally:
        if grandchild_pid is not None and _pid_alive(grandchild_pid):
            try:
                os.kill(grandchild_pid, 9)
            except OSError:
                pass
        sess.close()


# --- 3. Astra Medium #1: Atomic MCP shutdown & late session callback ------------------------


def test_atomic_mcp_close_vs_concurrent_tools_call_never_hangs(mcp_mod):
    manifest, _h2m, mcp_to_hermes, _sig = mcp_mod.build_tool_manifest([_sample_tool()])

    def run_one_round() -> None:
        entered_callback = threading.Event()
        release_callback = threading.Event()

        def on_tool_call(call):
            entered_callback.set()
            # Intentionally never resolve `call`; close() must abort it atomically.
            release_callback.wait(timeout=0.05)

        srv = mcp_mod.HermesMCPServer(manifest, mcp_to_hermes, on_tool_call=on_tool_call)
        results: list[dict[str, Any] | Exception] = []

        def invoke_tool():
            try:
                resp = _post_json(
                    srv.url,
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": "terminal", "arguments": {"command": "pwd"}},
                    },
                    timeout=3.0,
                )
                results.append(resp)
            except Exception as exc:  # noqa: BLE001
                results.append(exc)

        t1 = threading.Thread(target=invoke_tool)
        t2 = threading.Thread(target=invoke_tool)
        t1.start()
        t2.start()
        entered_callback.wait(timeout=1.0)
        srv.close()
        release_callback.set()

        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        assert not t1.is_alive(), "MCP tools/call handler thread hung across close()"
        assert not t2.is_alive(), "MCP tools/call handler thread hung across close()"
        assert len(results) == 2
        for res in results:
            if isinstance(res, dict):
                assert res.get("result", {}).get("isError") is True
            else:
                # Server socket closed before second request connected/finished; acceptable.
                assert isinstance(res, (urllib.error.URLError, OSError))
        with srv._lock:
            assert len(srv._in_flight) == 0

    for _ in range(5):
        run_one_round()


def test_late_on_mcp_tool_call_on_closed_session_aborts_immediately(session_mod, mcp_mod, fake_direct_devin):
    manifest, _h2m, mcp_to_hermes, sig = mcp_mod.build_tool_manifest([_sample_tool()])
    sess = session_mod.DevinSession(
        command="devin",
        base_args=["acp"],
        model="swe-2-1",
        system_prompt="",
        tools_manifest=manifest,
        mcp_to_hermes=mcp_to_hermes,
        tools_signature=sig,
        startup_timeout=10.0,
    )
    sess.close()

    # Drain any eof sentinel already queued by close().
    while not sess._turn_events.empty():
        sess._turn_events.get_nowait()

    late_call = mcp_mod.ParkedToolCall(
        call_id="call_after_close",
        hermes_name="terminal",
        mcp_name="terminal",
        arguments={"command": "echo late"},
    )
    sess._on_mcp_tool_call(late_call)

    assert late_call.done_event.is_set()
    assert late_call.is_error is True
    assert "closed" in (late_call.result_content[0]["text"]).lower()
    assert not sess.is_parked
    assert sess._turn_events.empty()


# --- 4. Astra Medium #2 (session side): Cancellable startup ---------------------------------


def test_startup_cancelled_during_delayed_mcp_handshake_raises_499_and_kills_process(
    session_mod, mcp_mod, errors_mod, fake_direct_devin, monkeypatch
):
    monkeypatch.setenv("FAKE_DEVIN_MCP_HANDSHAKE_DELAY", "5.0")
    manifest, _h2m, mcp_to_hermes, sig = mcp_mod.build_tool_manifest([_sample_tool()])
    cancel_event = threading.Event()
    cancel_fired_at: list[float] = []

    def cancel_soon():
        # Wait until fake Devin has entered session/new (so we know it is blocked in MCP handshake).
        _wait_until(
            lambda: any(ev.get("event") == "session_new" for ev in _events(fake_direct_devin.log)),
            timeout=3.0,
            step=0.01,
        )
        time.sleep(0.05)
        cancel_fired_at.append(time.monotonic())
        cancel_event.set()

    canceller = threading.Thread(target=cancel_soon, daemon=True)
    canceller.start()

    with pytest.raises(errors_mod.DevinCancelledError) as exc_info:
        session_mod.DevinSession(
            command="devin",
            base_args=["acp"],
            model="swe-2-1",
            system_prompt="",
            tools_manifest=manifest,
            mcp_to_hermes=mcp_to_hermes,
            tools_signature=sig,
            startup_timeout=15.0,
            cancel_event=cancel_event,
        )
    finished_at = time.monotonic()
    canceller.join(timeout=2.0)

    assert exc_info.value.status_code == 499
    assert cancel_fired_at, "cancel_event was not triggered"
    assert finished_at - cancel_fired_at[0] < 0.5

    pids = {ev["pid"] for ev in _events(fake_direct_devin.log) if "pid" in ev}
    assert pids, "Expected fake Devin process to have started before cancel"
    for pid in pids:
        assert _wait_until(lambda p=pid: not _pid_alive(p), timeout=3.0)


def test_startup_cancelled_during_blocked_rpc_sync_raises_499_and_kills_process(
    session_mod, errors_mod, tmp_path
):
    pid_file = tmp_path / "hung_rpc.pid"
    script = tmp_path / "hang_initialize_devin"
    script.write_text(
        f"""#!{sys.executable}
import os, time
open({str(pid_file)!r}, "w").write(str(os.getpid()))
time.sleep(30)
""",
        encoding="utf-8",
    )
    script.chmod(0o755)

    cancel_event = threading.Event()
    cancel_fired_at: list[float] = []

    def cancel_soon():
        _wait_until(lambda: pid_file.exists(), timeout=3.0, step=0.01)
        time.sleep(0.05)
        cancel_fired_at.append(time.monotonic())
        cancel_event.set()

    canceller = threading.Thread(target=cancel_soon, daemon=True)
    canceller.start()

    with pytest.raises(errors_mod.DevinCancelledError) as exc_info:
        session_mod.DevinSession(
            command=str(script),
            base_args=["acp"],
            model="swe-2-1",
            system_prompt="",
            tools_manifest=[],
            mcp_to_hermes={},
            tools_signature="empty",
            startup_timeout=15.0,
            cancel_event=cancel_event,
        )
    finished_at = time.monotonic()
    canceller.join(timeout=2.0)

    assert exc_info.value.status_code == 499
    assert cancel_fired_at
    assert finished_at - cancel_fired_at[0] < 0.5
    pid = int(pid_file.read_text().strip())
    assert _wait_until(lambda: not _pid_alive(pid), timeout=3.0)


def test_startup_with_pre_set_cancel_event_raises_immediately_without_spawning(
    session_mod, errors_mod, tmp_path
):
    marker = tmp_path / "should_not_spawn"
    script = tmp_path / "never_spawn_devin"
    script.write_text(
        f"""#!{sys.executable}
open({str(marker)!r}, "w").write("spawned")
""",
        encoding="utf-8",
    )
    script.chmod(0o755)

    cancel_event = threading.Event()
    cancel_event.set()

    with pytest.raises(errors_mod.DevinCancelledError) as exc_info:
        session_mod.DevinSession(
            command=str(script),
            base_args=["acp"],
            model="swe-2-1",
            system_prompt="",
            tools_manifest=[],
            mcp_to_hermes={},
            tools_signature="empty",
            startup_timeout=10.0,
            cancel_event=cancel_event,
        )
    assert exc_info.value.status_code == 499
    assert not marker.exists()


# --- 5. Lane 2 Perf #3: Lazy compact_pages / compact_manifest in HermesMCPServer -----------


def test_mcp_server_lazy_compact_pages_and_manifest_validates_budget_eagerly(mcp_mod, monkeypatch):
    tools = [_sample_tool(f"tool_{i}", f"Description for tool {i}") for i in range(15)]
    manifest, _h2m, mcp_to_hermes, _sig = mcp_mod.build_tool_manifest(tools)

    # Invalid max_tools_list_bytes MUST still fail eagerly in __init__.
    with pytest.raises(ValueError, match="max_total_bytes"):
        mcp_mod.HermesMCPServer(manifest, mcp_to_hermes, on_tool_call=lambda c: None, max_tools_list_bytes=10)
    with pytest.raises(ValueError, match="max_total_bytes"):
        mcp_mod.HermesMCPServer(manifest, mcp_to_hermes, on_tool_call=lambda c: None, max_tools_list_bytes=True)

    orig_paginate = mcp_mod.paginate_tool_manifest
    orig_build_compact = mcp_mod._build_compact_entries
    paginate_calls = 0
    build_compact_calls = 0

    def spy_paginate(*args, **kwargs):
        nonlocal paginate_calls
        paginate_calls += 1
        return orig_paginate(*args, **kwargs)

    def spy_build_compact(*args, **kwargs):
        nonlocal build_compact_calls
        build_compact_calls += 1
        return orig_build_compact(*args, **kwargs)

    monkeypatch.setattr(mcp_mod, "paginate_tool_manifest", spy_paginate)
    monkeypatch.setattr(mcp_mod, "_build_compact_entries", spy_build_compact)

    srv = mcp_mod.HermesMCPServer(manifest, mcp_to_hermes, on_tool_call=lambda c: None)
    try:
        # Neither paginate_tool_manifest nor _build_compact_entries runs during __init__!
        assert paginate_calls == 0
        assert build_compact_calls == 0

        # Accessing compact_pages computes once and caches both compact_pages and compact_manifest.
        pages1 = srv.compact_pages
        assert paginate_calls == 1
        pages2 = srv.compact_pages
        flat1 = srv.compact_manifest
        flat2 = srv.compact_manifest
        assert paginate_calls == 1
        assert pages1 is pages2
        assert flat1 is flat2
        assert len(flat1) == 15
    finally:
        srv.close()

    # On a fresh server, tools/list lazily initializes _min_compact_entries without calling paginate_tool_manifest.
    paginate_calls = 0
    build_compact_calls = 0
    srv2 = mcp_mod.HermesMCPServer(manifest, mcp_to_hermes, on_tool_call=lambda c: None)
    try:
        assert paginate_calls == 0
        assert build_compact_calls == 0
        resp = _post_json(srv2.url, {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
        assert len(resp["result"]["tools"]) == 15
        assert paginate_calls == 0
        assert srv2._min_compact_entries is not None
    finally:
        srv2.close()
