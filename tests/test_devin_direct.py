"""Comprehensive tests for ``hermes_plugin/devin-direct`` using ``tests/fake_devin_direct.py``."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DIRECT_PLUGIN_DIR = REPO_ROOT / "hermes_plugin" / "devin-direct"
ACP_PLUGIN_DIR = REPO_ROOT / "hermes_plugin" / "devin-acp"
FAKE_DEVIN_DIRECT = Path(__file__).resolve().parent / "fake_devin_direct.py"


def _load_direct_plugin(module_name: str = "devin_direct_under_test"):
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
    for var in ("HERMES_DEVIN_DIRECT_COMMAND", "HERMES_DEVIN_ACP_COMMAND", "DEVIN_CLI_PATH", "HERMES_DEVIN_DIRECT_ARGS"):
        monkeypatch.delenv(var, raising=False)
    for mod in [k for k in list(sys.modules) if k.startswith("devin_direct_under_test")]:
        sys.modules.pop(mod, None)
    module = _load_direct_plugin()
    module.registered_profiles = registered
    yield module
    for mod in [k for k in list(sys.modules) if k.startswith("devin_direct_under_test")]:
        sys.modules.pop(mod, None)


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


# --- 1. Parked MCP tool calls & original name mapping -------------------------------------


def test_mcp_tool_call_parks_turn_and_resumes_same_turn(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        tools = [_sample_tool("terminal")]
        msgs = [
            {"role": "system", "content": "You are Hermes."},
            {"role": "user", "content": 'CALL_TOOL:terminal:{"command":"date"}'},
        ]
        r1 = client.chat.completions.create(
            model="swe-2-1-medium", messages=msgs, tools=tools, hermes_session_id="sess-parked-1", timeout=15
        )
        assert r1.choices[0].finish_reason == "tool_calls"
        assert r1.choices[0].message.content == "Running tool..."
        assert r1.choices[0].message.reasoning_content == "calling terminal"
        tcs = r1.choices[0].message.tool_calls
        assert len(tcs) == 1
        assert tcs[0].function.name == "terminal"
        assert json.loads(tcs[0].function.arguments) == {"command": "date"}
        call_id = tcs[0].id

        # Deliver tool result -> resumes the EXACT same parked turn and same process!
        msgs2 = [
            *msgs,
            {
                "role": "assistant",
                "content": r1.choices[0].message.content,
                "tool_calls": [
                    {"id": call_id, "type": "function", "function": {"name": "terminal", "arguments": tcs[0].function.arguments}}
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "content": "Sat Dec 5 23:10:00 JST 2026"},
        ]
        r2 = client.chat.completions.create(
            model="swe-2-1-medium", messages=msgs2, tools=tools, hermes_session_id="sess-parked-1", timeout=15
        )
        assert r2.choices[0].finish_reason == "stop"
        assert r2.choices[0].message.content == "tool_output=Sat Dec 5 23:10:00 JST 2026"
        assert r2.usage.prompt_tokens_details.cached_tokens == 80

        ev = _events(fake_direct_devin.log)
        spawns = [e for e in ev if e.get("event") == "spawn"]
        prompts = [e for e in ev if e.get("event") == "prompt"]
        assert len(spawns) == 1
        assert len(prompts) == 1  # Same Devin turn! No second session/prompt was sent!
    finally:
        client.close()


def test_long_tool_name_aliases_and_maps_back_to_original_name(direct_module, fake_direct_devin):
    long_name = "very_long_hermes_tool_name_that_exceeds_fifty_characters_easily"
    assert len(long_name) > 50
    manifest, h2m, m2h, _sig = direct_module.build_tool_manifest([_sample_tool(long_name)])
    assert len(manifest[0]["name"]) <= 50
    assert m2h[h2m[long_name]] == long_name

    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        tools = [_sample_tool(long_name)]
        msgs = [{"role": "user", "content": f'CALL_TOOL:{long_name}:{{"command":"echo ok"}}'}]
        r1 = client.chat.completions.create(
            model="swe-2-1-medium", messages=msgs, tools=tools, hermes_session_id="sess-long-alias", timeout=15
        )
        assert r1.choices[0].finish_reason == "tool_calls"
        tc = r1.choices[0].message.tool_calls[0]
        assert tc.function.name == long_name  # Mapped back from alias to original Hermes name!

        msgs2 = [
            *msgs,
            {"role": "assistant", "content": r1.choices[0].message.content, "tool_calls": [tc.model_dump()]},
            {"role": "tool", "tool_call_id": tc.id, "content": "ok"},
        ]
        r2 = client.chat.completions.create(
            model="swe-2-1-medium", messages=msgs2, tools=tools, hermes_session_id="sess-long-alias", timeout=15
        )
        assert r2.choices[0].message.content == "tool_output=ok"
    finally:
        client.close()


def test_two_sequential_mcp_calls_inside_single_turn(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        tools = [_sample_tool("tool_a"), _sample_tool("tool_b")]
        msgs = [{"role": "user", "content": "CALL_TWO_TOOLS:tool_a:tool_b"}]

        r1 = client.chat.completions.create(
            model="swe-2-1-medium", messages=msgs, tools=tools, hermes_session_id="sess-two-tools", timeout=15
        )
        assert r1.choices[0].finish_reason == "tool_calls"
        tc1 = r1.choices[0].message.tool_calls[0]
        assert tc1.function.name == "tool_a"

        msgs.extend([
            {"role": "assistant", "content": r1.choices[0].message.content, "tool_calls": [tc1.model_dump()]},
            {"role": "tool", "tool_call_id": tc1.id, "content": "A_RES"},
        ])
        r2 = client.chat.completions.create(
            model="swe-2-1-medium", messages=msgs, tools=tools, hermes_session_id="sess-two-tools", timeout=15
        )
        assert r2.choices[0].finish_reason == "tool_calls"
        tc2 = r2.choices[0].message.tool_calls[0]
        assert tc2.function.name == "tool_b"

        msgs.extend([
            {"role": "assistant", "content": r2.choices[0].message.content, "tool_calls": [tc2.model_dump()]},
            {"role": "tool", "tool_call_id": tc2.id, "content": "B_RES"},
        ])
        r3 = client.chat.completions.create(
            model="swe-2-1-medium", messages=msgs, tools=tools, hermes_session_id="sess-two-tools", timeout=15
        )
        assert r3.choices[0].finish_reason == "stop"
        assert r3.choices[0].message.content == "both:A_RES+B_RES"

        prompts = [e for e in _events(fake_direct_devin.log) if e.get("event") == "prompt"]
        assert len(prompts) == 1  # All inside one single Devin turn!
    finally:
        client.close()


# --- 2. Persistent session, delta-only Turn 2, rebuild on history change ------------------


def test_second_turn_reuses_same_process_and_sends_only_delta(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        sys_msg = {"role": "system", "content": "UNIQUE_SYSTEM_PROMPT_MARKER"}
        u1 = {"role": "user", "content": "first message"}
        r1 = client.chat.completions.create(
            model="swe-2-1-medium", messages=[sys_msg, u1], hermes_session_id="sess-delta", timeout=15
        )
        a1 = {"role": "assistant", "content": r1.choices[0].message.content}

        u2 = {"role": "user", "content": "second message"}
        r2 = client.chat.completions.create(
            model="swe-2-1-medium", messages=[sys_msg, u1, a1, u2], hermes_session_id="sess-delta", timeout=15
        )
        assert "turn=2" in r2.choices[0].message.content

        ev = _events(fake_direct_devin.log)
        spawns = [e for e in ev if e.get("event") == "spawn"]
        prompts = [e for e in ev if e.get("event") == "prompt"]
        assert len(spawns) == 1
        assert len(prompts) == 2
        assert prompts[0]["pid"] == prompts[1]["pid"]
        assert "UNIQUE_SYSTEM_PROMPT_MARKER" in prompts[0]["text"]
        assert "UNIQUE_SYSTEM_PROMPT_MARKER" not in prompts[1]["text"]
        assert "first message" not in prompts[1]["text"]
        assert prompts[1]["text"].strip() == "second message"
    finally:
        client.close()


@pytest.mark.parametrize("change_kind", ["history_edit", "compaction", "model_change", "system_change"])
def test_rebuilds_session_when_history_model_or_system_changes(direct_module, fake_direct_devin, change_kind):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        sys_msg = {"role": "system", "content": "SYS_A"}
        u1 = {"role": "user", "content": "hello"}
        r1 = client.chat.completions.create(
            model="swe-2-1-medium", messages=[sys_msg, u1], hermes_session_id="conv-1", timeout=15
        )
        a1 = {"role": "assistant", "content": r1.choices[0].message.content}
        first_pid = client.active_sessions()[0].pid

        if change_kind == "history_edit":
            next_msgs = [sys_msg, {"role": "user", "content": "hello EDITED"}, a1, {"role": "user", "content": "next"}]
            next_model = "swe-2-1-medium"
        elif change_kind == "compaction":
            next_msgs = [sys_msg, {"role": "user", "content": "[Compacted summary]"}, {"role": "user", "content": "next"}]
            next_model = "swe-2-1-medium"
        elif change_kind == "model_change":
            next_msgs = [sys_msg, u1, a1, {"role": "user", "content": "next"}]
            next_model = "swe-2-1-high"
        else:
            next_msgs = [{"role": "system", "content": "SYS_B"}, u1, a1, {"role": "user", "content": "next"}]
            next_model = "swe-2-1-medium"

        r2 = client.chat.completions.create(
            model=next_model, messages=next_msgs, hermes_session_id="conv-1", timeout=15
        )
        assert "turn=1" in r2.choices[0].message.content
        second_pid = client.active_sessions()[0].pid
        assert second_pid != first_pid
        # Old session for conv-1 was closed cleanly.
        assert len(client.active_sessions()) == 1
        assert not _pid_alive(first_pid)
    finally:
        client.close()


# --- 3. Cancellation kills entire process tree & idle timeout cleanup ----------------------


def test_cancel_kills_entire_process_tree(direct_module, fake_direct_devin, tmp_path):
    pidfile = tmp_path / "pids.txt"
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    errors: list[BaseException] = []

    def _run():
        try:
            client.chat.completions.create(
                model="swe-2-1-medium",
                messages=[{"role": "user", "content": f"SPAWN_CHILD_AND_HANG:{pidfile}"}],
                timeout=30,
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    worker = threading.Thread(target=_run)
    worker.start()

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and (not pidfile.exists() or not pidfile.read_text().strip()):
        time.sleep(0.05)
    assert pidfile.exists()
    parent_pid, child_pid = (int(x) for x in pidfile.read_text().strip().split(","))
    assert _pid_alive(parent_pid) and _pid_alive(child_pid)

    client.cancel()
    worker.join(timeout=5.0)
    assert not worker.is_alive()
    assert errors and isinstance(errors[0], direct_module.DevinCancelledError)
    assert errors[0].status_code == 499

    # Both parent AND grandchild must be gone!
    time.sleep(0.15)
    assert not _pid_alive(parent_pid)
    assert not _pid_alive(child_pid)
    client.close()


def test_idle_timeout_reaps_abandoned_session(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path), idle_timeout=0.25)
    try:
        client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "hi"}],
            hermes_session_id="sess-idle",
            timeout=15,
        )
        sessions = client.active_sessions()
        assert len(sessions) == 1
        pid = sessions[0].pid
        assert _pid_alive(pid)

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and client.active_sessions():
            time.sleep(0.05)
        assert client.active_sessions() == []
        time.sleep(0.1)
        assert not _pid_alive(pid)
    finally:
        client.close()


# --- 4. Concurrent conversations stay isolated --------------------------------------------


def test_two_concurrent_conversations_do_not_mix(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        results: dict[str, tuple[str, str]] = {}

        def _conv(tag: str):
            sys_m = {"role": "system", "content": f"SYS_{tag}"}
            u1 = {"role": "user", "content": f"SLEEP:0.15 hello_{tag}_1"}
            r1 = client.chat.completions.create(
                model="swe-2-1-medium", messages=[sys_m, u1], hermes_session_id=f"conv-{tag}", timeout=15
            )
            a1 = {"role": "assistant", "content": r1.choices[0].message.content}
            u2 = {"role": "user", "content": f"followup_{tag}_2"}
            r2 = client.chat.completions.create(
                model="swe-2-1-medium", messages=[sys_m, u1, a1, u2], hermes_session_id=f"conv-{tag}", timeout=15
            )
            results[tag] = (r1.choices[0].message.content, r2.choices[0].message.content)

        t_a = threading.Thread(target=_conv, args=("ALPHA",))
        t_b = threading.Thread(target=_conv, args=("BETA",))
        t_a.start()
        t_b.start()
        t_a.join(timeout=20)
        t_b.join(timeout=20)
        assert not t_a.is_alive() and not t_b.is_alive()

        a1_txt, a2_txt = results["ALPHA"]
        b1_txt, b2_txt = results["BETA"]
        pid_a1 = a1_txt.split("pid=", 1)[1].split()[0]
        pid_a2 = a2_txt.split("pid=", 1)[1].split()[0]
        pid_b1 = b1_txt.split("pid=", 1)[1].split()[0]
        pid_b2 = b2_txt.split("pid=", 1)[1].split()[0]
        assert pid_a1 == pid_a2
        assert pid_b1 == pid_b2
        assert pid_a1 != pid_b1
        assert "turn=2" in a2_txt and "followup_ALPHA_2" in a2_txt
        assert "turn=2" in b2_txt and "followup_BETA_2" in b2_txt
    finally:
        client.close()


# --- 5. Devin built-in tools & permissions are disabled / denied --------------------------


def test_builtin_tools_disabled_in_config_and_requests_denied(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        r = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "ASK_BUILTIN_EXEC"}],
            tools=[_sample_tool("terminal")],
            hermes_session_id="sess-builtin",
            timeout=15,
        )
        assert "reject_once" in r.choices[0].message.content
        assert "fs_err=True" in r.choices[0].message.content

        ev = _events(fake_direct_devin.log)
        spawn = next(e for e in ev if e.get("event") == "spawn")
        cfg = spawn["config"]
        assert cfg["subagents_enabled"] is False
        for banned in ("exec", "read", "edit", "write", "grep", "glob", "skill", "webfetch", "web_search"):
            assert banned in cfg["disabled_tools"]
        assert "Exec(*)" in cfg["permissions"]["deny"]
        assert "mcp__hermes__*" in cfg["permissions"]["allow"]
        # Isolated HOME / XDG_CONFIG_HOME / XDG_DATA_HOME (not pointing at user's real ~/.config/devin)
        assert "hermes-devin-direct-" in spawn["xdg_config_home"]
        assert "hermes-devin-direct-" in spawn["xdg_data_home"]
        assert "hermes-devin-direct-" in spawn["home"]

        init_ev = next(e for e in ev if e.get("event") == "initialize")
        assert init_ev["clientCapabilities"] == {}

        sess = client.active_sessions()[0]
        assert len(sess.denied_permissions) == 2  # Both exec permission and fs/read_text_file denied!
    finally:
        client.close()


# --- 6. Streaming text + reasoning & async interface --------------------------------------


def test_streaming_emits_reasoning_and_text_deltas_incrementally(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        stream = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "STREAM_CHUNKS"}],
            stream=True,
            timeout=15,
        )
        thoughts: list[str] = []
        texts: list[str] = []
        final_chunk = None
        for chunk in stream:
            delta = chunk.choices[0].delta
            if getattr(delta, "reasoning_content", None):
                thoughts.append(delta.reasoning_content)
            if getattr(delta, "content", None):
                texts.append(delta.content)
            if chunk.choices[0].finish_reason is not None:
                final_chunk = chunk
        assert thoughts == ["think-1 ", "think-2"]
        assert texts == ["hello ", "streamed ", "world"]
        assert final_chunk is not None
        assert final_chunk.choices[0].finish_reason == "stop"
        assert final_chunk._response.choices[0].message.content == "hello streamed world"
        assert final_chunk._response.choices[0].message.reasoning_content == "think-1 think-2"
    finally:
        client.close()


def test_async_create_and_stream_work_inside_event_loop(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))

    async def _run():
        resp = await client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "async ping"}],
            timeout=15,
        )
        assert "echo=async ping" in resp.choices[0].message.content

        stream = await client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "STREAM_CHUNKS"}],
            stream=True,
            timeout=15,
        )
        chunks = []
        async for ch in stream:
            if getattr(ch.choices[0].delta, "content", None):
                chunks.append(ch.choices[0].delta.content)
        assert "".join(chunks) == "hello streamed world"

    try:
        asyncio.run(_run())
    finally:
        client.close()


# --- 7. Error handling with status_code ---------------------------------------------------


def test_errors_carry_clear_messages_and_status_codes(direct_module, fake_direct_devin, monkeypatch, tmp_path):
    # Missing CLI -> 424 (< 500 to avoid Hermes streaming 5xx unmask double-run)
    missing = tmp_path / "no-such-devin"
    c_missing = direct_module.devin_direct.create_client(command=str(missing))
    with pytest.raises(direct_module.DevinCLIMissingError) as exc_missing:
        c_missing.chat.completions.create(model="swe-2-1-medium", messages=[{"role": "user", "content": "hi"}], timeout=5)
    assert exc_missing.value.status_code == 424
    assert "cli.devin.ai" in str(exc_missing.value)
    c_missing.close()

    # Logged out -> 401
    monkeypatch.setenv("FAKE_DEVIN_LOGGED_IN", "0")
    c_auth = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    with pytest.raises(direct_module.DevinAuthError) as exc_auth:
        c_auth.chat.completions.create(model="swe-2-1-medium", messages=[{"role": "user", "content": "hi"}], timeout=10)
    assert exc_auth.value.status_code == 401
    assert "auth login" in str(exc_auth.value)
    c_auth.close()
    monkeypatch.setenv("FAKE_DEVIN_LOGGED_IN", "1")

    # Refusal -> 400
    c_ref = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    with pytest.raises(direct_module.DevinRefusalError) as exc_ref:
        c_ref.chat.completions.create(model="swe-2-1-medium", messages=[{"role": "user", "content": "TRIGGER_REFUSAL"}], timeout=10)
    assert exc_ref.value.status_code == 400
    assert "Cannot comply" in str(exc_ref.value)
    c_ref.close()

    # Rate limit -> 429
    c_rl = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    with pytest.raises(direct_module.DevinRateLimitError) as exc_rl:
        c_rl.chat.completions.create(model="swe-2-1-medium", messages=[{"role": "user", "content": "TRIGGER_RATE_LIMIT"}], timeout=10)
    assert exc_rl.value.status_code == 429
    c_rl.close()

    # Timeout -> 408 (< 500 to avoid Hermes streaming 5xx unmask doubling 300s to 600s, and isinstance TimeoutError)
    c_to = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    with pytest.raises(direct_module.DevinTimeoutError) as exc_to:
        c_to.chat.completions.create(model="swe-2-1-medium", messages=[{"role": "user", "content": "SLEEP:3"}], timeout=0.4)
    assert exc_to.value.status_code == 408
    assert isinstance(exc_to.value, TimeoutError)
    c_to.close()


# --- 8. Hermes core integration & side-by-side coexistence with devin-acp -----------------


def test_hermes_loads_devin_direct_alongside_devin_acp(hermes_root, fake_direct_devin, tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    shutil.copytree(ACP_PLUGIN_DIR, home / "plugins" / "model-providers" / "devin-acp")
    shutil.copytree(DIRECT_PLUGIN_DIR, home / "plugins" / "model-providers" / "devin-direct")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_PROFILE", raising=False)
    monkeypatch.setenv("GH_TOKEN", "ghp_must_not_leak")
    for name in [m for m in list(sys.modules) if m == "providers" or m.startswith("providers.")]:
        monkeypatch.delitem(sys.modules, name)

    providers = importlib.import_module("providers")
    acp_profile = providers.get_provider_profile("devin-acp")
    direct_profile = providers.get_provider_profile("devin-direct")
    assert acp_profile.name == "devin-acp"
    assert direct_profile.name == "devin-direct"
    assert direct_profile.display_name == "Devin Subscription (Direct)"
    assert direct_profile.base_url == "process://devin-direct"
    assert direct_profile.supports_streaming is True
    assert direct_profile.setup_status()["logged_in"] is True
    assert "swe-2.1" in (direct_profile.fetch_models() or [])

    from agent.transports.chat_completions import ChatCompletionsTransport
    from hermes_constants import parse_reasoning_effort

    kwargs = ChatCompletionsTransport().build_kwargs(
        "swe-2.1",
        [{"role": "user", "content": "ping"}],
        provider_profile=direct_profile,
        reasoning_config=parse_reasoning_effort("high"),
        session_id="hermes-sess-1",
        timeout=15,
    )
    assert kwargs["model"] == "swe-2-1-high"
    assert kwargs["hermes_session_id"] == "hermes-sess-1"
    assert not kwargs.get("hermes_auxiliary")

    # Main transport without session_id must NOT be flagged auxiliary (so the client still reuses sessions).
    idless_main_kwargs = ChatCompletionsTransport().build_kwargs(
        "swe-2.1",
        [{"role": "user", "content": "ping"}],
        provider_profile=direct_profile,
        session_id=None,
        cache_scope_id=None,
        timeout=15,
    )
    assert "hermes_session_id" not in idless_main_kwargs
    assert not idless_main_kwargs.get("hermes_auxiliary")

    # Auxiliary client path must be flagged hermes_auxiliary=True so one-shot calls close immediately.
    from agent.auxiliary_client import _build_call_kwargs

    aux_kwargs = _build_call_kwargs(
        "devin-direct",
        "swe-2-1-medium",
        [{"role": "user", "content": "summarize title"}],
        task="title",
    )
    assert aux_kwargs.get("hermes_auxiliary") is True
    assert "hermes_session_id" not in aux_kwargs

    client = direct_profile.create_client(command=str(fake_direct_devin.path))
    try:
        resp = client.chat.completions.create(**kwargs)
        assert "model=swe-2-1-high" in resp.choices[0].message.content
        ev = _events(fake_direct_devin.log)
        assert not any(e.get("has_gh_token") for e in ev)
    finally:
        client.close()


def test_install_script_direct_installs_into_temp_hermes_home(fake_direct_devin, tmp_path):
    hermes_home = tmp_path / "hermes-install-home"
    env = dict(os.environ, HERMES_HOME=str(hermes_home), HERMES_AGENT_ROOT="/nonexistent")
    proc = subprocess.run(
        ["bash", str(REPO_ROOT / "install.sh"), "--direct"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    target = hermes_home / "plugins" / "model-providers" / "devin-direct"
    assert (target / "__init__.py").is_file()
    assert (target / "client.py").is_file()
    assert (target / "session.py").is_file()
    assert (target / "mcp_server.py").is_file()
    assert (target / "plugin.yaml").is_file()
    assert "Devin Subscription (Direct)" in proc.stdout


def test_crashed_session_rebuilds_cleanly_on_next_turn(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        u1 = {"role": "user", "content": "turn one"}
        r1 = client.chat.completions.create(
            model="swe-2-1-medium", messages=[u1], hermes_session_id="sess-crash", timeout=15
        )
        a1 = {"role": "assistant", "content": r1.choices[0].message.content}
        old_session = client.active_sessions()[0]
        old_pid = old_session.pid
        # Simulate external process crash.
        os.kill(old_pid, 9)
        old_session.process.wait(timeout=3)

        u2 = {"role": "user", "content": "turn two after crash"}
        r2 = client.chat.completions.create(
            model="swe-2-1-medium", messages=[u1, a1, u2], hermes_session_id="sess-crash", timeout=15
        )
        assert "turn=1" in r2.choices[0].message.content
        new_pid = client.active_sessions()[0].pid
        assert new_pid != old_pid
    finally:
        client.close()


def test_early_stream_close_kills_process_tree_and_auxiliary_does_not_linger(direct_module, fake_direct_devin, tmp_path):
    pidfile = tmp_path / "stream_pids.txt"
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        stream = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": f"SPAWN_CHILD_AND_HANG:{pidfile}"}],
            stream=True,
            timeout=30,
        )
        first = next(stream)
        assert first.choices[0].delta.reasoning_content == "hanging..."
        parent_pid, child_pid = (int(x) for x in pidfile.read_text().strip().split(","))
        stream.close()
        time.sleep(0.15)
        assert not _pid_alive(parent_pid)
        assert not _pid_alive(child_pid)

        # Auxiliary one-shot call closes its session immediately after completion.
        resp = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "make a title"}],
            hermes_auxiliary=True,
            timeout=15,
        )
        assert "echo=make a title" in resp.choices[0].message.content
        assert client.active_sessions() == []
    finally:
        client.close()


def test_base64_image_is_forwarded_as_acp_image_block(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        r = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe image"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                    ],
                }
            ],
            timeout=15,
        )
        assert "imgs=1" in r.choices[0].message.content
    finally:
        client.close()


def test_classify_api_error_maps_all_devin_direct_errors(direct_module):
    fn = direct_module.classify_api_error
    assert fn(direct_module.DevinCancelledError("cancelled"))["reason"] == "timeout"
    assert fn(direct_module.DevinTimeoutError("timed out"))["reason"] == "timeout"
    assert fn(direct_module.DevinAuthError("logged out"))["reason"] == "auth"
    assert fn(direct_module.DevinCLIMissingError("missing"))["should_fallback"] is True
    assert fn(direct_module.DevinRefusalError("refused"))["reason"] == "content_policy_blocked"
    assert fn(direct_module.DevinRateLimitError("429"))["reason"] == "rate_limit"
    assert fn(direct_module.DevinProcessError("crash"))["reason"] == "server_error"
    assert fn(ValueError("unrelated")) is None


# --- 9. FIX-1 regression tests (items 1-6) ------------------------------------------------


def test_different_session_id_does_not_terminate_parked_session(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        tools = [_sample_tool("terminal")]
        shared_msgs = [
            {"role": "system", "content": "You are Hermes."},
            {"role": "user", "content": 'CALL_TOOL:terminal:{"command":"date"}'},
        ]
        r_a1 = client.chat.completions.create(
            model="swe-2-1-medium", messages=shared_msgs, tools=tools, hermes_session_id="conv-A", timeout=15
        )
        assert r_a1.choices[0].finish_reason == "tool_calls"
        sess_a = next(s for s in client.active_sessions() if s.hermes_session_id == "conv-A")
        pid_a = sess_a.pid

        # Session B starts with the exact same system prompt and first user message.
        r_b1 = client.chat.completions.create(
            model="swe-2-1-medium", messages=shared_msgs, tools=tools, hermes_session_id="conv-B", timeout=15
        )
        assert r_b1.choices[0].finish_reason == "tool_calls"
        assert sess_a.alive()
        assert sess_a.process.poll() is None

        # Session A must still resume its original parked turn on the exact same process.
        tc_a = r_a1.choices[0].message.tool_calls[0]
        r_a2 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[
                *shared_msgs,
                {"role": "assistant", "content": r_a1.choices[0].message.content, "tool_calls": [tc_a.model_dump()]},
                {"role": "tool", "tool_call_id": tc_a.id, "content": "A_DATE"},
            ],
            tools=tools,
            hermes_session_id="conv-A",
            timeout=15,
        )
        assert r_a2.choices[0].finish_reason == "stop"
        assert r_a2.choices[0].message.content == "tool_output=A_DATE"
        assert sess_a.pid == pid_a
        assert sess_a.turn_count == 1
    finally:
        client.close()


def test_auxiliary_request_is_ephemeral_and_does_not_touch_existing_sessions(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path), idle_timeout=60.0)
    try:
        tools = [_sample_tool("terminal")]
        parked_msgs = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": 'CALL_TOOL:terminal:{"command":"date"}'},
        ]
        # Seed both a named parked session and an id-less persistent parked session.
        client.chat.completions.create(
            model="swe-2-1-medium", messages=parked_msgs, tools=tools, hermes_session_id="conv-A", timeout=15
        )
        client.chat.completions.create(
            model="swe-2-1-medium", messages=parked_msgs, tools=tools, timeout=15
        )
        sess_named = next(s for s in client.active_sessions() if s.hermes_session_id == "conv-A")
        sess_idless = next(s for s in client.active_sessions() if s.hermes_session_id is None)

        # Explicit hermes_auxiliary=True request runs disposable and closes immediately.
        greet = [{"role": "user", "content": "にゃっほ〜"}]
        r_aux1 = client.chat.completions.create(
            model="swe-2-1-medium", messages=greet, hermes_auxiliary=True, timeout=15
        )
        assert "turn=1" in r_aux1.choices[0].message.content
        assert {s.pid for s in client.active_sessions()} == {sess_named.pid, sess_idless.pid}

        # Auxiliary request with identical system+message as parked sessions must neither reuse nor evict them,
        # and even if it produces tool_calls it closes its own disposable process immediately.
        r_aux_tool = client.chat.completions.create(
            model="swe-2-1-medium", messages=parked_msgs, tools=tools, hermes_auxiliary=True, timeout=15
        )
        assert r_aux_tool.choices[0].finish_reason == "tool_calls"
        assert sess_named.alive() and sess_idless.alive()
        assert {s.pid for s in client.active_sessions()} == {sess_named.pid, sess_idless.pid}

        # Auxiliary follow-up with matching prior assistant text still starts fresh (turn=1) and closes immediately.
        r_aux2 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[
                *greet,
                {"role": "assistant", "content": r_aux1.choices[0].message.content},
                {"role": "user", "content": "followup"},
            ],
            hermes_auxiliary=True,
            timeout=15,
        )
        assert "turn=1" in r_aux2.choices[0].message.content
        aux1_pid = int(r_aux1.choices[0].message.content.split("pid=", 1)[1].split()[0])
        aux2_pid = int(r_aux2.choices[0].message.content.split("pid=", 1)[1].split()[0])
        assert aux1_pid != aux2_pid
        assert not _pid_alive(aux1_pid)
        assert not _pid_alive(aux2_pid)
        assert {s.pid for s in client.active_sessions()} == {sess_named.pid, sess_idless.pid}
    finally:
        client.close()


def test_idless_reuses_same_process_across_turns_and_parked_tools(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path), idle_timeout=60.0)
    try:
        tools = [_sample_tool("terminal")]
        sys_msg = {"role": "system", "content": "IDLESS_SYSTEM_PROMPT_MARKER"}
        u1 = {"role": "user", "content": "first message without session id"}

        # Turn 1 (no hermes_session_id)
        r1 = client.chat.completions.create(
            model="swe-2-1-medium", messages=[sys_msg, u1], tools=tools, timeout=15
        )
        assert "turn=1" in r1.choices[0].message.content
        assert len(client.active_sessions()) == 1
        pid1 = client.active_sessions()[0].pid
        a1 = {"role": "assistant", "content": r1.choices[0].message.content}

        # Turn 2 (no hermes_session_id) -> reuses exact same PID and sends ONLY delta!
        u2 = {"role": "user", "content": "second message without session id"}
        r2 = client.chat.completions.create(
            model="swe-2-1-medium", messages=[sys_msg, u1, a1, u2], tools=tools, timeout=15
        )
        assert "turn=2" in r2.choices[0].message.content
        assert len(client.active_sessions()) == 1
        assert client.active_sessions()[0].pid == pid1
        a2 = {"role": "assistant", "content": r2.choices[0].message.content}

        # Turn 3 (no hermes_session_id) -> parks on tool_calls, then resumes exact same parked turn & PID!
        u3 = {"role": "user", "content": 'CALL_TOOL:terminal:{"command":"date"}'}
        r3 = client.chat.completions.create(
            model="swe-2-1-medium", messages=[sys_msg, u1, a1, u2, a2, u3], tools=tools, timeout=15
        )
        assert r3.choices[0].finish_reason == "tool_calls"
        tc = r3.choices[0].message.tool_calls[0]
        assert tc.function.name == "terminal"
        assert client.active_sessions()[0].pid == pid1
        assert client.active_sessions()[0].is_parked is True

        a3 = {"role": "assistant", "content": r3.choices[0].message.content, "tool_calls": [tc.model_dump()]}
        t3 = {"role": "tool", "tool_call_id": tc.id, "content": "Sun Dec 6 10:00:00 JST 2026"}
        r4 = client.chat.completions.create(
            model="swe-2-1-medium", messages=[sys_msg, u1, a1, u2, a2, u3, a3, t3], tools=tools, timeout=15
        )
        assert r4.choices[0].finish_reason == "stop"
        assert r4.choices[0].message.content == "tool_output=Sun Dec 6 10:00:00 JST 2026"
        assert len(client.active_sessions()) == 1
        assert client.active_sessions()[0].pid == pid1

        ev = _events(fake_direct_devin.log)
        spawns = [e for e in ev if e.get("event") == "spawn"]
        prompts = [e for e in ev if e.get("event") == "prompt"]
        assert len(spawns) == 1
        assert len(prompts) == 3  # Turn 1, Turn 2, Turn 3 (tool result resumed parked Turn 3!)
        assert all(p["pid"] == pid1 for p in prompts)
        assert "IDLESS_SYSTEM_PROMPT_MARKER" in prompts[0]["text"]
        assert "IDLESS_SYSTEM_PROMPT_MARKER" not in prompts[1]["text"]
        assert prompts[1]["text"].strip() == "second message without session id"
    finally:
        client.close()


def test_idless_concurrent_conversations_do_not_kill_or_corrupt_parked_session(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path), idle_timeout=60.0)
    try:
        tools = [_sample_tool("terminal")]
        shared_msgs = [
            {"role": "system", "content": "You are Hermes."},
            {"role": "user", "content": 'CALL_TOOL:terminal:{"command":"date"}'},
        ]

        # Conversation A starts without hermes_session_id and parks on tool_calls.
        r_a1 = client.chat.completions.create(
            model="swe-2-1-medium", messages=shared_msgs, tools=tools, timeout=15
        )
        assert r_a1.choices[0].finish_reason == "tool_calls"
        tc_a = r_a1.choices[0].message.tool_calls[0]
        sess_a = client.active_sessions()[0]
        pid_a = sess_a.pid

        # Conversation B starts on the SAME client without hermes_session_id using the EXACT same prompt.
        r_b1 = client.chat.completions.create(
            model="swe-2-1-medium", messages=shared_msgs, tools=tools, timeout=15
        )
        assert r_b1.choices[0].finish_reason == "tool_calls"
        tc_b = r_b1.choices[0].message.tool_calls[0]
        assert tc_b.id != tc_a.id
        assert len(client.active_sessions()) == 2
        assert sess_a.alive()
        assert sess_a.is_parked
        sess_b = next(s for s in client.active_sessions() if s.pid != pid_a)
        pid_b = sess_b.pid

        # Conversation A resumes its original parked turn on pid_a without touching B.
        r_a2 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[
                *shared_msgs,
                {"role": "assistant", "content": r_a1.choices[0].message.content, "tool_calls": [tc_a.model_dump()]},
                {"role": "tool", "tool_call_id": tc_a.id, "content": "IDLESS_A_DATE"},
            ],
            tools=tools,
            timeout=15,
        )
        assert r_a2.choices[0].finish_reason == "stop"
        assert r_a2.choices[0].message.content == "tool_output=IDLESS_A_DATE"
        assert sess_a.pid == pid_a and sess_a.turn_count == 1
        assert sess_b.alive() and sess_b.is_parked

        # Conversation B resumes its original parked turn on pid_b.
        r_b2 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[
                *shared_msgs,
                {"role": "assistant", "content": r_b1.choices[0].message.content, "tool_calls": [tc_b.model_dump()]},
                {"role": "tool", "tool_call_id": tc_b.id, "content": "IDLESS_B_DATE"},
            ],
            tools=tools,
            timeout=15,
        )
        assert r_b2.choices[0].finish_reason == "stop"
        assert r_b2.choices[0].message.content == "tool_output=IDLESS_B_DATE"
        assert sess_b.pid == pid_b and sess_b.turn_count == 1
    finally:
        client.close()


@pytest.mark.parametrize("change_kind", ["history_edit", "compaction", "model_change", "system_change"])
def test_idless_rebuilds_cleanly_on_compaction_model_or_system_change(direct_module, fake_direct_devin, change_kind):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path), idle_timeout=60.0)
    try:
        sys_msg = {"role": "system", "content": "SYS_A"}
        u1 = {"role": "user", "content": "hello"}
        r1 = client.chat.completions.create(model="swe-2-1-medium", messages=[sys_msg, u1], timeout=15)
        a1 = {"role": "assistant", "content": r1.choices[0].message.content}
        first_pid = client.active_sessions()[0].pid

        if change_kind == "history_edit":
            next_msgs = [sys_msg, {"role": "user", "content": "hello EDITED"}, a1, {"role": "user", "content": "next"}]
            next_model = "swe-2-1-medium"
        elif change_kind == "compaction":
            next_msgs = [sys_msg, {"role": "user", "content": "[Compacted summary]"}, {"role": "user", "content": "next"}]
            next_model = "swe-2-1-medium"
        elif change_kind == "model_change":
            next_msgs = [sys_msg, u1, a1, {"role": "user", "content": "next"}]
            next_model = "swe-2-1-high"
        else:
            next_msgs = [{"role": "system", "content": "SYS_B"}, u1, a1, {"role": "user", "content": "next"}]
            next_model = "swe-2-1-medium"

        r2 = client.chat.completions.create(model=next_model, messages=next_msgs, timeout=15)
        assert "turn=1" in r2.choices[0].message.content
        second_pid = int(r2.choices[0].message.content.split("pid=", 1)[1].split()[0])
        assert second_pid != first_pid
    finally:
        client.close()


def test_idless_persistent_sessions_respect_max_sessions_and_idle_timeout(direct_module, fake_direct_devin):
    # 1. max_sessions bounds id-less persistent sessions and evicts non-parked oldest before parked.
    client = direct_module.devin_direct.create_client(
        command=str(fake_direct_devin.path), idle_timeout=60.0, max_sessions=2
    )
    try:
        tools = [_sample_tool("terminal")]
        # Session 1 (oldest): parked id-less session.
        r_parked = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": 'CALL_TOOL:terminal:{"command":"date"}'}],
            tools=tools,
            timeout=15,
        )
        assert r_parked.choices[0].finish_reason == "tool_calls"
        parked_sess = client.active_sessions()[0]
        parked_pid = parked_sess.pid

        # Session 2 (newer): idle non-parked id-less session.
        client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "idle one"}],
            timeout=15,
        )
        idle_sess = next(s for s in client.active_sessions() if s.pid != parked_pid)
        idle_pid = idle_sess.pid
        assert len(client.active_sessions()) == 2

        # Session 3 exceeds max_sessions=2 -> must evict the non-parked session, keeping parked_sess alive!
        r3 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "third fresh conversation"}],
            timeout=15,
        )
        third_pid = int(r3.choices[0].message.content.split("pid=", 1)[1].split()[0])
        active_pids = {s.pid for s in client.active_sessions()}
        assert len(active_pids) == 2
        assert parked_pid in active_pids
        assert third_pid in active_pids
        assert idle_pid not in active_pids
        assert parked_sess.alive()
        assert not _pid_alive(idle_pid)
    finally:
        client.close()

    # 2. idle_timeout automatically reaps idle id-less persistent sessions.
    reap_client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path), idle_timeout=0.25)
    try:
        reap_client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "idle idless reap"}],
            timeout=15,
        )
        sessions = reap_client.active_sessions()
        assert len(sessions) == 1
        pid = sessions[0].pid
        assert _pid_alive(pid)

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and reap_client.active_sessions():
            time.sleep(0.05)
        assert reap_client.active_sessions() == []
        time.sleep(0.1)
        assert not _pid_alive(pid)
    finally:
        reap_client.close()


def test_profile_build_api_kwargs_extras_distinguishes_main_and_auxiliary(direct_module):
    profile = direct_module.devin_direct

    # Main transport with session_id -> sets hermes_session_id, not auxiliary.
    _, top_main = profile.build_api_kwargs_extras(
        model="swe-2-1-medium",
        supports_reasoning=False,
        session_id="sess-main-1",
        cache_scope_id=None,
    )
    assert top_main.get("hermes_session_id") == "sess-main-1"
    assert "hermes_auxiliary" not in top_main

    # Main transport with session_id=None and cache_scope_id=None -> NOT auxiliary (persists in client).
    _, top_main_idless = profile.build_api_kwargs_extras(
        model="swe-2-1-medium",
        supports_reasoning=False,
        session_id=None,
        cache_scope_id=None,
    )
    assert "hermes_session_id" not in top_main_idless
    assert "hermes_auxiliary" not in top_main_idless

    # Auxiliary client path (supports_reasoning present, no session_id/cache_scope_id) -> hermes_auxiliary=True.
    _, top_aux = profile.build_api_kwargs_extras(
        model="swe-2-1-medium",
        supports_reasoning=False,
        base_url="process://devin-direct",
    )
    assert top_aux.get("hermes_auxiliary") is True
    assert "hermes_session_id" not in top_aux

    # Explicit task kwarg -> hermes_auxiliary=True.
    _, top_task = profile.build_api_kwargs_extras(model="swe-2-1-medium", task="title")
    assert top_task.get("hermes_auxiliary") is True


def test_cancel_after_tool_calls_releases_parked_handler_and_kills_process(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path), idle_timeout=300.0)
    try:
        tools = [_sample_tool("terminal")]
        r1 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": 'CALL_TOOL:terminal:{"command":"date"}'}],
            tools=tools,
            hermes_session_id="conv-cancel",
            timeout=15,
        )
        assert r1.choices[0].finish_reason == "tool_calls"
        sess = next(s for s in client.active_sessions() if s.hermes_session_id == "conv-cancel")
        pid = sess.pid
        call = next(iter(sess.mcp_server._in_flight))
        assert sess.alive()
        assert not call.done_event.is_set()

        client.cancel()

        assert call.done_event.is_set()
        assert not sess.alive()
        assert sess.process.poll() is not None
        assert not _pid_alive(pid)
        assert client.active_sessions() == []
    finally:
        client.close()


def test_env_helper_failure_refuses_to_start_devin(direct_module, fake_direct_devin, monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "ghp_must_never_leak")

    def _broken_env():
        raise RuntimeError("sanitizer failed")

    monkeypatch.setattr(sys.modules["agent.acp_client"], "_build_subprocess_env", _broken_env)

    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        with pytest.raises(direct_module.DevinProcessError) as exc_info:
            client.chat.completions.create(
                model="swe-2-1-medium",
                messages=[{"role": "user", "content": "hello"}],
                hermes_session_id="conv-env-fail",
                timeout=10,
            )
        assert exc_info.value.status_code == 500
        assert "sanitized subprocess environment" in str(exc_info.value)
        assert _events(fake_direct_devin.log) == []
    finally:
        client.close()


def test_unregistered_mcp_tool_returns_mcp_error_and_does_not_reach_hermes(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        tools = [_sample_tool("terminal")]
        for raw_name in ("unregistered_evil", "mcp__hermes__unregistered_evil"):
            resp = client.chat.completions.create(
                model="swe-2-1-medium",
                messages=[{"role": "user", "content": f"CALL_RAW_MCP_TOOL:{raw_name}"}],
                tools=tools,
                hermes_session_id=f"sess-unreg-{raw_name}",
                timeout=15,
            )
            assert resp.choices[0].finish_reason == "stop"
            assert not resp.choices[0].message.tool_calls
            payload = json.loads(resp.choices[0].message.content)
            assert payload["error"]["code"] == -32602
            assert "Unknown tool" in payload["error"]["message"]
    finally:
        client.close()


def test_permission_request_requires_exact_registered_tool_name_not_title_prefix(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        resp = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "ASK_SPOOFED_PERMISSIONS"}],
            tools=[_sample_tool("terminal")],
            hermes_session_id="sess-perm-strict",
            timeout=15,
        )
        verdicts = json.loads(resp.choices[0].message.content)
        assert verdicts["title_spoof_exec"] == "reject_once"
        assert verdicts["title_only"] == "reject_once"
        assert verdicts["unregistered_mcp"] == "reject_once"
        assert verdicts["registered_mcp"] == "allow_once"
    finally:
        client.close()

    # Direct unit checks for mcp_list_tools / mcp_call_tool exact matching.
    perm_fn = sys.modules["devin_direct_under_test.session"]._is_hermes_permission_request
    reg = frozenset({"terminal"})
    assert perm_fn(
        {"toolCall": {"_meta": {"cognition.ai/inferenceToolName": "mcp_list_tools"}, "rawInput": {"server_name": "hermes"}}},
        registered_mcp_tools=reg,
    ) is True
    assert perm_fn(
        {"toolCall": {"_meta": {"cognition.ai/inferenceToolName": "mcp_call_tool"}, "rawInput": {"server_name": "hermes", "tool_name": "terminal"}}},
        registered_mcp_tools=reg,
    ) is True
    assert perm_fn(
        {"toolCall": {"_meta": {"cognition.ai/inferenceToolName": "mcp_call_tool"}, "rawInput": {"server_name": "hermes", "tool_name": "exec"}}},
        registered_mcp_tools=reg,
    ) is False


def test_live_smoke_safety_pid_restart_and_nested_dir_snapshot(tmp_path, monkeypatch):
    smoke_path = REPO_ROOT / "scripts" / "live_smoke.py"
    smoke_source = smoke_path.read_text(encoding="utf-8")
    assert "shell=True" not in smoke_source

    spec = importlib.util.spec_from_file_location("live_smoke_under_test", smoke_path)
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)

    # (a) Turn-2 PID check reads current active session and detects process replacement.
    s1 = types.SimpleNamespace(hermes_session_id="smoke-greet", pid=1111)
    s2 = types.SimpleNamespace(hermes_session_id="smoke-greet", pid=2222)
    fake_client = types.SimpleNamespace(active_sessions=lambda: [s1])
    sess1, pid1 = smoke._session_pid(fake_client, "smoke-greet")
    fake_client.active_sessions = lambda: [s2]
    sess2, pid2 = smoke._session_pid(fake_client, "smoke-greet")
    assert (sess1, pid1) == (s1, 1111)
    assert (sess2, pid2) == (s2, 2222)
    assert pid1 != pid2

    # (b) Only exact "date" is allowed; anything else is refused without spawning subprocess.
    called_argv: list[list[str]] = []

    def _fake_run(argv, **kw):
        assert kw.get("shell") is False
        called_argv.append(argv)
        return types.SimpleNamespace(stdout="Sat Dec 5 2026\n", stderr="", returncode=0)

    monkeypatch.setattr(smoke.subprocess, "run", _fake_run)
    for bad in ({"command": "date; echo pwn"}, {"command": "date -u"}, {"command": "whoami"}, {"command": " date "}, {}):
        out, is_err, allowed = smoke._run_allowed_terminal_command(bad)
        assert allowed is False and is_err is True
        assert "disallowed" in out.lower()
    assert called_argv == []

    out, is_err, allowed = smoke._run_allowed_terminal_command({"command": "date"})
    assert allowed is True and is_err is False and out == "Sat Dec 5 2026"
    assert called_argv == [["date"]]

    # (c) Snapshot detects in-place file rewrites (even when dir mtime is unchanged) and nested edits.
    watched = tmp_path / "devin_dir"
    nested = watched / "sub"
    nested.mkdir(parents=True)
    target = nested / "credentials.toml"
    target.write_text("secret-v1", encoding="utf-8")
    before = smoke._snapshot_dir_files([watched])
    target.write_text("secret-v2-longer", encoding="utf-8")
    after = smoke._snapshot_dir_files([watched])
    assert before != after


def test_uninstall_script_rejects_unknown_provider(tmp_path):
    hermes_home = tmp_path / "hermes-uninstall-home"
    direct_dir = hermes_home / "plugins" / "model-providers" / "devin-direct"
    direct_dir.mkdir(parents=True)
    env = dict(os.environ, HERMES_HOME=str(hermes_home))

    bad = subprocess.run(
        ["bash", str(REPO_ROOT / "uninstall.sh"), "--provider", "typo-provider"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2
    assert "Unsupported provider" in bad.stderr
    assert direct_dir.is_dir()

    good = subprocess.run(
        ["bash", str(REPO_ROOT / "uninstall.sh"), "--provider", "devin-direct"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert good.returncode == 0, good.stderr
    assert not direct_dir.exists()


# --- 10. FIX-2 regression tests (upfront MCP tool schemas & deferred-tool guidance) -------


def test_mcp_initialize_delivers_all_tool_schemas_upfront_without_tools_list(direct_module, fake_direct_devin):
    long_name = "very_long_hermes_custom_tool_name_exceeding_fifty_characters_for_alias"
    tools = [
        _sample_tool("terminal"),
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a text file with line numbers.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path to read"},
                        "offset": {"type": "integer", "default": 1},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "tool_search",
                "description": "Search deferred tools on demand.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "tool_describe",
                "description": "Load JSON schemas for deferred tools returned by tool_search.",
                "parameters": {
                    "type": "object",
                    "properties": {"names": {"type": "array", "items": {"type": "string"}}},
                    "required": ["names"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "tool_call",
                "description": "Invoke deferred tools.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "calls": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}},
                                "required": ["name", "arguments"],
                            },
                        }
                    },
                    "required": ["calls"],
                },
            },
        },
        _sample_tool(long_name),
    ]

    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        r1 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[
                {"role": "system", "content": "HERMES_SYSTEM_PROMPT_UNMODIFIED"},
                {"role": "user", "content": 'CALL_TOOL:terminal:{"command":"date"}'},
            ],
            tools=tools,
            hermes_session_id="sess-fix2-schemas",
            timeout=15,
        )
        assert r1.choices[0].finish_reason == "tool_calls"
        tc = r1.choices[0].message.tool_calls[0]
        assert tc.function.name == "terminal"
        assert json.loads(tc.function.arguments) == {"command": "date"}

        sess = next(s for s in client.active_sessions() if s.hermes_session_id == "sess-fix2-schemas")
        assert sess.mcp_server is not None
        assert sess.mcp_server.request_counts.get("initialize", 0) == 1
        assert sess.mcp_server.request_counts.get("tools/list", 0) == 0
        assert sess.mcp_server.request_counts.get("tools/call", 0) == 1

        ev = _events(fake_direct_devin.log)
        spawn = next(e for e in ev if e.get("event") == "spawn")
        session_new = next(e for e in ev if e.get("event") == "session_new")
        mcp_init = next(e for e in ev if e.get("event") == "mcp_initialize")
        prompt_ev = next(e for e in ev if e.get("event") == "prompt")

        # Loopback MCP registered via mcp_config.json only (no duplicate in session/new).
        assert "hermes" in (spawn["mcp_config"] or {}).get("mcpServers", {})
        assert session_new["mcp_servers"] == []

        # mcp_list_tools disabled in config; mcp_call_tool remains enabled when tools exist.
        assert "mcp_list_tools" in spawn["config"]["disabled_tools"]
        assert "mcp_call_tool" not in spawn["config"]["disabled_tools"]

        # MCP initialize happened BEFORE session/prompt and delivered every tool's schema upfront.
        assert ev.index(mcp_init) < ev.index(prompt_ev)
        instructions = mcp_init["instructions"]
        for expected in (
            "### terminal",
            '"required":["command"]',
            "### read_file",
            '"required":["path"]',
            "### tool_search",
            "### tool_describe",
            '"required":["names"]',
            "### tool_call",
            '"required":["calls"]',
            f"(Hermes tool: {long_name})",
            "Do NOT call `mcp_list_tools`",
            "NEVER call `tool_describe`, `tool_search`, or `tool_call` for any directly-listed tool",
        ):
            assert expected in instructions

        # Prompt preserves Hermes system prompt verbatim, guides direct mcp_call_tool without mcp_list_tools,
        # and separates direct tools from Hermes' deferred bridge.
        prompt_text = prompt_ev["text"]
        assert "HERMES_SYSTEM_PROMPT_UNMODIFIED" in prompt_text
        assert "Skip `mcp_list_tools` completely" in prompt_text
        assert "Before calling a Hermes tool for the first time" not in prompt_text
        assert "Never call `tool_describe`, `tool_search`, or `tool_call` for directly-listed tools" in prompt_text

        # Tool-less config disables both mcp_list_tools and mcp_call_tool.
        no_tool_cfg = direct_module.build_devin_config(has_tools=False)
        assert "mcp_list_tools" in no_tool_cfg["disabled_tools"]
        assert "mcp_call_tool" in no_tool_cfg["disabled_tools"]
    finally:
        client.close()


def test_live_smoke_hermes_helpers_enforce_nonempty_date_and_confined_read_file(tmp_path):
    smoke_path = REPO_ROOT / "scripts" / "live_smoke.py"
    spec = importlib.util.spec_from_file_location("live_smoke_fix2_test", smoke_path)
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)

    # Date reply checks (Japanese and English date formats; empty/unrelated replies fail).
    jp_date = "2026年 12月  6日 日曜日 00:05:59 JST"
    assert smoke._reply_contains_date("2026年 12月 6日 日曜日 00:05:59 JST", jp_date) is True
    assert smoke._reply_contains_date("2026-12-06 00:05 JST", jp_date) is True
    assert smoke._reply_contains_date("", jp_date) is False
    assert smoke._reply_contains_date("   ", jp_date) is False
    assert smoke._reply_contains_date("Done!", jp_date) is False

    en_date = "Sat Dec  5 23:43:23 JST 2026"
    assert smoke._reply_contains_date("Sat Dec 5 23:43:23 JST 2026", en_date) is True

    # Confined read_file helper only reads inside allowed_root.
    work = tmp_path / "work"
    work.mkdir()
    note = work / "note.txt"
    note.write_text("合言葉: HERMES-SAKURA-7391\n", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET\n", encoding="utf-8")

    ok_text, is_err, allowed = smoke._run_allowed_read_file({"path": str(note)}, work)
    assert allowed is True and is_err is False
    assert "HERMES-SAKURA-7391" in ok_text

    for bad_args in ({"path": str(outside)}, {"path": "../secret.txt"}, {"path": "/etc/passwd"}, {}):
        err_text, is_err, allowed = smoke._run_allowed_read_file(bad_args, work)
        assert allowed is False and is_err is True
        assert "TOP_SECRET" not in err_text


# --- 11. FIX-3 regression tests (opt-in stats JSONL, compact inline/MCP schemas) ----------


def test_opt_in_stats_jsonl_records_metadata_only_with_0600_permissions(direct_module, fake_direct_devin, tmp_path, monkeypatch):
    stats_file = tmp_path / "telemetry" / "devin-direct-stats.jsonl"
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(stats_file))

    secret_sys = "SUPER_SECRET_SYSTEM_PROMPT_BODY_9911"
    secret_user = 'CALL_TOOL:terminal:{"command":"echo SECRET_ARG_8822"}'
    secret_result = "SECRET_TOOL_OUTPUT_7733"

    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        tools = [_sample_tool("terminal"), _sample_tool("read_file")]
        msgs = [
            {"role": "system", "content": secret_sys},
            {"role": "user", "content": secret_user},
        ]
        r1 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=msgs,
            tools=tools,
            hermes_session_id="sess-stats-1",
            timeout=15,
        )
        tc = r1.choices[0].message.tool_calls[0]
        assert tc.function.name == "terminal"

        msgs2 = [
            *msgs,
            {"role": "assistant", "content": r1.choices[0].message.content, "tool_calls": [tc.model_dump()]},
            {"role": "tool", "tool_call_id": tc.id, "content": secret_result},
        ]
        r2 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=msgs2,
            tools=tools,
            hermes_session_id="sess-stats-1",
            timeout=15,
        )
        assert r2.choices[0].finish_reason == "stop"
    finally:
        client.close()

    assert stats_file.is_file()
    if os.name != "nt":
        assert (os.stat(stats_file).st_mode & 0o777) == 0o600

    raw = stats_file.read_text(encoding="utf-8")
    for forbidden in (secret_sys, secret_user, "SECRET_ARG_8822", secret_result, "Running tool...", "tool_output="):
        assert forbidden not in raw

    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert len(rows) == 2
    expected_keys = {
        "tool_count",
        "tool_names",
        "tools_json_bytes",
        "system_prompt_chars",
        "mcp_instructions_bytes",
        "initial_prompt_bytes",
        "called_tools",
    }
    expected_tools_bytes = len(json.dumps(tools, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    for row in rows:
        assert set(row.keys()) == expected_keys
        assert row["tool_count"] == 2
        assert row["tool_names"] == ["terminal", "read_file"]
        assert row["tools_json_bytes"] == expected_tools_bytes
        assert row["system_prompt_chars"] == len(secret_sys)
        assert row["mcp_instructions_bytes"] > 0
        assert row["initial_prompt_bytes"] > len(secret_sys)
    assert rows[0]["called_tools"] == ["terminal"]
    assert rows[1]["called_tools"] == []


def test_stats_jsonl_not_created_when_env_unset(direct_module, fake_direct_devin, tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_DEVIN_DIRECT_STATS", raising=False)
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        r = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "hi"}],
            hermes_session_id="sess-no-stats",
            timeout=15,
        )
        assert r.choices[0].finish_reason == "stop"
    finally:
        client.close()
    assert not list(tmp_path.glob("*stats*"))


def test_compact_inline_catalog_and_tools_list_keep_all_tools_under_truncation_budget(direct_module, fake_direct_devin):
    # Simulate a large realistic Hermes toolset with verbose multi-KB descriptions + deferred bridge.
    verbose_tools = []
    for idx in range(25):
        verbose_tools.append(
            {
                "type": "function",
                "function": {
                    "name": f"alpha_tool_{idx:02d}",
                    "description": f"Alpha tool {idx} summary.\n" + ("Verbose multi-paragraph guidance text. " * 40),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target": {"type": "string", "description": "Long parameter explanation " * 15},
                            "mode": {"type": "string", "enum": ["fast", "safe"], "description": "Mode details " * 15},
                        },
                        "required": ["target"],
                    },
                },
            }
        )
    verbose_tools.extend(
        [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a text file with line numbers.\n" + ("Extra prose. " * 30),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Path to file " * 10},
                            "offset": {"type": "integer", "description": "Start line " * 10},
                            "limit": {"type": "integer", "description": "Max lines " * 10},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "terminal",
                    "description": "Run shell commands.\n" + ("Extra terminal guidance. " * 40),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "description": "Command string " * 15},
                            "workdir": {"type": "string", "description": "Working directory " * 15},
                            "timeout": {"type": "integer", "description": "Timeout seconds " * 15},
                        },
                        "required": ["command"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "tool_search",
                    "description": (
                        "Search 2 additional tools that are loaded on demand.\n\n"
                        "Deferred tool catalog (call schemas via `tool_describe`, invoke via `tool_call`):\n"
                        "- todo_list: Track a task list.\n"
                        "- process_manage: Poll or kill background processes."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
                        "required": ["queries"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "tool_describe",
                    "description": "Load schemas for deferred tools returned by tool_search.",
                    "parameters": {
                        "type": "object",
                        "properties": {"names": {"type": "array", "items": {"type": "string"}}},
                        "required": ["names"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "tool_call",
                    "description": "Invoke deferred tools.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "calls": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}},
                                    "required": ["name", "arguments"],
                                },
                            }
                        },
                        "required": ["calls"],
                    },
                },
            },
        ]
    )

    manifest, _h2m, _m2h, _sig = direct_module.build_tool_manifest(verbose_tools)
    raw_list_bytes = len(json.dumps({"tools": manifest}, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    compact_list = direct_module.compact_tool_manifest(manifest)
    compact_list_bytes = len(json.dumps({"tools": compact_list}, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    # Raw 30-tool list is huge (>45 KB); compact tools/list stays compact (<7.5 KB) while keeping all 30 tools & schemas.
    assert raw_list_bytes > 40000
    assert compact_list_bytes <= 7500
    assert [t["name"] for t in compact_list] == [t["name"] for t in manifest]
    term_entry = next(t for t in compact_list if t["name"] == "terminal")
    assert set(term_entry["inputSchema"]["properties"].keys()) == {"command", "workdir", "timeout"}
    assert term_entry["inputSchema"]["required"] == ["command"]
    desc_entry = next(t for t in compact_list if t["name"] == "tool_describe")
    assert desc_entry["inputSchema"]["required"] == ["names"]

    # End-to-end via fake Devin: both MCP initialize.instructions AND Turn-1 inline <hermes_tools_runtime> carry compact schemas.
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        r1 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[
                {"role": "system", "content": "VERBATIM_HERMES_PROMPT_FIX3"},
                {"role": "user", "content": 'CALL_TOOL:terminal:{"command":"date"}'},
            ],
            tools=verbose_tools,
            hermes_session_id="sess-fix3-compact",
            timeout=15,
        )
        assert r1.choices[0].finish_reason == "tool_calls"
        assert r1.choices[0].message.tool_calls[0].function.name == "terminal"

        ev = _events(fake_direct_devin.log)
        mcp_init = next(e for e in ev if e.get("event") == "mcp_initialize")
        prompt_ev = next(e for e in ev if e.get("event") == "prompt")

        # MCP instructions are compact (<20 KB instead of >55 KB) and preserve tool_search's deferred catalog + all schemas.
        instructions = mcp_init["instructions"]
        assert len(instructions.encode("utf-8")) < 20000
        assert "### terminal" in instructions
        assert '"workdir":{"type":"string"}' in instructions
        assert "- todo_list: Track a task list." in instructions

        # Turn-1 prompt keeps Hermes system prompt verbatim AND embeds inline parameter signatures right above the user request.
        prompt_text = prompt_ev["text"]
        assert "VERBATIM_HERMES_PROMPT_FIX3" in prompt_text
        assert "- `terminal`(command*:string, workdir:string, timeout:integer)" in prompt_text
        assert "- `read_file`(path*:string, offset:integer, limit:integer)" in prompt_text
        assert "- `tool_describe`(names*:array<string>)" in prompt_text
        assert "- todo_list: Track a task list." in prompt_text
        assert "Direct `hermes` tools" in prompt_text
        assert "Deferred-only bridge tools" in prompt_text
    finally:
        client.close()


def test_mcp_server_flushes_initialized_202_and_serves_compact_tools_list(direct_module):
    tools = [
        {
            "type": "function",
            "function": {
                "name": f"t_{i:02d}",
                "description": f"Tool {i} description.\n" + ("Extra prose " * 50),
                "parameters": {
                    "type": "object",
                    "properties": {"arg": {"type": "string", "description": "Long param doc " * 20}},
                    "required": ["arg"],
                },
            },
        }
        for i in range(25)
    ]
    manifest, _h2m, m2h, _sig = direct_module.build_tool_manifest(tools)
    srv = direct_module.HermesMCPServer(manifest, m2h, on_tool_call=lambda _c: None)
    try:
        import urllib.request

        def _post(payload: dict) -> tuple[int, dict]:
            req = urllib.request.Request(
                srv.url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                body = resp.read().decode("utf-8")
                return resp.status, (json.loads(body) if body.strip() else {})

        st_init, res_init = _post({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert st_init == 200
        assert "### t_24" in res_init["result"]["instructions"]
        st_notif, _ = _post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert st_notif == 202
        assert srv.wait_for_handshake(timeout=1.0) is True

        st_list, res_list = _post({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        assert st_list == 200
        listed = res_list["result"]["tools"]
        assert len(listed) == 25
        assert listed[-1]["name"] == "t_24"
        assert listed[-1]["inputSchema"]["required"] == ["arg"]
        encoded = json.dumps(res_list["result"], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        assert len(encoded) <= 7500
    finally:
        srv.close()

