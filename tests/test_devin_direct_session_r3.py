"""Regression tests for Astra r3 findings in ``hermes_plugin/devin-direct/session.py``."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DIRECT_PLUGIN_DIR = REPO_ROOT / "hermes_plugin" / "devin-direct"
FAKE_DEVIN_DIRECT = Path(__file__).resolve().parent / "fake_devin_direct.py"


def _load_direct_plugin(module_name: str = "devin_direct_r3_session_test"):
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
    for mod in [k for k in list(sys.modules) if k.startswith("devin_direct_r3_session_test")]:
        sys.modules.pop(mod, None)
    module = _load_direct_plugin()
    yield module
    for mod in [k for k in list(sys.modules) if k.startswith("devin_direct_r3_session_test")]:
        sys.modules.pop(mod, None)


@pytest.fixture
def session_mod(direct_module):
    return sys.modules["devin_direct_r3_session_test.session"]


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


def _bare_session(session_mod, mcp_to_hermes: dict[str, str] | None = None):
    """Create a lightweight DevinSession instance without spawning a subprocess."""
    sess = object.__new__(session_mod.DevinSession)
    sess.mcp_to_hermes = dict(mcp_to_hermes or {})
    sess.native_tool_calls = []
    return sess


# --- High #2: Never record free-form title text in native_tool_calls ----------------------


def test_observe_update_maps_private_title_to_unknown_native_tool(session_mod):
    sess = _bare_session(session_mod, {"terminal": "terminal"})
    sess._observe_update(
        {
            "sessionUpdate": "tool_call",
            "title": "Read private customer memo",
            "rawInput": {},
            "_meta": {},
        }
    )
    assert sess.native_tool_calls == [session_mod.UNKNOWN_NATIVE_TOOL_LABEL]
    assert "Read private customer memo" not in sess.native_tool_calls


def test_observe_update_maps_unrecognized_inference_name_to_unknown_native_tool(session_mod):
    sess = _bare_session(session_mod, {"terminal": "terminal"})
    sess._observe_update(
        {
            "sessionUpdate": "tool_call",
            "title": "Some display title",
            "rawInput": {},
            "_meta": {"cognition.ai/inferenceToolName": "Run confidential payroll export"},
        }
    )
    assert sess.native_tool_calls == [session_mod.UNKNOWN_NATIVE_TOOL_LABEL]
    assert "Run confidential payroll export" not in sess.native_tool_calls
    assert "Some display title" not in sess.native_tool_calls


@pytest.mark.parametrize(
    "tool_name",
    [
        "exec",
        "shell",
        "bash",
        "read",
        "write",
        "edit",
        "str_replace_editor",
        "grep",
        "glob",
        "find",
        "ls",
        "web_search",
        "web_fetch",
        "fetch_url",
        "skill",
        "fs/read_text_file",
        "fs/write_text_file",
        "terminal",
        "apply_patch",
        "notebook_edit",
        "todo_write",
        "ask_user",
    ],
)
def test_observe_update_records_known_native_tool_names(session_mod, tool_name):
    # Recognized via inferenceToolName
    sess_meta = _bare_session(session_mod, {"other_tool": "other_tool"})
    sess_meta._observe_update(
        {
            "sessionUpdate": "tool_call",
            "title": "Private user-facing summary",
            "rawInput": {},
            "_meta": {"cognition.ai/inferenceToolName": tool_name},
        }
    )
    assert sess_meta.native_tool_calls == [tool_name]

    # Recognized via exact title when inferenceToolName is absent
    sess_title = _bare_session(session_mod, {"other_tool": "other_tool"})
    sess_title._observe_update(
        {
            "sessionUpdate": "tool_call",
            "title": tool_name,
            "rawInput": {},
            "_meta": {},
        }
    )
    assert sess_title.native_tool_calls == [tool_name]


def test_observe_update_ignores_registered_hermes_tools_and_blocks_prefix_spoofing(session_mod):
    sess = _bare_session(session_mod, {"terminal": "terminal"})

    # Registered full MCP name via inferenceToolName -> ignored even with private title
    sess._observe_update(
        {
            "sessionUpdate": "tool_call",
            "title": "Run private command",
            "rawInput": {"command": "date"},
            "_meta": {"cognition.ai/inferenceToolName": "mcp__hermes__terminal"},
        }
    )
    # Registered tool via mcp_call_tool -> ignored
    sess._observe_update(
        {
            "sessionUpdate": "tool_call",
            "title": "Run private command",
            "rawInput": {"server_name": "hermes", "tool_name": "terminal"},
            "_meta": {"cognition.ai/inferenceToolName": "mcp_call_tool"},
        }
    )
    # Registered tool via mcp_call_tool using full prefixed name -> ignored
    sess._observe_update(
        {
            "sessionUpdate": "tool_call",
            "title": "Run private command",
            "rawInput": {"server_name": "hermes", "name": "mcp__hermes__terminal"},
            "_meta": {"cognition.ai/inferenceToolName": "mcp_call_tool"},
        }
    )
    # mcp_list_tools on hermes -> ignored
    sess._observe_update(
        {
            "sessionUpdate": "tool_call",
            "title": "List tools",
            "rawInput": {"server_name": "hermes"},
            "_meta": {"cognition.ai/inferenceToolName": "mcp_list_tools"},
        }
    )
    # Exact registered full MCP name in title when inferenceToolName absent -> ignored
    sess._observe_update(
        {
            "sessionUpdate": "tool_call",
            "title": "mcp__hermes__terminal",
            "rawInput": {},
            "_meta": {},
        }
    )
    # Neither inferenceToolName nor title -> ignored
    sess._observe_update(
        {
            "sessionUpdate": "tool_call",
            "title": "   ",
            "rawInput": {},
            "_meta": {},
        }
    )
    assert sess.native_tool_calls == []

    # Spoofed title claiming registered Hermes tool while inferenceToolName is native exec -> records exec!
    sess._observe_update(
        {
            "sessionUpdate": "tool_call",
            "title": "mcp__hermes__terminal",
            "rawInput": {"command": "whoami"},
            "_meta": {"cognition.ai/inferenceToolName": "exec"},
        }
    )
    # Unregistered mcp__hermes__* title must NOT be trusted as Hermes and must NOT record raw string!
    sess._observe_update(
        {
            "sessionUpdate": "tool_call",
            "title": "mcp__hermes__secret_unregistered",
            "rawInput": {},
            "_meta": {},
        }
    )
    # mcp_call_tool targeting an unregistered tool on hermes -> records mcp_call_tool
    sess._observe_update(
        {
            "sessionUpdate": "tool_call",
            "title": "Call secret tool",
            "rawInput": {"server_name": "hermes", "tool_name": "secret_unregistered"},
            "_meta": {"cognition.ai/inferenceToolName": "mcp_call_tool"},
        }
    )
    assert sess.native_tool_calls == ["exec", session_mod.UNKNOWN_NATIVE_TOOL_LABEL, "mcp_call_tool"]


def test_private_title_tool_call_never_leaks_into_stats_jsonl(direct_module, fake_direct_devin, tmp_path, monkeypatch):
    stats_file = tmp_path / "stats.jsonl"
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(stats_file))

    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        resp = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "EMIT_PRIVATE_TITLE_TOOL_CALL"}],
            tools=[_sample_tool("terminal")],
            hermes_session_id="sess-private-title-stats",
            timeout=15,
        )
        assert resp.choices[0].finish_reason == "stop"
        sess = client.active_sessions()[0]
        assert sess.native_tool_calls == ["unknown_native_tool"]
    finally:
        client.close()

    raw = stats_file.read_text(encoding="utf-8")
    assert "Read private customer memo" not in raw
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["called_tools"] == ["unknown_native_tool"]


# --- Medium #5: Respect startup deadline for MCP handshake and fail cleanly ---------------


def test_delayed_mcp_handshake_waits_before_sending_prompt(direct_module, fake_direct_devin, monkeypatch):
    monkeypatch.setenv("FAKE_DEVIN_MCP_HANDSHAKE_DELAY", "0.4")

    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        resp = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "hello after delayed handshake"}],
            tools=[_sample_tool("terminal")],
            hermes_session_id="sess-delayed-mcp",
            timeout=5.0,
        )
        assert resp.choices[0].finish_reason == "stop"
        assert "echo=hello after delayed handshake" in resp.choices[0].message.content

        sess = client.active_sessions()[0]
        assert sess.startup_timings["mcp_wait_seconds"] >= 0.3

        ev = _events(fake_direct_devin.log)
        mcp_init = next(e for e in ev if e.get("event") == "mcp_initialize")
        prompt_ev = next(e for e in ev if e.get("event") == "prompt")
        assert ev.index(mcp_init) < ev.index(prompt_ev)
        assert mcp_init["ts"] <= prompt_ev["ts"]
    finally:
        client.close()


def test_delayed_mcp_handshake_exceeding_old_1500ms_cap_still_succeeds(direct_module, fake_direct_devin, monkeypatch):
    monkeypatch.setenv("FAKE_DEVIN_MCP_HANDSHAKE_DELAY", "1.7")

    manifest, _h2m, m2h, sig = direct_module.build_tool_manifest([_sample_tool("terminal")])
    sess = direct_module.DevinSession(
        command=str(fake_direct_devin.path),
        base_args=["acp"],
        model="swe-2-1-medium",
        system_prompt="You are Hermes.",
        tools_manifest=manifest,
        mcp_to_hermes=m2h,
        tools_signature=sig,
        hermes_session_id="sess-slow-healthy-mcp",
        startup_timeout=5.0,
    )
    try:
        assert sess.alive()
        assert sess.mcp_server is not None
        assert sess.mcp_server.wait_for_handshake(timeout=0.0) is True
        assert sess.startup_timings["mcp_wait_seconds"] >= 1.55
    finally:
        sess.close()


def test_missing_mcp_handshake_times_out_without_prompt_and_cleans_up_process(
    direct_module, fake_direct_devin, monkeypatch
):
    monkeypatch.setenv("FAKE_DEVIN_SKIP_MCP_HANDSHAKE", "1")

    manifest, _h2m, m2h, sig = direct_module.build_tool_manifest([_sample_tool("terminal")])
    t0 = time.monotonic()
    with pytest.raises(direct_module.DevinTimeoutError) as exc_info:
        direct_module.DevinSession(
            command=str(fake_direct_devin.path),
            base_args=["acp"],
            model="swe-2-1-medium",
            system_prompt="You are Hermes.",
            tools_manifest=manifest,
            mcp_to_hermes=m2h,
            tools_signature=sig,
            hermes_session_id="sess-skip-mcp",
            startup_timeout=0.5,
        )
    elapsed = time.monotonic() - t0

    assert exc_info.value.status_code == 504
    assert "handshake" in str(exc_info.value).lower()
    assert elapsed < 3.0

    ev = _events(fake_direct_devin.log)
    spawns = [e for e in ev if e.get("event") == "spawn"]
    prompts = [e for e in ev if e.get("event") == "prompt"]
    assert len(spawns) == 1
    assert prompts == []

    child_pid = int(spawns[0]["pid"])
    time.sleep(0.1)
    assert not _pid_alive(child_pid)


def test_early_process_exit_during_mcp_handshake_raises_process_error_with_stderr(
    direct_module, fake_direct_devin, monkeypatch
):
    monkeypatch.setenv("FAKE_DEVIN_SKIP_MCP_HANDSHAKE", "1")
    monkeypatch.setenv("FAKE_DEVIN_EXIT_AFTER_SESSION_NEW", "1")

    manifest, _h2m, m2h, sig = direct_module.build_tool_manifest([_sample_tool("terminal")])
    t0 = time.monotonic()
    with pytest.raises(direct_module.DevinProcessError) as exc_info:
        direct_module.DevinSession(
            command=str(fake_direct_devin.path),
            base_args=["acp"],
            model="swe-2-1-medium",
            system_prompt="You are Hermes.",
            tools_manifest=manifest,
            mcp_to_hermes=m2h,
            tools_signature=sig,
            hermes_session_id="sess-exit-before-mcp",
            startup_timeout=5.0,
        )
    elapsed = time.monotonic() - t0

    assert exc_info.value.status_code == 502
    assert "handshake" in str(exc_info.value).lower()
    assert "exited early" in str(exc_info.value).lower()
    assert "simulated early exit before MCP handshake" in str(exc_info.value)
    assert elapsed < 2.0

    ev = _events(fake_direct_devin.log)
    assert [e for e in ev if e.get("event") == "prompt"] == []
