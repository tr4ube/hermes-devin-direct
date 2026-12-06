"""Astra r3 hardening tests for ``hermes_plugin/devin-direct/client.py``.

Covers:
- High #3: hardened POSIX stats JSONL writer (symlinks, hardlinks, FIFOs, wrong owners,
  unsafe parent dirs, fchmod failures, short writes).
- High #2 (defense-in-depth): ``called_tools`` allowlist sanitization in ``client.py``.
- Medium #4: idempotent request finalization for unstarted streams, preprocessing failures,
  async cancellation, and normal streaming/non-streaming turns.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import stat
import sys
import time
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DIRECT_PLUGIN_DIR = REPO_ROOT / "hermes_plugin" / "devin-direct"
FAKE_DEVIN_DIRECT = Path(__file__).resolve().parent / "fake_devin_direct.py"


def _load_direct_plugin(module_name: str = "devin_direct_r3_under_test"):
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
    for mod in [k for k in list(sys.modules) if k.startswith("devin_direct_r3_under_test")]:
        sys.modules.pop(mod, None)
    module = _load_direct_plugin()
    module.registered_profiles = registered
    yield module
    for mod in [k for k in list(sys.modules) if k.startswith("devin_direct_r3_under_test")]:
        sys.modules.pop(mod, None)


@pytest.fixture
def client_mod(direct_module):
    return sys.modules["devin_direct_r3_under_test.client"]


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


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- High #3: Hardened _append_stats_record -----------------------------------------------


@pytest.mark.skipif(os.name == "nt", reason="POSIX-specific symlink/hardlink/FIFO hardening")
def test_stats_refuses_symlink_target_and_dangling_and_symlinked_parent(client_mod, tmp_path, monkeypatch):
    # 1. Symlink to existing file: target content and mode must remain untouched.
    victim = tmp_path / "victim.txt"
    victim.write_text("KEEP_ME_INTACT\n", encoding="utf-8")
    os.chmod(victim, 0o644)
    symlink_path = tmp_path / "stats-link.jsonl"
    os.symlink(victim, symlink_path)

    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(symlink_path))
    client_mod._append_stats_record({"tool_count": 1, "called_tools": ["terminal"]})

    assert victim.read_text(encoding="utf-8") == "KEEP_ME_INTACT\n"
    assert stat.S_IMODE(os.stat(victim).st_mode) == 0o644

    # 2. Dangling symlink: target must NOT be created.
    dangling_target = tmp_path / "never-created.txt"
    dangling_link = tmp_path / "dangling-stats.jsonl"
    os.symlink(dangling_target, dangling_link)
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(dangling_link))
    client_mod._append_stats_record({"tool_count": 0, "called_tools": []})
    assert not dangling_target.exists()

    # 3. Symlinked parent directory: must be rejected by O_NOFOLLOW on dir_fd.
    real_dir = tmp_path / "real-dir"
    real_dir.mkdir(mode=0o700)
    sym_dir = tmp_path / "sym-dir"
    os.symlink(real_dir, sym_dir)
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(sym_dir / "stats.jsonl"))
    client_mod._append_stats_record({"tool_count": 0, "called_tools": []})
    assert not (real_dir / "stats.jsonl").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX-specific hardlink hardening")
def test_stats_refuses_hardlink_file(client_mod, tmp_path, monkeypatch):
    victim = tmp_path / "victim-hard.txt"
    victim.write_text("HARDLINK_ORIGINAL\n", encoding="utf-8")
    os.chmod(victim, 0o644)
    hardlink = tmp_path / "stats-hardlink.jsonl"
    os.link(victim, hardlink)
    assert os.stat(hardlink).st_nlink == 2

    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(hardlink))
    client_mod._append_stats_record({"tool_count": 2, "called_tools": ["terminal"]})

    assert victim.read_text(encoding="utf-8") == "HARDLINK_ORIGINAL\n"
    assert stat.S_IMODE(os.stat(victim).st_mode) == 0o644


@pytest.mark.skipif(os.name == "nt", reason="POSIX-specific FIFO hardening")
def test_stats_refuses_readerless_fifo_without_blocking(client_mod, tmp_path, monkeypatch):
    fifo = tmp_path / "stats.fifo"
    os.mkfifo(fifo, 0o600)

    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(fifo))
    started = time.monotonic()
    client_mod._append_stats_record({"tool_count": 1, "called_tools": []})
    elapsed = time.monotonic() - started

    assert elapsed < 1.0


@pytest.mark.skipif(os.name == "nt", reason="POSIX-specific fchmod hardening")
def test_stats_aborts_without_writing_when_fchmod_fails_or_is_noop(client_mod, tmp_path, monkeypatch):
    stats_file = tmp_path / "stats-fchmod-err.jsonl"
    stats_file.write_text("PREEXISTING\n", encoding="utf-8")
    os.chmod(stats_file, 0o644)

    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(stats_file))

    def _boom_fchmod(_fd, _mode):
        raise PermissionError("fchmod denied")

    monkeypatch.setattr(client_mod.os, "fchmod", _boom_fchmod)
    client_mod._append_stats_record({"tool_count": 1, "called_tools": []})
    assert stats_file.read_text(encoding="utf-8") == "PREEXISTING\n"

    # Also verify a silent no-op fchmod (leaving mode 0644) aborts before writing.
    monkeypatch.setattr(client_mod.os, "fchmod", lambda _fd, _mode: None)
    client_mod._append_stats_record({"tool_count": 1, "called_tools": []})
    assert stats_file.read_text(encoding="utf-8") == "PREEXISTING\n"


@pytest.mark.skipif(os.name == "nt", reason="POSIX-specific owner and parent dir hardening")
def test_stats_refuses_wrong_owner_and_unsafe_parent_dir_and_trailing_slash(client_mod, tmp_path, monkeypatch):
    # 1. Trailing slash path rejected cleanly.
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", f"{tmp_path}/")
    client_mod._append_stats_record({"tool_count": 0})

    # 2. World-writable non-sticky parent directory rejected.
    unsafe_dir = tmp_path / "world-writable"
    unsafe_dir.mkdir()
    os.chmod(unsafe_dir, 0o777)
    # Only assert if umask/FS allowed setting world-writable bit.
    if (os.stat(unsafe_dir).st_mode & 0o002) and not (os.stat(unsafe_dir).st_mode & stat.S_ISVTX):
        target = unsafe_dir / "stats.jsonl"
        monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(target))
        client_mod._append_stats_record({"tool_count": 1})
        assert not target.exists()

    # 3. Wrong file owner (st_uid != geteuid) rejected before fchmod/write.
    owned_file = tmp_path / "wrong-owner.jsonl"
    owned_file.write_text("UNCHANGED\n", encoding="utf-8")
    os.chmod(owned_file, 0o644)
    real_fstat = os.fstat
    target_stat = os.stat(owned_file)
    fake_other_uid = os.geteuid() + 1

    def _spoof_file_uid(fd):
        st = real_fstat(fd)
        if st.st_ino == target_stat.st_ino and st.st_dev == target_stat.st_dev:
            return os.stat_result(
                (
                    st.st_mode,
                    st.st_ino,
                    st.st_dev,
                    st.st_nlink,
                    fake_other_uid,
                    st.st_gid,
                    st.st_size,
                    st.st_atime,
                    st.st_mtime,
                    st.st_ctime,
                )
            )
        return st

    with monkeypatch.context() as mp:
        mp.setattr(client_mod.os, "fstat", _spoof_file_uid)
        mp.setenv("HERMES_DEVIN_DIRECT_STATS", str(owned_file))
        client_mod._append_stats_record({"tool_count": 1})
    assert owned_file.read_text(encoding="utf-8") == "UNCHANGED\n"
    assert stat.S_IMODE(os.stat(owned_file).st_mode) == 0o644


def test_stats_handles_short_writes_completely(client_mod, tmp_path, monkeypatch):
    stats_file = tmp_path / "short-write-stats.jsonl"
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(stats_file))

    real_write = os.write
    write_calls: list[int] = []

    def _short_write(fd, data):
        chunk = data[:5]
        written = real_write(fd, chunk)
        write_calls.append(written)
        return written

    monkeypatch.setattr(client_mod.os, "write", _short_write)
    payload = {
        "tool_count": 2,
        "tool_names": ["terminal", "read_file"],
        "tools_json_bytes": 420,
        "system_prompt_chars": 128,
        "mcp_instructions_bytes": 512,
        "initial_prompt_bytes": 768,
        "called_tools": ["terminal"],
    }
    client_mod._append_stats_record(payload)

    assert len(write_calls) > 10
    assert all(n <= 5 for n in write_calls)
    rows = _read_jsonl(stats_file)
    assert rows == [payload]
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(stats_file).st_mode) == 0o600


# --- High #2 (defense-in-depth): called_tools sanitization --------------------------------


def test_called_tools_defense_in_depth_sanitizes_rogue_entries(direct_module, client_mod, fake_direct_devin, tmp_path, monkeypatch):
    # Direct unit test of _sanitize_called_tools.
    sanitized = client_mod._sanitize_called_tools(
        [
            "my_registered_tool",
            "exec",
            "fs/read_text_file",
            "mcp_list_tools",
            "exec: cat /etc/passwd --secret=XYZ",
            "UNEXPECTED_INJECTED_STRING",
            "",
            None,
        ],
        {"my_registered_tool"},
    )
    assert sanitized == [
        "my_registered_tool",
        "exec",
        "fs/read_text_file",
        "mcp_list_tools",
        "unknown_native_tool",
        "unknown_native_tool",
        "unknown_native_tool",
        "unknown_native_tool",
    ]

    # End-to-end test: inject rogue string into session.native_tool_calls during a real turn.
    stats_file = tmp_path / "sanitized-stats.jsonl"
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(stats_file))

    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    orig_acquire = client._acquire_session

    def _acquire_with_rogue_native(*args, **kwargs):
        sess, mode, d_canon, d_raw = orig_acquire(*args, **kwargs)
        orig_start = sess.start_prompt

        def _start_and_inject(blocks):
            sess.native_tool_calls.append("exec")
            sess.native_tool_calls.append("ROGUE_SECRET_CMD_9999 /etc/shadow")
            return orig_start(blocks)

        sess.start_prompt = _start_and_inject
        return sess, mode, d_canon, d_raw

    monkeypatch.setattr(client, "_acquire_session", _acquire_with_rogue_native)
    try:
        r = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": 'CALL_TOOL:custom_hermes_tool:{"command":"echo hi"}'}],
            tools=[_sample_tool("custom_hermes_tool")],
            hermes_session_id="sess-sanitize",
            timeout=15,
        )
        assert r.choices[0].finish_reason == "tool_calls"
    finally:
        client.close()

    raw = stats_file.read_text(encoding="utf-8")
    assert "ROGUE_SECRET_CMD_9999" not in raw
    assert "/etc/shadow" not in raw
    rows = _read_jsonl(stats_file)
    assert len(rows) == 1
    assert rows[0]["called_tools"] == ["exec", "unknown_native_tool", "custom_hermes_tool"]


# --- Medium #4: Idempotent request finalization -------------------------------------------


def test_unstarted_stream_close_cleans_up_request_and_emits_one_stats_record(
    direct_module, fake_direct_devin, tmp_path, monkeypatch
):
    stats_file = tmp_path / "unstarted-stream-stats.jsonl"
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(stats_file))

    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        tools = [_sample_tool("terminal"), _sample_tool("read_file")]
        secret_sys = "UNSTARTED_SECRET_SYS_PROMPT"
        stream = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[
                {"role": "system", "content": secret_sys},
                {"role": "user", "content": "UNSTARTED_SECRET_USER_BODY"},
            ],
            tools=tools,
            stream=True,
            hermes_session_id="sess-unstarted",
            timeout=15,
        )
        assert len(client._requests) == 1
        stream.close()
        # Closing twice must remain completely idempotent.
        stream.close()
        assert len(client._requests) == 0
        assert client.active_sessions() == []
    finally:
        client.close()

    raw = stats_file.read_text(encoding="utf-8")
    assert "UNSTARTED_SECRET_SYS_PROMPT" not in raw
    assert "UNSTARTED_SECRET_USER_BODY" not in raw
    rows = _read_jsonl(stats_file)
    assert len(rows) == 1
    assert rows[0]["tool_count"] == 2
    assert rows[0]["tool_names"] == ["terminal", "read_file"]
    assert rows[0]["system_prompt_chars"] == len(secret_sys)
    assert rows[0]["mcp_instructions_bytes"] == 0
    assert rows[0]["initial_prompt_bytes"] == 0
    assert rows[0]["called_tools"] == []


def test_preprocessing_error_cleans_up_request_and_emits_one_stats_record(
    direct_module, client_mod, fake_direct_devin, tmp_path, monkeypatch
):
    stats_file = tmp_path / "preprocess-err-stats.jsonl"
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(stats_file))

    def _boom_extract(_messages):
        raise RuntimeError("preprocessing exploded")

    monkeypatch.setattr(client_mod, "extract_system_and_history", _boom_extract)

    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        with pytest.raises(RuntimeError, match="preprocessing exploded"):
            client.chat.completions.create(
                model="swe-2-1-medium",
                messages=[{"role": "system", "content": "SYS_PRE"}, {"role": "user", "content": "hello"}],
                tools=[_sample_tool("terminal")],
                hermes_session_id="sess-pre-err",
                timeout=15,
            )
        assert len(client._requests) == 0

        # Streaming path hitting the same preprocessing error on first next().
        stream = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "hello stream"}],
            tools=[_sample_tool("terminal")],
            stream=True,
            hermes_session_id="sess-pre-err-stream",
            timeout=15,
        )
        with pytest.raises(RuntimeError, match="preprocessing exploded"):
            next(stream)
        stream.close()
        assert len(client._requests) == 0
    finally:
        client.close()

    rows = _read_jsonl(stats_file)
    assert len(rows) == 2
    assert rows[0]["tool_names"] == ["terminal"]
    assert rows[0]["system_prompt_chars"] == len("SYS_PRE")
    assert rows[1]["tool_names"] == ["terminal"]
    assert rows[1]["system_prompt_chars"] == 0


def test_normal_streaming_and_non_streaming_emit_exactly_one_stats_record_each(
    direct_module, fake_direct_devin, tmp_path, monkeypatch
):
    stats_file = tmp_path / "normal-stats.jsonl"
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(stats_file))

    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        tools = [_sample_tool("terminal")]
        # 1. Non-streaming call
        r1 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "system", "content": "SYS"}, {"role": "user", "content": "hello sync"}],
            tools=tools,
            hermes_session_id="sess-normal-sync",
            timeout=15,
        )
        assert r1.choices[0].finish_reason == "stop"
        assert len(client._requests) == 0
        assert len(_read_jsonl(stats_file)) == 1

        # 2. Streaming call consumed to completion + explicit close()
        stream = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "system", "content": "SYS"}, {"role": "user", "content": "STREAM_CHUNKS"}],
            tools=tools,
            stream=True,
            hermes_session_id="sess-normal-stream",
            timeout=15,
        )
        chunks = list(stream)
        stream.close()
        assert any(c.choices[0].finish_reason == "stop" for c in chunks)
        assert len(client._requests) == 0
        rows_after_stream = _read_jsonl(stats_file)
        assert len(rows_after_stream) == 2
        assert rows_after_stream[1]["mcp_instructions_bytes"] > 0
        assert rows_after_stream[1]["initial_prompt_bytes"] > 0

        # 3. Streaming call closed right after receiving terminal chunk (before StopIteration)
        stream2 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "system", "content": "SYS"}, {"role": "user", "content": "STREAM_CHUNKS"}],
            tools=tools,
            stream=True,
            hermes_session_id="sess-normal-stream-break",
            timeout=15,
        )
        saw_final = False
        for ch in stream2:
            if ch.choices[0].finish_reason is not None:
                saw_final = True
                break
        stream2.close()
        assert saw_final is True
        assert len(client._requests) == 0
        assert len(_read_jsonl(stats_file)) == 3
        # Persistent session must still be kept because stream reached completion.
        assert any(s.hermes_session_id == "sess-normal-stream-break" for s in client.active_sessions())
    finally:
        client.close()


def test_async_create_cancellation_finalizes_request_and_emits_stats(
    direct_module, fake_direct_devin, tmp_path, monkeypatch
):
    stats_file = tmp_path / "async-cancel-stats.jsonl"
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(stats_file))

    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))

    async def _run():
        # Unstarted AsyncStream closed via aclose()
        astream = await client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[{"role": "user", "content": "async unstarted"}],
            tools=[_sample_tool("terminal")],
            stream=True,
            hermes_session_id="sess-async-unstarted",
            timeout=15,
        )
        assert len(client._requests) == 1
        await astream.aclose()
        assert len(client._requests) == 0

    try:
        asyncio.run(_run())
    finally:
        client.close()

    rows = _read_jsonl(stats_file)
    assert len(rows) == 1
    assert rows[0]["tool_names"] == ["terminal"]


def test_alias_collision_toolset_change_does_not_reuse_parked_session(
    direct_module, client_mod, fake_direct_devin
):
    """Astra r3 Medium #3: swapping a >50-char tool for its literal alias must invalidate the session."""
    long_name = "super_long_connector_namespace_tool_name_exceeding_fifty_chars_001"
    assert len(long_name) > 50
    long_tool = _sample_tool(long_name)
    _, hermes_to_mcp, _, sig_long = client_mod.build_tool_manifest([long_tool])
    literal_alias = hermes_to_mcp[long_name]
    assert literal_alias != long_name
    alias_tool = _sample_tool(literal_alias)
    _, _, _, sig_alias = client_mod.build_tool_manifest([alias_tool])
    assert sig_long != sig_alias

    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        # Turn 1: park a two-tool turn under the >50-char Hermes tool name.
        r1 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": f"CALL_TWO_TOOLS:{literal_alias}:{literal_alias}"},
            ],
            tools=[long_tool],
            hermes_session_id="sess-alias-swap",
            timeout=15,
        )
        assert r1.choices[0].finish_reason == "tool_calls"
        tc1 = r1.choices[0].message.tool_calls[0]
        assert tc1.function.name == long_name
        sessions_after_t1 = client.active_sessions()
        assert len(sessions_after_t1) == 1
        assert sessions_after_t1[0].is_parked is True
        pid1 = sessions_after_t1[0].process.pid

        # Parked continuation with identical prefix + tool result, EXCEPT tools now expose
        # the literal alias as the Hermes tool name instead of the >50-char original name.
        # Because tools_signature includes mcp_to_hermes, the parked session MUST NOT be reused.
        r2 = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=[
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": f"CALL_TWO_TOOLS:{literal_alias}:{literal_alias}"},
                {
                    "role": "assistant",
                    "content": r1.choices[0].message.content,
                    "tool_calls": [tc1.model_dump()],
                },
                {"role": "tool", "tool_call_id": tc1.id, "content": "ok"},
            ],
            tools=[alias_tool],
            hermes_session_id="sess-alias-swap",
            timeout=15,
        )
        assert r2.choices[0].finish_reason == "tool_calls"
        tc2 = r2.choices[0].message.tool_calls[0]
        # Must NOT return the stale long_name from the previous session's mcp_to_hermes map.
        assert tc2.function.name == literal_alias
        sessions_after_t2 = client.active_sessions()
        assert len(sessions_after_t2) == 1
        assert sessions_after_t2[0].process.pid != pid1
    finally:
        client.close()


# --- Astra r4 regressions -----------------------------------------------------------------


@pytest.mark.skipif(os.name == "nt", reason="POSIX-specific full-path O_NOFOLLOW walk")
def test_stats_refuses_intermediate_symlink_and_dotdot_and_allows_safe_relative(
    client_mod, tmp_path, monkeypatch
):
    real_dir = tmp_path / "real-parent"
    sub_dir = real_dir / "sub"
    sub_dir.mkdir(parents=True, mode=0o700)
    os.chmod(real_dir, 0o700)
    os.chmod(sub_dir, 0o700)

    victim = sub_dir / "stats.jsonl"
    victim.write_text("KEEP_INTERMEDIATE\n", encoding="utf-8")
    os.chmod(victim, 0o644)

    link_dir = tmp_path / "link-parent"
    os.symlink(real_dir, link_dir)

    # 1. Intermediate symlink with existing target file: target stays untouched.
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(link_dir / "sub" / "stats.jsonl"))
    client_mod._append_stats_record({"tool_count": 1, "called_tools": ["terminal"]})
    assert victim.read_text(encoding="utf-8") == "KEEP_INTERMEDIATE\n"
    assert stat.S_IMODE(os.stat(victim).st_mode) == 0o644

    # 2. Intermediate symlink with non-existent target file or subdir: neither is created.
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(link_dir / "sub" / "new.jsonl"))
    client_mod._append_stats_record({"tool_count": 1, "called_tools": []})
    assert not (sub_dir / "new.jsonl").exists()

    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(link_dir / "new-sub" / "stats.jsonl"))
    client_mod._append_stats_record({"tool_count": 1, "called_tools": []})
    assert not (real_dir / "new-sub").exists()

    # 3. Parent traversal ('..') rejected.
    dotdot_target = tmp_path / "escaped.jsonl"
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", f"{real_dir}/../escaped.jsonl")
    client_mod._append_stats_record({"tool_count": 1, "called_tools": []})
    assert not dotdot_target.exists()

    # 4. Relative path via intermediate symlink rejected; safe relative path succeeds.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", "link-parent/sub/rel-stats.jsonl")
    client_mod._append_stats_record({"tool_count": 1, "called_tools": []})
    assert not (sub_dir / "rel-stats.jsonl").exists()

    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", "safe-rel/nested/stats.jsonl")
    client_mod._append_stats_record({"tool_count": 3, "called_tools": ["terminal"]})
    safe_file = tmp_path / "safe-rel" / "nested" / "stats.jsonl"
    assert _read_jsonl(safe_file) == [{"tool_count": 3, "called_tools": ["terminal"]}]
    assert stat.S_IMODE(os.stat(safe_file).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(tmp_path / "safe-rel").st_mode) == 0o700


@pytest.mark.skipif(os.name == "nt", reason="POSIX-specific non-sticky group-writable dir hardening")
def test_stats_refuses_non_sticky_group_writable_parent_directory(client_mod, tmp_path, monkeypatch):
    group_dir = tmp_path / "group-writable"
    group_dir.mkdir()
    os.chmod(group_dir, 0o770)
    mode = os.stat(group_dir).st_mode
    if not ((mode & 0o020) and not (mode & stat.S_ISVTX)):
        pytest.skip("filesystem did not preserve 0770 group-writable bit")

    # Direct child in 0770 directory must be rejected.
    direct_target = group_dir / "stats.jsonl"
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(direct_target))
    client_mod._append_stats_record({"tool_count": 1, "called_tools": []})
    assert not direct_target.exists()

    # Nested child under an intermediate 0770 directory must also be rejected even if leaf dir is 0700.
    safe_child = group_dir / "safe-child"
    safe_child.mkdir()
    os.chmod(safe_child, 0o700)
    nested_target = safe_child / "stats.jsonl"
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(nested_target))
    client_mod._append_stats_record({"tool_count": 1, "called_tools": []})
    assert not nested_target.exists()


def test_client_close_finalizes_unstarted_stream_once(direct_module, fake_direct_devin, tmp_path, monkeypatch):
    stats_file = tmp_path / "client-close-unstarted.jsonl"
    monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(stats_file))

    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    stream = client.chat.completions.create(
        model="swe-2-1-medium",
        messages=[{"role": "system", "content": "SYS_CLOSE"}, {"role": "user", "content": "hello"}],
        tools=[_sample_tool("terminal")],
        stream=True,
        hermes_session_id="sess-close-unstarted",
        timeout=15,
    )
    assert len(client._requests) == 1

    client.close()
    assert len(client._requests) == 0
    assert client.active_sessions() == []
    rows = _read_jsonl(stats_file)
    assert len(rows) == 1
    assert rows[0]["tool_names"] == ["terminal"]
    assert rows[0]["system_prompt_chars"] == len("SYS_CLOSE")

    # Calling stream.close() after client.close() must remain a safe no-op without duplicating stats.
    stream.close()
    assert len(client._requests) == 0
    assert len(_read_jsonl(stats_file)) == 1


@pytest.mark.parametrize("stats_enabled", [True, False])
def test_one_shot_tools_generator_reaches_mcp_manifest_and_stats(
    direct_module, fake_direct_devin, tmp_path, monkeypatch, stats_enabled
):
    stats_file = tmp_path / f"gen-tools-{'on' if stats_enabled else 'off'}.jsonl"
    if stats_enabled:
        monkeypatch.setenv("HERMES_DEVIN_DIRECT_STATS", str(stats_file))
    else:
        monkeypatch.delenv("HERMES_DEVIN_DIRECT_STATS", raising=False)

    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        tools_gen = (t for t in [_sample_tool("gen_tool")])
        msgs_gen = (
            m
            for m in [
                {"role": "system", "content": "GEN_SYS"},
                {"role": "user", "content": 'CALL_TOOL:gen_tool:{"command":"echo gen"}'},
            ]
        )
        r = client.chat.completions.create(
            model="swe-2-1-medium",
            messages=msgs_gen,
            tools=tools_gen,
            hermes_session_id=f"sess-gen-{stats_enabled}",
            timeout=15,
        )
        assert r.choices[0].finish_reason == "tool_calls"
        assert r.choices[0].message.tool_calls[0].function.name == "gen_tool"
        assert len(client._requests) == 0

        # Async path with one-shot generator as well.
        async def _run_async():
            return await client.chat.completions.create(
                model="swe-2-1-medium",
                messages=(m for m in [{"role": "user", "content": 'CALL_TOOL:async_gen_tool:{"command":"echo a"}'}]),
                tools=(t for t in [_sample_tool("async_gen_tool")]),
                hermes_session_id=f"sess-gen-async-{stats_enabled}",
                timeout=15,
            )

        r_async = asyncio.run(_run_async())
        assert r_async.choices[0].finish_reason == "tool_calls"
        assert r_async.choices[0].message.tool_calls[0].function.name == "async_gen_tool"
        assert len(client._requests) == 0
    finally:
        client.close()

    if stats_enabled:
        rows = _read_jsonl(stats_file)
        assert len(rows) == 2
        assert rows[0]["tool_count"] == 1
        assert rows[0]["tool_names"] == ["gen_tool"]
        assert rows[0]["tools_json_bytes"] > 2
        assert rows[0]["system_prompt_chars"] == len("GEN_SYS")
        assert rows[0]["called_tools"] == ["gen_tool"]
        assert rows[1]["tool_names"] == ["async_gen_tool"]
        assert rows[1]["called_tools"] == ["async_gen_tool"]
    else:
        assert not stats_file.exists()


def test_failing_tools_generator_cleans_up_request_sync_and_async(direct_module, fake_direct_devin):
    client = direct_module.devin_direct.create_client(command=str(fake_direct_devin.path))
    try:
        def _bad_tools():
            yield _sample_tool("terminal")
            raise ValueError("broken tools iterator")

        with pytest.raises(ValueError, match="broken tools iterator"):
            client.chat.completions.create(
                model="swe-2-1-medium",
                messages=[{"role": "user", "content": "hi"}],
                tools=_bad_tools(),
                timeout=15,
            )
        assert len(client._requests) == 0

        async def _run_bad_async():
            return await client.chat.completions.create(
                model="swe-2-1-medium",
                messages=[{"role": "user", "content": "hi"}],
                tools=_bad_tools(),
                timeout=15,
            )

        with pytest.raises(ValueError, match="broken tools iterator"):
            asyncio.run(_run_bad_async())
        assert len(client._requests) == 0
    finally:
        client.close()
