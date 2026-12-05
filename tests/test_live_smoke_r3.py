"""Offline regression tests for Astra r3 findings in ``scripts/live_smoke.py``."""

from __future__ import annotations

import ast
import copy
import importlib
import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_PATH = REPO_ROOT / "scripts" / "live_smoke.py"


def _load_smoke_module(name: str = "live_smoke_r3_under_test") -> Any:
    spec = importlib.util.spec_from_file_location(name, SMOKE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> Any:
    arg_str = json.dumps(arguments, ensure_ascii=False)

    class _TC:
        def __init__(self) -> None:
            self.id = call_id
            self.type = "function"
            self.function = types.SimpleNamespace(name=name, arguments=arg_str)

        def model_dump(self) -> dict[str, Any]:
            return {
                "id": self.id,
                "type": self.type,
                "function": {"name": self.function.name, "arguments": self.function.arguments},
            }

    return _TC()


def _fake_stream(message: Any) -> list[Any]:
    resp = types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])
    chunk = types.SimpleNamespace(
        choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content=message.content, reasoning_content=None))],
        _response=resp,
    )
    return [chunk]


def test_run_hermes_tool_scenario_blocks_bridge_tools_without_model_tools_dispatch(monkeypatch):
    """High #1: tool_call/tool_describe/tool_search must NEVER invoke model_tools.handle_function_call."""
    smoke = _load_smoke_module("live_smoke_r3_high1")
    tree = ast.parse(SMOKE_PATH.read_text(encoding="utf-8"), filename=str(SMOKE_PATH))
    called_attr_names = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "handle_function_call" not in called_attr_names

    dispatch_attempts: list[tuple[str, Any]] = []

    def _forbid_handle_function_call(function_name: str, function_args: Any, **_kwargs: Any) -> str:
        dispatch_attempts.append((function_name, function_args))
        raise AssertionError(f"model_tools.handle_function_call must never be called (got {function_name!r})")

    fake_model_tools = types.ModuleType("model_tools")
    fake_model_tools.handle_function_call = _forbid_handle_function_call  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "model_tools", fake_model_tools)

    received_tool_messages: list[dict[str, Any]] = []
    turns = [
        types.SimpleNamespace(
            content="",
            tool_calls=[
                _make_tool_call(
                    "call_bridge_1",
                    "tool_call",
                    {"calls": [{"name": "todo_list", "arguments": {"action": "list"}}]},
                ),
                _make_tool_call("call_bridge_2", "tool_describe", {"names": ["terminal"]}),
                _make_tool_call("call_bridge_3", "tool_describe", {"names": ["todo_list"]}),
                _make_tool_call("call_bridge_4", "tool_search", {"queries": ["calendar events"]}),
            ],
        ),
        types.SimpleNamespace(content="Recovered after blocked bridge calls.", tool_calls=[]),
    ]
    turn_idx = {"i": 0}

    fake_sess = types.SimpleNamespace(
        hermes_session_id="smoke-bridge-test",
        pid=424242,
        native_tool_calls=[],
        denied_permissions=[],
        turn_count=2,
        startup_timings={},
        mcp_server=None,
        initial_prompt_bytes=128,
    )

    def _create(**kwargs: Any) -> list[Any]:
        for msg in kwargs.get("messages") or []:
            if isinstance(msg, dict) and msg.get("role") == "tool":
                received_tool_messages.append(msg)
        idx = turn_idx["i"]
        turn_idx["i"] += 1
        return _fake_stream(turns[idx])

    fake_client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=_create)),
        active_sessions=lambda: [fake_sess],
    )

    tools = [
        {"type": "function", "function": {"name": "terminal", "description": "Run shell", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "read_file", "description": "Read file", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "tool_search", "description": "Search", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "tool_describe", "description": "Describe", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "tool_call", "description": "Call", "parameters": {"type": "object", "properties": {}}}},
    ]
    spawned_pids: set[int] = set()
    res = smoke._run_hermes_tool_scenario(
        fake_client,
        session_id="smoke-bridge-test",
        sys_prompt="You are Hermes.",
        tools=tools,
        user_prompt="Test bridge blocking",
        allowed_note_dir=None,
        spawned_pids=spawned_pids,
    )

    assert dispatch_attempts == []
    assert res["bridge_tool_calls"] == 4
    assert res["tool_error_results"] == 4
    assert res["tool_call_counts"] == {"tool_call": 1, "tool_describe": 2, "tool_search": 1}
    assert res["does_not_exist_errors"] == 0
    assert res["final_reply"] == "Recovered after blocked bridge calls."
    assert len(received_tool_messages) == 4
    for msg in received_tool_messages:
        assert msg["is_error"] is True
        payload = json.loads(msg["content"])
        assert isinstance(payload, dict) and payload.get("error")

    by_id = {m["tool_call_id"]: json.loads(m["content"])["error"] for m in received_tool_messages}
    assert "tool_call is blocked" in by_id["call_bridge_1"]
    assert "terminal" in by_id["call_bridge_2"]
    assert "directly listed" in by_id["call_bridge_2"]
    assert "tool_describe is blocked" in by_id["call_bridge_3"]
    assert "tool_search is blocked" in by_id["call_bridge_4"]


def test_build_realistic_hermes_context_scopes_context_discovery_to_work_dir(tmp_path, monkeypatch):
    """High #4: context files and cwd from the launching repo must never leak into sys_prompt."""
    pytest.importorskip("agent.runtime_cwd")
    pytest.importorskip("hermes_cli.config")
    smoke = _load_smoke_module("live_smoke_r3_high4")

    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(
        f"model:\n  provider: devin-direct\n  default: {smoke.MODEL}\n",
        encoding="utf-8",
    )

    launch_repo = tmp_path / "launch_repo"
    (launch_repo / ".git").mkdir(parents=True)
    agents_sentinel = "LAUNCH_REPO_AGENTS_SENTINEL_73821"
    hermes_md_sentinel = "LAUNCH_REPO_HERMES_MD_SENTINEL_91402"
    claude_md_sentinel = "LAUNCH_REPO_CLAUDE_MD_SENTINEL_55123"
    (launch_repo / "AGENTS.md").write_text(f"# Launch Repo\n{agents_sentinel}\n", encoding="utf-8")
    (launch_repo / ".hermes.md").write_text(f"# Launch Hermes\n{hermes_md_sentinel}\n", encoding="utf-8")
    (launch_repo / "CLAUDE.md").write_text(f"# Launch Claude\n{claude_md_sentinel}\n", encoding="utf-8")

    smoke_work = tmp_path / "smoke_work"
    smoke_work.mkdir()

    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("HERMES_PROFILE", raising=False)
    monkeypatch.setenv("TERMINAL_CWD", str(launch_repo))
    monkeypatch.chdir(launch_repo)

    tools, sys_prompt, meta = smoke._build_realistic_hermes_context(
        smoke.MODEL,
        work_dir=smoke_work,
    )

    assert len(tools) > 0
    assert agents_sentinel not in sys_prompt
    assert hermes_md_sentinel not in sys_prompt
    assert claude_md_sentinel not in sys_prompt
    assert str(launch_repo) not in sys_prompt
    assert str(smoke_work.resolve()) in sys_prompt
    assert meta["context_work_dir"] == str(smoke_work.resolve())
    # Original cwd and TERMINAL_CWD must be restored on exit.
    assert Path(os.getcwd()).resolve() == launch_repo.resolve()
    assert os.environ.get("TERMINAL_CWD") == str(launch_repo)

    # Confirm skip_context_files=False still discovers files strictly inside smoke_work itself.
    work_sentinel = "SMOKE_WORK_LOCAL_AGENTS_SENTINEL_44019"
    (smoke_work / "AGENTS.md").write_text(f"# Smoke Work\n{work_sentinel}\n", encoding="utf-8")
    _tools2, sys_prompt2, _meta2 = smoke._build_realistic_hermes_context(
        smoke.MODEL,
        work_dir=smoke_work,
    )
    assert work_sentinel in sys_prompt2
    assert agents_sentinel not in sys_prompt2
    assert hermes_md_sentinel not in sys_prompt2


def test_build_realistic_hermes_context_large_catalog_uses_real_tool_search_and_cleans_up(tmp_path, monkeypatch):
    """Medium #6: --catalog large registers synthetic MCP tools via Hermes's real path, defers them, and cleans up."""
    pytest.importorskip("agent.runtime_cwd")
    pytest.importorskip("hermes_cli.config")
    smoke = _load_smoke_module("live_smoke_r3_med6")

    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(
        f"model:\n  provider: devin-direct\n  default: {smoke.MODEL}\n",
        encoding="utf-8",
    )
    smoke_work = tmp_path / "smoke_work"
    smoke_work.mkdir()

    fake_home = tmp_path / "fake_user_home"
    fake_user_hermes = fake_home / ".hermes"
    fake_user_hermes.mkdir(parents=True)
    user_soul_sentinel = "FAKE_USER_HERMES_SOUL_SENTINEL_88312"
    (fake_user_hermes / "SOUL.md").write_text(f"{user_soul_sentinel}\n", encoding="utf-8")
    (fake_user_hermes / "config.yaml").write_text(
        "mcp_servers:\n  private_user_mcp:\n    enabled: true\n",
        encoding="utf-8",
    )
    before_user_hermes = smoke._snapshot_dir_files([fake_user_hermes])

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("HERMES_PROFILE", raising=False)

    tools, sys_prompt, meta = smoke._build_realistic_hermes_context(
        smoke.MODEL,
        work_dir=smoke_work,
        catalog="large",
    )

    after_user_hermes = smoke._snapshot_dir_files([fake_user_hermes])
    assert before_user_hermes == after_user_hermes
    assert user_soul_sentinel not in sys_prompt
    assert "private_user_mcp" not in meta["enabled_toolsets"]

    tool_map = {t["function"]["name"]: t["function"] for t in tools}
    assert meta["catalog"] == "large"
    assert meta["uncollapsed_tool_count"] >= 50
    assert meta["deferred_tool_count"] >= 48
    assert meta["synthetic_tool_count"] == 48
    assert set(meta["synthetic_mcp_servers"]) == {
        "smoke_issues",
        "smoke_calendar",
        "smoke_docs",
        "smoke_analytics",
    }
    assert smoke.BRIDGE_TOOL_NAMES.issubset(tool_map.keys())
    # Synthetic MCP tools must be collapsed behind the bridge, never exposed directly.
    assert not any(name.startswith("mcp__smoke_") for name in tool_map)

    # Hermes c627ec8 embeds its real deferred-tool guidance + catalog inside tool_search's description.
    ts_desc = tool_map["tool_search"]["description"]
    assert "loaded on demand" in ts_desc
    assert "Deferred tool catalog" in ts_desc
    assert "tool_describe" in ts_desc
    assert "tool_call" in ts_desc
    for ns in ("smoke_issues", "smoke_calendar", "smoke_docs", "smoke_analytics"):
        assert ns in ts_desc
    assert len(sys_prompt) > 1000
    assert str(smoke_work.resolve()) in sys_prompt

    # Registry cleanup: no synthetic tools remain registered after return.
    registry = importlib.import_module("tools.registry").registry
    assert registry.get_entry("mcp__smoke_issues__list_issues") is None
    assert not any(e.name.startswith("mcp__smoke_") for e in registry.get_all_entries())

    # Default catalog call afterward must return normal uncollapsed count without synthetic tools.
    _default_tools, _default_prompt, default_meta = smoke._build_realistic_hermes_context(
        smoke.MODEL,
        work_dir=smoke_work,
        catalog="default",
    )
    assert default_meta["catalog"] == "default"
    assert default_meta["synthetic_tool_count"] == 0
    assert default_meta["uncollapsed_tool_count"] < meta["uncollapsed_tool_count"]

    with pytest.raises(ValueError, match="Unsupported catalog mode"):
        smoke._build_realistic_hermes_context(smoke.MODEL, work_dir=smoke_work, catalog="bogus")


def _sample_stats_row(tool_names: list[str], called_tools: list[str] | None = None) -> dict[str, Any]:
    return {
        "tool_count": len(tool_names),
        "tool_names": list(tool_names),
        "tools_json_bytes": 12345,
        "system_prompt_chars": 7000,
        "mcp_instructions_bytes": 8000,
        "initial_prompt_bytes": 9000,
        "called_tools": list(called_tools or []),
    }


def _write_jsonl(path: Path, rows: list[Any], mode: int = 0o600) -> None:
    content = "".join(
        (row if isinstance(row, str) else json.dumps(row, ensure_ascii=False, separators=(",", ":"))) + "\n"
        for row in rows
    )
    path.write_text(content, encoding="utf-8")
    os.chmod(path, mode)


def _valid_hermes_report(stats_telemetry: dict[str, Any]) -> dict[str, Any]:
    return {
        "chat_turns": {
            "same_process": True,
            "turn1_non_empty": True,
            "turn2_non_empty": True,
            "mcp_tools_list_calls": 0,
            "native_tool_calls": [],
        },
        "date_tool_run": {
            "round_trips": 2,
            "total_hermes_tool_calls": 1,
            "hermes_terminal_calls": 1,
            "bridge_tool_calls": 0,
            "mcp_tools_list_calls": 0,
            "does_not_exist_errors": 0,
            "disallowed_command_errors": 0,
            "tool_error_results": 0,
            "reply_non_empty": True,
            "reply_contains_date": True,
            "devin_native_tool_calls": [],
        },
        "note_read_run": {
            "round_trips": 2,
            "total_hermes_tool_calls": 1,
            "hermes_read_file_calls": 1,
            "bridge_tool_calls": 0,
            "mcp_tools_list_calls": 0,
            "does_not_exist_errors": 0,
            "tool_error_results": 0,
            "reply_non_empty": True,
            "passphrase_matched": True,
            "devin_native_tool_calls": [],
        },
        "stats_telemetry": stats_telemetry,
        "cleanup": {
            "leftover_count": 0,
            "user_devin_dirs_untouched": True,
            "user_devin_dirs_untouched_during_acp": True,
        },
    }


def test_validate_stats_telemetry_and_hermes_smoke_ok_predicate(tmp_path):
    """Low #1: strict stats JSONL validation and smoke success predicate."""
    smoke = _load_smoke_module("live_smoke_r3_low1")
    tools = ["terminal", "read_file", "tool_search", "tool_describe", "tool_call"]
    forbidden = [smoke.NOTE_PASSPHRASE, "にゃっほ〜♡", "SECRET_REPLY_BODY"]

    # 1. Missing file fails.
    missing = smoke._validate_stats_telemetry(
        tmp_path / "missing.jsonl",
        expected_create_count=6,
        expected_tool_names=tools,
        forbidden_substrings=forbidden,
    )
    assert missing["exists"] is False
    assert missing["all_rows_valid"] is False
    assert missing["record_count_matches"] is False
    assert smoke._evaluate_hermes_smoke_ok(_valid_hermes_report(missing)) is False

    # 2. Empty file fails even with 0600 permissions.
    empty_path = tmp_path / "empty.jsonl"
    empty_path.write_text("", encoding="utf-8")
    os.chmod(empty_path, 0o600)
    empty = smoke._validate_stats_telemetry(
        empty_path,
        expected_create_count=6,
        expected_tool_names=tools,
        forbidden_substrings=forbidden,
    )
    assert empty["record_count"] == 0
    assert empty["mode_is_0600"] is True
    assert empty["all_rows_valid"] is False
    assert empty["record_count_matches"] is False
    assert smoke._evaluate_hermes_smoke_ok(_valid_hermes_report(empty)) is False

    # 3. Valid complete telemetry passes.
    valid_path = tmp_path / "valid.jsonl"
    valid_rows = [
        _sample_stats_row(tools, []),
        _sample_stats_row(tools, []),
        _sample_stats_row(tools, ["terminal"]),
        _sample_stats_row(tools, []),
        _sample_stats_row(tools, ["read_file"]),
        _sample_stats_row(tools, []),
    ]
    _write_jsonl(valid_path, valid_rows, mode=0o600)
    valid_stats = smoke._validate_stats_telemetry(
        valid_path,
        expected_create_count=6,
        expected_tool_names=tools,
        forbidden_substrings=forbidden,
    )
    assert valid_stats["record_count"] == 6
    assert valid_stats["record_count_matches"] is True
    assert valid_stats["all_rows_valid"] is True
    assert valid_stats["mode_is_0600"] is True
    assert valid_stats["no_body_text_leaked"] is True
    assert valid_stats["invalid_row_reasons"] == []
    valid_report = _valid_hermes_report(valid_stats)
    assert smoke._evaluate_hermes_smoke_ok(valid_report) is True

    # 4. Wrong record count fails.
    short_path = tmp_path / "short.jsonl"
    _write_jsonl(short_path, valid_rows[:4], mode=0o600)
    short_stats = smoke._validate_stats_telemetry(
        short_path,
        expected_create_count=6,
        expected_tool_names=tools,
        forbidden_substrings=forbidden,
    )
    assert short_stats["record_count_matches"] is False
    assert smoke._evaluate_hermes_smoke_ok(_valid_hermes_report(short_stats)) is False

    # 5. Extra/disallowed key fails.
    extra_key_path = tmp_path / "extra_key.jsonl"
    bad_row = {**_sample_stats_row(tools), "prompt_body": "leaked"}
    _write_jsonl(extra_key_path, [*valid_rows[:5], bad_row], mode=0o600)
    extra_stats = smoke._validate_stats_telemetry(
        extra_key_path,
        expected_create_count=6,
        expected_tool_names=tools,
        forbidden_substrings=forbidden,
    )
    assert extra_stats["all_rows_valid"] is False
    assert smoke._evaluate_hermes_smoke_ok(_valid_hermes_report(extra_stats)) is False

    # 6. Disallowed tool name / prose in called_tools fails.
    prose_called_path = tmp_path / "prose_called.jsonl"
    _write_jsonl(
        prose_called_path,
        [*valid_rows[:5], _sample_stats_row(tools, ["unallowed_tool_or_prose"])],
        mode=0o600,
    )
    prose_stats = smoke._validate_stats_telemetry(
        prose_called_path,
        expected_create_count=6,
        expected_tool_names=tools,
        forbidden_substrings=forbidden,
    )
    assert prose_stats["all_rows_valid"] is False
    assert smoke._evaluate_hermes_smoke_ok(_valid_hermes_report(prose_stats)) is False

    # 7. Body text leakage fails.
    leak_path = tmp_path / "leak.jsonl"
    _write_jsonl(
        leak_path,
        [*valid_rows[:5], {**_sample_stats_row(tools), "called_tools": [smoke.NOTE_PASSPHRASE]}],
        mode=0o600,
    )
    leak_stats = smoke._validate_stats_telemetry(
        leak_path,
        expected_create_count=6,
        expected_tool_names=tools,
        forbidden_substrings=forbidden,
    )
    assert leak_stats["no_body_text_leaked"] is False
    assert leak_stats["all_rows_valid"] is False
    assert smoke._evaluate_hermes_smoke_ok(_valid_hermes_report(leak_stats)) is False

    # 8. Non-0600 file permissions fail.
    loose_path = tmp_path / "loose.jsonl"
    _write_jsonl(loose_path, valid_rows, mode=0o644)
    loose_stats = smoke._validate_stats_telemetry(
        loose_path,
        expected_create_count=6,
        expected_tool_names=tools,
        forbidden_substrings=forbidden,
    )
    assert loose_stats["mode_is_0600"] is False
    assert smoke._evaluate_hermes_smoke_ok(_valid_hermes_report(loose_stats)) is False

    # 9. user_devin_dirs_untouched=False or user_devin_dirs_untouched_during_acp=False fails ok predicate.
    dirty_user_dir = copy.deepcopy(valid_report)
    dirty_user_dir["cleanup"]["user_devin_dirs_untouched"] = False
    assert smoke._evaluate_hermes_smoke_ok(dirty_user_dir) is False

    dirty_acp_dir = copy.deepcopy(valid_report)
    dirty_acp_dir["cleanup"]["user_devin_dirs_untouched_during_acp"] = False
    assert smoke._evaluate_hermes_smoke_ok(dirty_acp_dir) is False


def test_validate_stats_telemetry_never_republishes_unvalidated_rows_or_secret_keys(tmp_path):
    """Astra r4 Medium #5: failed telemetry validation must never leak raw keys, values, or sample rows."""
    smoke = _load_smoke_module("live_smoke_r4_med5")
    tools = ["terminal", "read_file"]
    forbidden = ["SECRET_VAL_XYZ", "FORBIDDEN_BODY_MARKER"]

    # 1. Unexpected secret key + secret value in row 0: never republished in sample or reasons.
    secret_key_path = tmp_path / "secret_key.jsonl"
    bad_first_row = {
        **_sample_stats_row(tools, ["terminal"]),
        "SECRET_KEY_ABC": "SECRET_VAL_XYZ",
    }
    _write_jsonl(secret_key_path, [bad_first_row], mode=0o600)
    res_secret = smoke._validate_stats_telemetry(
        secret_key_path,
        expected_create_count=1,
        expected_tool_names=tools,
        forbidden_substrings=forbidden,
    )
    serialized_secret = json.dumps(res_secret, ensure_ascii=False)
    assert res_secret["all_rows_valid"] is False
    assert res_secret["no_body_text_leaked"] is False
    assert res_secret["sample_first_record"] is None
    assert "SECRET_KEY_ABC" not in serialized_secret
    assert "SECRET_VAL_XYZ" not in serialized_secret
    assert any("extra_count=1" in r for r in res_secret["invalid_row_reasons"])

    # 2. Invalid JSON with embedded secret text: no exception detail or raw snippet leaked.
    bad_json_path = tmp_path / "bad_json.jsonl"
    _write_jsonl(bad_json_path, ['{"broken": "SECRET_RAW_JSON_999"'], mode=0o600)
    res_bad_json = smoke._validate_stats_telemetry(
        bad_json_path,
        expected_create_count=1,
        expected_tool_names=tools,
        forbidden_substrings=["SECRET_RAW_JSON_999"],
    )
    serialized_bad_json = json.dumps(res_bad_json, ensure_ascii=False)
    assert res_bad_json["all_rows_valid"] is False
    assert res_bad_json["sample_first_record"] is None
    assert res_bad_json["invalid_row_reasons"] == ["line 1: invalid JSON"]
    assert "SECRET_RAW_JSON_999" not in serialized_bad_json

    # 3. Malformed tool_count containing secret string: raw value never echoed into reasons or sample.
    bad_count_path = tmp_path / "bad_count.jsonl"
    bad_count_row = {**_sample_stats_row(tools, []), "tool_count": "SECRET_COUNT_777"}
    _write_jsonl(bad_count_path, [bad_count_row], mode=0o600)
    res_bad_count = smoke._validate_stats_telemetry(
        bad_count_path,
        expected_create_count=1,
        expected_tool_names=tools,
        forbidden_substrings=["SECRET_COUNT_777"],
    )
    serialized_bad_count = json.dumps(res_bad_count, ensure_ascii=False)
    assert res_bad_count["all_rows_valid"] is False
    assert res_bad_count["sample_first_record"] is None
    assert "SECRET_COUNT_777" not in serialized_bad_count
    assert any("tool_count mismatch (expected 2)" in r for r in res_bad_count["invalid_row_reasons"])

    # 4. Schema-valid row when forbidden text is detected in file: sample_first_record must still be None.
    leak_valid_schema_path = tmp_path / "leak_valid_schema.jsonl"
    valid_row = _sample_stats_row(tools, ["terminal"])
    _write_jsonl(leak_valid_schema_path, [valid_row], mode=0o600)
    res_leak = smoke._validate_stats_telemetry(
        leak_valid_schema_path,
        expected_create_count=1,
        expected_tool_names=tools,
        forbidden_substrings=["terminal"],
    )
    assert res_leak["all_rows_valid"] is True
    assert res_leak["no_body_text_leaked"] is False
    assert res_leak["sample_first_record"] is None

    # 5. Clean valid row with matching count and 0600 mode includes sample_first_record.
    res_clean = smoke._validate_stats_telemetry(
        leak_valid_schema_path,
        expected_create_count=1,
        expected_tool_names=tools,
        forbidden_substrings=forbidden,
    )
    assert res_clean["all_rows_valid"] is True
    assert res_clean["no_body_text_leaked"] is True
    assert res_clean["record_count_matches"] is True
    assert res_clean["mode_is_0600"] is True
    assert res_clean["sample_first_record"] == valid_row

    # 6. Count mismatch suppresses sample_first_record even when row schema is valid.
    res_count_mismatch = smoke._validate_stats_telemetry(
        leak_valid_schema_path,
        expected_create_count=2,
        expected_tool_names=tools,
        forbidden_substrings=forbidden,
    )
    assert res_count_mismatch["all_rows_valid"] is True
    assert res_count_mismatch["record_count_matches"] is False
    assert res_count_mismatch["sample_first_record"] is None

    # 7. Loose file permissions (0644) suppress sample_first_record even when row schema & count match.
    os.chmod(leak_valid_schema_path, 0o644)
    res_bad_mode = smoke._validate_stats_telemetry(
        leak_valid_schema_path,
        expected_create_count=1,
        expected_tool_names=tools,
        forbidden_substrings=forbidden,
    )
    assert res_bad_mode["all_rows_valid"] is True
    assert res_bad_mode["mode_is_0600"] is False
    assert res_bad_mode["sample_first_record"] is None


def test_watched_user_devin_dirs_covers_xdg_and_macos_and_deduplicates(tmp_path, monkeypatch):
    """Astra r4 High #1: watched user Devin directories cover default, macOS, and custom XDG paths."""
    smoke = _load_smoke_module("live_smoke_r4_watched_dirs")

    fake_home = tmp_path / "fake_home"
    custom_xdg_cfg = tmp_path / "custom_xdg_cfg"
    custom_xdg_data = tmp_path / "custom_xdg_data"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(custom_xdg_cfg))
    monkeypatch.setenv("XDG_DATA_HOME", str(custom_xdg_data))

    watched = smoke._watched_user_devin_dirs()
    assert watched == [
        fake_home / ".config" / "devin",
        fake_home / ".local" / "share" / "devin",
        fake_home / "Library" / "Application Support" / "devin",
        custom_xdg_cfg / "devin",
        custom_xdg_data / "devin",
    ]

    # When XDG vars point to the standard HOME locations, paths are deduplicated.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(fake_home / ".config") + "/")
    monkeypatch.setenv("XDG_DATA_HOME", str(fake_home / ".local" / "share"))
    deduped = smoke._watched_user_devin_dirs()
    assert deduped == [
        fake_home / ".config" / "devin",
        fake_home / ".local" / "share" / "devin",
        fake_home / "Library" / "Application Support" / "devin",
    ]


def test_isolated_devin_probe_env_keeps_user_devin_dirs_untouched(tmp_path, monkeypatch):
    """Astra r4 High #1: _isolated_devin_probe_env never symlinks or copies user credentials."""
    smoke = _load_smoke_module("live_smoke_r3_probe_env")
    assert "os.symlink" not in SMOKE_PATH.read_text(encoding="utf-8")

    fake_home = tmp_path / "fake_user_home"
    user_cfg_dir = fake_home / ".config" / "devin"
    user_data_dir = fake_home / ".local" / "share" / "devin"
    user_cfg_dir.mkdir(parents=True)
    user_data_dir.mkdir(parents=True)
    (user_cfg_dir / "config.json").write_text('{"existing": true}\n', encoding="utf-8")
    real_creds = user_data_dir / "credentials.toml"
    real_creds.write_text('token = "dummy"\n', encoding="utf-8")

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)

    watched = smoke._watched_user_devin_dirs()
    before = smoke._snapshot_dir_files(watched)

    probe_root = tmp_path / "probe_root"
    with smoke._isolated_devin_probe_env(probe_root):
        assert Path(os.environ["HOME"]) == probe_root / "home"
        assert Path(os.environ["XDG_CONFIG_HOME"]) == probe_root / "xdg_config"
        assert Path(os.environ["XDG_DATA_HOME"]) == probe_root / "xdg_data"
        # No symlink or copy of user credentials.toml may exist anywhere in probe_root.
        assert not (probe_root / "xdg_data" / "devin" / "credentials.toml").exists()
        assert not (probe_root / "xdg_data" / "devin" / "credentials.toml").is_symlink()
        assert not (probe_root / "home" / ".local" / "share" / "devin" / "credentials.toml").exists()
        assert not (probe_root / "home" / ".local" / "share" / "devin" / "credentials.toml").is_symlink()
        # Simulate `devin auth status` writing state/cache files under XDG dirs.
        (Path(os.environ["XDG_CONFIG_HOME"]) / "devin" / "probe_state.json").write_text("{}", encoding="utf-8")
        (Path(os.environ["XDG_DATA_HOME"]) / "devin" / "probe.log").write_text("ok\n", encoding="utf-8")

    # Default _probe_setup_status skips calling profile.setup_status() completely.
    probe_calls: list[dict[str, str]] = []

    def _fake_setup_status() -> dict[str, Any]:
        probe_calls.append({"HOME": os.environ.get("HOME", "")})
        return {"available": True, "logged_in": False}

    fake_profile = types.SimpleNamespace(setup_status=_fake_setup_status)
    skipped = smoke._probe_setup_status(fake_profile, tmp_path / "probe_skipped", allow_auth_probe=False)
    assert skipped["skipped"] is True
    assert probe_calls == []

    # Opt-in allow_auth_probe=True runs inside isolated probe env without symlinking credentials.
    probed = smoke._probe_setup_status(fake_profile, tmp_path / "probe_optin", allow_auth_probe=True)
    assert probed == {"available": True, "logged_in": False}
    assert len(probe_calls) == 1
    assert Path(probe_calls[0]["HOME"]) == tmp_path / "probe_optin" / "home"

    # Original environment restored and user Devin directories untouched.
    assert os.environ.get("HOME") == str(fake_home)
    assert "XDG_CONFIG_HOME" not in os.environ
    assert "XDG_DATA_HOME" not in os.environ
    after = smoke._snapshot_dir_files(watched)
    assert before == after
