#!/usr/bin/env python3
"""Live smoke test for ``hermes_plugin/devin-direct`` against real Devin CLI (``swe-2-1-medium``).

Runs inside an isolated temporary ``HERMES_HOME`` (never writes to ``~/.hermes``,
``~/.config/devin``, or ``~/.local/share/devin``) and records measured timings,
tool-call round trips, native-tool audit counts, and leftover-process checks into
``evidence/live-smoke.json``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_SRC = REPO_ROOT / "hermes_plugin" / "devin-direct"
DEFAULT_HERMES_ROOT = Path(os.environ.get("HERMES_AGENT_ROOT", "/home/tr4ube/.local/share/hermes-clean-main-c627ec8"))
EVIDENCE_PATH = REPO_ROOT / "evidence" / "live-smoke.json"
HERMES_EVIDENCE_PATH = REPO_ROOT / "evidence" / "live-smoke-hermes-full.json"
MODEL = "swe-2-1-medium"
BRIDGE_TOOL_NAMES = frozenset({"tool_search", "tool_describe", "tool_call"})
NOTE_PASSPHRASE = "HERMES-SAKURA-7391"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _hermes_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "terminal",
                "description": "Run a shell command in the local environment and return stdout/stderr.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Shell command to execute."},
                    },
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_files",
                "description": "Search for text in files.",
                "parameters": {
                    "type": "object",
                    "properties": {"pattern": {"type": "string"}},
                    "required": ["pattern"],
                },
            },
        },
    ]


def _session_pid(client: Any, hermes_session_id: str) -> tuple[Any, int | None]:
    """Read the currently active session object and PID for ``hermes_session_id``."""
    for sess in client.active_sessions():
        if getattr(sess, "hermes_session_id", None) == hermes_session_id:
            return sess, sess.pid
    return None, None


def _run_allowed_terminal_command(args: Any) -> tuple[str, bool, bool]:
    """Execute ``['date']`` without a shell only when ``args['command'] == 'date'``."""
    raw_cmd = args.get("command") if isinstance(args, dict) else None
    if raw_cmd != "date":
        return (
            f"Error: Refused disallowed smoke-test command (expected exact 'date'): {raw_cmd!r}",
            True,
            False,
        )
    proc = subprocess.run(["date"], shell=False, capture_output=True, text=True, timeout=10)
    return (proc.stdout + proc.stderr).strip(), proc.returncode != 0, True


def _run_allowed_read_file(args: Any, allowed_root: Path) -> tuple[str, bool, bool]:
    """Read a text file strictly confined to ``allowed_root``, formatted like Hermes ``read_file``."""
    raw_path = args.get("path") if isinstance(args, dict) else None
    if not isinstance(raw_path, str) or not raw_path.strip():
        return json.dumps({"error": "path is required and must be a non-empty string"}), True, False
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = allowed_root / candidate
    try:
        resolved = candidate.resolve()
        root_resolved = allowed_root.resolve()
        if not resolved.is_relative_to(root_resolved):
            return (
                json.dumps({"error": f"Refused read_file outside smoke dir: {raw_path!r}"}),
                True,
                False,
            )
    except OSError as exc:
        return json.dumps({"error": f"Invalid path: {exc}"}), True, False
    if not resolved.is_file():
        return json.dumps({"error": f"File not found: {raw_path}"}), True, False
    lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
    numbered = "\n".join(f"{idx}|{line}" for idx, line in enumerate(lines, start=1))
    return json.dumps({"content": numbered, "total_lines": len(lines)}, ensure_ascii=False), False, True


def _reply_contains_date(reply: str, actual_date_output: str) -> bool:
    """Verify ``reply`` is non-empty and carries real date/time evidence from ``actual_date_output``."""
    text = (reply or "").strip()
    if not text:
        return False
    # Check year (4 digits) and HH:MM from the executed `date` output.
    # Avoid \b because Japanese suffixes like "2026年" are Unicode \w characters.
    year_match = re.search(r"(?<!\d)(20\d{2})(?!\d)", actual_date_output)
    time_match = re.search(r"(?<!\d)(\d{2}:\d{2})(?::\d{2})?(?!\d)", actual_date_output)
    has_year = bool(year_match and year_match.group(1) in text)
    has_time = bool(time_match and time_match.group(1) in text)
    if has_year and has_time:
        return True
    # Fallback: whitespace-normalized comparison.
    norm_actual = " ".join(actual_date_output.split())
    norm_reply = " ".join(text.split())
    return bool(norm_actual and norm_actual in norm_reply)


def _session_mcp_stats(sess: Any) -> dict[str, Any]:
    """Extract startup timings and MCP request counts from a ``DevinSession``."""
    timings = dict(getattr(sess, "startup_timings", {}) or {})
    srv = getattr(sess, "mcp_server", None)
    counts: dict[str, int] = {}
    handshake_sec: float | None = None
    instructions_chars = 0
    instructions_bytes = 0
    compact_tools_list_bytes = 0
    if srv is not None:
        counts = dict(getattr(srv, "request_counts", {}) or {})
        started = getattr(srv, "handshake_started_at", None)
        completed = getattr(srv, "handshake_completed_at", None)
        if started is not None and completed is not None:
            handshake_sec = round(max(0.0, completed - started), 4)
        instr = getattr(srv, "instructions", "") or ""
        instructions_chars = len(instr)
        instructions_bytes = len(instr.encode("utf-8"))
        compact_manifest = getattr(srv, "compact_manifest", None)
        if compact_manifest is not None:
            compact_tools_list_bytes = len(
                json.dumps({"tools": compact_manifest}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            )
    return {
        "startup_timings": timings,
        "mcp_handshake_seconds": handshake_sec,
        "mcp_request_counts": counts,
        "mcp_tools_list_calls": int(counts.get("tools/list", 0)),
        "mcp_instructions_chars": instructions_chars,
        "mcp_instructions_bytes": instructions_bytes,
        "mcp_compact_tools_list_bytes": compact_tools_list_bytes,
        "initial_prompt_bytes": int(getattr(sess, "initial_prompt_bytes", 0) or 0) if sess is not None else 0,
    }


def _build_realistic_hermes_context(model: str) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    """Load real Hermes CLI oneshot tool definitions and system prompt matching c627ec8.

    Mirrors ``hermes_cli/oneshot.py`` + ``agent/agent_init.py``:
    - ``enabled_toolsets = sorted(_get_platform_tools(cfg, "cli"))``
    - ``disabled_toolsets = session_disabled_toolsets(None, "cli", oneshot=True)``
    - ``model_tools.get_tool_definitions(enabled_toolsets=..., disabled_toolsets=..., quiet_mode=True)``
    - ``agent_tool_surface(agent, tools)`` (applies oneshot ``delegate_task`` schema)
    - ``agent.system_prompt.build_system_prompt(agent)`` with ``HERMES_SINGLE_QUERY_SESSION=1``
    """
    os.environ["HERMES_SINGLE_QUERY_SESSION"] = "1"
    config_mod = importlib.import_module("hermes_cli.config")
    tools_config_mod = importlib.import_module("hermes_cli.tools_config")
    toolsets_mod = importlib.import_module("toolsets")
    model_tools = importlib.import_module("model_tools")
    system_prompt_mod = importlib.import_module("agent.system_prompt")
    tool_search_mod = importlib.import_module("tools.tool_search")

    cfg = config_mod.load_config()
    enabled_toolsets = sorted(tools_config_mod._get_platform_tools(cfg, "cli"))
    disabled_toolsets = toolsets_mod.session_disabled_toolsets(None, "cli", oneshot=True)

    # Clear memoized tool-defs cache so tmp HERMES_HOME config.yaml is freshly read.
    if hasattr(model_tools, "_clear_tool_defs_cache"):
        model_tools._clear_tool_defs_cache()

    raw_uncollapsed = model_tools.get_tool_definitions(
        enabled_toolsets=enabled_toolsets,
        disabled_toolsets=disabled_toolsets,
        quiet_mode=True,
        skip_tool_search_assembly=True,
    )
    assembled_tools = model_tools.get_tool_definitions(
        enabled_toolsets=enabled_toolsets,
        disabled_toolsets=disabled_toolsets,
        quiet_mode=True,
    )
    deferred_names = sorted(tool_search_mod.scoped_deferrable_names(raw_uncollapsed))

    class _SmokeAgent:
        def __init__(self) -> None:
            self.model = model
            self.provider = "devin-direct"
            self.platform = "cli"
            self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S_smoke")
            self.pass_session_id = False
            self.valid_tool_names: set[str] = set()
            self.ephemeral_system_prompt = None
            self._memory_store = None
            self._memory_manager = None
            self._memory_enabled = False
            self._user_profile_enabled = False
            self._cached_system_prompt = None
            self._cached_system_prompt_static = None
            self._platform_hint_overrides = None
            self.context_compressor = None
            self.enabled_toolsets = enabled_toolsets
            self.disabled_toolsets = disabled_toolsets
            self.tools: list[dict[str, Any]] = []
            self.load_soul_identity = False
            self.skip_context_files = False
            self._tool_use_enforcement = "auto"
            self._execution_guidance = "auto"
            self._task_completion_guidance = True
            self._parallel_tool_call_guidance = True
            self._environment_probe = True
            self._bot_mode_protocol = True
            self._session_db = None
            self.session_start = None
            self.skip_memory = True
            self._skills_disabled = False
            self._auto_load_skills = ()
            self._pinned_skills = ()
            self._is_delegated_child = False
            self._oneshot_session = True
            self.oneshot = True

        def _emit_diagnostic_status(self, _msg: str) -> None:
            return

    agent = _SmokeAgent()
    tools = toolsets_mod.agent_tool_surface(agent, assembled_tools)
    agent.tools = tools
    agent.valid_tool_names = {
        t["function"]["name"]
        for t in tools
        if isinstance(t, dict) and isinstance(t.get("function"), dict) and t["function"].get("name")
    }
    sys_prompt = system_prompt_mod.build_system_prompt(agent)
    meta = {
        "enabled_toolsets": enabled_toolsets,
        "disabled_toolsets": list(disabled_toolsets or []),
        "uncollapsed_tool_count": len(raw_uncollapsed),
        "deferred_tool_count": len(deferred_names),
        "deferred_tool_names": deferred_names,
        "tools_json_bytes": len(json.dumps(tools, ensure_ascii=False, separators=(",", ":")).encode("utf-8")),
    }
    return tools, sys_prompt, meta


def _snapshot_dir_files(dirs: list[Path]) -> dict[str, list[tuple[str, int, int]] | None]:
    """Record ``(relpath, st_mtime_ns, st_size)`` for every file under each dir without reading contents."""
    snapshots: dict[str, list[tuple[str, int, int]] | None] = {}
    for root in dirs:
        if not root.exists():
            snapshots[str(root)] = None
            continue
        entries: list[tuple[str, int, int]] = []
        for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
            for filename in filenames:
                full = Path(dirpath) / filename
                try:
                    st = os.lstat(full)
                except OSError:
                    continue
                entries.append((str(full.relative_to(root)), st.st_mtime_ns, st.st_size))
        entries.sort()
        snapshots[str(root)] = entries
    return snapshots


def _consume_stream(stream: Any) -> tuple[Any, dict[str, int]]:
    text_chunks = 0
    reasoning_chunks = 0
    final_response = None
    for chunk in stream:
        delta = chunk.choices[0].delta
        if getattr(delta, "content", None):
            text_chunks += 1
        if getattr(delta, "reasoning_content", None):
            reasoning_chunks += 1
        if hasattr(chunk, "_response"):
            final_response = chunk._response
    return final_response, {"text_chunks": text_chunks, "reasoning_chunks": reasoning_chunks}


def _run_hermes_tool_scenario(
    client: Any,
    *,
    session_id: str,
    sys_prompt: str,
    tools: list[dict[str, Any]],
    user_prompt: str,
    allowed_note_dir: Path | None,
    spawned_pids: set[int],
    timeout: float = 90.0,
) -> dict[str, Any]:
    """Run one Hermes-loop tool scenario and collect detailed call/timing/error telemetry."""
    model_tools = importlib.import_module("model_tools")
    tool_names = {t["function"]["name"] for t in tools}
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    call_counts: dict[str, int] = {}
    does_not_exist_errors = 0
    disallowed_command_errors = 0
    tool_error_results = 0
    round_trips = 0
    tool_invocations: list[dict[str, Any]] = []
    actual_date_output = ""
    final_reply = ""
    sess = None

    t_start = time.monotonic()
    for _ in range(6):
        round_trips += 1
        stream = client.chat.completions.create(
            model=MODEL,
            messages=msgs,
            tools=tools,
            stream=True,
            hermes_session_id=session_id,
            timeout=timeout,
        )
        resp, _stream_stats = _consume_stream(stream)
        sess, pid = _session_pid(client, session_id)
        if pid:
            spawned_pids.add(pid)
        msg = resp.choices[0].message
        tcs = msg.tool_calls or []
        if not tcs:
            final_reply = msg.content or ""
            break

        msgs.append(
            {
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [tc.model_dump() for tc in tcs],
            }
        )
        for tc in tcs:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except ValueError:
                args = {}
            call_counts[name] = call_counts.get(name, 0) + 1
            if name not in tool_names:
                does_not_exist_errors += 1
                result_text = f"Error: Tool '{name}' does not exist."
                is_err = True
            elif name == "terminal":
                raw_out, is_err, allowed = _run_allowed_terminal_command(args)
                if not allowed:
                    disallowed_command_errors += 1
                    result_text = json.dumps({"error": raw_out, "exit_code": 1}, ensure_ascii=False)
                else:
                    actual_date_output = raw_out
                    result_text = json.dumps({"output": raw_out, "exit_code": 0}, ensure_ascii=False)
            elif name == "read_file" and allowed_note_dir is not None:
                result_text, is_err, _allowed = _run_allowed_read_file(args, allowed_note_dir)
            elif name in BRIDGE_TOOL_NAMES:
                result_text = str(
                    model_tools.handle_function_call(
                        name,
                        args,
                        task_id=session_id,
                        enabled_tools=tool_names,
                    )
                )
                try:
                    parsed = json.loads(result_text)
                    is_err = isinstance(parsed, dict) and bool(parsed.get("error"))
                except ValueError:
                    is_err = "error" in result_text.lower()
            else:
                result_text = json.dumps({"error": f"Tool '{name}' is not enabled in this smoke test"})
                is_err = True

            if is_err or "does not exist" in result_text.lower():
                tool_error_results += 1
            tool_invocations.append(
                {
                    "id": tc.id,
                    "name": name,
                    "arguments": args,
                    "is_error": is_err,
                }
            )
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_text,
                    "is_error": is_err,
                }
            )

    total_sec = round(time.monotonic() - t_start, 3)
    mcp_stats = _session_mcp_stats(sess)
    bridge_calls = sum(call_counts.get(b, 0) for b in BRIDGE_TOOL_NAMES)
    return {
        "total_seconds": total_sec,
        "round_trips": round_trips,
        "total_hermes_tool_calls": sum(call_counts.values()),
        "tool_call_counts": call_counts,
        "bridge_tool_calls": bridge_calls,
        "does_not_exist_errors": does_not_exist_errors,
        "disallowed_command_errors": disallowed_command_errors,
        "tool_error_results": tool_error_results,
        "tool_invocations": tool_invocations,
        "final_reply": final_reply,
        "reply_non_empty": bool((final_reply or "").strip()),
        "actual_date_output": actual_date_output or None,
        "devin_native_tool_calls": list(sess.native_tool_calls) if sess else [],
        "devin_denied_permissions": len(sess.denied_permissions) if sess else 0,
        "devin_session_prompt_count": sess.turn_count if sess else 0,
        **mcp_stats,
    }


def run_hermes_mode(output_path: Path) -> int:
    """Run realistic Hermes smoke (full ``model_tools`` + ``build_system_prompt``) on ``swe-2-1-medium``."""
    watched_dirs = [
        Path.home() / ".config" / "devin",
        Path.home() / ".local" / "share" / "devin",
    ]
    before_snapshot = _snapshot_dir_files(watched_dirs)

    spawned_pids: set[int] = set()
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "hermes",
        "model": MODEL,
        "provider": "devin-direct",
    }

    with tempfile.TemporaryDirectory(prefix="hermes-devin-direct-real-smoke-") as tmp_home:
        home_path = Path(tmp_home)
        work_dir = home_path / "smoke_work"
        work_dir.mkdir(parents=True, exist_ok=True)
        note_path = work_dir / "note.txt"
        note_path.write_text(f"合言葉: {NOTE_PASSPHRASE}\n", encoding="utf-8")

        shutil.copytree(PLUGIN_SRC, home_path / "plugins" / "model-providers" / "devin-direct")
        (home_path / "config.yaml").write_text(
            f"model:\n  provider: devin-direct\n  default: {MODEL}\n",
            encoding="utf-8",
        )
        stats_path = home_path / "devin-direct-stats.jsonl"
        os.environ["HERMES_HOME"] = str(home_path)
        os.environ["HERMES_DEVIN_DIRECT_STATS"] = str(stats_path)
        os.environ.pop("HERMES_PROFILE", None)

        tools, sys_prompt, ctx_meta = _build_realistic_hermes_context(MODEL)
        report["hermes_context"] = {
            "tool_count": len(tools),
            "tool_names": [t["function"]["name"] for t in tools],
            "has_deferred_bridge": all(
                name in {t["function"]["name"] for t in tools} for name in BRIDGE_TOOL_NAMES
            ),
            "system_prompt_chars": len(sys_prompt),
            **ctx_meta,
        }

        providers = importlib.import_module("providers")
        profile = providers.get_provider_profile("devin-direct")
        assert profile is not None and profile.name == "devin-direct", "devin-direct profile not loaded"
        report["setup_status"] = profile.setup_status()
        before_acp_snapshot = _snapshot_dir_files(watched_dirs)

        client = profile.create_client()
        try:
            # --- Scenario 1: 2-turn chat with real Hermes system prompt + all 20 tools ---
            chat_msgs: list[dict[str, Any]] = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "にゃっほ〜♡ ひとことで返して"},
            ]
            t0 = time.monotonic()
            s1 = client.chat.completions.create(
                model=MODEL,
                messages=chat_msgs,
                tools=tools,
                stream=True,
                hermes_session_id="smoke-hermes-chat",
                timeout=90,
            )
            r1, stats1 = _consume_stream(s1)
            t1_sec = round(time.monotonic() - t0, 3)
            chat_sess1, pid1 = _session_pid(client, "smoke-hermes-chat")
            if pid1:
                spawned_pids.add(pid1)
            chat_mcp1 = _session_mcp_stats(chat_sess1)
            startup_tot = chat_mcp1["startup_timings"].get("total_startup_seconds", 0.0)
            turn1_inference_sec = round(max(0.0, t1_sec - startup_tot), 3)

            reply1 = (r1.choices[0].message.content or "").strip()
            chat_msgs.append({"role": "assistant", "content": r1.choices[0].message.content})
            chat_msgs.append({"role": "user", "content": "ありがとう！好きな季節を一言で教えて。"})

            t0 = time.monotonic()
            s2 = client.chat.completions.create(
                model=MODEL,
                messages=chat_msgs,
                tools=tools,
                stream=True,
                hermes_session_id="smoke-hermes-chat",
                timeout=90,
            )
            r2, stats2 = _consume_stream(s2)
            t2_sec = round(time.monotonic() - t0, 3)
            chat_sess2, pid2 = _session_pid(client, "smoke-hermes-chat")
            if pid2:
                spawned_pids.add(pid2)
            reply2 = (r2.choices[0].message.content or "").strip()

            chat_sessions = [chat_sess1] if chat_sess1 is chat_sess2 else [chat_sess1, chat_sess2]
            chat_native_calls = [
                call for sess in chat_sessions if sess is not None for call in sess.native_tool_calls
            ]
            chat_denied_perms = sum(
                len(sess.denied_permissions) for sess in chat_sessions if sess is not None
            )

            report["chat_turns"] = {
                "turn1_seconds": t1_sec,
                "turn1_inference_seconds": turn1_inference_sec,
                "turn2_seconds": t2_sec,
                "same_process": pid1 is not None and pid2 is not None and pid1 == pid2 and chat_sess1 is chat_sess2,
                "pid_turn1": pid1,
                "pid_turn2": pid2,
                "turn1_reply": reply1,
                "turn2_reply": reply2,
                "turn1_non_empty": bool(reply1),
                "turn2_non_empty": bool(reply2),
                "turn1_stream_chunks": stats1,
                "turn2_stream_chunks": stats2,
                "turn1_usage": r1.usage.model_dump() if hasattr(r1.usage, "model_dump") else {},
                "turn2_usage": r2.usage.model_dump() if hasattr(r2.usage, "model_dump") else {},
                "turn2_cached_tokens": r2.usage.prompt_tokens_details.cached_tokens,
                "native_tool_calls": chat_native_calls,
                "denied_permissions": chat_denied_perms,
                **chat_mcp1,
            }

            # --- Scenario 2: terminal date (1 call, 0 bridge calls, 0 errors, non-empty date reply) ---
            date_res = _run_hermes_tool_scenario(
                client,
                session_id="smoke-hermes-date",
                sys_prompt=sys_prompt,
                tools=tools,
                user_prompt="terminal で date を実行して結果だけ教えて",
                allowed_note_dir=None,
                spawned_pids=spawned_pids,
            )
            date_res["hermes_terminal_calls"] = date_res["tool_call_counts"].get("terminal", 0)
            date_res["reply_contains_date"] = _reply_contains_date(
                date_res["final_reply"],
                date_res["actual_date_output"] or "",
            )
            report["date_tool_run"] = date_res

            # --- Scenario 3: note.txt read_file (1 call, 0 bridge calls, 0 errors, exact passphrase) ---
            note_res = _run_hermes_tool_scenario(
                client,
                session_id="smoke-hermes-note",
                sys_prompt=sys_prompt,
                tools=tools,
                user_prompt=f"{note_path} を読んで合言葉だけ答えて",
                allowed_note_dir=work_dir,
                spawned_pids=spawned_pids,
            )
            note_res["hermes_read_file_calls"] = note_res["tool_call_counts"].get("read_file", 0)
            note_res["expected_passphrase"] = NOTE_PASSPHRASE
            note_res["passphrase_matched"] = NOTE_PASSPHRASE in (note_res["final_reply"] or "")
            report["note_read_run"] = note_res
        finally:
            client.close()
            os.environ.pop("HERMES_DEVIN_DIRECT_STATS", None)

        if stats_path.is_file():
            raw_stats = stats_path.read_text(encoding="utf-8")
            parsed_rows = [json.loads(line) for line in raw_stats.splitlines() if line.strip()]
            mode_bits = os.stat(stats_path).st_mode & 0o777
            report["stats_telemetry"] = {
                "record_count": len(parsed_rows),
                "file_mode_octal": oct(mode_bits),
                "mode_is_0600": mode_bits == 0o600,
                "no_body_text_leaked": (
                    NOTE_PASSPHRASE not in raw_stats
                    and "にゃっほ〜♡" not in raw_stats
                    and "Hermes Agent, built by Nous Research" not in raw_stats
                ),
                "sample_first_record": parsed_rows[0] if parsed_rows else None,
            }
        else:
            report["stats_telemetry"] = {"record_count": 0, "mode_is_0600": False, "no_body_text_leaked": True}

    time.sleep(0.2)
    leftover_pids = [pid for pid in sorted(spawned_pids) if _pid_alive(pid)]
    after_snapshot = _snapshot_dir_files(watched_dirs)

    report["cleanup"] = {
        "spawned_pids": sorted(spawned_pids),
        "leftover_pids": leftover_pids,
        "leftover_count": len(leftover_pids),
        "user_devin_dirs_untouched": before_snapshot == after_snapshot,
        "user_devin_dirs_untouched_during_acp": before_acp_snapshot == after_snapshot,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    chat = report["chat_turns"]
    date_run = report["date_tool_run"]
    note_run = report["note_read_run"]
    ok = (
        chat["same_process"]
        and chat["turn1_non_empty"]
        and chat["turn2_non_empty"]
        and chat["mcp_tools_list_calls"] == 0
        and len(chat["native_tool_calls"]) == 0
        and date_run["total_hermes_tool_calls"] == 1
        and date_run["hermes_terminal_calls"] == 1
        and date_run["bridge_tool_calls"] == 0
        and date_run["mcp_tools_list_calls"] == 0
        and date_run["does_not_exist_errors"] == 0
        and date_run["disallowed_command_errors"] == 0
        and date_run["tool_error_results"] == 0
        and date_run["reply_non_empty"]
        and date_run["reply_contains_date"]
        and len(date_run["devin_native_tool_calls"]) == 0
        and note_run["total_hermes_tool_calls"] == 1
        and note_run["bridge_tool_calls"] == 0
        and note_run["mcp_tools_list_calls"] == 0
        and note_run["does_not_exist_errors"] == 0
        and note_run["tool_error_results"] == 0
        and note_run["reply_non_empty"]
        and note_run["passphrase_matched"]
        and len(note_run["devin_native_tool_calls"]) == 0
        and report.get("stats_telemetry", {}).get("mode_is_0600", False)
        and report.get("stats_telemetry", {}).get("no_body_text_leaked", False)
        and report["cleanup"]["leftover_count"] == 0
    )
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live smoke test for hermes_plugin/devin-direct.")
    parser.add_argument(
        "--mode",
        choices=("minimal", "hermes"),
        default="minimal",
        help="minimal = small synthetic prompt/tools (evidence/live-smoke.json); "
        "hermes = real Hermes model_tools + build_system_prompt (evidence/live-smoke-hermes.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional override path for the JSON evidence report.",
    )
    args = parser.parse_args(argv)

    if str(DEFAULT_HERMES_ROOT) not in sys.path:
        sys.path.insert(0, str(DEFAULT_HERMES_ROOT))

    # Strip /tmp/.mount_* from PATH if present.
    clean_path = os.pathsep.join(
        p for p in os.environ.get("PATH", "").split(os.pathsep) if not p.startswith("/tmp/.mount_")
    )
    os.environ["PATH"] = clean_path

    if args.mode == "hermes":
        return run_hermes_mode(args.output or HERMES_EVIDENCE_PATH)

    output_path = args.output or EVIDENCE_PATH

    # Record recursive file (mtime_ns, size) snapshots of user dirs before running (no content reads).
    watched_dirs = [
        Path.home() / ".config" / "devin",
        Path.home() / ".local" / "share" / "devin",
    ]
    before_snapshot = _snapshot_dir_files(watched_dirs)

    spawned_pids: set[int] = set()
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "provider": "devin-direct",
    }

    with tempfile.TemporaryDirectory(prefix="hermes-devin-direct-smoke-") as tmp_home:
        home_path = Path(tmp_home)
        shutil.copytree(PLUGIN_SRC, home_path / "plugins" / "model-providers" / "devin-direct")
        os.environ["HERMES_HOME"] = str(home_path)
        os.environ.pop("HERMES_PROFILE", None)

        providers = importlib.import_module("providers")
        profile = providers.get_provider_profile("devin-direct")
        assert profile is not None and profile.name == "devin-direct", "devin-direct profile not loaded"
        report["setup_status"] = profile.setup_status()
        before_acp_snapshot = _snapshot_dir_files(watched_dirs)

        client = profile.create_client()
        try:
            # --- Scenario 1: 2-turn greeting conversation (same persistent session) ---
            sys_prompt = "You are Hermes, a concise helpful assistant. Reply briefly."
            greet_msgs: list[dict[str, Any]] = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "こんにちは！一言であいさつして。"},
            ]
            t0 = time.monotonic()
            s1 = client.chat.completions.create(
                model=MODEL,
                messages=greet_msgs,
                stream=True,
                hermes_session_id="smoke-greet",
                timeout=60,
            )
            r1, stats1 = _consume_stream(s1)
            t1_sec = round(time.monotonic() - t0, 3)
            greet_sess1, pid1 = _session_pid(client, "smoke-greet")
            if pid1:
                spawned_pids.add(pid1)

            greet_msgs.append({"role": "assistant", "content": r1.choices[0].message.content})
            greet_msgs.append({"role": "user", "content": "ありがとう！好きな季節を一言で教えて。"})

            t0 = time.monotonic()
            s2 = client.chat.completions.create(
                model=MODEL,
                messages=greet_msgs,
                stream=True,
                hermes_session_id="smoke-greet",
                timeout=60,
            )
            r2, stats2 = _consume_stream(s2)
            t2_sec = round(time.monotonic() - t0, 3)
            greet_sess2, pid2 = _session_pid(client, "smoke-greet")
            if pid2:
                spawned_pids.add(pid2)

            greet_sessions = [greet_sess1] if greet_sess1 is greet_sess2 else [greet_sess1, greet_sess2]
            greet_native_calls = [
                call for sess in greet_sessions if sess is not None for call in sess.native_tool_calls
            ]
            greet_denied_perms = sum(
                len(sess.denied_permissions) for sess in greet_sessions if sess is not None
            )

            report["greeting"] = {
                "turn1_seconds": t1_sec,
                "turn2_seconds": t2_sec,
                "same_process": pid1 is not None and pid2 is not None and pid1 == pid2 and greet_sess1 is greet_sess2,
                "pid": pid2,
                "pid_turn1": pid1,
                "pid_turn2": pid2,
                "turn1_reply": r1.choices[0].message.content,
                "turn2_reply": r2.choices[0].message.content,
                "turn1_stream_chunks": stats1,
                "turn2_stream_chunks": stats2,
                "turn2_cached_tokens": r2.usage.prompt_tokens_details.cached_tokens,
                "native_tool_calls": greet_native_calls,
                "denied_permissions": greet_denied_perms,
            }

            # --- Scenario 2: Hermes terminal tool for `date` (parked turn) ---
            tools = _hermes_tools()
            tool_names = {t["function"]["name"] for t in tools}
            date_msgs: list[dict[str, Any]] = [
                {"role": "system", "content": "You are Hermes. Use the provided tools when asked to run commands."},
                {"role": "user", "content": "terminal で date を実行して結果だけ返してください。"},
            ]
            terminal_calls = 0
            does_not_exist_errors = 0
            disallowed_command_errors = 0
            round_trips = 0
            tool_invocations: list[dict[str, Any]] = []

            t_date_start = time.monotonic()
            final_date_reply = ""
            date_sess = None

            for _ in range(5):
                round_trips += 1
                stream = client.chat.completions.create(
                    model=MODEL,
                    messages=date_msgs,
                    tools=tools,
                    stream=True,
                    hermes_session_id="smoke-date",
                    timeout=60,
                )
                resp, _stream_stats = _consume_stream(stream)
                date_sess, date_pid = _session_pid(client, "smoke-date")
                if date_pid:
                    spawned_pids.add(date_pid)
                msg = resp.choices[0].message
                tcs = msg.tool_calls or []
                if not tcs:
                    final_date_reply = msg.content or ""
                    break

                date_msgs.append(
                    {
                        "role": "assistant",
                        "content": msg.content,
                        "tool_calls": [tc.model_dump() for tc in tcs],
                    }
                )
                for tc in tcs:
                    name = tc.function.name
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except ValueError:
                        args = {}
                    tool_invocations.append({"id": tc.id, "name": name, "arguments": args})
                    if name not in tool_names:
                        does_not_exist_errors += 1
                        result_text = f"Error: Tool '{name}' does not exist."
                        is_err = True
                    elif name == "terminal":
                        terminal_calls += 1
                        result_text, is_err, allowed = _run_allowed_terminal_command(args)
                        if not allowed:
                            disallowed_command_errors += 1
                    else:
                        result_text = "Unsupported in smoke test"
                        is_err = True
                    date_msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result_text,
                            "is_error": is_err,
                        }
                    )

            t_date_total = round(time.monotonic() - t_date_start, 3)
            report["date_tool_run"] = {
                "total_seconds": t_date_total,
                "round_trips": round_trips,
                "hermes_terminal_calls": terminal_calls,
                "does_not_exist_errors": does_not_exist_errors,
                "disallowed_command_errors": disallowed_command_errors,
                "tool_invocations": tool_invocations,
                "final_reply": final_date_reply,
                "devin_native_tool_calls": list(date_sess.native_tool_calls) if date_sess else [],
                "devin_denied_permissions": len(date_sess.denied_permissions) if date_sess else 0,
                "devin_session_prompt_count": date_sess.turn_count if date_sess else 0,
            }
        finally:
            client.close()

    # Give OS a moment to reap terminated processes, then verify zero survivors.
    time.sleep(0.2)
    leftover_pids = [pid for pid in sorted(spawned_pids) if _pid_alive(pid)]
    after_snapshot = _snapshot_dir_files(watched_dirs)

    report["cleanup"] = {
        "spawned_pids": sorted(spawned_pids),
        "leftover_pids": leftover_pids,
        "leftover_count": len(leftover_pids),
        "user_devin_dirs_untouched": before_snapshot == after_snapshot,
        "user_devin_dirs_untouched_during_acp": before_acp_snapshot == after_snapshot,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    ok = (
        report["greeting"]["same_process"]
        and bool((report["greeting"]["turn1_reply"] or "").strip())
        and bool((report["greeting"]["turn2_reply"] or "").strip())
        and report["date_tool_run"]["hermes_terminal_calls"] == 1
        and report["date_tool_run"]["does_not_exist_errors"] == 0
        and report["date_tool_run"]["disallowed_command_errors"] == 0
        and bool((report["date_tool_run"]["final_reply"] or "").strip())
        and len(report["date_tool_run"]["devin_native_tool_calls"]) == 0
        and len(report["greeting"]["native_tool_calls"]) == 0
        and report["cleanup"]["leftover_count"] == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
