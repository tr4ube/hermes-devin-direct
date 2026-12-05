#!/usr/bin/env python3
"""Live smoke test for ``hermes_plugin/devin-direct`` against real Devin CLI (``swe-2-1-medium``).

Runs inside an isolated temporary ``HERMES_HOME`` (never writes to ``~/.hermes``,
``~/.config/devin``, or ``~/.local/share/devin``) and records measured timings,
tool-call round trips, native-tool audit counts, and leftover-process checks into
``evidence/live-smoke.json``.
"""

from __future__ import annotations

import importlib
import json
import os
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
MODEL = "swe-2-1-medium"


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


def main() -> int:
    if str(DEFAULT_HERMES_ROOT) not in sys.path:
        sys.path.insert(0, str(DEFAULT_HERMES_ROOT))

    # Strip /tmp/.mount_* from PATH if present.
    clean_path = os.pathsep.join(
        p for p in os.environ.get("PATH", "").split(os.pathsep) if not p.startswith("/tmp/.mount_")
    )
    os.environ["PATH"] = clean_path

    # Record mtimes of user dirs before running to prove zero writes.
    watched_dirs = [
        Path.home() / ".config" / "devin",
        Path.home() / ".local" / "share" / "devin",
    ]
    before_mtimes = {str(p): (p.stat().st_mtime if p.exists() else None) for p in watched_dirs}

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
            greet_sess = client.active_sessions()[0]
            pid1 = greet_sess.pid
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
            pid2 = greet_sess.pid

            report["greeting"] = {
                "turn1_seconds": t1_sec,
                "turn2_seconds": t2_sec,
                "same_process": pid1 == pid2 and pid1 is not None,
                "pid": pid1,
                "turn1_reply": r1.choices[0].message.content,
                "turn2_reply": r2.choices[0].message.content,
                "turn1_stream_chunks": stats1,
                "turn2_stream_chunks": stats2,
                "turn2_cached_tokens": r2.usage.prompt_tokens_details.cached_tokens,
                "native_tool_calls": list(greet_sess.native_tool_calls),
                "denied_permissions": len(greet_sess.denied_permissions),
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
                for s in client.active_sessions():
                    if s.hermes_session_id == "smoke-date":
                        date_sess = s
                        if s.pid:
                            spawned_pids.add(s.pid)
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
                    args = json.loads(tc.function.arguments or "{}")
                    tool_invocations.append({"id": tc.id, "name": name, "arguments": args})
                    if name not in tool_names:
                        does_not_exist_errors += 1
                        result_text = f"Error: Tool '{name}' does not exist."
                        is_err = True
                    elif name == "terminal":
                        terminal_calls += 1
                        cmd = str(args.get("command") or "")
                        proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10)
                        result_text = (proc.stdout + proc.stderr).strip()
                        is_err = proc.returncode != 0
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
    after_mtimes = {str(p): (p.stat().st_mtime if p.exists() else None) for p in watched_dirs}

    report["cleanup"] = {
        "spawned_pids": sorted(spawned_pids),
        "leftover_pids": leftover_pids,
        "leftover_count": len(leftover_pids),
        "user_devin_dirs_untouched": before_mtimes == after_mtimes,
    }

    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    ok = (
        report["greeting"]["same_process"]
        and report["date_tool_run"]["hermes_terminal_calls"] == 1
        and report["date_tool_run"]["does_not_exist_errors"] == 0
        and len(report["date_tool_run"]["devin_native_tool_calls"]) == 0
        and len(report["greeting"]["native_tool_calls"]) == 0
        and report["cleanup"]["leftover_count"] == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
