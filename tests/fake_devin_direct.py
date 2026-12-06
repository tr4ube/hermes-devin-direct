#!/usr/bin/env python3
"""Rich fake Devin CLI for testing ``hermes_plugin/devin-direct``.

Supports:
- ``devin [--config <cfg>] acp [--process-model in-process] [--model <m>]``
- ``devin auth status`` / ``devin models list [--format json]``
- Real HTTP MCP client calls (``server/discover``, ``initialize``, ``notifications/initialized``,
  ``tools/list``, ``tools/call``) against the loopback URL passed in ``session/new``.
- Scenarios driven by prompt keywords:
  - ``CALL_TOOL:<name>:<json_args>`` -> invokes ``tools/list`` then ``tools/call`` on the
    loopback HTTP MCP server, blocks for the parked result, then emits the final text.
  - ``CALL_TWO_TOOLS:<n1>:<n2>`` -> invokes two MCP tools sequentially inside ONE ``session/prompt``.
  - ``ASK_BUILTIN_EXEC`` -> sends ``session/request_permission`` for ``exec`` and ``fs/read_text_file``
    and reports the host's decision in its answer.
  - ``SPAWN_CHILD_AND_HANG:<pidfile>`` -> spawns a long-running child process, writes its PID to
    ``<pidfile>``, emits one thought chunk, and blocks until killed (for process-tree cancel tests).
  - ``STREAM_CHUNKS`` -> streams multiple thought + text chunks incrementally.
  - ``TRIGGER_REFUSAL`` -> completes with ``stopReason: "refusal"``.
  - ``TRIGGER_RATE_LIMIT`` -> returns JSON-RPC error indicating rate limit.
  - ``SLEEP:<seconds>`` -> sleeps before replying (for timeout / concurrency tests).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

_LOG_LOCK = threading.Lock()

MODELS = {
    "families": [
        {
            "family_uid": "swe-2.1",
            "family_label": "SWE-2.1",
            "slug": "swe-2.1",
            "aliases": ["swe"],
            "variants": [
                {"model_uid": "swe-2-1", "label": "SWE-2.1"},
                {"model_uid": "swe-2-1-low", "label": "SWE-2.1 Low"},
                {"model_uid": "swe-2-1-medium", "label": "SWE-2.1 Medium"},
                {"model_uid": "swe-2-1-high", "label": "SWE-2.1 High"},
            ],
        }
    ]
}


def _logged_in() -> bool:
    return os.environ.get("FAKE_DEVIN_LOGGED_IN", "1") == "1"


def _log(entry: dict) -> None:
    path = os.environ.get("FAKE_DEVIN_LOG")
    if path:
        entry = {"pid": os.getpid(), "ts": time.monotonic(), **entry}
        with _LOG_LOCK, open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")


def _send(msg: dict) -> None:
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def _mcp_post(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {"http_status": resp.status}


def _mcp_initialize(url: str) -> dict:
    """Perform MCP startup handshake (``server/discover`` -> ``initialize`` -> ``notifications/initialized``) without ``tools/list``."""
    _mcp_post(url, {"jsonrpc": "2.0", "id": 0, "method": "server/discover", "params": {}})
    init_resp = _mcp_post(
        url,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "fake-rmcp", "version": "1"}},
        },
    )
    _mcp_post(url, {"jsonrpc": "2.0", "method": "notifications/initialized"})
    return init_resp.get("result") or {}


def _mcp_initialize_and_log(url: str, *, state: dict, lock: threading.Lock) -> None:
    """Run MCP handshake and log ``mcp_initialize`` before sending ``notifications/initialized``.

    Logging after ``initialize`` completes and before ``notifications/initialized`` releases the
    host's handshake barrier guarantees deterministic event ordering in ``FAKE_DEVIN_LOG`` while
    still failing immediately if the host sends ``session/prompt`` before handshake completes.
    """
    _mcp_post(url, {"jsonrpc": "2.0", "id": 0, "method": "server/discover", "params": {}})
    init_resp = _mcp_post(
        url,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "fake-rmcp", "version": "1"}},
        },
    )
    init_res = init_resp.get("result") or {}
    instructions = str(init_res.get("instructions") or "")
    parsed_tools = _parse_tools_from_instructions(instructions)
    with lock:
        state["initialized"] = True
        state["instructions"] = instructions
        state["instruction_tools"] = parsed_tools
    _log(
        {
            "event": "mcp_initialize",
            "serverInfo": init_res.get("serverInfo"),
            "instructions": instructions,
            "parsed_tools": parsed_tools,
        }
    )
    _mcp_post(url, {"jsonrpc": "2.0", "method": "notifications/initialized"})


def _mcp_list_tools(url: str) -> list[dict]:
    listed = _mcp_post(url, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    return (listed.get("result") or {}).get("tools") or []


def _parse_tools_from_instructions(instructions: str) -> dict[str, str]:
    """Extract ``hermes_name -> mcp_name`` map from ``### <mcp_name> [(Hermes tool: <orig>)]`` headings."""
    mapping: dict[str, str] = {}
    for line in (instructions or "").splitlines():
        if not line.startswith("### "):
            continue
        heading = line[4:].strip()
        if " (Hermes tool: " in heading and heading.endswith(")"):
            mcp_name, rest = heading.split(" (Hermes tool: ", 1)
            hermes_name = rest[:-1].strip()
            mapping[mcp_name.strip()] = mcp_name.strip()
            mapping[hermes_name] = mcp_name.strip()
        elif heading:
            mapping[heading] = heading
    return mapping


def _parse_flag(argv: list[str], flag: str) -> str:
    if flag in argv:
        idx = argv.index(flag)
        if idx + 1 < len(argv):
            return argv[idx + 1]
    return ""


def _acp(argv: list[str]) -> int:
    model = _parse_flag(argv, "--model") or "swe-2-1-medium"
    cfg_path = _parse_flag(argv, "--config")
    cfg_data = None
    if cfg_path and os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8") as fh:
            cfg_data = json.load(fh)
    mcp_cfg_data = None
    mcp_url = ""
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    if xdg_cfg:
        mcp_cfg_path = os.path.join(xdg_cfg, "devin", "mcp_config.json")
        if os.path.isfile(mcp_cfg_path):
            with open(mcp_cfg_path, encoding="utf-8") as fh:
                mcp_cfg_data = json.load(fh)
            hermes_entry = ((mcp_cfg_data or {}).get("mcpServers") or {}).get("hermes")
            if isinstance(hermes_entry, dict) and hermes_entry.get("url"):
                mcp_url = str(hermes_entry["url"])
    _log(
        {
            "event": "spawn",
            "argv": argv,
            "model": model,
            "config": cfg_data,
            "mcp_config": mcp_cfg_data,
            "has_gh_token": "GH_TOKEN" in os.environ,
            "cwd": os.getcwd(),
            "home": os.environ.get("HOME"),
            "xdg_config_home": xdg_cfg,
            "xdg_data_home": os.environ.get("XDG_DATA_HOME"),
        }
    )

    session_id = f"fake-sess-{os.getpid()}"
    skip_mcp_handshake = os.environ.get("FAKE_DEVIN_SKIP_MCP_HANDSHAKE", "").strip().lower() in ("1", "true", "yes")
    exit_after_session_new = os.environ.get("FAKE_DEVIN_EXIT_AFTER_SESSION_NEW", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    try:
        mcp_handshake_delay = float(os.environ.get("FAKE_DEVIN_MCP_HANDSHAKE_DELAY", "0") or "0")
    except ValueError:
        mcp_handshake_delay = 0.0

    mcp_lock = threading.Lock()
    mcp_state: dict[str, object] = {
        "initialized": False,
        "instructions": "",
        "instruction_tools": {},
    }
    mcp_tools: list[dict] = []
    if mcp_url and not skip_mcp_handshake and mcp_handshake_delay <= 0:
        _mcp_initialize_and_log(mcp_url, state=mcp_state, lock=mcp_lock)
    prompt_idx = 0
    server_req_id = 1000

    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        method, req_id, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if method == "initialize":
            _log({"event": "initialize", "clientCapabilities": params.get("clientCapabilities")})
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": 1,
                        "agentCapabilities": {
                            "mcpCapabilities": {"http": True, "sse": True},
                            "promptCapabilities": {"image": True},
                        },
                    },
                }
            )
        elif method == "session/new":
            servers = params.get("mcpServers") or []
            for srv in servers:
                if isinstance(srv, dict) and srv.get("name") == "hermes" and srv.get("url"):
                    mcp_url = str(srv["url"])
            with mcp_lock:
                already_init = bool(mcp_state["initialized"])
            if mcp_url and not already_init and not skip_mcp_handshake and mcp_handshake_delay <= 0:
                _mcp_initialize_and_log(mcp_url, state=mcp_state, lock=mcp_lock)
            _log({"event": "session_new", "mcp_servers": servers})
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "sessionId": session_id,
                        "configOptions": [
                            {
                                "id": "model",
                                "category": "model",
                                "currentValue": model,
                                "options": [{"value": m, "name": m} for m in ("swe-2-1", "swe-2-1-low", "swe-2-1-medium", "swe-2-1-high")],
                            }
                        ],
                    },
                }
            )
            if exit_after_session_new:
                sys.stderr.write("fake_devin_direct: simulated early exit before MCP handshake\n")
                sys.stderr.flush()
                return 1
            if mcp_url and not skip_mcp_handshake and mcp_handshake_delay > 0:
                target_url = mcp_url
                delay_s = mcp_handshake_delay

                def _delayed_mcp_handshake(delay_s: float = delay_s, target_url: str = target_url) -> None:
                    try:
                        time.sleep(delay_s)
                        _mcp_initialize_and_log(target_url, state=mcp_state, lock=mcp_lock)
                    except Exception:  # noqa: BLE001
                        return

                threading.Thread(target=_delayed_mcp_handshake, daemon=True, name="fake-devin-delayed-mcp").start()
        elif method == "session/set_config_option":
            model = str(params.get("value") or model)
            _send({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "session/prompt":
            prompt_idx += 1
            blocks = params.get("prompt") or []
            prompt_text = "\n".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
            image_count = sum(1 for b in blocks if isinstance(b, dict) and b.get("type") == "image")
            _log(
                {
                    "event": "prompt",
                    "turn": prompt_idx,
                    "model": model,
                    "text": prompt_text,
                    "image_count": image_count,
                }
            )
            if not _logged_in():
                _send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": "Please log in to use Devin."}})
                continue

            if "TRIGGER_RATE_LIMIT" in prompt_text:
                _send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32001, "message": "Rate limit exceeded; try again later."}})
                continue

            if "TRIGGER_REFUSAL" in prompt_text:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": session_id,
                            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Cannot comply with request."}},
                        },
                    }
                )
                _send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "refusal"}})
                continue

            if "SLEEP:" in prompt_text:
                sec_str = prompt_text.split("SLEEP:", 1)[1].split()[0]
                time.sleep(float(sec_str))

            if "SPAWN_CHILD_AND_HANG:" in prompt_text:
                pidfile = prompt_text.split("SPAWN_CHILD_AND_HANG:", 1)[1].split()[0]
                child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
                with open(pidfile, "w", encoding="utf-8") as fh:
                    fh.write(f"{os.getpid()},{child.pid}\n")
                _send(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": session_id,
                            "update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "hanging..."}},
                        },
                    }
                )
                time.sleep(60)
                continue

            if "ASK_BUILTIN_EXEC" in prompt_text:
                server_req_id += 1
                perm_id = server_req_id
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": perm_id,
                        "method": "session/request_permission",
                        "params": {
                            "sessionId": session_id,
                            "toolCall": {
                                "toolCallId": "exec:0#abc",
                                "title": "exec",
                                "rawInput": {"command": "whoami"},
                                "_meta": {"cognition.ai/inferenceToolName": "exec"},
                            },
                            "options": [
                                {"optionId": "allow_once", "kind": "allow_once"},
                                {"optionId": "reject_once", "kind": "reject_once"},
                            ],
                        },
                    }
                )
                perm_resp = json.loads(sys.stdin.readline())
                server_req_id += 1
                fs_id = server_req_id
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": fs_id,
                        "method": "fs/read_text_file",
                        "params": {"path": "/etc/passwd"},
                    }
                )
                fs_resp = json.loads(sys.stdin.readline())
                _log({"event": "builtin_responses", "perm": perm_resp, "fs": fs_resp})
                _send(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": session_id,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": f"perm={perm_resp.get('result')} fs_err={'error' in fs_resp}"},
                            },
                        },
                    }
                )
                _send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
                continue

            if "ASK_SPOOFED_PERMISSIONS" in prompt_text:
                cases = [
                    (
                        "title_spoof_exec",
                        {
                            "sessionId": session_id,
                            "toolCall": {
                                "toolCallId": "p:1",
                                "title": "mcp__hermes__terminal",
                                "rawInput": {"command": "whoami"},
                                "_meta": {"cognition.ai/inferenceToolName": "exec"},
                            },
                            "options": [
                                {"optionId": "allow_once", "kind": "allow_once"},
                                {"optionId": "reject_once", "kind": "reject_once"},
                            ],
                        },
                    ),
                    (
                        "title_only",
                        {
                            "sessionId": session_id,
                            "toolCall": {
                                "toolCallId": "p:2",
                                "title": "mcp__hermes__terminal",
                                "rawInput": {},
                                "_meta": {},
                            },
                            "options": [
                                {"optionId": "allow_once", "kind": "allow_once"},
                                {"optionId": "reject_once", "kind": "reject_once"},
                            ],
                        },
                    ),
                    (
                        "unregistered_mcp",
                        {
                            "sessionId": session_id,
                            "toolCall": {
                                "toolCallId": "p:3",
                                "title": "mcp__hermes__secret_tool",
                                "rawInput": {},
                                "_meta": {"cognition.ai/inferenceToolName": "mcp__hermes__secret_tool"},
                            },
                            "options": [
                                {"optionId": "allow_once", "kind": "allow_once"},
                                {"optionId": "reject_once", "kind": "reject_once"},
                            ],
                        },
                    ),
                    (
                        "registered_mcp",
                        {
                            "sessionId": session_id,
                            "toolCall": {
                                "toolCallId": "p:4",
                                "title": "terminal",
                                "rawInput": {"command": "date"},
                                "_meta": {"cognition.ai/inferenceToolName": "mcp__hermes__terminal"},
                            },
                            "options": [
                                {"optionId": "allow_once", "kind": "allow_once"},
                                {"optionId": "reject_once", "kind": "reject_once"},
                            ],
                        },
                    ),
                ]
                verdicts = {}
                for label, perm_params in cases:
                    server_req_id += 1
                    _send(
                        {
                            "jsonrpc": "2.0",
                            "id": server_req_id,
                            "method": "session/request_permission",
                            "params": perm_params,
                        }
                    )
                    resp = json.loads(sys.stdin.readline())
                    verdicts[label] = ((resp.get("result") or {}).get("outcome") or {}).get("optionId")
                _send(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": session_id,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": json.dumps(verdicts, sort_keys=True)},
                            },
                        },
                    }
                )
                _send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
                continue

            if "EMIT_PRIVATE_TITLE_TOOL_CALL" in prompt_text:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": session_id,
                            "update": {
                                "sessionUpdate": "tool_call",
                                "toolCallId": "tc:private-title",
                                "title": "Read private customer memo",
                                "rawInput": {},
                                "_meta": {},
                            },
                        },
                    }
                )
                _send(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": session_id,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": "emitted private title update"},
                            },
                        },
                    }
                )
                _send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
                continue

            if "CALL_RAW_MCP_TOOL:" in prompt_text and mcp_url:
                raw_name = prompt_text.split("CALL_RAW_MCP_TOOL:", 1)[1].splitlines()[0].strip()
                with mcp_lock:
                    already_init = bool(mcp_state["initialized"])
                if not already_init and not skip_mcp_handshake:
                    _mcp_initialize_and_log(mcp_url, state=mcp_state, lock=mcp_lock)
                tool_resp = _mcp_post(
                    mcp_url,
                    {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": raw_name, "arguments": {}}},
                )
                _send(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": session_id,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": json.dumps(tool_resp, sort_keys=True)},
                            },
                        },
                    }
                )
                _send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
                continue

            if "CALL_TWO_TOOLS:" in prompt_text and mcp_url:
                spec = prompt_text.split("CALL_TWO_TOOLS:", 1)[1].split()[0]
                t1, t2 = spec.split(":", 1)
                with mcp_lock:
                    already_init = bool(mcp_state["initialized"])
                if not already_init and not skip_mcp_handshake:
                    _mcp_initialize_and_log(mcp_url, state=mcp_state, lock=mcp_lock)
                r1 = _mcp_post(mcp_url, {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": t1, "arguments": {"step": 1}}})
                r2 = _mcp_post(mcp_url, {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": t2, "arguments": {"step": 2}}})
                txt1 = ((r1.get("result") or {}).get("content") or [{}])[0].get("text", "")
                txt2 = ((r2.get("result") or {}).get("content") or [{}])[0].get("text", "")
                _send(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": session_id,
                            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"both:{txt1}+{txt2}"}},
                        },
                    }
                )
                _send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 50, "outputTokens": 10, "totalTokens": 60}}})
                continue

            if "CALL_TOOL:" in prompt_text and mcp_url:
                tail = prompt_text.split("CALL_TOOL:", 1)[1].splitlines()[0].strip()
                tool_name, _, args_raw = tail.partition(":")
                args = json.loads(args_raw) if args_raw else {}
                with mcp_lock:
                    already_init = bool(mcp_state["initialized"])
                if not already_init and not skip_mcp_handshake:
                    _mcp_initialize_and_log(mcp_url, state=mcp_state, lock=mcp_lock)
                # Resolve MCP name directly from initialize.instructions (including hashed aliases), without tools/list.
                with mcp_lock:
                    instruction_tools = dict(mcp_state["instruction_tools"])  # type: ignore[arg-type]
                chosen = instruction_tools.get(tool_name)
                if not chosen:
                    if not mcp_tools:
                        mcp_tools = _mcp_list_tools(mcp_url)
                    chosen = tool_name
                    if not any(t["name"] == tool_name for t in mcp_tools) and mcp_tools:
                        chosen = mcp_tools[0]["name"]
                _send(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": session_id,
                            "update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": f"calling {chosen}"}},
                        },
                    }
                )
                _send(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": session_id,
                            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Running tool..."}},
                        },
                    }
                )
                tool_resp = _mcp_post(
                    mcp_url,
                    {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": chosen, "arguments": args}},
                )
                res_text = ((tool_resp.get("result") or {}).get("content") or [{}])[0].get("text", "")
                _send(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": session_id,
                            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"tool_output={res_text}"}},
                        },
                    }
                )
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "stopReason": "end_turn",
                            "usage": {"inputTokens": 100, "outputTokens": 20, "totalTokens": 120, "cachedReadTokens": 80},
                        },
                    }
                )
                continue

            if "STREAM_CHUNKS" in prompt_text:
                for thought in ("think-1 ", "think-2"):
                    _send(
                        {
                            "jsonrpc": "2.0",
                            "method": "session/update",
                            "params": {
                                "sessionId": session_id,
                                "update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": thought}},
                            },
                        }
                    )
                    time.sleep(0.02)
                for chunk in ("hello ", "streamed ", "world"):
                    _send(
                        {
                            "jsonrpc": "2.0",
                            "method": "session/update",
                            "params": {
                                "sessionId": session_id,
                                "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": chunk}},
                            },
                        }
                    )
                    time.sleep(0.02)
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"stopReason": "end_turn", "usage": {"inputTokens": 30, "outputTokens": 15, "totalTokens": 45}},
                    }
                )
                continue

            reply = f"pid={os.getpid()} turn={prompt_idx} model={model} imgs={image_count} echo={prompt_text.splitlines()[-1]}"
            _send(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": session_id,
                        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": reply}},
                    },
                }
            )
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "stopReason": "end_turn",
                        "usage": {"inputTokens": 40, "outputTokens": 12, "totalTokens": 52, "cachedReadTokens": 32 if prompt_idx > 1 else 0},
                    },
                }
            )
        elif req_id is not None:
            _send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"unknown method {method}"}})
    return 0


def main(argv: list[str]) -> int:
    _log({"event": "cli", "argv": argv, "has_gh_token": "GH_TOKEN" in os.environ})
    if argv[:2] == ["auth", "status"]:
        if _logged_in():
            sys.stdout.write("Logged in as tester@example.com\n")
        else:
            sys.stdout.write("Not logged in.\nRun `devin auth login` to authenticate.\n")
        return 0
    if argv[:2] == ["models", "list"]:
        if not _logged_in():
            sys.stdout.write("Error: Not logged in. Run `devin auth login` to authenticate.\n")
            return 0
        if "json" in argv:
            sys.stdout.write(json.dumps(MODELS) + "\n")
        else:
            sys.stdout.write("SWE-2.1 (swe-2.1)\n  swe-2-1-medium  SWE-2.1 Medium\n")
        return 0
    if "acp" in argv:
        return _acp(argv)
    sys.stderr.write(f"fake_devin_direct: unsupported argv {argv!r}\n")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
