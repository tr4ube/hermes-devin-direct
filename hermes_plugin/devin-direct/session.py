"""Persistent Devin ACP session with loopback MCP tool bridging and parked-turn support."""

from __future__ import annotations

import atexit
import contextlib
import itertools
import json
import logging
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import weakref
from collections import deque
from pathlib import Path
from typing import Any

try:
    from .errors import (
        DevinAuthError,
        DevinCancelledError,
        DevinCLIMissingError,
        DevinDirectError,
        DevinProcessError,
        DevinRateLimitError,
        DevinRefusalError,
        DevinTimeoutError,
    )
    from .mcp_server import (
        MCP_SERVER_NAME,
        MCP_TOOL_PREFIX,
        HermesMCPServer,
        ParkedToolCall,
    )
    from .process_tree import (
        is_process_alive,
        kill_process_tree,
        own_process_group,
        peek_returncode,
    )
except ImportError:
    from errors import (
        DevinAuthError,
        DevinCancelledError,
        DevinCLIMissingError,
        DevinDirectError,
        DevinProcessError,
        DevinRateLimitError,
        DevinRefusalError,
        DevinTimeoutError,
    )
    from mcp_server import (
        MCP_SERVER_NAME,
        MCP_TOOL_PREFIX,
        HermesMCPServer,
        ParkedToolCall,
    )
    from process_tree import (
        is_process_alive,
        kill_process_tree,
        own_process_group,
        peek_returncode,
    )

logger = logging.getLogger(__name__)

_ACP_AUTH_REQUIRED = -32000

# All built-in Devin tools we disable so Devin never runs tools on its own.
# Empirically verified against Devin 3000.16.16 (plus defensive aliases).
BUILTIN_DISABLED_TOOLS: tuple[str, ...] = (
    "exec",
    "read",
    "edit",
    "write",
    "grep",
    "glob",
    "find_file_by_name",
    "apply_patch",
    "shell_command",
    "webfetch",
    "web_search",
    "notebook_read",
    "notebook_edit",
    "todo_write",
    "ask_user_question",
    "run_subagent",
    "read_subagent",
    "kill_shell",
    "write_to_process",
    "find_code_context",
    "browser_tab",
    "skill",
    "list_skills",
    "read_skill",
    "enter_plan_mode",
    "exit_plan_mode",
    "request_scope",
    "add_workspace_directory",
    "get_output",
    "read_page_content",
    "mcp_read_resource",
    "mcp_list_servers",
)

# ``mcp_list_tools`` is always disabled because all direct Hermes tool schemas are delivered
# upfront in the loopback MCP server's ``initialize.result.instructions`` (avoiding an extra
# round-trip and Devin's truncation of large ``tools/list`` outputs). ``mcp_call_tool`` stays
# enabled only when Hermes supplies tools.
MCP_LIST_TOOL = "mcp_list_tools"
MCP_CALL_TOOL = "mcp_call_tool"
MCP_BRIDGE_TOOLS: tuple[str, ...] = (MCP_CALL_TOOL, MCP_LIST_TOOL)

UNKNOWN_NATIVE_TOOL_LABEL = "unknown_native_tool"

# Allowlist of recognized Devin / ACP native tool identifiers that may be recorded in
# ``native_tool_calls`` / stats telemetry. Any unrecognized or free-form label (such as a
# human-readable ``title``) is mapped to ``UNKNOWN_NATIVE_TOOL_LABEL`` so private content
# can never leak into stats files.
KNOWN_NATIVE_TOOL_NAMES: frozenset[str] = (
    frozenset(BUILTIN_DISABLED_TOOLS)
    | frozenset(MCP_BRIDGE_TOOLS)
    | frozenset(
        {
            "shell",
            "bash",
            "str_replace_editor",
            "find",
            "ls",
            "web_fetch",
            "fetch_url",
            "fs/read_text_file",
            "fs/write_text_file",
            "fs/list_directory",
            "terminal",
            "terminal/create",
            "terminal/output",
            "terminal/kill",
            "terminal/wait_for_exit",
            "terminal/release",
            "ask_user",
        }
    )
)

BUILTIN_DENY_RULES: tuple[str, ...] = (
    "Exec(*)",
    "Read(**)",
    "Write(**)",
    "Edit(**)",
    "WebFetch(*)",
    "WebSearch(*)",
)

_AUTH_MARKERS = ("not logged in", "not authenticated", "please log in", "auth login", "unauthorized", "authentication")
_RATE_LIMIT_MARKERS = ("rate limit", "rate_limit", "too many requests", "quota exceeded", "usage limit")
_REFUSAL_MARKERS = ("content policy", "usage policy", "safety filter", "refused", "refusal")

# Global weak registry so atexit always kills any live child process trees.
_LIVE_SESSIONS: weakref.WeakSet[DevinSession] = weakref.WeakSet()
_LIVE_SESSIONS_LOCK = threading.Lock()


def _cleanup_all_sessions() -> None:
    with _LIVE_SESSIONS_LOCK:
        sessions = list(_LIVE_SESSIONS)
    for session in sessions:
        with contextlib.suppress(Exception):
            session.close()


atexit.register(_cleanup_all_sessions)


def _sanitized_base_env(explicit_env: dict[str, str] | None = None) -> dict[str, str]:
    if explicit_env is not None:
        env = dict(explicit_env)
    else:
        try:
            from agent.acp_client import _build_subprocess_env

            built = _build_subprocess_env()
            if not isinstance(built, dict):
                raise TypeError(f"_build_subprocess_env returned {type(built).__name__}, expected dict")
            env = dict(built)
        except Exception as exc:
            raise DevinProcessError(
                "Refusing to start Devin CLI: failed to build sanitized subprocess environment "
                f"via agent.acp_client._build_subprocess_env ({type(exc).__name__}: {exc}).",
                status_code=500,
            ) from exc
    if os.name != "nt":
        user = env.get("USER") or os.environ.get("USER") or ""
        if not user:
            try:
                import pwd

                user = pwd.getpwuid(os.getuid()).pw_name
            except (ImportError, KeyError, OSError):
                user = ""
        if user:
            env.setdefault("USER", user)
            env.setdefault("LOGNAME", user)
    return env


def _real_credentials_path(env: dict[str, str]) -> Path | None:
    """Locate Devin's existing credentials.toml without reading or copying it."""
    real_home = env.get("HOME") or os.path.expanduser("~")
    candidates: list[Path] = []
    xdg_data = (env.get("XDG_DATA_HOME") or "").strip()
    if xdg_data:
        candidates.append(Path(xdg_data) / "devin" / "credentials.toml")
    if real_home and real_home != "~":
        candidates.append(Path(real_home) / ".local" / "share" / "devin" / "credentials.toml")
        candidates.append(Path(real_home) / "Library" / "Application Support" / "devin" / "credentials.toml")
    for path in candidates:
        try:
            if path.is_file():
                return path
        except OSError:
            continue
    return None


def _ensure_loopback_no_proxy(env: dict[str, str]) -> None:
    for key in ("NO_PROXY", "no_proxy"):
        existing = env.get(key, "")
        parts = [p.strip() for p in existing.split(",") if p.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in parts:
                parts.append(host)
        env[key] = ",".join(parts)


def build_devin_config(has_tools: bool) -> dict[str, Any]:
    """Generate the isolated Devin config.json that disables native tools."""
    disabled = list(BUILTIN_DISABLED_TOOLS)
    disabled.append(MCP_LIST_TOOL)
    if not has_tools:
        disabled.append(MCP_CALL_TOOL)
    return {
        "process_model": "in-process",
        "subagents_enabled": False,
        "auto_update": False,
        "skip_workspace_trust": True,
        "disabled_tools": disabled,
        "permissions": {
            "allow": [f"{MCP_TOOL_PREFIX}*"] if has_tools else [],
            "deny": list(BUILTIN_DENY_RULES),
        },
    }


def build_devin_argv(
    command: str,
    base_args: list[str],
    *,
    config_path: str,
    model: str,
    placeholder_model: str = "devin-direct",
) -> list[str]:
    """Build ``devin [--config <cfg>] acp [--process-model in-process] [--model <m>]``."""
    args = list(base_args) if base_args else ["acp"]
    prefix: list[str] = []
    if "--config" not in args:
        prefix = ["--config", config_path]
    suffix: list[str] = []
    if "--cloud" not in args and "--process-model" not in args:
        suffix.extend(["--process-model", "in-process"])
    clean_model = (model or "").strip()
    if (
        clean_model
        and clean_model != placeholder_model
        and "--model" not in args
        and "--cloud" not in args
    ):
        suffix.extend(["--model", clean_model])
    return [command, *prefix, *args, *suffix]


def _classify_acp_error(method: str, err: Any, *, command: str = "devin") -> DevinDirectError:
    if isinstance(err, dict):
        code = err.get("code")
        message = str(err.get("message") or err)
    else:
        code = None
        message = str(err)
    lowered = message.lower()
    if code == _ACP_AUTH_REQUIRED or any(m in lowered for m in _AUTH_MARKERS):
        return DevinAuthError(
            f"Devin CLI is not authenticated ({message}). Run `{command} auth login` and retry.",
            status_code=401,
        )
    if any(m in lowered for m in _RATE_LIMIT_MARKERS):
        return DevinRateLimitError(f"Devin rate limit exceeded: {message}", status_code=429)
    if any(m in lowered for m in _REFUSAL_MARKERS):
        return DevinRefusalError(f"Devin refused the request: {message}", status_code=400)
    return DevinProcessError(f"Devin ACP {method} failed: {message}", status_code=502)


def _is_hermes_permission_request(
    params: dict[str, Any],
    *,
    registered_mcp_tools: frozenset[str] | set[str] | None = None,
) -> bool:
    if not registered_mcp_tools:
        return False
    tool_call = params.get("toolCall") if isinstance(params.get("toolCall"), dict) else {}
    meta = tool_call.get("_meta") if isinstance(tool_call.get("_meta"), dict) else {}
    inference_name = str(meta.get("cognition.ai/inferenceToolName") or "").strip()
    param_tool_name = str(params.get("toolName") or "").strip()
    raw_input = tool_call.get("rawInput") if isinstance(tool_call.get("rawInput"), dict) else {}

    # Never trust display `title`; require exact match on authoritative tool name.
    if inference_name and param_tool_name and inference_name != param_tool_name:
        return False
    tool_name = inference_name or param_tool_name
    if not tool_name:
        return False

    registered_full_names = {f"{MCP_TOOL_PREFIX}{name}" for name in registered_mcp_tools}
    if tool_name in registered_full_names:
        return True
    if tool_name == "mcp_list_tools" and raw_input.get("server_name") == MCP_SERVER_NAME:
        return True
    if tool_name == "mcp_call_tool" and raw_input.get("server_name") == MCP_SERVER_NAME:
        called = str(raw_input.get("tool_name") or raw_input.get("name") or "").strip()
        return called in registered_mcp_tools or called in registered_full_names
    return False


def sanitize_observed_tool_name(
    *,
    inference_name: str = "",
    title: str = "",
    raw_input: dict[str, Any] | None = None,
    registered_mcp_tools: frozenset[str] | set[str] | dict[str, Any] | None = None,
) -> str | None:
    """Classify an observed ACP ``tool_call`` update into a safe native tool label, or ``None``.

    Returns ``None`` when neither name is present or when the update matches a registered
    Hermes MCP tool (requiring exact matches; never trusting prefixes). Otherwise returns the
    identifier only if it is in ``KNOWN_NATIVE_TOOL_NAMES``, falling back to
    ``UNKNOWN_NATIVE_TOOL_LABEL`` so free-form display titles never enter ``native_tool_calls``.
    """
    clean_inference = str(inference_name or "").strip()
    clean_title = str(title or "").strip()
    if not clean_inference and not clean_title:
        return None

    candidate = clean_inference or clean_title
    raw = raw_input if isinstance(raw_input, dict) else {}
    registered = set(registered_mcp_tools or ())
    registered_full_names = {f"{MCP_TOOL_PREFIX}{name}" for name in registered}

    if candidate in registered_full_names:
        return None
    if candidate == MCP_LIST_TOOL and raw.get("server_name") == MCP_SERVER_NAME:
        return None
    if candidate == MCP_CALL_TOOL and raw.get("server_name") == MCP_SERVER_NAME:
        called = str(raw.get("tool_name") or raw.get("name") or "").strip()
        if called in registered or called in registered_full_names:
            return None

    if candidate in KNOWN_NATIVE_TOOL_NAMES:
        return candidate
    return UNKNOWN_NATIVE_TOOL_LABEL


def _pick_permission_option(options: Any, *, allow: bool) -> str | None:
    if not isinstance(options, list):
        return None
    preferred = ("allow_once", "allow_always", "allow") if allow else ("reject_once", "reject_always", "reject", "deny")
    for want in preferred:
        for opt in options:
            if not isinstance(opt, dict):
                continue
            kind = str(opt.get("kind") or "").lower()
            opt_id = str(opt.get("optionId") or "")
            if opt_id and (kind == want or want in opt_id.lower()):
                return opt_id
    return None


class DevinSession:
    """One persistent ``devin acp`` process bound to one conversation."""

    def __init__(
        self,
        *,
        command: str,
        base_args: list[str],
        model: str,
        system_prompt: str,
        tools_manifest: list[dict[str, Any]],
        mcp_to_hermes: dict[str, str],
        tools_signature: str,
        hermes_session_id: str | None = None,
        ephemeral: bool = False,
        explicit_env: dict[str, str] | None = None,
        startup_timeout: float = 30.0,
        placeholder_model: str = "devin-direct",
        cancel_event: threading.Event | None = None,
    ) -> None:
        self.command = command
        self.base_args = list(base_args)
        self.model = model
        self.system_prompt = system_prompt
        self.tools_manifest = list(tools_manifest)
        self.mcp_to_hermes = dict(mcp_to_hermes)
        self.tools_signature = tools_signature
        self.hermes_session_id = hermes_session_id
        self.ephemeral = bool(ephemeral)
        self.placeholder_model = placeholder_model

        self.synced_history: list[tuple[Any, ...]] = []
        self.in_use = False
        self.last_used = time.monotonic()
        self.created_at = self.last_used
        self.turn_count = 0
        self.initial_prompt_bytes = 0
        self.native_tool_calls: list[str] = []
        self.denied_permissions: list[dict[str, Any]] = []
        self.startup_timings: dict[str, float] = {}

        self._cancel_event = cancel_event
        self._closed = threading.Event()
        self._stdin_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._req_ids = itertools.count(1)
        self._rpc_waiters: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._turn_events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._in_flight_prompt_id: int | None = None
        self._parked_calls: dict[str, ParkedToolCall] = {}
        self._advertised_call_ids: frozenset[str] = frozenset()
        self._stderr_tail: deque[str] = deque(maxlen=40)

        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self.mcp_server: HermesMCPServer | None = None
        self.process: subprocess.Popen[str] | None = None
        self.session_id: str = ""
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None

        with _LIVE_SESSIONS_LOCK:
            _LIVE_SESSIONS.add(self)

        try:
            self._start(explicit_env=explicit_env, startup_timeout=startup_timeout)
        except BaseException:
            self.close()
            raise

    @property
    def pid(self) -> int | None:
        return self.process.pid if self.process is not None else None

    @property
    def is_parked(self) -> bool:
        with self._state_lock:
            return bool(self._parked_calls)

    @property
    def advertised_call_ids(self) -> frozenset[str]:
        with self._state_lock:
            if not self._parked_calls:
                return frozenset()
            return self._advertised_call_ids

    @property
    def parked_call_ids(self) -> frozenset[str]:
        with self._state_lock:
            if self._advertised_call_ids:
                return self._advertised_call_ids
            return frozenset(self._parked_calls)

    def _is_cancelled(self) -> bool:
        return self._cancel_event is not None and self._cancel_event.is_set()

    def alive(self) -> bool:
        return not self._closed.is_set() and is_process_alive(self.process)

    def _start(self, *, explicit_env: dict[str, str] | None, startup_timeout: float) -> None:
        if self._is_cancelled():
            raise DevinCancelledError("Devin startup cancelled.", status_code=499)

        resolved = shutil.which(self.command)
        if not resolved:
            raise DevinCLIMissingError(
                f"Devin CLI '{self.command}' was not found. "
                "Install it from https://cli.devin.ai/install.sh or set HERMES_DEVIN_DIRECT_COMMAND/DEVIN_CLI_PATH.",
                status_code=424,
            )

        env = _sanitized_base_env(explicit_env)
        real_creds = _real_credentials_path(env)

        self._temp_dir = tempfile.TemporaryDirectory(prefix="hermes-devin-direct-", ignore_cleanup_errors=True)
        root = Path(self._temp_dir.name)
        home_dir = root / "home"
        xdg_cfg = root / "xdg_config"
        xdg_data = root / "xdg_data"
        work_dir = root / "work"
        for directory in (home_dir, xdg_cfg / "devin", xdg_data / "devin", work_dir):
            directory.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(directory, 0o700)
            except OSError:
                pass

        if real_creds is not None:
            try:
                os.symlink(real_creds, xdg_data / "devin" / "credentials.toml")
            except OSError:
                pass

        has_tools = bool(self.tools_manifest)
        if has_tools:
            self.mcp_server = HermesMCPServer(
                self.tools_manifest,
                self.mcp_to_hermes,
                on_tool_call=self._on_mcp_tool_call,
            )

        config_path = xdg_cfg / "devin" / "config.json"
        config_path.write_text(json.dumps(build_devin_config(has_tools), indent=2), encoding="utf-8")
        mcp_config: dict[str, Any] = {"mcpServers": {}}
        if self.mcp_server is not None:
            mcp_config["mcpServers"][MCP_SERVER_NAME] = {
                "type": "http",
                "url": self.mcp_server.url,
            }
        (xdg_cfg / "devin" / "mcp_config.json").write_text(json.dumps(mcp_config), encoding="utf-8")

        env["HOME"] = str(home_dir)
        env["XDG_CONFIG_HOME"] = str(xdg_cfg)
        env["XDG_DATA_HOME"] = str(xdg_data)
        _ensure_loopback_no_proxy(env)

        argv = build_devin_argv(
            resolved,
            self.base_args,
            config_path=str(config_path),
            model=self.model,
            placeholder_model=self.placeholder_model,
        )

        t_start = time.monotonic()
        if self._is_cancelled():
            raise DevinCancelledError("Devin startup cancelled.", status_code=499)
        t_popen = time.monotonic()
        try:
            self.process = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=str(work_dir),
                env=env,
                **own_process_group(),
            )
        except FileNotFoundError as exc:
            raise DevinCLIMissingError(
                f"Devin CLI '{self.command}' could not be started. "
                "Install it from https://cli.devin.ai/install.sh or set HERMES_DEVIN_DIRECT_COMMAND/DEVIN_CLI_PATH.",
                status_code=424,
            ) from exc
        popen_seconds = time.monotonic() - t_popen

        if self.process.stdin is None or self.process.stdout is None:
            raise DevinProcessError("Devin ACP process did not expose stdin/stdout pipes.", status_code=502)

        self._stdout_thread = threading.Thread(target=self._pump_stdout, daemon=True, name="devin-direct-stdout")
        self._stderr_thread = threading.Thread(target=self._pump_stderr, daemon=True, name="devin-direct-stderr")
        self._stdout_thread.start()
        self._stderr_thread.start()

        deadline = time.monotonic() + max(float(startup_timeout), 0.05)
        t_init = time.monotonic()
        self._rpc_sync(
            "initialize",
            {
                "protocolVersion": 1,
                "clientCapabilities": {},
                "clientInfo": {"name": "hermes-devin-direct", "title": "Hermes Devin Direct", "version": "0.1.0"},
            },
            deadline=deadline,
        )
        acp_init_seconds = time.monotonic() - t_init

        t_sess = time.monotonic()
        session_result = self._rpc_sync(
            "session/new",
            {"cwd": str(work_dir), "mcpServers": []},
            deadline=deadline,
        )
        acp_session_new_seconds = time.monotonic() - t_sess
        if not isinstance(session_result, dict) or not str(session_result.get("sessionId") or "").strip():
            raise DevinProcessError("Devin ACP session/new did not return a sessionId.", status_code=502)
        self.session_id = str(session_result["sessionId"]).strip()

        # Select model via ACP config option if session/new did not already bind it.
        clean_model = (self.model or "").strip()
        if clean_model and clean_model != self.placeholder_model:
            self._maybe_select_model(session_result, clean_model, deadline=deadline)

        # Wait up to the remaining startup deadline for the loopback MCP handshake so
        # Turn 1 is guaranteed to see the full tool catalog and fail cleanly if handshake stalls.
        mcp_wait_seconds = 0.0
        if self.mcp_server is not None:
            t_wait = time.monotonic()
            while not self.mcp_server.wait_for_handshake(timeout=0.0):
                if self._is_cancelled():
                    raise DevinCancelledError("Devin startup cancelled.", status_code=499)
                if self._closed.is_set():
                    raise DevinCancelledError(
                        "Devin request cancelled while waiting for Hermes MCP server handshake.",
                        status_code=499,
                    )
                if not self.alive():
                    if self._stderr_thread is not None:
                        self._stderr_thread.join(timeout=0.5)
                    rc = peek_returncode(self.process)
                    snippet = self._stderr_snippet()
                    raise DevinProcessError(
                        f"Hermes MCP server handshake failed because Devin exited early (exit={rc}){snippet}.",
                        status_code=502,
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise DevinTimeoutError(
                        f"Hermes MCP server handshake did not complete within startup timeout ({startup_timeout:g}s).",
                        status_code=408,
                    )
                step = min(0.05, remaining)
                if self.mcp_server.wait_for_handshake(timeout=step):
                    break
            mcp_wait_seconds = time.monotonic() - t_wait

        if self._is_cancelled():
            raise DevinCancelledError("Devin startup cancelled.", status_code=499)

        self.startup_timings = {
            "popen_seconds": round(popen_seconds, 4),
            "acp_initialize_seconds": round(acp_init_seconds, 4),
            "acp_session_new_seconds": round(acp_session_new_seconds, 4),
            "mcp_wait_seconds": round(mcp_wait_seconds, 4),
            "total_startup_seconds": round(time.monotonic() - t_start, 4),
        }

    def _maybe_select_model(self, session_result: dict[str, Any], requested_model: str, *, deadline: float) -> None:
        options = session_result.get("configOptions") or []
        model_opt = next(
            (o for o in options if isinstance(o, dict) and "model" in (o.get("category"), o.get("id"))),
            None,
        )
        if not model_opt:
            return
        if str(model_opt.get("currentValue") or "").strip() == requested_model:
            return
        available = {
            str(entry.get("value") or "").strip()
            for entry in (model_opt.get("options") or [])
            if isinstance(entry, dict)
        }
        if available and requested_model not in available:
            return
        try:
            self._rpc_sync(
                "session/set_config_option",
                {
                    "sessionId": self.session_id,
                    "configId": str(model_opt.get("id") or "model"),
                    "value": requested_model,
                },
                deadline=deadline,
            )
        except DevinDirectError as exc:
            logger.debug("Devin session/set_config_option(%s) skipped: %s", requested_model, exc)

    def _on_mcp_tool_call(self, call: ParkedToolCall) -> None:
        with self._state_lock:
            if self._closed.is_set():
                closed = True
            else:
                closed = False
                self._parked_calls[call.call_id] = call
        if closed:
            call.abort("Devin session closed.")
            return
        self._turn_events.put(("tool_call", call))

    def _write_json(self, payload: dict[str, Any]) -> None:
        proc = self.process
        if proc is None or proc.stdin is None or self._closed.is_set():
            raise DevinProcessError("Devin ACP stdin is closed.", status_code=502)
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._stdin_lock:
            try:
                proc.stdin.write(line)
                proc.stdin.flush()
            except OSError as exc:
                raise DevinProcessError(f"Failed writing to Devin ACP stdin: {exc}", status_code=502) from exc

    def _pump_stderr(self) -> None:
        proc = self.process
        if proc is None or proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                text = line.rstrip("\n")
                if text:
                    self._stderr_tail.append(text)
        except OSError:
            pass
        finally:
            with contextlib.suppress(OSError):
                proc.stderr.close()

    def _stderr_snippet(self) -> str:
        if not self._stderr_tail:
            return ""
        text = " | ".join(list(self._stderr_tail)[-5:])
        return f" (stderr: {text[:400]})"

    def _pump_stdout(self) -> None:
        proc = self.process
        if proc is None or proc.stdout is None:
            return
        try:
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                self._dispatch_incoming(msg)
        except Exception:
            logger.debug("Devin stdout pump stopped", exc_info=True)
        finally:
            with self._state_lock:
                waiters = list(self._rpc_waiters.values())
                self._rpc_waiters.clear()
            for waiter in waiters:
                waiter.put({"_eof": True})
            self._turn_events.put(("eof", None))

    def _dispatch_incoming(self, msg: dict[str, Any]) -> None:
        method = msg.get("method")
        msg_id = msg.get("id")

        # Server -> client request (expects JSON-RPC response)
        if isinstance(method, str) and msg_id is not None:
            self._handle_server_request(msg_id, method, msg.get("params") or {})
            return

        # Server -> client notification
        if isinstance(method, str):
            if method == "session/update":
                params = msg.get("params") or {}
                update = params.get("update")
                if isinstance(update, dict):
                    self._observe_update(update)
                    self._turn_events.put(("update", update))
            return

        # Response to one of our JSON-RPC requests
        if msg_id is not None:
            with self._state_lock:
                waiter = self._rpc_waiters.pop(msg_id, None)
                is_prompt = msg_id == self._in_flight_prompt_id
            if waiter is not None:
                waiter.put(msg)
            elif is_prompt:
                self._turn_events.put(("prompt_done", msg))

    def _observe_update(self, update: dict[str, Any]) -> None:
        if update.get("sessionUpdate") != "tool_call":
            return
        meta = update.get("_meta") if isinstance(update.get("_meta"), dict) else {}
        raw_input = update.get("rawInput") if isinstance(update.get("rawInput"), dict) else {}
        observed = sanitize_observed_tool_name(
            inference_name=str(meta.get("cognition.ai/inferenceToolName") or ""),
            title=str(update.get("title") or ""),
            raw_input=raw_input,
            registered_mcp_tools=self.mcp_to_hermes,
        )
        if observed is not None:
            self.native_tool_calls.append(observed)

    def _handle_server_request(self, msg_id: Any, method: str, params: dict[str, Any]) -> None:
        if method == "session/request_permission":
            allowed = _is_hermes_permission_request(
                params,
                registered_mcp_tools=frozenset(self.mcp_to_hermes) if self.mcp_server is not None else frozenset(),
            )
            options = params.get("options")
            if allowed:
                option_id = _pick_permission_option(options, allow=True)
                outcome = {"outcome": "selected", "optionId": option_id} if option_id else {"outcome": "cancelled"}
            else:
                self.denied_permissions.append(params)
                option_id = _pick_permission_option(options, allow=False)
                outcome = {"outcome": "selected", "optionId": option_id} if option_id else {"outcome": "cancelled"}
            response = {"jsonrpc": "2.0", "id": msg_id, "result": {"outcome": outcome}}
        else:
            # Deny fs/*, terminal/*, and all other host capabilities.
            self.denied_permissions.append({"method": method, "params": params})
            response = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method '{method}' is disabled by Hermes."},
            }
        with contextlib.suppress(DevinDirectError, OSError):
            self._write_json(response)

    def _rpc_sync(self, method: str, params: dict[str, Any], *, deadline: float) -> Any:
        if self._is_cancelled():
            raise DevinCancelledError("Devin startup cancelled.", status_code=499)
        if self._closed.is_set():
            raise DevinCancelledError("Devin request cancelled.", status_code=499)
        req_id = next(self._req_ids)
        waiter: queue.Queue[dict[str, Any]] = queue.Queue()
        with self._state_lock:
            self._rpc_waiters[req_id] = waiter
        try:
            self._write_json({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        except BaseException:
            with self._state_lock:
                self._rpc_waiters.pop(req_id, None)
            raise

        while True:
            if self._is_cancelled():
                with self._state_lock:
                    self._rpc_waiters.pop(req_id, None)
                raise DevinCancelledError("Devin startup cancelled.", status_code=499)
            if self._closed.is_set():
                with self._state_lock:
                    self._rpc_waiters.pop(req_id, None)
                raise DevinCancelledError("Devin request cancelled.", status_code=499)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                with self._state_lock:
                    self._rpc_waiters.pop(req_id, None)
                raise DevinTimeoutError(f"Timed out waiting for Devin ACP {method}.", status_code=408)
            try:
                msg = waiter.get(timeout=min(remaining, 0.05))
            except queue.Empty:
                continue
            if msg.get("_eof"):
                if self._is_cancelled():
                    raise DevinCancelledError("Devin startup cancelled.", status_code=499)
                raise self._eof_error(method)
            if "error" in msg:
                raise _classify_acp_error(method, msg.get("error"), command=self.command)
            return msg.get("result")

    def _eof_error(self, context: str) -> DevinDirectError:
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=0.5)
        snippet = self._stderr_snippet()
        lowered = snippet.lower()
        if any(m in lowered for m in _AUTH_MARKERS):
            return DevinAuthError(
                f"Devin CLI is not authenticated{snippet}. Run `{self.command} auth login` and retry.",
                status_code=401,
            )
        rc = peek_returncode(self.process)
        return DevinProcessError(
            f"Devin ACP process exited unexpectedly during {context} (exit={rc}){snippet}.",
            status_code=502,
        )

    def start_prompt(self, prompt_blocks: list[dict[str, Any]]) -> None:
        """Start a new ``session/prompt`` turn asynchronously on this live session."""
        # Drain any stale notifications left between turns.
        while True:
            try:
                self._turn_events.get_nowait()
            except queue.Empty:
                break
        req_id = next(self._req_ids)
        with self._state_lock:
            self._in_flight_prompt_id = req_id
            self._advertised_call_ids = frozenset()
        self.turn_count += 1
        self._write_json(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/prompt",
                "params": {"sessionId": self.session_id, "prompt": prompt_blocks},
            }
        )

    def deliver_tool_results(self, results: dict[str, tuple[list[dict[str, Any]], bool]]) -> None:
        """Unpark the advertised batch of parked MCP ``tools/call`` handlers with Hermes' results."""
        to_resolve: list[tuple[ParkedToolCall, list[dict[str, Any]], bool]] = []
        with self._state_lock:
            allowed_ids = self._advertised_call_ids
            if allowed_ids:
                for call_id in allowed_ids:
                    if call_id not in results:
                        continue
                    parked = self._parked_calls.pop(call_id, None)
                    if parked is not None:
                        content, is_error = results[call_id]
                        to_resolve.append((parked, content, is_error))
                self._advertised_call_ids = frozenset(
                    cid for cid in allowed_ids if cid in self._parked_calls
                )
            else:
                for call_id, (content, is_error) in results.items():
                    parked = self._parked_calls.pop(call_id, None)
                    if parked is not None:
                        to_resolve.append((parked, content, is_error))
        for parked, content, is_error in to_resolve:
            parked.resolve(content, is_error=is_error)

    def next_turn_event(self, *, deadline: float, cancelled: threading.Event) -> tuple[str, Any]:
        """Block for the next turn event (update, parked tool_call, prompt_done, or eof)."""
        while True:
            if cancelled.is_set() or self._closed.is_set():
                raise DevinCancelledError("Devin request cancelled.", status_code=499)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DevinTimeoutError("Timed out waiting for Devin response.", status_code=408)
            try:
                return self._turn_events.get(timeout=min(remaining, 0.1))
            except queue.Empty:
                continue

    def drain_concurrent_tool_calls(
        self,
        first: ParkedToolCall,
        *,
        settle_seconds: float = 0.025,
    ) -> tuple[list[ParkedToolCall], list[dict[str, Any]]]:
        """Collect simultaneous MCP tool calls and flush any pre-tool stdout updates still in flight.

        Because ``session/update`` notifications travel over stdout while ``tools/call`` arrives
        over loopback HTTP, already-written text/thought chunks can trail the HTTP call by a few
        milliseconds in the stdout pipe. Draining updates during the brief settle window keeps
        pre-tool text/reasoning attached to this assistant turn rather than leaking into the next.
        """
        batch = [first]
        updates: list[dict[str, Any]] = []
        settle_deadline = time.monotonic() + settle_seconds
        requeue: list[tuple[str, Any]] = []
        while True:
            remaining = settle_deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                event = self._turn_events.get(timeout=min(remaining, 0.005))
            except queue.Empty:
                break
            if event[0] == "tool_call":
                batch.append(event[1])
                settle_deadline = time.monotonic() + settle_seconds
            elif event[0] == "update":
                updates.append(event[1])
                settle_deadline = time.monotonic() + settle_seconds
            else:
                requeue.append(event)
                break
        for item in requeue:
            self._turn_events.put(item)
        with self._state_lock:
            if not self._closed.is_set():
                self._advertised_call_ids = frozenset(c.call_id for c in batch)
        return batch, updates

    def clear_in_flight(self) -> None:
        with self._state_lock:
            self._in_flight_prompt_id = None

    def send_cancel_best_effort(self) -> None:
        if not self.session_id or self._closed.is_set():
            return
        with contextlib.suppress(DevinDirectError, OSError):
            self._write_json(
                {
                    "jsonrpc": "2.0",
                    "method": "session/cancel",
                    "params": {"sessionId": self.session_id},
                }
            )

    def close(self) -> None:
        with self._state_lock:
            if self._closed.is_set():
                return
            self._closed.set()
            parked = list(self._parked_calls.values())
            self._parked_calls.clear()
            self._advertised_call_ids = frozenset()
            self._in_flight_prompt_id = None
            waiters = list(self._rpc_waiters.values())
            self._rpc_waiters.clear()
        for call in parked:
            call.abort("Devin session closed.")
        for waiter in waiters:
            waiter.put({"_eof": True})
        self._turn_events.put(("eof", None))

        if self.mcp_server is not None:
            with contextlib.suppress(Exception):
                self.mcp_server.close()
            self.mcp_server = None

        proc = self.process
        if proc is not None:
            kill_process_tree(proc)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None and not pipe.closed:
                    with contextlib.suppress(OSError):
                        pipe.close()

        if self._temp_dir is not None:
            with contextlib.suppress(OSError):
                self._temp_dir.cleanup()
            self._temp_dir = None
