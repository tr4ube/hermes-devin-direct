"""Session-scoped loopback HTTP MCP server for Hermes-owned tools (parked-turn bridge)."""

from __future__ import annotations

import hashlib
import http.server
import json
import re
import secrets
import socketserver
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

MCP_SERVER_NAME = "hermes"
MCP_TOOL_PREFIX = f"mcp__{MCP_SERVER_NAME}__"
DEFERRED_BRIDGE_TOOL_NAMES: frozenset[str] = frozenset({"tool_search", "tool_describe", "tool_call"})
_VALID_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_ALIAS_CHARS = re.compile(r"[^A-Za-z0-9_-]")
_BANNED_TOP_LEVEL = ("oneOf", "allOf", "anyOf")
_STRUCTURAL_SCHEMA_KEYS: tuple[str, ...] = (
    "type",
    "enum",
    "const",
    "required",
    "additionalProperties",
    "default",
    "format",
    "minimum",
    "maximum",
    "minItems",
    "maxItems",
)
DEFAULT_MCP_TOOLS_LIST_MAX_BYTES = 7500


def normalize_input_schema(schema: Any) -> dict[str, Any]:
    """Produce a JSON Schema object safe for Devin's MCP client and upstream models."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    normalized = dict(schema)
    try:
        from tools.schema_sanitizer import strip_nullable_unions

        normalized = strip_nullable_unions(normalized, keep_nullable_hint=False)
    except Exception:
        pass
    if any(key in normalized for key in _BANNED_TOP_LEVEL):
        normalized = {k: v for k, v in normalized.items() if k not in _BANNED_TOP_LEVEL}
        normalized.setdefault("type", "object")
    if normalized.get("type") == "object" and not isinstance(normalized.get("properties"), dict):
        normalized = {**normalized, "properties": {}}
    return normalized


def build_tool_manifest(
    tools: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, str], str]:
    """Convert OpenAI function tool definitions to an MCP tool manifest.

    Returns ``(manifest, hermes_to_mcp, mcp_to_hermes, signature)``.
    Long tool names (>50 chars) receive a stable deterministic alias so the
    ``mcp__hermes__<alias>`` identifier stays within upstream 64-char limits.
    """
    manifest: list[dict[str, Any]] = []
    hermes_to_mcp: dict[str, str] = {}
    mcp_to_hermes: dict[str, str] = {}
    for tool in tools or []:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        fn = tool.get("function")
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        if not isinstance(name, str) or not name or name in hermes_to_mcp:
            continue
        if len(name) <= 50 and _VALID_TOOL_NAME.fullmatch(name):
            mcp_name = name
        else:
            safe_head = _SAFE_ALIAS_CHARS.sub("_", name)[:41] or "tool"
            mcp_name = f"{safe_head}_{hashlib.sha256(name.encode('utf-8')).hexdigest()[:8]}"
        while mcp_name in mcp_to_hermes:
            mcp_name = f"{mcp_name[:41]}_{hashlib.sha256((name + mcp_name).encode('utf-8')).hexdigest()[:8]}"
        hermes_to_mcp[name] = mcp_name
        mcp_to_hermes[mcp_name] = name
        description = fn.get("description") if isinstance(fn.get("description"), str) else ""
        schema = normalize_input_schema(fn.get("parameters"))
        manifest.append(
            {
                "name": mcp_name,
                "description": description,
                "inputSchema": schema,
            }
        )
    signature = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return manifest, hermes_to_mcp, mcp_to_hermes, signature


def compact_input_schema(schema: Any, *, is_root: bool = True) -> dict[str, Any]:
    """Strip verbose prose descriptions from a JSON Schema while preserving full parameter structure.

    Keeps every property name, type, enum, required list, default, and nested object/array shape so
    the model can invoke any Hermes tool accurately without blowing Devin's prompt/truncation budgets.
    """
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}} if is_root else {}
    out: dict[str, Any] = {}
    for key in _STRUCTURAL_SCHEMA_KEYS:
        if key in schema:
            out[key] = schema[key]
    props = schema.get("properties")
    if isinstance(props, dict):
        out["properties"] = {
            str(pk): compact_input_schema(pv, is_root=False)
            for pk, pv in props.items()
        }
    items = schema.get("items")
    if isinstance(items, dict):
        out["items"] = compact_input_schema(items, is_root=False)
    if is_root:
        out.setdefault("type", "object")
        if out.get("type") == "object" and not isinstance(out.get("properties"), dict):
            out["properties"] = {}
    return out


def _compact_type_expr(schema: Any, *, depth: int = 0) -> str:
    """Render a compact TypeScript-like type expression for inline parameter signatures."""
    if not isinstance(schema, dict):
        return "any"
    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        rendered = [json.dumps(v, ensure_ascii=False) for v in enum_vals[:10]]
        if len(enum_vals) > 10:
            rendered.append("...")
        return "|".join(rendered)
    if "const" in schema:
        return json.dumps(schema["const"], ensure_ascii=False)
    raw_type = schema.get("type", "any")
    if isinstance(raw_type, list):
        raw_type = "|".join(str(t) for t in raw_type)
    t_str = str(raw_type or "any")
    if t_str == "array":
        items = schema.get("items")
        if isinstance(items, dict) and depth < 2:
            return f"array<{_compact_type_expr(items, depth=depth + 1)}>"
        return "array"
    if t_str == "object":
        props = schema.get("properties")
        if isinstance(props, dict) and props and depth < 2:
            req = set(schema.get("required") or [])
            inner = ", ".join(
                f"{k}{'*' if k in req else ''}:{_compact_type_expr(v, depth=depth + 1)}"
                for k, v in props.items()
            )
            return "{" + inner + "}"
        return "object"
    return t_str


def _extract_deferred_catalog_lines(description: str, *, max_lines: int = 40) -> list[str]:
    """Extract embedded deferred-tool catalog lines from Hermes ``tool_search`` descriptions."""
    lines = (description or "").splitlines()
    if len(lines) <= 1:
        return []
    kept: list[str] = []
    for raw in lines[1:]:
        s = raw.strip()
        if not s:
            continue
        if s.startswith(("- ", "Deferred tool catalog", "The servers below")):
            kept.append(s[:140] + ("..." if len(s) > 140 else ""))
            if len(kept) >= max_lines:
                kept.append("- ... (use tool_search to query remaining deferred tools)")
                break
    return kept


def compact_tool_description(
    name: str,
    description: str,
    *,
    max_first_line: int = 160,
    include_deferred_catalog: bool = True,
) -> str:
    """Shorten a tool description to its first line while preserving ``tool_search``'s deferred catalog."""
    text = (description or "").strip()
    if not text:
        return ""
    first = text.splitlines()[0].strip()
    if max_first_line <= 0:
        first = ""
    elif len(first) > max_first_line:
        first = first[: max(1, max_first_line - 3)].rstrip() + "..."
    if include_deferred_catalog and name == "tool_search":
        extra = _extract_deferred_catalog_lines(text)
        if extra:
            return (first + "\n" + "\n".join(extra)).strip()
    return first


def compact_tool_manifest(
    manifest: list[dict[str, Any]],
    *,
    max_total_bytes: int = DEFAULT_MCP_TOOLS_LIST_MAX_BYTES,
) -> list[dict[str, Any]]:
    """Produce a compact ``tools/list`` manifest that stays below Devin's tool-output truncation cap.

    Preserves every tool name and full structural ``inputSchema`` (every parameter name, type,
    enum, required list, and nested object keys), progressively trimming prose descriptions only
    when needed so late-alphabet tools (``read_file``, ``terminal``, ``tool_describe``) are never cut off.
    """
    if not manifest:
        return []

    def _build(max_desc: int, include_catalog: bool) -> list[dict[str, Any]]:
        return [
            {
                "name": item["name"],
                "description": compact_tool_description(
                    item["name"],
                    item.get("description") or "",
                    max_first_line=max_desc,
                    include_deferred_catalog=include_catalog,
                ),
                "inputSchema": compact_input_schema(item.get("inputSchema")),
            }
            for item in manifest
        ]

    for max_desc, include_cat in ((120, True), (60, True), (32, False), (0, False)):
        candidate = _build(max_desc, include_cat)
        encoded = json.dumps({"tools": candidate}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) <= max_total_bytes or max_desc == 0:
            return candidate
    return _build(0, False)


def format_tool_signature(item: dict[str, Any], hermes_name: str | None = None) -> str:
    """Format one tool as a single concise signature line: ``- name(req*:type, opt:type)``."""
    mcp_name = item["name"]
    schema = item.get("inputSchema") if isinstance(item.get("inputSchema"), dict) else {}
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    req = set(schema.get("required") or [])
    params = ", ".join(
        f"{k}{'*' if k in req else ''}:{_compact_type_expr(v)}"
        for k, v in props.items()
    )
    alias = f" [Hermes tool: {hermes_name}]" if hermes_name and hermes_name != mcp_name else ""
    return f"- `{mcp_name}`({params}){alias}"


def format_inline_tool_catalog(
    manifest: list[dict[str, Any]],
    mcp_to_hermes: dict[str, str] | None = None,
) -> str:
    """Format a compact inline parameter catalog for ``<hermes_tools_runtime>`` in the Turn-1 prompt.

    Delivered synchronously inside ``session/prompt`` right above the user request so every tool's
    exact parameter names and types are immediately visible regardless of MCP instruction size or
    startup timing, and direct tools are visually separated from the deferred-only bridge.
    """
    if not manifest:
        return ""
    mapping = mcp_to_hermes or {}
    direct_items = [item for item in manifest if item["name"] not in DEFERRED_BRIDGE_TOOL_NAMES]
    bridge_items = [item for item in manifest if item["name"] in DEFERRED_BRIDGE_TOOL_NAMES]

    lines: list[str] = []
    if direct_items:
        lines.append(
            f"Direct `{MCP_SERVER_NAME}` tools (invoke directly via `mcp_call_tool`; "
            "NEVER pass these names to `tool_describe`, `tool_search`, or `tool_call`):"
        )
        for item in direct_items:
            mcp_name = item["name"]
            lines.append(format_tool_signature(item, mapping.get(mcp_name, mcp_name)))
    if bridge_items:
        lines.append(
            "Deferred-only bridge tools (ONLY for on-demand/connector tools NOT listed above):"
        )
        for item in bridge_items:
            mcp_name = item["name"]
            lines.append(format_tool_signature(item, mapping.get(mcp_name, mcp_name)))
            if mcp_name == "tool_search":
                for extra in _extract_deferred_catalog_lines(item.get("description") or ""):
                    lines.append(f"  {extra}")
    return "\n".join(lines)


def format_tool_instructions(
    manifest: list[dict[str, Any]],
    mcp_to_hermes: dict[str, str] | None = None,
) -> str:
    """Build compact MCP ``initialize`` instructions containing every Hermes tool's schema.

    Devin CLI injects an MCP server's ``initialize.result.instructions`` into its system context
    during session startup, before Turn 1 inference. Keeping every tool's description concise and
    its ``Parameters`` JSON Schema structurally complete (without verbose multi-paragraph prose)
    cuts Turn-1 prompt bloat by ~4x and prevents late-alphabet tools (``read_file``, ``terminal``,
    ``tool_describe``) from getting lost in a massive instruction wall.
    """
    if not manifest:
        return ""
    mapping = mcp_to_hermes or {}
    manifest_names = [item["name"] for item in manifest]
    has_deferred_bridge = bool(DEFERRED_BRIDGE_TOOL_NAMES.intersection(manifest_names))
    direct_non_bridge = [name for name in manifest_names if name not in DEFERRED_BRIDGE_TOOL_NAMES]

    header_lines = [
        f"Hermes MCP server (`{MCP_SERVER_NAME}`) direct tool catalog ({len(manifest)} tools).",
        "Every direct Hermes tool and its complete JSON parameter schema is ALREADY preloaded below and inline in `<hermes_tools_runtime>`.",
        "Do NOT call `mcp_list_tools` for `hermes`: all schemas are already right here, and calling `mcp_list_tools` wastes a turn and can return truncated output.",
        (
            f"Call `mcp_call_tool` directly on your first step with "
            f"`{{\"server_name\": \"{MCP_SERVER_NAME}\", \"tool_name\": \"<tool_name>\", \"arguments\": {{...}}}}` "
            "matching the exact `Parameters` JSON Schema below."
        ),
    ]
    if has_deferred_bridge:
        direct_list = ", ".join(direct_non_bridge) if direct_non_bridge else "(none)"
        header_lines.append(
            "IMPORTANT — direct tools vs deferred bridge (`tool_search`, `tool_describe`, `tool_call`): "
            "`tool_search`, `tool_describe`, and `tool_call` are ONLY for Hermes on-demand/deferred tools "
            "(such as connected app/connector tools) that are NOT listed in the direct catalog below. "
            f"NEVER call `tool_describe`, `tool_search`, or `tool_call` for any directly-listed tool ({direct_list}) — "
            "those already have their full schemas below and MUST be invoked directly via `mcp_call_tool`."
        )

    sections = ["\n".join(header_lines)]
    for item in manifest:
        mcp_name = item["name"]
        hermes_name = mapping.get(mcp_name, mcp_name)
        heading = f"### {mcp_name}" if hermes_name == mcp_name else f"### {mcp_name} (Hermes tool: {hermes_name})"
        desc = compact_tool_description(mcp_name, item.get("description") or "", max_first_line=160)
        schema_json = json.dumps(compact_input_schema(item.get("inputSchema")), ensure_ascii=False, separators=(",", ":"))
        if desc:
            sections.append(f"{heading}\n{desc}\nParameters: {schema_json}")
        else:
            sections.append(f"{heading}\nParameters: {schema_json}")
    return "\n\n".join(sections)


def map_tool_name_to_hermes(raw_name: str, mcp_to_hermes: dict[str, str]) -> str | None:
    """Map a registered MCP or prefixed tool name back to the original Hermes tool name.

    Returns ``None`` if ``raw_name`` is not in the session's registered tool manifest.
    """
    if raw_name in mcp_to_hermes:
        return mcp_to_hermes[raw_name]
    if raw_name.startswith(MCP_TOOL_PREFIX):
        bare = raw_name[len(MCP_TOOL_PREFIX) :]
        if bare in mcp_to_hermes:
            return mcp_to_hermes[bare]
    return None


@dataclass(eq=False)
class ParkedToolCall:
    """An in-flight MCP ``tools/call`` parked until Hermes returns its tool result."""

    call_id: str
    hermes_name: str
    mcp_name: str
    arguments: dict[str, Any]
    done_event: threading.Event = field(default_factory=threading.Event)
    result_content: list[dict[str, Any]] = field(default_factory=list)
    is_error: bool = False

    def resolve(self, content: list[dict[str, Any]], *, is_error: bool = False) -> None:
        self.result_content = content
        self.is_error = is_error
        self.done_event.set()

    def abort(self, reason: str = "Request cancelled or session closed.") -> None:
        if not self.done_event.is_set():
            self.result_content = [{"type": "text", "text": reason}]
            self.is_error = True
            self.done_event.set()

    def to_openai_tool_call(self) -> dict[str, Any]:
        return {
            "id": self.call_id,
            "type": "function",
            "function": {
                "name": self.hermes_name,
                "arguments": json.dumps(self.arguments, separators=(",", ":"), ensure_ascii=False),
            },
        }


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class HermesMCPServer:
    """Loopback Streamable-HTTP MCP server exposing one session's Hermes tools."""

    def __init__(
        self,
        manifest: list[dict[str, Any]],
        mcp_to_hermes: dict[str, str],
        on_tool_call: Callable[[ParkedToolCall], None],
    ) -> None:
        self.manifest = list(manifest)
        self.compact_manifest = compact_tool_manifest(self.manifest)
        self.mcp_to_hermes = dict(mcp_to_hermes)
        self.instructions = format_tool_instructions(self.manifest, self.mcp_to_hermes)
        self._on_tool_call = on_tool_call
        self._token = secrets.token_urlsafe(24)
        self._expected_path = f"/mcp/{self._token}"
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._in_flight: set[ParkedToolCall] = set()
        self.request_counts: dict[str, int] = {}
        self.handshake_started_at: float | None = None
        self.handshake_completed_at: float | None = None
        self._handshake_done = threading.Event()
        self._server = self._start_server()
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}{self._expected_path}"
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
            name=f"devin-direct-mcp-{self.port}",
        )
        self._thread.start()

    def _start_server(self) -> _ThreadingHTTPServer:
        owner = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def _send_empty(self, status: int) -> None:
                self.send_response(status)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    self.wfile.flush()
                except OSError:
                    pass

            def do_GET(self) -> None:
                if self.path != owner._expected_path:
                    self._send_empty(404)
                    return
                self._send_empty(405)

            def do_DELETE(self) -> None:
                if self.path != owner._expected_path:
                    self._send_empty(404)
                    return
                self._send_empty(200)

            def do_POST(self) -> None:
                if self.path != owner._expected_path:
                    self._send_empty(404)
                    return
                length = int(self.headers.get("Content-Length", "0") or "0")
                body = self.rfile.read(length).decode("utf-8", errors="replace") if length > 0 else ""
                try:
                    msg = json.loads(body) if body else {}
                except ValueError:
                    self._send_json(
                        {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
                        status=400,
                    )
                    return

                method = msg.get("method")
                req_id = msg.get("id")
                if isinstance(method, str) and method:
                    now = time.monotonic()
                    with owner._lock:
                        owner.request_counts[method] = owner.request_counts.get(method, 0) + 1
                        if owner.handshake_started_at is None:
                            owner.handshake_started_at = now

                if method == "server/discover":
                    self._send_json(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32601, "message": "Method not found"},
                        }
                    )
                    return

                if method == "initialize":
                    requested_proto = (msg.get("params") or {}).get("protocolVersion") or "2025-11-25"
                    init_result: dict[str, Any] = {
                        "protocolVersion": requested_proto,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": MCP_SERVER_NAME, "version": "1.0.0"},
                    }
                    if owner.instructions:
                        init_result["instructions"] = owner.instructions
                    self._send_json(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": init_result,
                        }
                    )
                    return

                if method == "notifications/initialized" or req_id is None:
                    self._send_empty(202)
                    if method == "notifications/initialized":
                        with owner._lock:
                            if owner.handshake_completed_at is None:
                                owner.handshake_completed_at = time.monotonic()
                        owner._handshake_done.set()
                    return

                if method == "ping":
                    self._send_json({"jsonrpc": "2.0", "id": req_id, "result": {}})
                    return

                if method == "tools/list":
                    self._send_json(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {"tools": owner.compact_manifest},
                        }
                    )
                    return

                if method == "tools/call":
                    params = msg.get("params") or {}
                    raw_name = str(params.get("name") or "")
                    hermes_name = map_tool_name_to_hermes(raw_name, owner.mcp_to_hermes)
                    if hermes_name is None:
                        self._send_json(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "error": {
                                    "code": -32602,
                                    "message": f"Unknown tool: {raw_name}",
                                },
                            }
                        )
                        return
                    arguments = params.get("arguments")
                    if not isinstance(arguments, dict):
                        arguments = {} if arguments is None else {"value": arguments}
                    call = ParkedToolCall(
                        call_id=f"call_devin_{uuid.uuid4().hex[:16]}",
                        hermes_name=hermes_name,
                        mcp_name=raw_name,
                        arguments=arguments,
                    )
                    if owner._closed.is_set():
                        call.abort("Hermes MCP server is closed.")
                    else:
                        with owner._lock:
                            owner._in_flight.add(call)
                        try:
                            owner._on_tool_call(call)
                            call.done_event.wait()
                        finally:
                            with owner._lock:
                                owner._in_flight.discard(call)
                    try:
                        self._send_json(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "content": call.result_content or [{"type": "text", "text": ""}],
                                    "isError": bool(call.is_error),
                                },
                            }
                        )
                    except OSError:
                        pass
                    return

                self._send_json(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unsupported method: {method}"},
                    }
                )

        return _ThreadingHTTPServer(("127.0.0.1", 0), _Handler)

    def wait_for_handshake(self, timeout: float = 1.5) -> bool:
        """Wait until the MCP client completes ``initialize`` + ``notifications/initialized``."""
        return self._handshake_done.wait(timeout=max(0.0, timeout))

    def abort_parked(self, reason: str = "Session closed.") -> None:
        with self._lock:
            calls = tuple(self._in_flight)
        for call in calls:
            call.abort(reason)

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        self.abort_parked("Hermes MCP server closed.")
        try:
            self._server.shutdown()
        except Exception:
            pass
        try:
            self._server.server_close()
        except Exception:
            pass
        self._thread.join(timeout=2.0)
