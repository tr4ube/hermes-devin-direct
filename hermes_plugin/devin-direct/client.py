"""OpenAI-compatible direct Devin client with persistent sessions and parked MCP turns."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import inspect
import json
import logging
import os
import shlex
import stat
import sys
import threading
import time
import uuid
import weakref
from collections.abc import Iterable, Iterator
from types import SimpleNamespace
from typing import Any

try:
    from .errors import (
        DevinCancelledError,
        DevinProcessError,
        DevinRefusalError,
    )
    from .mcp_server import (
        DEFERRED_BRIDGE_TOOL_NAMES,
        MCP_SERVER_NAME,
        build_tool_manifest,
        format_inline_tool_catalog,
    )
    from .session import (
        KNOWN_NATIVE_TOOL_NAMES,
        UNKNOWN_NATIVE_TOOL_LABEL,
        DevinSession,
        _classify_acp_error,
    )
except ImportError:
    from errors import (
        DevinCancelledError,
        DevinProcessError,
        DevinRefusalError,
    )
    from mcp_server import (
        DEFERRED_BRIDGE_TOOL_NAMES,
        MCP_SERVER_NAME,
        build_tool_manifest,
        format_inline_tool_catalog,
    )
    from session import (
        KNOWN_NATIVE_TOOL_NAMES,
        UNKNOWN_NATIVE_TOOL_LABEL,
        DevinSession,
        _classify_acp_error,
    )

logger = logging.getLogger(__name__)

DEFAULT_COMMAND = "devin"
DEFAULT_ARGS: tuple[str, ...] = ("acp",)
COMMAND_ENV_VARS: tuple[str, ...] = ("HERMES_DEVIN_DIRECT_COMMAND", "HERMES_DEVIN_ACP_COMMAND", "DEVIN_CLI_PATH")
ARGS_ENV_VAR = "HERMES_DEVIN_DIRECT_ARGS"
IDLE_TIMEOUT_ENV_VAR = "HERMES_DEVIN_DIRECT_IDLE_TIMEOUT"
STATS_ENV_VAR = "HERMES_DEVIN_DIRECT_STATS"
DEFAULT_TIMEOUT_SECONDS = 300.0
DEFAULT_IDLE_TIMEOUT_SECONDS = 300.0
DEFAULT_MAX_SESSIONS = 8

_STATS_LOCK = threading.Lock()

_KNOWN_NATIVE_TOOLS: frozenset[str] = KNOWN_NATIVE_TOOL_NAMES | frozenset({UNKNOWN_NATIVE_TOOL_LABEL})


def _sanitize_called_tools(raw_tools: list[Any], allowed_tool_names: set[str] | frozenset[str]) -> list[str]:
    """Defense-in-depth allowlist for ``called_tools`` in opt-in telemetry stats."""
    sanitized: list[str] = []
    for entry in raw_tools:
        if isinstance(entry, str) and (entry in allowed_tool_names or entry in _KNOWN_NATIVE_TOOLS):
            sanitized.append(entry)
        else:
            sanitized.append(UNKNOWN_NATIVE_TOOL_LABEL)
    return sanitized


def _prompt_blocks_bytes(prompt_blocks: list[dict[str, Any]]) -> int:
    """UTF-8 byte length of serialized ACP ``session/prompt`` blocks."""
    try:
        return len(json.dumps(prompt_blocks, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    except (TypeError, ValueError):
        return 0


def _dir_fd_is_safe(dir_fd: int, euid: int) -> bool:
    """Return True iff ``dir_fd`` is a trusted directory owned by euid/root without non-sticky group/world write."""
    dir_st = os.fstat(dir_fd)
    if not stat.S_ISDIR(dir_st.st_mode):
        return False
    owner_ok = dir_st.st_uid in (euid, 0)
    perm_ok = (dir_st.st_mode & 0o022) == 0 or bool(dir_st.st_mode & stat.S_ISVTX)
    return owner_ok and perm_ok


def _append_stats_record(record: dict[str, Any]) -> None:
    """Opt-in JSONL stats logger (0600) controlled by ``HERMES_DEVIN_DIRECT_STATS``."""
    raw_path = os.getenv(STATS_ENV_VAR, "").strip()
    if not raw_path:
        return
    try:
        path = os.path.expanduser(raw_path)
        if not path or path.endswith("/") or (os.altsep and path.endswith(os.altsep)):
            logger.warning("Refusing %s path with empty path or trailing separator", STATS_ENV_VAR)
            return
        sep_normalized = path.replace(os.altsep, "/") if os.altsep else path
        if os.sep != "/":
            sep_normalized = sep_normalized.replace(os.sep, "/")
        if any(part == ".." for part in sep_normalized.split("/")):
            logger.warning("Refusing %s path containing '..' component", STATS_ENV_VAR)
            return
        parent, basename = os.path.split(path)
        if not basename or basename in (".", ".."):
            logger.warning("Refusing %s path with invalid basename", STATS_ENV_VAR)
            return
        line = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with _STATS_LOCK:
            if os.name == "nt":
                if parent:
                    os.makedirs(parent, exist_ok=True)
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                try:
                    view = memoryview(line)
                    written = 0
                    while written < len(line):
                        n = os.write(fd, view[written:])
                        if n <= 0:
                            logger.warning("Aborting %s write after non-positive write count %d", STATS_ENV_VAR, n)
                            return
                        written += n
                finally:
                    os.close(fd)
                return

            if path.startswith("/"):
                parent_parts = [part for part in parent.split("/") if part and part != "."]
            else:
                cwd = os.getcwd()
                if not cwd.startswith("/") or any(part == ".." for part in cwd.split("/")):
                    logger.warning("Refusing %s: unable to resolve relative path safely", STATS_ENV_VAR)
                    return
                cwd_parts = [part for part in cwd.split("/") if part and part != "."]
                rel_parts = [part for part in parent.split("/") if part and part != "."]
                parent_parts = cwd_parts + rel_parts

            root_flags = (
                os.O_RDONLY
                | getattr(os, "O_DIRECTORY", 0)
                | getattr(os, "O_CLOEXEC", 0)
            )
            step_flags = root_flags | getattr(os, "O_NOFOLLOW", 0)
            euid = os.geteuid()
            cur_fd: int | None = None
            fd: int | None = None
            try:
                cur_fd = os.open("/", root_flags)
                for part in parent_parts:
                    if not _dir_fd_is_safe(cur_fd, euid):
                        logger.warning("Refusing %s: unsafe parent directory ownership or permissions", STATS_ENV_VAR)
                        return
                    try:
                        next_fd = os.open(part, step_flags, dir_fd=cur_fd)
                    except FileNotFoundError:
                        try:
                            os.mkdir(part, 0o700, dir_fd=cur_fd)
                        except FileExistsError:
                            pass
                        next_fd = os.open(part, step_flags, dir_fd=cur_fd)
                    prev_fd = cur_fd
                    cur_fd = next_fd
                    try:
                        os.close(prev_fd)
                    except OSError:
                        pass

                if not _dir_fd_is_safe(cur_fd, euid):
                    logger.warning("Refusing %s: unsafe parent directory ownership or permissions", STATS_ENV_VAR)
                    return

                file_flags = (
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_APPEND
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_NONBLOCK", 0)
                    | getattr(os, "O_CLOEXEC", 0)
                )
                fd = os.open(basename, file_flags, 0o600, dir_fd=cur_fd)
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    logger.warning("Refusing %s: target is not a regular file", STATS_ENV_VAR)
                    return
                if st.st_nlink != 1:
                    logger.warning("Refusing %s: target has st_nlink=%d (expected 1)", STATS_ENV_VAR, st.st_nlink)
                    return
                if st.st_uid != euid:
                    logger.warning("Refusing %s: target owner uid=%d != euid=%d", STATS_ENV_VAR, st.st_uid, euid)
                    return

                os.fchmod(fd, 0o600)
                st_after = os.fstat(fd)
                if stat.S_IMODE(st_after.st_mode) != 0o600:
                    logger.warning("Refusing %s: failed to enforce 0600 permissions", STATS_ENV_VAR)
                    return

                view = memoryview(line)
                written = 0
                total = len(line)
                while written < total:
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        logger.warning("Aborting %s write after non-positive write count %d", STATS_ENV_VAR, n)
                        return
                    written += n
            finally:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                if cur_fd is not None:
                    try:
                        os.close(cur_fd)
                    except OSError:
                        pass
    except OSError as exc:
        logger.warning(
            "Failed writing %s record (%s: errno=%s)",
            STATS_ENV_VAR,
            type(exc).__name__,
            exc.errno,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed writing %s record (%s)", STATS_ENV_VAR, type(exc).__name__)


class Object(SimpleNamespace):
    """Attribute-accessible dict mirror with ``model_dump`` matching OpenAI SDK shapes."""

    def model_dump(self, **_: Any) -> dict[str, Any]:
        def unpack(value: Any) -> Any:
            if isinstance(value, Object):
                return {k: unpack(v) for k, v in vars(value).items()}
            if isinstance(value, list):
                return [unpack(x) for x in value]
            return copy.deepcopy(value)

        return unpack(self)


def obj(value: Any) -> Any:
    if isinstance(value, dict):
        return Object(**{k: obj(v) for k, v in value.items()})
    if isinstance(value, list):
        return [obj(v) for v in value]
    return value


def _effective_timeout(timeout: Any, default: float = DEFAULT_TIMEOUT_SECONDS) -> float:
    if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and timeout > 0:
        return float(timeout)
    candidates = [getattr(timeout, attr, None) for attr in ("read", "write", "connect", "pool", "timeout")]
    valid = [float(v) for v in candidates if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0]
    return max(valid) if valid else default


def _canonical_json(raw: Any) -> str:
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return raw.strip()
        return json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    try:
        return json.dumps(raw, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(raw)


def _canonical_content(content: Any) -> Any:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[Any] = []
        for item in content:
            if isinstance(item, str):
                if item.strip():
                    parts.append(("text", item.strip()))
            elif isinstance(item, dict):
                kind = item.get("type")
                if kind == "text":
                    txt = str(item.get("text") or "").strip()
                    if txt:
                        parts.append(("text", txt))
                elif kind == "image_url":
                    url = (item.get("image_url") or {}).get("url") if isinstance(item.get("image_url"), dict) else ""
                    parts.append(("image_url", str(url or "")))
                else:
                    parts.append(("block", _canonical_json(item)))
        return tuple(parts)
    if isinstance(content, dict):
        return ("dict", _canonical_json(content))
    return str(content).strip()


def canonicalize_message(message: dict[str, Any]) -> tuple[Any, ...]:
    """Stable hashable representation of one OpenAI chat message for prefix matching."""
    role = str(message.get("role") or "").strip().lower()
    if role == "assistant":
        calls: list[tuple[str, str, str]] = []
        for tc in message.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            calls.append(
                (
                    str(tc.get("id") or ""),
                    str(fn.get("name") or ""),
                    _canonical_json(fn.get("arguments") or "{}"),
                )
            )
        return ("assistant", _canonical_content(message.get("content")), tuple(calls))
    if role == "tool":
        return (
            "tool",
            str(message.get("tool_call_id") or ""),
            _canonical_content(message.get("content")),
            bool(message.get("is_error", False)),
        )
    return (role, _canonical_content(message.get("content")))


def extract_system_and_history(
    messages: list[dict[str, Any]] | None,
) -> tuple[str, list[tuple[Any, ...]], list[dict[str, Any]]]:
    """Split leading system/developer messages from the ordered conversation history."""
    system_parts: list[str] = []
    canonical_history: list[tuple[Any, ...]] = []
    raw_history: list[dict[str, Any]] = []
    seen_non_system = False
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").strip().lower()
        if not seen_non_system and role in ("system", "developer"):
            text = _render_text(msg.get("content"))
            if text:
                system_parts.append(text)
            continue
        seen_non_system = True
        canonical_history.append(canonicalize_message(msg))
        raw_history.append(msg)
    return "\n\n".join(system_parts), canonical_history, raw_history


def _render_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, dict) and item.get("type") == "image_url":
                url = (item.get("image_url") or {}).get("url") if isinstance(item.get("image_url"), dict) else ""
                if isinstance(url, str) and url[:8].lower().startswith(("http://", "https://")):
                    parts.append(f"[Image URL: {url}]")
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _parse_image_block(item: dict[str, Any]) -> dict[str, Any] | None:
    """Extract an ACP ``image`` block from an OpenAI ``image_url`` data URI or raw ``image`` dict."""
    kind = item.get("type")
    if kind == "image_url":
        url = (item.get("image_url") or {}).get("url") if isinstance(item.get("image_url"), dict) else ""
        if isinstance(url, str) and url.startswith("data:") and ";base64," in url:
            mime, b64 = url[5:].split(";base64,", 1)
            return {"type": "image", "data": b64, "mimeType": mime or "image/png"}
        return None
    if kind == "image":
        data = item.get("data")
        if isinstance(data, str) and data:
            mime = str(item.get("mimeType") or item.get("mime_type") or "image/png")
            return {"type": "image", "data": data, "mimeType": mime}
        source = item.get("source")
        if isinstance(source, dict) and source.get("type") == "base64":
            b64 = source.get("data")
            if isinstance(b64, str) and b64:
                mime = str(source.get("media_type") or source.get("mimeType") or "image/png")
                return {"type": "image", "data": b64, "mimeType": mime}
    return None


def _extract_image_blocks(content: Any) -> list[dict[str, Any]]:
    """Return all ACP ``image`` blocks embedded in an OpenAI message content payload."""
    if isinstance(content, dict):
        img = _parse_image_block(content)
        return [img] if img is not None else []
    if isinstance(content, list):
        images: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, dict):
                img = _parse_image_block(item)
                if img is not None:
                    images.append(img)
        return images
    return []


def _content_to_acp_blocks(content: Any) -> list[dict[str, Any]]:
    """Convert OpenAI user message content into ACP prompt content blocks (text + base64 image)."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if isinstance(content, dict):
        img = _parse_image_block(content)
        if img is not None:
            return [img]
        text = _render_text(content)
        return [{"type": "text", "text": text}] if text else []
    if isinstance(content, list):
        blocks: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, str):
                if item:
                    blocks.append({"type": "text", "text": item})
            elif isinstance(item, dict):
                img = _parse_image_block(item)
                if img is not None:
                    blocks.append(img)
                    continue
                kind = item.get("type")
                if kind == "text":
                    text = str(item.get("text") or "")
                    if text:
                        blocks.append({"type": "text", "text": text})
                elif kind == "image_url":
                    url = (item.get("image_url") or {}).get("url") if isinstance(item.get("image_url"), dict) else ""
                    if isinstance(url, str) and url:
                        blocks.append({"type": "text", "text": f"[Remote image URL: {url}]"})
        return blocks
    text = _render_text(content)
    return [{"type": "text", "text": text}] if text else []


def _tool_content_to_mcp_blocks(content: Any) -> list[dict[str, Any]]:
    """Convert an OpenAI ``role: tool`` message's content into MCP tool result content blocks."""
    if content is None:
        return [{"type": "text", "text": ""}]
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, dict):
        img = _parse_image_block(content)
        if img is not None:
            return [img]
        return [{"type": "text", "text": _render_text(content)}]
    if isinstance(content, list):
        blocks: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, str):
                blocks.append({"type": "text", "text": item})
            elif isinstance(item, dict):
                img = _parse_image_block(item)
                if img is not None:
                    blocks.append(img)
                    continue
                kind = item.get("type")
                if kind == "text":
                    blocks.append({"type": "text", "text": str(item.get("text") or "")})
                elif kind == "image_url":
                    url = (item.get("image_url") or {}).get("url") if isinstance(item.get("image_url"), dict) else ""
                    blocks.append({"type": "text", "text": str(url)})
                else:
                    blocks.append({"type": "text", "text": json.dumps(item, ensure_ascii=False)})
        return blocks or [{"type": "text", "text": ""}]
    return [{"type": "text", "text": _render_text(content)}]


def _coalesce_text_blocks(blocks: list[dict[str, Any]], sep: str = "\n") -> list[dict[str, Any]]:
    """Merge adjacent ``text`` blocks with ``sep`` while preserving ``image`` block positions."""
    merged: list[dict[str, Any]] = []
    for block in blocks:
        if block.get("type") == "text":
            text = str(block.get("text") or "")
            if not text:
                continue
            if merged and merged[-1].get("type") == "text":
                merged[-1] = {"type": "text", "text": f"{merged[-1]['text']}{sep}{text}"}
            else:
                merged.append({"type": "text", "text": text})
        else:
            merged.append(block)
    return merged


def _tool_content_to_replay_blocks(content: Any) -> list[dict[str, Any]]:
    """Convert a ``role: tool`` message's content into ordered ACP text/image blocks for fresh replay."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if isinstance(content, dict):
        img = _parse_image_block(content)
        if img is not None:
            return [img]
        text = _render_text(content)
        return [{"type": "text", "text": text}] if text else []
    if isinstance(content, list):
        blocks: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, str):
                if item:
                    blocks.append({"type": "text", "text": item})
            elif isinstance(item, dict):
                img = _parse_image_block(item)
                if img is not None:
                    blocks.append(img)
                    continue
                kind = item.get("type")
                if kind == "text":
                    text = str(item.get("text") or "")
                    if text:
                        blocks.append({"type": "text", "text": text})
                elif kind == "image_url":
                    url = (item.get("image_url") or {}).get("url") if isinstance(item.get("image_url"), dict) else ""
                    if isinstance(url, str) and url:
                        blocks.append({"type": "text", "text": f"[Image URL: {url}]"})
                else:
                    blocks.append({"type": "text", "text": json.dumps(item, ensure_ascii=False)})
        return _coalesce_text_blocks(blocks, sep="\n")
    text = _render_text(content)
    return [{"type": "text", "text": text}] if text else []


def _render_message_with_images(msg: dict[str, Any]) -> list[dict[str, Any]]:
    """Render one history message into ordered ACP text/image blocks for fresh-session replay."""
    role = str(msg.get("role") or "user").strip().lower()
    if role == "user":
        content_blocks = _coalesce_text_blocks(_content_to_acp_blocks(msg.get("content")), sep="\n")
        if not content_blocks:
            return []
        if content_blocks[0].get("type") == "text":
            return [{"type": "text", "text": f"User:\n{content_blocks[0]['text']}"}, *content_blocks[1:]]
        return [{"type": "text", "text": "User:"}, *content_blocks]
    if role == "assistant":
        text = _render_text(msg.get("content"))
        parts = [text] if text else []
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            parts.append(f"[Tool call {tc.get('id', '')}: {fn.get('name', '')}({fn.get('arguments', '{}')})]")
        if parts:
            return [{"type": "text", "text": "Assistant:\n" + "\n".join(parts)}]
        return []
    if role == "tool":
        call_id = str(msg.get("tool_call_id") or "")
        label = f"Tool result ({call_id}):"
        content_blocks = _tool_content_to_replay_blocks(msg.get("content"))
        if not content_blocks:
            return [{"type": "text", "text": f"{label}\n"}]
        if content_blocks[0].get("type") == "text":
            return [{"type": "text", "text": f"{label}\n{content_blocks[0]['text']}"}, *content_blocks[1:]]
        return [{"type": "text", "text": label}, *content_blocks]
    text = _render_text(msg.get("content"))
    if text:
        return [{"type": "text", "text": f"{role.capitalize()}:\n{text}"}]
    return []


def _tool_bridge_instruction(
    manifest: list[dict[str, Any]],
    mcp_to_hermes: dict[str, str] | None = None,
) -> str:
    if not manifest:
        return ""
    manifest_names = [item["name"] for item in manifest]
    lines = [
        "<hermes_tools_runtime>",
        f"All tools available to you are provided by the `{MCP_SERVER_NAME}` MCP server ({len(manifest)} tools).",
        "Devin built-in tools are disabled; never call or invent `exec`, `read`, `edit`, `write`, `grep`, `glob`, or `skill`.",
        (
            f"Skip `mcp_list_tools` completely: every `{MCP_SERVER_NAME}` tool's exact parameters are listed directly below "
            f"(and in the `{MCP_SERVER_NAME}` MCP server instructions above). "
            f"Invoke any listed tool immediately via `mcp_call_tool` with `{{\"server_name\": \"{MCP_SERVER_NAME}\", \"tool_name\": \"<name>\", \"arguments\": {{...}}}}` "
            "(`*` marks required parameters). Hermes runs every tool in Hermes' own working directory, not Devin's internal cwd."
        ),
    ]
    if DEFERRED_BRIDGE_TOOL_NAMES.intersection(manifest_names):
        direct_non_bridge = ", ".join(n for n in manifest_names if n not in DEFERRED_BRIDGE_TOOL_NAMES)
        lines.append(
            "`tool_search`, `tool_describe`, and `tool_call` are ONLY for Hermes deferred/on-demand tools (such as connected app/connector tools) not listed above. "
            f"Never call `tool_describe`, `tool_search`, or `tool_call` for directly-listed tools ({direct_non_bridge}) — call them directly via `mcp_call_tool`."
        )
    inline_catalog = format_inline_tool_catalog(manifest, mcp_to_hermes)
    if inline_catalog:
        lines.append(inline_catalog)
    lines.append("</hermes_tools_runtime>")
    return "\n".join(lines)


def build_fresh_prompt_blocks(
    system_prompt: str,
    raw_history: list[dict[str, Any]],
    manifest: list[dict[str, Any]],
    mcp_to_hermes: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Build the initial ``session/prompt`` content blocks for a brand-new Devin session."""
    header_parts: list[str] = []
    if system_prompt:
        header_parts.append(f"<system_instructions>\n{system_prompt}\n</system_instructions>")
    tool_note = _tool_bridge_instruction(manifest, mcp_to_hermes)
    if tool_note:
        header_parts.append(tool_note)

    # Single initial user turn: pass header + user blocks cleanly (preserving images).
    if len(raw_history) == 1 and str(raw_history[0].get("role") or "").lower() == "user":
        user_blocks = _content_to_acp_blocks(raw_history[0].get("content"))
        if header_parts:
            prefix = "\n\n".join(header_parts)
            if user_blocks and user_blocks[0].get("type") == "text":
                merged = dict(user_blocks[0])
                merged["text"] = f"{prefix}\n\n{merged['text']}"
                return [merged, *user_blocks[1:]]
            return [{"type": "text", "text": prefix}, *user_blocks]
        return user_blocks or [{"type": "text", "text": ""}]

    # Multi-turn history replay (e.g., after compaction, edit, model switch, or crash).
    # Preserve every ACP image block in all user and tool messages in exact order,
    # accumulating adjacent text fragments linearly to avoid O(n^2) string copying.
    history_blocks: list[dict[str, Any]] = []
    pending_texts: list[str] = []

    def _flush_pending_texts() -> None:
        if pending_texts:
            history_blocks.append({"type": "text", "text": "\n\n".join(pending_texts)})
            pending_texts.clear()

    for msg in raw_history:
        msg_blocks = _render_message_with_images(msg)
        if not msg_blocks:
            continue
        for blk in msg_blocks:
            if blk.get("type") == "text":
                pending_texts.append(str(blk.get("text") or ""))
            else:
                _flush_pending_texts()
                history_blocks.append(blk)
    _flush_pending_texts()

    blocks: list[dict[str, Any]] = []
    if header_parts:
        blocks.append({"type": "text", "text": "\n\n".join(header_parts)})

    if history_blocks:
        if history_blocks[0].get("type") == "text":
            first_hist = {"type": "text", "text": f"<conversation_history>\n{history_blocks[0]['text']}"}
            wrapped_hist = [first_hist, *history_blocks[1:]]
        else:
            wrapped_hist = [{"type": "text", "text": "<conversation_history>"}, *history_blocks]

        if wrapped_hist[-1].get("type") == "text":
            wrapped_hist[-1] = {"type": "text", "text": f"{wrapped_hist[-1]['text']}\n</conversation_history>"}
        else:
            wrapped_hist.append({"type": "text", "text": "</conversation_history>"})

        if blocks and blocks[-1].get("type") == "text" and wrapped_hist[0].get("type") == "text":
            blocks[-1] = {"type": "text", "text": f"{blocks[-1]['text']}\n\n{wrapped_hist[0]['text']}"}
            blocks.extend(wrapped_hist[1:])
        else:
            blocks.extend(wrapped_hist)

    closing = "Continue the conversation from the latest message above."
    if blocks and blocks[-1].get("type") == "text":
        blocks[-1] = {"type": "text", "text": f"{blocks[-1]['text']}\n\n{closing}"}
    else:
        blocks.append({"type": "text", "text": closing})
    return blocks


def build_incremental_prompt_blocks(raw_delta: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build incremental ``session/prompt`` blocks containing ONLY newly-added user message(s)."""
    blocks: list[dict[str, Any]] = []
    for msg in raw_delta:
        blocks.extend(_content_to_acp_blocks(msg.get("content")))
    return blocks or [{"type": "text", "text": ""}]


def _normalize_usage(raw_usage: dict[str, Any] | None) -> dict[str, Any]:
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    inp = int(usage.get("inputTokens") or usage.get("cognition.ai/inputTokens") or 0)
    out = int(usage.get("outputTokens") or usage.get("cognition.ai/outputTokens") or 0)
    total = int(usage.get("totalTokens") or usage.get("used") or (inp + out))
    cached = int(usage.get("cachedReadTokens") or usage.get("cognition.ai/cachedReadTokens") or 0)
    thought = int(usage.get("thoughtTokens") or 0)
    return {
        "prompt_tokens": inp,
        "completion_tokens": out,
        "total_tokens": total,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_details": {"reasoning_tokens": thought},
    }


def _materialize_request_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Copy request kwargs and materialize one-shot ``tools``/``messages`` iterables once."""
    normalized = dict(kwargs)
    tools = normalized.get("tools")
    if isinstance(tools, list) or (
        tools is not None
        and not isinstance(tools, (tuple, str, bytes, bytearray, dict))
        and isinstance(tools, Iterable)
    ):
        normalized["tools"] = list(tools)
    messages = normalized.get("messages")
    if isinstance(messages, list) or (
        messages is not None
        and not isinstance(messages, (str, bytes, bytearray, dict))
        and isinstance(messages, Iterable)
    ):
        normalized["messages"] = list(messages)
    return normalized


def _compute_tools_json_bytes(tools: Any) -> int:
    """Compute UTF-8 serialized byte size of OpenAI ``tools`` payload (only called when stats are enabled)."""
    try:
        return len(
            json.dumps(
                tools if isinstance(tools, (list, tuple)) else [],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
    except Exception:  # noqa: BLE001
        return 0


def _extract_base_stats_metadata(kwargs: dict[str, Any]) -> tuple[list[str], int, int]:
    """Compute ``(tool_names, tools_json_bytes, system_prompt_chars)`` safely from request kwargs."""
    tools = kwargs.get("tools")
    tool_names: list[str] = []
    try:
        manifest, _h2m, mcp_to_hermes, _sig = build_tool_manifest(tools)
        tool_names = [mcp_to_hermes.get(item["name"], item["name"]) for item in manifest]
    except Exception:  # noqa: BLE001
        tool_names = []

    tools_json_bytes = _compute_tools_json_bytes(tools)

    system_prompt_chars = 0
    try:
        messages = kwargs.get("messages")
        if isinstance(messages, list):
            system_parts: list[str] = []
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role") or "").strip().lower()
                if role in ("system", "developer"):
                    text = _render_text(msg.get("content"))
                    if text:
                        system_parts.append(text)
                else:
                    break
            system_prompt_chars = len("\n\n".join(system_parts))
    except Exception:  # noqa: BLE001
        system_prompt_chars = 0

    return tool_names, tools_json_bytes, system_prompt_chars


class _ActiveRequest:
    """Tracks one in-flight ``create()`` call for cross-thread cancellation and idempotent finalization."""

    def __init__(self, client: DevinDirectClient) -> None:
        self.client = client
        self.cancelled = threading.Event()
        self.completed = False
        self.finalized = False
        self.hermes_session_id: str | None = None
        self.session: DevinSession | None = None
        self.keep_session = False
        self.stream: weakref.ref[Stream] | None = None
        self.lock = threading.Lock()

        self._stats_initialized = False
        self._stats_emitted = False
        self._raw_tools: Any = None
        self._raw_messages: Any = None
        self._tool_names: list[str] = []
        self._system_prompt_chars: int = 0
        self._mcp_instructions_bytes: int = 0
        self._native_calls_before: int = 0
        self._called_tools: list[str] = []

    def set_request_inputs(self, *, tools: Any, messages: Any) -> None:
        with self.lock:
            self._raw_tools = tools
            self._raw_messages = messages

    def set_prepared_metadata(
        self,
        *,
        tool_names: list[str],
        system_prompt_chars: int,
    ) -> None:
        with self.lock:
            self._tool_names = list(tool_names)
            self._system_prompt_chars = system_prompt_chars
            self._stats_initialized = True

    def record_called_tools(self, names: list[str]) -> None:
        with self.lock:
            self._called_tools.extend(names)

    def attach(self, session: DevinSession) -> None:
        mcp_server = getattr(session, "mcp_server", None)
        mcp_instr_bytes = (
            len(mcp_server.instructions.encode("utf-8"))
            if mcp_server is not None and getattr(mcp_server, "instructions", None)
            else 0
        )
        native_before = len(getattr(session, "native_tool_calls", ()))
        with self.lock:
            self.session = session
            self._mcp_instructions_bytes = mcp_instr_bytes
            self._native_calls_before = native_before
            must_kill = self.cancelled.is_set() or self.finalized
        if must_kill:
            self._kill_session(session)

    def _kill_session(self, session: DevinSession) -> None:
        session.send_cancel_best_effort()
        session.close()
        self.client._discard_session(session)

    def cancel(self) -> None:
        with self.lock:
            if self.completed:
                return
            self.cancelled.set()
            session = self.session
        if session is not None:
            self._kill_session(session)

    def mark_completed(self, *, keep_session: bool) -> None:
        with self.lock:
            if not self.cancelled.is_set():
                self.keep_session = keep_session
            self.completed = True

    def emit_stats(self) -> None:
        with self.lock:
            if self._stats_emitted:
                return
            self._stats_emitted = True
            stats_initialized = self._stats_initialized
            tool_names = list(self._tool_names)
            system_prompt_chars = self._system_prompt_chars
            raw_tools = self._raw_tools
            raw_messages = self._raw_messages
            self._raw_tools = None
            self._raw_messages = None
            mcp_instr_bytes = self._mcp_instructions_bytes
            native_calls_before = self._native_calls_before
            called_tools = list(self._called_tools)
            session = self.session

        if not os.getenv(STATS_ENV_VAR, "").strip():
            return

        if stats_initialized:
            tools_json_bytes = _compute_tools_json_bytes(raw_tools)
        else:
            tool_names, tools_json_bytes, system_prompt_chars = _extract_base_stats_metadata(
                {"tools": raw_tools, "messages": raw_messages}
            )

        initial_prompt_bytes = 0
        new_native: list[str] = []
        if session is not None:
            mcp_server = getattr(session, "mcp_server", None)
            if mcp_server is not None and getattr(mcp_server, "instructions", None):
                mcp_instr_bytes = len(mcp_server.instructions.encode("utf-8"))
            initial_prompt_bytes = int(getattr(session, "initial_prompt_bytes", 0) or 0)
            try:
                new_native = list(session.native_tool_calls[native_calls_before:])
            except Exception:  # noqa: BLE001
                new_native = []

        sanitized_called = _sanitize_called_tools([*new_native, *called_tools], set(tool_names))
        _append_stats_record(
            {
                "tool_count": len(tool_names),
                "tool_names": tool_names,
                "tools_json_bytes": tools_json_bytes,
                "system_prompt_chars": system_prompt_chars,
                "mcp_instructions_bytes": mcp_instr_bytes,
                "initial_prompt_bytes": initial_prompt_bytes,
                "called_tools": sanitized_called,
            }
        )

    def finalize(self, *, keep_session: bool | None = None) -> None:
        """Idempotently emit stats once, unregister request, and release/close any attached session."""
        with self.lock:
            if keep_session is not None and not self.cancelled.is_set():
                self.keep_session = keep_session
            if self.finalized:
                return
            self.finalized = True
            session = self.session
            should_keep = self.keep_session and not self.cancelled.is_set()

        try:
            self.emit_stats()
        finally:
            with self.lock:
                self._raw_tools = None
                self._raw_messages = None
            with self.client._lock:
                self.client._requests.discard(self)
                if session is not None:
                    session.in_use = False
                    session.last_used = time.monotonic()
                    if not should_keep and session in self.client._sessions:
                        self.client._sessions.remove(session)
            if session is not None and not should_keep:
                session.close()


def _finalize_abandoned_stream(request: _ActiveRequest) -> None:
    """GC finalizer for unclosed/abandoned ``Stream`` instances (holds no ref to stream)."""
    with contextlib.suppress(Exception):
        if not request.completed:
            request.cancel()
        request.finalize()


class Stream:
    """OpenAI-compatible synchronous chunk iterator with safe early-close cancellation."""

    def __init__(self, iterator: Iterator[Any], request: _ActiveRequest) -> None:
        self._iterator = iterator
        self._request = request
        self._advancing = threading.Lock()
        request.stream = weakref.ref(self)
        self._finalizer = weakref.finalize(self, _finalize_abandoned_stream, request)

    def __iter__(self) -> Stream:
        return self

    def __next__(self) -> Any:
        with self._advancing:
            return next(self._iterator)

    def close(self) -> None:
        self._finalizer.detach()
        if not self._request.completed:
            self._request.cancel()
        if self._advancing.acquire(blocking=False):
            try:
                self._iterator.close()
            finally:
                self._advancing.release()
        self._request.finalize()

    def __enter__(self) -> Stream:  # noqa: PYI034
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class AsyncStream:
    """Async iterator wrapper over :class:`Stream` for Hermes async callers."""

    def __init__(self, stream: Stream) -> None:
        self._stream = stream

    def __aiter__(self) -> AsyncStream:
        return self

    async def __anext__(self) -> Any:
        def _advance() -> tuple[bool, Any]:
            try:
                return True, next(self._stream)
            except StopIteration:
                return False, None

        try:
            present, item = await asyncio.to_thread(_advance)
        except asyncio.CancelledError:
            self._stream.close()
            raise
        if not present:
            raise StopAsyncIteration
        return item

    async def aclose(self) -> None:
        self._stream.close()

    async def __aenter__(self) -> AsyncStream:  # noqa: PYI034
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()


def _finalize_client_sessions(
    sessions_list: list[DevinSession],
    lock: threading.Lock,
    reaper_stop: threading.Event,
) -> None:
    """GC finalizer for abandoned ``DevinDirectClient`` instances (holds no ref to client)."""
    reaper_stop.set()
    with lock:
        sessions = list(sessions_list)
        sessions_list.clear()
    for session in sessions:
        with contextlib.suppress(Exception):
            session.send_cancel_best_effort()
        with contextlib.suppress(Exception):
            session.close()


class DevinDirectClient:
    """OpenAI chat-completions facade backed by persistent Devin ACP sessions."""

    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        command: str | None = None,
        args: list[str] | tuple[str, ...] | None = None,
        acp_command: str | None = None,
        acp_args: list[str] | tuple[str, ...] | None = None,
        timeout: float | None = None,
        idle_timeout: float | None = None,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        env: dict[str, str] | None = None,
        **_: Any,
    ) -> None:
        self.api_key = api_key or "external-process"
        self.base_url = base_url or "process://devin-direct"
        self._explicit_env = dict(env) if env is not None else None
        self._command = acp_command or command or self._resolve_command()
        raw_args = acp_args if (acp_args is not None and len(acp_args) > 0) else args
        self._base_args = (
            list(raw_args) if (raw_args is not None and len(raw_args) > 0) else self._resolve_args()
        )
        self.timeout = _effective_timeout(timeout, DEFAULT_TIMEOUT_SECONDS)
        self.idle_timeout = self._resolve_idle_timeout(idle_timeout)
        self._max_sessions = max(1, int(max_sessions))

        self._lock = threading.Lock()
        self._sessions: list[DevinSession] = []
        self._requests: set[_ActiveRequest] = set()
        self._closed = threading.Event()
        self._reaper_stop = threading.Event()
        self._reaper_thread: threading.Thread | None = None
        self.is_closed = False

        self._finalizer = weakref.finalize(
            self,
            _finalize_client_sessions,
            self._sessions,
            self._lock,
            self._reaper_stop,
        )

    @property
    def chat(self) -> SimpleNamespace:
        return SimpleNamespace(completions=SimpleNamespace(create=self.create))

    @staticmethod
    def _resolve_command() -> str:
        for var in COMMAND_ENV_VARS:
            value = os.getenv(var, "").strip()
            if value:
                return value
        return DEFAULT_COMMAND

    @staticmethod
    def _resolve_args() -> list[str]:
        override = os.getenv(ARGS_ENV_VAR, "").strip()
        return shlex.split(override) if override else list(DEFAULT_ARGS)

    @staticmethod
    def _resolve_idle_timeout(explicit: float | None) -> float:
        if isinstance(explicit, (int, float)) and not isinstance(explicit, bool) and explicit > 0:
            return float(explicit)
        raw = os.getenv(IDLE_TIMEOUT_ENV_VAR, "").strip()
        if raw:
            try:
                parsed = float(raw)
                if parsed > 0:
                    return parsed
            except ValueError:
                pass
        return DEFAULT_IDLE_TIMEOUT_SECONDS

    def _ensure_reaper(self) -> None:
        if self._reaper_thread is not None and self._reaper_thread.is_alive():
            return
        self._reaper_stop.clear()
        interval = max(0.05, min(self.idle_timeout / 2.0, 10.0))
        self._reaper_thread = threading.Thread(
            target=self._reap_loop,
            args=(weakref.ref(self), self._reaper_stop, interval),
            daemon=True,
            name="devin-direct-idle-reaper",
        )
        self._reaper_thread.start()

    @staticmethod
    def _reap_loop(
        client_ref: weakref.ref[DevinDirectClient],
        reaper_stop: threading.Event,
        interval: float,
    ) -> None:
        while not reaper_stop.wait(interval):
            client = client_ref()
            if client is None:
                return
            client.reap_idle_sessions()
            with client._lock:
                empty = not client._sessions
                if empty and client._reaper_thread is threading.current_thread():
                    client._reaper_thread = None
            del client
            if empty:
                return

    def reap_idle_sessions(self) -> int:
        """Close and remove any idle session that has exceeded ``self.idle_timeout``."""
        now = time.monotonic()
        expired: list[DevinSession] = []
        with self._lock:
            kept: list[DevinSession] = []
            for session in self._sessions:
                if not session.alive() or (not session.in_use and (now - session.last_used) >= self.idle_timeout):
                    expired.append(session)
                else:
                    kept.append(session)
            self._sessions[:] = kept
        for session in expired:
            session.close()
        return len(expired)

    def _discard_session(self, session: DevinSession) -> None:
        with self._lock:
            if session in self._sessions:
                self._sessions.remove(session)

    def active_sessions(self) -> list[DevinSession]:
        """Snapshot of currently tracked live sessions (primarily for diagnostics/tests)."""
        with self._lock:
            return [s for s in self._sessions if s.alive()]

    def cancel(self, hermes_session_id: str | None = None) -> None:
        """Cancel in-flight requests and parked turns, terminating their process trees immediately."""
        with self._lock:
            requests = tuple(self._requests)
            parked_sessions = [
                s
                for s in self._sessions
                if s.is_parked and (hermes_session_id is None or s.hermes_session_id == hermes_session_id)
            ]
            for s in parked_sessions:
                self._sessions.remove(s)
        for req in requests:
            if hermes_session_id is None or req.hermes_session_id == hermes_session_id:
                req.cancel()
        for session in parked_sessions:
            session.send_cancel_best_effort()
            session.close()

    def close(self) -> None:
        """Terminate every active and idle Devin session owned by this client."""
        with self._lock:
            self.is_closed = True
        self._closed.set()
        self._reaper_stop.set()
        self.cancel()
        with self._lock:
            requests = tuple(self._requests)
        for req in requests:
            stream = req.stream() if req.stream is not None else None
            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.close()
            req.finalize()
        with self._lock:
            sessions = list(self._sessions)
            self._sessions.clear()
        for session in sessions:
            session.close()
        self._finalizer.detach()

    def create(self, **kwargs: Any) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            caller_flags = sys._getframe(1).f_code.co_flags
            if caller_flags & (inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR | inspect.CO_ITERABLE_COROUTINE):
                return self._acreate(**kwargs)
        return self._create(**kwargs)

    async def _acreate(self, **kwargs: Any) -> Any:
        request = self._register_request()
        try:
            normalized = _materialize_request_kwargs(kwargs)
            request.set_request_inputs(tools=normalized.get("tools"), messages=normalized.get("messages"))
            result = await asyncio.to_thread(self._create_normalized, request, normalized)
            return AsyncStream(result) if normalized.get("stream") else result
        except asyncio.CancelledError:
            request.cancel()
            request.finalize()
            raise
        except BaseException:
            request.finalize()
            raise

    def _register_request(self) -> _ActiveRequest:
        request = _ActiveRequest(self)
        with self._lock:
            if self.is_closed:
                raise DevinProcessError("Devin client is closed.", status_code=502)
            self._requests.add(request)
        return request

    def _create(self, request: _ActiveRequest | None = None, **kwargs: Any) -> Any:
        request = request or self._register_request()
        try:
            normalized = _materialize_request_kwargs(kwargs)
            request.set_request_inputs(tools=normalized.get("tools"), messages=normalized.get("messages"))
        except BaseException:
            request.finalize()
            raise
        return self._create_normalized(request, normalized)

    def _create_normalized(self, request: _ActiveRequest, normalized: dict[str, Any]) -> Any:
        try:
            stream = Stream(self._run_request(request, normalized), request)
        except BaseException:
            request.finalize()
            raise
        if normalized.get("stream"):
            return stream
        try:
            final_response = None
            for chunk in stream:
                if hasattr(chunk, "_response"):
                    final_response = chunk._response
            if final_response is None:
                raise DevinProcessError("Devin stream ended without a final response.", status_code=502)
            return final_response
        finally:
            stream.close()

    def _spawn_session(self, **kwargs: Any) -> DevinSession:
        """Instantiate ``DevinSession``, forwarding ``cancel_event`` when supported."""
        cancel_event = kwargs.pop("cancel_event", None)
        if cancel_event is not None:
            try:
                sig = inspect.signature(DevinSession)
                accepts_cancel = "cancel_event" in sig.parameters or any(
                    param.kind is inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
                )
            except (TypeError, ValueError):
                accepts_cancel = False
            if accepts_cancel:
                kwargs["cancel_event"] = cancel_event
        return DevinSession(**kwargs)

    def _acquire_session(
        self,
        *,
        model: str,
        system_prompt: str,
        canonical_history: list[tuple[Any, ...]],
        raw_history: list[dict[str, Any]],
        tools_manifest: list[dict[str, Any]],
        mcp_to_hermes: dict[str, str],
        tools_signature: str,
        hermes_session_id: str | None,
        ephemeral: bool,
        timeout: float,
        request: _ActiveRequest,
    ) -> tuple[DevinSession, str, list[tuple[Any, ...]], list[dict[str, Any]]]:
        """Match a persistent session by ``hermes_session_id`` and history prefix, or spawn a fresh one.

        Requests marked ``hermes_auxiliary`` are ephemeral: they never reuse or evict existing
        sessions and are closed immediately upon completion.

        Non-auxiliary requests persist within this client whether or not ``hermes_session_id`` is
        supplied:
        - When ``hermes_session_id`` is a string, matching and divergence eviction stay strictly
          scoped to that exact ``hermes_session_id``.
        - When ``hermes_session_id`` is ``None`` (e.g. callers/routes that rely on one client per
          conversation), matching only considers persistent ``hermes_session_id is None`` sessions
          with an exact ``(model, system_prompt, tools_signature)`` + strict ``synced_history``
          prefix match. Unmatched ``None`` sessions are never evicted on divergence (preserving
          concurrent parked conversations on a shared client) and are instead bounded by
          ``max_sessions`` (evicting ONLY idle non-parked sessions; overflow requests run as
          bounded ephemeral sessions rather than killing parked conversations) and ``idle_timeout``.
        """
        if ephemeral:
            if self.is_closed or request.cancelled.is_set():
                raise DevinCancelledError("Devin request cancelled.", status_code=499)
            new_session = self._spawn_session(
                command=self._command,
                base_args=self._base_args,
                model=model,
                system_prompt=system_prompt,
                tools_manifest=tools_manifest,
                mcp_to_hermes=mcp_to_hermes,
                tools_signature=tools_signature,
                hermes_session_id=None,
                ephemeral=True,
                explicit_env=self._explicit_env,
                startup_timeout=min(timeout, 60.0),
                cancel_event=request.cancelled,
            )
            new_session.in_use = True
            new_session.last_used = time.monotonic()
            with self._lock:
                if self.is_closed or request.cancelled.is_set():
                    aborted = True
                else:
                    aborted = False
                    self._sessions.append(new_session)
            if aborted:
                new_session.close()
                raise DevinCancelledError("Devin request cancelled.", status_code=499)
            request.attach(new_session)
            if request.cancelled.is_set():
                raise DevinCancelledError("Devin request cancelled.", status_code=499)
            return new_session, "fresh", canonical_history, raw_history

        evicted: list[DevinSession] = []
        matched: DevinSession | None = None
        mode = "fresh"
        delta_canon: list[tuple[Any, ...]] = canonical_history
        delta_raw: list[dict[str, Any]] = raw_history
        spawn_ephemeral = False
        aborted_early = False

        with self._lock:
            # Drop any dead sessions first.
            alive_sessions: list[DevinSession] = []
            for s in self._sessions:
                if s.alive():
                    alive_sessions.append(s)
                else:
                    evicted.append(s)
            self._sessions[:] = alive_sessions

            if self.is_closed or request.cancelled.is_set():
                aborted_early = True
            else:
                best_len = -1
                for s in self._sessions:
                    if s.in_use or s.ephemeral:
                        continue
                    if s.hermes_session_id != hermes_session_id:
                        continue
                    if s.model != model or s.system_prompt != system_prompt or s.tools_signature != tools_signature:
                        continue
                    synced_len = len(s.synced_history)
                    if synced_len == 0 or len(canonical_history) <= synced_len:
                        continue
                    if canonical_history[:synced_len] != s.synced_history:
                        continue
                    cand_delta = canonical_history[synced_len:]
                    if s.is_parked:
                        # Parked turn continuation: tail must be tool results matching the exact advertised batch.
                        if not all(item[0] == "tool" for item in cand_delta):
                            continue
                        expected_ids = set(getattr(s, "advertised_call_ids", s.parked_call_ids))
                        supplied_ids = {item[1] for item in cand_delta}
                        if not expected_ids or len(cand_delta) != len(expected_ids) or supplied_ids != expected_ids:
                            continue
                        cand_mode = "parked"
                    else:
                        # Idle session continuation: tail must be new user message(s).
                        if not all(item[0] == "user" for item in cand_delta):
                            continue
                        cand_mode = "continue"
                    if synced_len > best_len or (
                        synced_len == best_len and matched is not None and s.last_used > matched.last_used
                    ):
                        best_len = synced_len
                        matched = s
                        mode = cand_mode
                        delta_canon = cand_delta
                        delta_raw = raw_history[synced_len:]

                if matched is not None:
                    matched.in_use = True
                    matched.last_used = time.monotonic()
                else:
                    if hermes_session_id is not None:
                        # Reclaim stale diverged sessions ONLY for this exact non-None hermes_session_id.
                        remaining: list[DevinSession] = []
                        for s in self._sessions:
                            if not s.in_use and not s.ephemeral and s.hermes_session_id == hermes_session_id:
                                evicted.append(s)
                            else:
                                remaining.append(s)
                    else:
                        # Never blindly evict unmatched id-less sessions on divergence: another concurrent
                        # conversation on the same client may be parked waiting for a tool result.
                        remaining = list(self._sessions)
                    # Enforce max_sessions across all persistent sessions by evicting ONLY idle
                    # non-parked sessions; never evict a parked tool-waiting conversation.
                    while sum(1 for s in remaining if not s.ephemeral) >= self._max_sessions:
                        non_parked = [
                            s for s in remaining if not s.in_use and not s.ephemeral and not s.is_parked
                        ]
                        if not non_parked:
                            break
                        oldest = min(non_parked, key=lambda s: s.last_used)
                        remaining.remove(oldest)
                        evicted.append(oldest)
                    spawn_ephemeral = sum(1 for s in remaining if not s.ephemeral) >= self._max_sessions
                    self._sessions[:] = remaining

        for stale in evicted:
            stale.close()

        if aborted_early:
            raise DevinCancelledError("Devin request cancelled.", status_code=499)

        if matched is not None:
            request.attach(matched)
            if request.cancelled.is_set():
                raise DevinCancelledError("Devin request cancelled.", status_code=499)
            return matched, mode, delta_canon, delta_raw

        if self.is_closed or request.cancelled.is_set():
            raise DevinCancelledError("Devin request cancelled.", status_code=499)

        new_session = self._spawn_session(
            command=self._command,
            base_args=self._base_args,
            model=model,
            system_prompt=system_prompt,
            tools_manifest=tools_manifest,
            mcp_to_hermes=mcp_to_hermes,
            tools_signature=tools_signature,
            hermes_session_id=None if spawn_ephemeral else hermes_session_id,
            ephemeral=spawn_ephemeral,
            explicit_env=self._explicit_env,
            startup_timeout=min(timeout, 60.0),
            cancel_event=request.cancelled,
        )
        new_session.in_use = True
        new_session.last_used = time.monotonic()
        with self._lock:
            if self.is_closed or request.cancelled.is_set():
                aborted = True
            else:
                aborted = False
                if (
                    not new_session.ephemeral
                    and sum(1 for s in self._sessions if not s.ephemeral) >= self._max_sessions
                ):
                    new_session.ephemeral = True
                self._sessions.append(new_session)
                if not new_session.ephemeral:
                    self._ensure_reaper()
        if aborted:
            new_session.close()
            raise DevinCancelledError("Devin request cancelled.", status_code=499)
        request.attach(new_session)
        if request.cancelled.is_set():
            raise DevinCancelledError("Devin request cancelled.", status_code=499)
        return new_session, "fresh", canonical_history, raw_history

    def _chunk(
        self,
        model: str,
        delta: dict[str, Any],
        *,
        finish_reason: str | None = None,
        usage: dict[str, Any] | None = None,
        chunk_id: str | None = None,
    ) -> Object:
        return obj(
            {
                "id": chunk_id or f"chatcmpl-devin-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                "usage": usage,
            }
        )

    def _run_request(self, request: _ActiveRequest, kwargs: dict[str, Any]) -> Iterator[Object]:
        keep_session = False
        try:
            model = str(kwargs.get("model") or "devin-direct").strip() or "devin-direct"
            messages = kwargs.get("messages") or []
            tools = kwargs.get("tools")
            timeout = _effective_timeout(kwargs.get("timeout"), self.timeout)
            hermes_session_id = kwargs.get("hermes_session_id")
            if not isinstance(hermes_session_id, str) or not hermes_session_id.strip():
                hermes_session_id = None
            else:
                hermes_session_id = hermes_session_id.strip()
            request.hermes_session_id = hermes_session_id
            hermes_auxiliary = bool(kwargs.get("hermes_auxiliary", False))
            ephemeral = hermes_auxiliary

            system_prompt, canonical_history, raw_history = extract_system_and_history(messages)
            manifest, _hermes_to_mcp, mcp_to_hermes, tools_signature = build_tool_manifest(tools)
            tool_names = [mcp_to_hermes.get(item["name"], item["name"]) for item in manifest]
            request.set_prepared_metadata(
                tool_names=tool_names,
                system_prompt_chars=len(system_prompt),
            )

            session, mode, delta_canon, delta_raw = self._acquire_session(
                model=model,
                system_prompt=system_prompt,
                canonical_history=canonical_history,
                raw_history=raw_history,
                tools_manifest=manifest,
                mcp_to_hermes=mcp_to_hermes,
                tools_signature=tools_signature,
                hermes_session_id=hermes_session_id,
                ephemeral=ephemeral,
                timeout=timeout,
                request=request,
            )

            deadline = time.monotonic() + timeout
            chunk_id = f"chatcmpl-devin-{uuid.uuid4().hex[:12]}"

            if mode == "parked":
                # Deliver Hermes' tool results to parked HTTP MCP handlers and resume the same turn.
                results_map: dict[str, tuple[list[dict[str, Any]], bool]] = {}
                for msg in delta_raw:
                    call_id = str(msg.get("tool_call_id") or "")
                    if call_id:
                        results_map[call_id] = (
                            _tool_content_to_mcp_blocks(msg.get("content")),
                            bool(msg.get("is_error", False)),
                        )
                session.synced_history.extend(delta_canon)
                session.deliver_tool_results(results_map)
            elif mode == "continue":
                prompt_blocks = build_incremental_prompt_blocks(delta_raw)
                session.synced_history.extend(delta_canon)
                session.start_prompt(prompt_blocks)
            else:
                prompt_blocks = build_fresh_prompt_blocks(system_prompt, raw_history, manifest, mcp_to_hermes)
                session.initial_prompt_bytes = _prompt_blocks_bytes(prompt_blocks)
                session.synced_history = list(canonical_history)
                session.start_prompt(prompt_blocks)

            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            latest_usage: dict[str, Any] = {}

            while True:
                kind, payload = session.next_turn_event(deadline=deadline, cancelled=request.cancelled)

                if kind == "update":
                    deadline = time.monotonic() + timeout
                    update_type = str(payload.get("sessionUpdate") or "")
                    if update_type == "agent_message_chunk":
                        content = payload.get("content")
                        chunk_text = str(content.get("text") or "") if isinstance(content, dict) else ""
                        if chunk_text:
                            text_parts.append(chunk_text)
                            yield self._chunk(model, {"content": chunk_text}, chunk_id=chunk_id)
                    elif update_type == "agent_thought_chunk":
                        content = payload.get("content")
                        chunk_text = str(content.get("text") or "") if isinstance(content, dict) else ""
                        if chunk_text:
                            reasoning_parts.append(chunk_text)
                            yield self._chunk(model, {"reasoning_content": chunk_text}, chunk_id=chunk_id)
                    elif update_type == "usage_update":
                        meta = payload.get("_meta") if isinstance(payload.get("_meta"), dict) else {}
                        latest_usage = {**payload, **meta}
                    elif update_type in ("tool_call", "tool_call_update"):
                        # Keepalive delta so Hermes' streaming stale watchdog sees progress during MCP discovery.
                        yield self._chunk(model, {}, chunk_id=chunk_id)
                    continue

                if kind == "tool_call":
                    batch, trailing_updates = session.drain_concurrent_tool_calls(payload)
                    for upd in trailing_updates:
                        u_type = str(upd.get("sessionUpdate") or "")
                        if u_type == "agent_message_chunk":
                            c = upd.get("content")
                            txt = str(c.get("text") or "") if isinstance(c, dict) else ""
                            if txt:
                                text_parts.append(txt)
                                yield self._chunk(model, {"content": txt}, chunk_id=chunk_id)
                        elif u_type == "agent_thought_chunk":
                            c = upd.get("content")
                            txt = str(c.get("text") or "") if isinstance(c, dict) else ""
                            if txt:
                                reasoning_parts.append(txt)
                                yield self._chunk(model, {"reasoning_content": txt}, chunk_id=chunk_id)
                        elif u_type == "usage_update":
                            meta = upd.get("_meta") if isinstance(upd.get("_meta"), dict) else {}
                            latest_usage = {**upd, **meta}
                    tool_calls = [call.to_openai_tool_call() for call in batch]
                    request.record_called_tools([tc["function"]["name"] for tc in tool_calls])
                    full_text = "".join(text_parts)
                    full_reasoning = "".join(reasoning_parts) or None

                    assistant_msg = {
                        "role": "assistant",
                        "content": full_text or None,
                        "tool_calls": tool_calls,
                        "reasoning_content": full_reasoning,
                        "reasoning": full_reasoning,
                        "reasoning_details": None,
                    }
                    session.synced_history.append(canonicalize_message(assistant_msg))

                    tool_deltas = [
                        {
                            "index": idx,
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["function"]["name"],
                                "arguments": tc["function"]["arguments"],
                            },
                        }
                        for idx, tc in enumerate(tool_calls)
                    ]
                    usage = _normalize_usage(latest_usage)
                    response = obj(
                        {
                            "id": chunk_id,
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": model,
                            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": assistant_msg}],
                            "usage": usage,
                        }
                    )
                    final_chunk = self._chunk(
                        model,
                        {"content": None, "tool_calls": tool_deltas},
                        finish_reason="tool_calls",
                        usage=usage,
                        chunk_id=chunk_id,
                    )
                    final_chunk._response = response
                    keep_session = not (ephemeral or session.ephemeral)
                    request.mark_completed(keep_session=keep_session)
                    request.emit_stats()
                    yield final_chunk
                    return

                if kind == "prompt_done":
                    session.clear_in_flight()
                    if "error" in payload:
                        raise _classify_acp_error("session/prompt", payload.get("error"), command=self._command)
                    result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
                    stop_reason = str(result.get("stopReason") or "end_turn")
                    if stop_reason == "refusal":
                        detail = "".join(text_parts).strip() or "Devin refused this request."
                        raise DevinRefusalError(detail, status_code=400)
                    if stop_reason == "cancelled":
                        raise DevinCancelledError("Devin request was cancelled.", status_code=499)

                    full_text = "".join(text_parts)
                    full_reasoning = "".join(reasoning_parts) or None
                    finish_reason = "length" if stop_reason in ("max_tokens", "max_turn_requests") else "stop"
                    usage_raw = result.get("usage") if isinstance(result.get("usage"), dict) else latest_usage
                    usage = _normalize_usage(usage_raw)

                    assistant_msg = {
                        "role": "assistant",
                        "content": full_text,
                        "tool_calls": None,
                        "reasoning_content": full_reasoning,
                        "reasoning": full_reasoning,
                        "reasoning_details": None,
                    }
                    session.synced_history.append(canonicalize_message(assistant_msg))

                    response = obj(
                        {
                            "id": chunk_id,
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": model,
                            "choices": [{"index": 0, "finish_reason": finish_reason, "message": assistant_msg}],
                            "usage": usage,
                        }
                    )
                    final_chunk = self._chunk(
                        model,
                        {"content": None},
                        finish_reason=finish_reason,
                        usage=usage,
                        chunk_id=chunk_id,
                    )
                    final_chunk._response = response
                    keep_session = not (ephemeral or session.ephemeral)
                    request.mark_completed(keep_session=keep_session)
                    request.emit_stats()
                    yield final_chunk
                    return

                if kind == "eof":
                    if request.cancelled.is_set():
                        raise DevinCancelledError("Devin request cancelled.", status_code=499)
                    raise session._eof_error("session/prompt")
        finally:
            request.finalize(keep_session=keep_session)
