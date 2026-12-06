"""Session-scoped loopback HTTP MCP server for Hermes-owned tools (parked-turn bridge)."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import http.server
import json
import re
import secrets
import socketserver
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

MCP_SERVER_NAME = "hermes"
MCP_TOOL_PREFIX = f"mcp__{MCP_SERVER_NAME}__"
DEFERRED_BRIDGE_TOOL_NAMES: frozenset[str] = frozenset({"tool_search", "tool_describe", "tool_call"})
_VALID_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_ALIAS_CHARS = re.compile(r"[^A-Za-z0-9_-]")
_NULLABLE_UNION_KEYS = ("anyOf", "oneOf")
_NULLABLE_UNION_META_KEYS: frozenset[str] = frozenset({"title", "description", "default", "examples"})
_PURE_NULL_BRANCH_KEYS: frozenset[str] = frozenset({"type", "title", "description", "$comment"})
_PROSE_SCHEMA_KEYS: frozenset[str] = frozenset({"description", "title", "$comment", "examples"})
_SCHEMA_MAP_KEYS: frozenset[str] = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
)
_SCHEMA_LIST_KEYS: frozenset[str] = frozenset({"prefixItems", "anyOf", "oneOf", "allOf"})
_SUBSCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "additionalProperties",
        "additionalItems",
        "unevaluatedProperties",
        "unevaluatedItems",
        "contains",
        "propertyNames",
        "not",
        "if",
        "then",
        "else",
        "contentSchema",
    }
)
DEFAULT_MCP_TOOLS_LIST_MAX_BYTES = 7500
_TOOLS_LIST_ID_PLACEHOLDER = "0" * 36  # UUID-sized headroom for JSON-RPC request id
_TOOLS_LIST_BUDGET_ERROR_MESSAGE = "tools/list response exceeds maximum wire byte budget"
_MAX_PAGES_CACHE_ENTRIES = 64


class ToolManifestBudgetError(ValueError):
    """Raised when a ``tools/list`` response cannot fit within ``max_total_bytes``."""


def _encode_json_bytes(payload: Any) -> bytes:
    """Serialize JSON compactly so byte-budget checks match the exact HTTP wire payload."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


_DEFAULT_TOOLS_LIST_ID_BYTES = len(_encode_json_bytes(_TOOLS_LIST_ID_PLACEHOLDER))
_BUDGET_EXCEEDED_SHORT_MESSAGE = "Budget exceeded"
MIN_MCP_TOOLS_LIST_MAX_BYTES = len(
    _encode_json_bytes(
        {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32602, "message": _BUDGET_EXCEEDED_SHORT_MESSAGE},
        }
    )
)
_LOGICAL_CONSTRAINT_KEYS: frozenset[str] = frozenset(
    {
        "not",
        "if",
        "then",
        "else",
        "anyOf",
        "oneOf",
        "allOf",
        "dependentSchemas",
        "dependencies",
        "contains",
        "propertyNames",
        "unevaluatedProperties",
        "unevaluatedItems",
        "$defs",
        "definitions",
    }
)


def _validate_max_tools_list_bytes(max_bytes: int) -> int:
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < MIN_MCP_TOOLS_LIST_MAX_BYTES:
        raise ValueError(
            f"max_total_bytes must be an int >= {MIN_MCP_TOOLS_LIST_MAX_BYTES} (got {max_bytes!r})"
        )
    return max_bytes


def _is_pure_null_branch(branch: Any) -> bool:
    return (
        isinstance(branch, dict)
        and branch.get("type") == "null"
        and set(branch.keys()) <= _PURE_NULL_BRANCH_KEYS
    )


def _strip_safe_nullable_unions(
    node: Any,
    *,
    is_root: bool = True,
    in_logical_constraint: bool = False,
) -> Any:
    """Collapse pure nested ``anyOf``/``oneOf`` nullable unions only in positive data positions.

    Only collapses non-root union nodes outside logical/negated/definition constraints
    (``not``, ``if``/``then``/``else``, ``anyOf``/``oneOf``/``allOf``, ``dependentSchemas``,
    ``dependencies``, ``contains``, ``propertyNames``, ``$defs``/``definitions``, etc.) that
    contain at least one pure ``{"type": "null"}`` branch, exactly one non-null dict branch, and
    no sibling validation keywords beyond prose/default metadata.
    """
    if not isinstance(node, dict):
        return copy.deepcopy(node)

    out: dict[str, Any] = {}
    for key, value in node.items():
        child_logical = in_logical_constraint or (key in _LOGICAL_CONSTRAINT_KEYS)
        if key in _SCHEMA_MAP_KEYS:
            if isinstance(value, dict):
                out[key] = {
                    str(sub_key): _strip_safe_nullable_unions(
                        sub_val,
                        is_root=False,
                        in_logical_constraint=child_logical,
                    )
                    for sub_key, sub_val in value.items()
                }
            else:
                out[key] = copy.deepcopy(value)
        elif key == "dependencies":
            if isinstance(value, dict):
                out[key] = {
                    str(sub_key): (
                        _strip_safe_nullable_unions(
                            sub_val,
                            is_root=False,
                            in_logical_constraint=True,
                        )
                        if isinstance(sub_val, dict)
                        else copy.deepcopy(sub_val)
                    )
                    for sub_key, sub_val in value.items()
                }
            else:
                out[key] = copy.deepcopy(value)
        elif key == "items":
            if isinstance(value, dict):
                out[key] = _strip_safe_nullable_unions(
                    value,
                    is_root=False,
                    in_logical_constraint=child_logical,
                )
            elif isinstance(value, list):
                out[key] = [
                    _strip_safe_nullable_unions(
                        item,
                        is_root=False,
                        in_logical_constraint=child_logical,
                    )
                    for item in value
                ]
            else:
                out[key] = copy.deepcopy(value)
        elif key in _SCHEMA_LIST_KEYS:
            if isinstance(value, list):
                out[key] = [
                    _strip_safe_nullable_unions(
                        item,
                        is_root=False,
                        in_logical_constraint=child_logical,
                    )
                    for item in value
                ]
            else:
                out[key] = copy.deepcopy(value)
        elif key in _SUBSCHEMA_KEYS:
            if isinstance(value, dict):
                out[key] = _strip_safe_nullable_unions(
                    value,
                    is_root=False,
                    in_logical_constraint=child_logical,
                )
            else:
                out[key] = copy.deepcopy(value)
        else:
            out[key] = copy.deepcopy(value)

    if not is_root and not in_logical_constraint:
        for union_key in _NULLABLE_UNION_KEYS:
            variants = out.get(union_key)
            if not isinstance(variants, list):
                continue
            if not (set(out.keys()) <= (_NULLABLE_UNION_META_KEYS | {union_key})):
                continue
            non_null = [item for item in variants if not _is_pure_null_branch(item)]
            if len(non_null) == 1 and len(non_null) != len(variants) and isinstance(non_null[0], dict):
                replacement = dict(non_null[0])
                for meta_key in _NULLABLE_UNION_META_KEYS:
                    if meta_key in out and meta_key not in replacement and not (
                        meta_key == "default" and "$ref" in replacement
                    ):
                        replacement[meta_key] = out[meta_key]
                return replacement
    return out


def _schema_contains_ref(node: Any) -> bool:
    """Return True if a JSON Schema tree contains any ``$ref`` or ``$dynamicRef`` keyword."""
    if not isinstance(node, dict):
        return False
    if "$ref" in node or "$dynamicRef" in node:
        return True
    for key, value in node.items():
        if key in _SCHEMA_MAP_KEYS:
            if isinstance(value, dict) and any(_schema_contains_ref(v) for v in value.values()):
                return True
        elif key == "dependencies":
            if isinstance(value, dict) and any(
                isinstance(v, dict) and _schema_contains_ref(v) for v in value.values()
            ):
                return True
        elif key == "items":
            if isinstance(value, dict) and _schema_contains_ref(value):
                return True
            if isinstance(value, list) and any(_schema_contains_ref(it) for it in value):
                return True
        elif key in _SCHEMA_LIST_KEYS:
            if isinstance(value, list) and any(_schema_contains_ref(it) for it in value):
                return True
        elif key in _SUBSCHEMA_KEYS and isinstance(value, dict) and _schema_contains_ref(value):
            return True
    return False


def normalize_input_schema(schema: Any) -> dict[str, Any]:
    """Produce an object-root JSON Schema for Devin's MCP client while preserving constraints."""
    if schema is False:
        return {"type": "object", "properties": {}, "not": {}}
    if schema is True:
        return {"type": "object", "properties": {}, "additionalProperties": True}
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    if _schema_contains_ref(schema):
        normalized = copy.deepcopy(schema)
    else:
        normalized = _strip_safe_nullable_unions(schema, is_root=True)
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
        json.dumps(
            {"manifest": manifest, "mcp_to_hermes": mcp_to_hermes},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return manifest, hermes_to_mcp, mcp_to_hermes, signature


def compact_input_schema(schema: Any, *, is_root: bool = True) -> dict[str, Any] | bool:
    """Strip verbose prose annotations from a JSON Schema while preserving its validation contract.

    Removes only prose/annotation keys (``description``, ``title``, ``$comment``, ``examples``)
    from schema objects while preserving every property/definition name, ``$ref``, ``$defs``/
    ``definitions``, boolean subschemas, combinators, and validation constraints.
    """
    if not isinstance(schema, dict):
        if not is_root and isinstance(schema, bool):
            return schema
        if is_root:
            if schema is False:
                return {"type": "object", "properties": {}, "not": {}}
            if schema is True:
                return {"type": "object", "properties": {}, "additionalProperties": True}
            return {"type": "object", "properties": {}}
        return {}

    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _PROSE_SCHEMA_KEYS:
            continue
        if key in _SCHEMA_MAP_KEYS:
            if isinstance(value, dict):
                out[key] = {
                    str(sub_key): compact_input_schema(sub_val, is_root=False)
                    for sub_key, sub_val in value.items()
                }
            else:
                out[key] = value
        elif key == "dependencies":
            if isinstance(value, dict):
                out[key] = {
                    str(sub_key): (
                        compact_input_schema(sub_val, is_root=False)
                        if isinstance(sub_val, (dict, bool))
                        else sub_val
                    )
                    for sub_key, sub_val in value.items()
                }
            else:
                out[key] = value
        elif key == "items":
            if isinstance(value, dict):
                out[key] = compact_input_schema(value, is_root=False)
            elif isinstance(value, bool):
                out[key] = value
            elif isinstance(value, list):
                out[key] = [compact_input_schema(item, is_root=False) for item in value]
            else:
                out[key] = value
        elif key in _SCHEMA_LIST_KEYS:
            if isinstance(value, list):
                out[key] = [compact_input_schema(item, is_root=False) for item in value]
            else:
                out[key] = value
        elif key in _SUBSCHEMA_KEYS:
            if isinstance(value, dict):
                out[key] = compact_input_schema(value, is_root=False)
            elif isinstance(value, bool):
                out[key] = value
            else:
                out[key] = value
        else:
            out[key] = value

    if is_root:
        out.setdefault("type", "object")
        if out.get("type") == "object" and not isinstance(out.get("properties"), dict):
            out["properties"] = {}
    return out


def _compact_type_expr(schema: Any, *, depth: int = 0) -> str:
    """Render a compact TypeScript-like type expression for inline parameter signatures."""
    if isinstance(schema, bool):
        return "any" if schema else "never"
    if not isinstance(schema, dict):
        return "any"
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref:
        return ref.rsplit("/", 1)[-1] or ref
    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        rendered = [json.dumps(v, ensure_ascii=False) for v in enum_vals[:10]]
        if len(enum_vals) > 10:
            rendered.append("...")
        return "|".join(rendered)
    if "const" in schema:
        return json.dumps(schema["const"], ensure_ascii=False)
    for comb_key, joiner in (("anyOf", "|"), ("oneOf", "|"), ("allOf", "&")):
        branches = schema.get(comb_key)
        if isinstance(branches, list) and branches and "type" not in schema:
            if depth >= 2:
                return "any"
            rendered_branches = [_compact_type_expr(b, depth=depth + 1) for b in branches[:6]]
            if len(branches) > 6:
                rendered_branches.append("...")
            return joiner.join(rendered_branches)
    raw_type = schema.get("type", "any")
    if isinstance(raw_type, list):
        raw_type = "|".join(str(t) for t in raw_type)
    t_str = str(raw_type or "any")
    if t_str == "array":
        items = schema.get("items")
        if isinstance(items, (dict, bool)) and depth < 2:
            return f"array<{_compact_type_expr(items, depth=depth + 1)}>"
        tuple_items = items if isinstance(items, list) else schema.get("prefixItems")
        if isinstance(tuple_items, list) and tuple_items and depth < 2:
            inner = ", ".join(_compact_type_expr(it, depth=depth + 1) for it in tuple_items[:6])
            if len(tuple_items) > 6:
                inner += ", ..."
            return f"[{inner}]"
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


def _tools_list_response_bytes(
    tools: list[dict[str, Any]],
    *,
    next_cursor: str | None = None,
    request_id: Any = _TOOLS_LIST_ID_PLACEHOLDER,
) -> int:
    """Return exact compact JSON-RPC ``tools/list`` response byte length (with request-id headroom)."""
    result: dict[str, Any] = {"tools": tools}
    if next_cursor is not None:
        result["nextCursor"] = next_cursor
    return len(_encode_json_bytes({"jsonrpc": "2.0", "id": request_id, "result": result}))


def _build_compact_entries(
    manifest: list[dict[str, Any]],
    *,
    max_desc: int,
    include_catalog: bool,
) -> list[dict[str, Any]]:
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


def _parse_tools_list_cursor(cursor: Any, total_items: int) -> int | None:
    """Parse an absolute 0-based manifest offset cursor for ``tools/list``."""
    if total_items <= 0:
        return None
    if not isinstance(cursor, str) or not cursor:
        return None
    max_len = len(str(total_items - 1))
    if len(cursor) > max_len:
        return None
    if len(cursor) > 1 and cursor[0] == "0":
        return None
    if not (cursor.isascii() and cursor.isdigit()):
        return None
    offset = int(cursor)
    if offset < 0 or offset >= total_items:
        return None
    return offset


def _build_bounded_error_payload(
    req_id: Any,
    *,
    code: int,
    message: str,
    max_bytes: int,
) -> dict[str, Any]:
    _validate_max_tools_list_bytes(max_bytes)
    payload: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message},
    }
    if len(_encode_json_bytes(payload)) <= max_bytes:
        return payload
    fallback: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": None,
        "error": {"code": code, "message": message},
    }
    if len(_encode_json_bytes(fallback)) <= max_bytes:
        return fallback
    return {
        "jsonrpc": "2.0",
        "id": None,
        "error": {"code": code, "message": _BUDGET_EXCEEDED_SHORT_MESSAGE},
    }


_NEXT_CURSOR_FIXED_OVERHEAD = len(_encode_json_bytes({"tools": [], "nextCursor": ""})) - len(
    _encode_json_bytes({"tools": []})
)


def _compute_max_single_tool_overhead(item_sizes: list[int]) -> tuple[int, int]:
    """Return ``(max_overhead_bytes, tool_index)`` above the empty ``tools/list`` envelope."""
    total = len(item_sizes)
    max_overhead = -1
    max_idx = 0
    for idx, size in enumerate(item_sizes):
        overhead = size + (_NEXT_CURSOR_FIXED_OVERHEAD + len(str(idx + 1)) if idx + 1 < total else 0)
        if overhead > max_overhead:
            max_overhead = overhead
            max_idx = idx
    return max_overhead, max_idx


def _pack_tools_list_page(
    manifest: list[dict[str, Any]],
    *,
    start_offset: int = 0,
    max_total_bytes: int = DEFAULT_MCP_TOOLS_LIST_MAX_BYTES,
    request_id: Any = _TOOLS_LIST_ID_PLACEHOLDER,
    min_entries: list[dict[str, Any]] | None = None,
    min_item_sizes: list[int] | None = None,
    min_suffix_sizes: list[int] | None = None,
    max_single_tool_overhead: tuple[int, int] | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Pack one ``tools/list`` page starting at absolute ``start_offset`` for ``request_id``.

    Returns ``(page_tools, next_cursor)`` where ``next_cursor`` is the next absolute manifest
    offset (string) if more tools remain, or ``None`` if this page reaches the end of the catalog.
    """
    _validate_max_tools_list_bytes(max_total_bytes)
    empty_no_cursor = _tools_list_response_bytes([], request_id=request_id)
    if empty_no_cursor > max_total_bytes:
        raise ToolManifestBudgetError(
            f"tools/list response envelope ({empty_no_cursor} bytes) exceeds max_total_bytes ({max_total_bytes})"
        )
    if not manifest:
        return [], None

    if start_offset == 0:
        for max_desc, include_cat in ((120, True), (60, True), (32, False)):
            candidate = _build_compact_entries(manifest, max_desc=max_desc, include_catalog=include_cat)
            if _tools_list_response_bytes(candidate, request_id=request_id) <= max_total_bytes:
                return candidate, None

    entries = (
        min_entries
        if min_entries is not None
        else _build_compact_entries(manifest, max_desc=0, include_catalog=False)
    )
    total = len(entries)
    if start_offset < 0 or start_offset >= total:
        raise ValueError(f"start_offset {start_offset} out of range for manifest of size {total}")

    item_sizes = (
        min_item_sizes
        if min_item_sizes is not None
        else [len(_encode_json_bytes(entry)) for entry in entries]
    )
    if min_suffix_sizes is not None:
        suffix_sizes = min_suffix_sizes
    else:
        suffix_sizes = [0] * (total + 1)
        for i in range(total - 1, -1, -1):
            suffix_sizes[i] = suffix_sizes[i + 1] + item_sizes[i]

    # O(1) upfront check: reject unrepresentable catalogs before serving any partial page.
    max_overhead, max_idx = (
        max_single_tool_overhead
        if max_single_tool_overhead is not None
        else _compute_max_single_tool_overhead(item_sizes)
    )
    if empty_no_cursor + max_overhead > max_total_bytes:
        raise ToolManifestBudgetError(
            f"Tool {entries[max_idx]['name']!r} requires {empty_no_cursor + max_overhead} bytes "
            f"(exceeds max_total_bytes={max_total_bytes})"
        )

    remaining_count = total - start_offset
    remaining_bytes = empty_no_cursor + suffix_sizes[start_offset] + (remaining_count - 1)
    if remaining_bytes <= max_total_bytes:
        return entries[start_offset:], None

    cursor_base_cache: dict[int, int] = {}

    def _base_for_cursor_digits(digits: int) -> int:
        cached = cursor_base_cache.get(digits)
        if cached is not None:
            return cached
        val = empty_no_cursor + _NEXT_CURSOR_FIXED_OVERHEAD + digits
        cursor_base_cache[digits] = val
        return val

    # Pack as many consecutive entries starting at start_offset as fit together with the exact
    # nextCursor string (which is the next absolute offset ``end_idx``).
    end_idx = start_offset
    items_payload_bytes = 0
    while end_idx < total:
        cand_end = end_idx + 1
        cand_items_bytes = items_payload_bytes + item_sizes[end_idx] + (1 if end_idx > start_offset else 0)
        if cand_end == total:
            cand_total_bytes = empty_no_cursor + cand_items_bytes
        else:
            cand_total_bytes = _base_for_cursor_digits(len(str(cand_end))) + cand_items_bytes
        if cand_total_bytes <= max_total_bytes:
            end_idx = cand_end
            items_payload_bytes = cand_items_bytes
        else:
            break

    if end_idx == start_offset:
        first_cursor_len = len(str(start_offset + 1)) if (start_offset + 1) < total else 0
        first_base = _base_for_cursor_digits(first_cursor_len) if first_cursor_len else empty_no_cursor
        first_size = first_base + item_sizes[start_offset]
        raise ToolManifestBudgetError(
            f"Tool {entries[start_offset]['name']!r} requires {first_size} bytes "
            f"(exceeds max_total_bytes={max_total_bytes})"
        )

    next_cursor = str(end_idx) if end_idx < total else None
    return entries[start_offset:end_idx], next_cursor


def paginate_tool_manifest(
    manifest: list[dict[str, Any]],
    *,
    max_total_bytes: int = DEFAULT_MCP_TOOLS_LIST_MAX_BYTES,
    request_id: Any = _TOOLS_LIST_ID_PLACEHOLDER,
) -> list[list[dict[str, Any]]]:
    """Compact and paginate a ``tools/list`` manifest so every page stays within ``max_total_bytes``.

    Progressively trims prose descriptions while preserving every tool's contract-preserving
    ``inputSchema``. When the full manifest still exceeds ``max_total_bytes``, splits it into
    sequential pages using absolute manifest offsets as ``nextCursor`` so every page's serialized
    JSON-RPC ``tools/list`` response strictly fits within ``max_total_bytes`` without dropping any
    tools. Raises :class:`ToolManifestBudgetError` if even the empty response envelope or any
    single tool alone exceeds ``max_total_bytes``.
    """
    _validate_max_tools_list_bytes(max_total_bytes)
    empty_no_cursor = _tools_list_response_bytes([], request_id=request_id)
    if empty_no_cursor > max_total_bytes:
        raise ToolManifestBudgetError(
            f"tools/list response envelope ({empty_no_cursor} bytes) exceeds max_total_bytes ({max_total_bytes})"
        )
    if not manifest:
        return []

    first_page, next_cursor = _pack_tools_list_page(
        manifest,
        start_offset=0,
        max_total_bytes=max_total_bytes,
        request_id=request_id,
    )
    if next_cursor is None:
        return [first_page]

    min_entries = _build_compact_entries(manifest, max_desc=0, include_catalog=False)
    min_item_sizes = [len(_encode_json_bytes(entry)) for entry in min_entries]
    total = len(min_entries)
    min_suffix_sizes = [0] * (total + 1)
    for i in range(total - 1, -1, -1):
        min_suffix_sizes[i] = min_suffix_sizes[i + 1] + min_item_sizes[i]
    max_single_overhead = _compute_max_single_tool_overhead(min_item_sizes)

    pages: list[list[dict[str, Any]]] = [first_page]
    offset = int(next_cursor)
    while offset < total:
        page, next_cursor = _pack_tools_list_page(
            manifest,
            start_offset=offset,
            max_total_bytes=max_total_bytes,
            request_id=request_id,
            min_entries=min_entries,
            min_item_sizes=min_item_sizes,
            min_suffix_sizes=min_suffix_sizes,
            max_single_tool_overhead=max_single_overhead,
        )
        pages.append(page)
        if next_cursor is None:
            break
        offset = int(next_cursor)
    return pages


def compact_tool_manifest(
    manifest: list[dict[str, Any]],
    *,
    max_total_bytes: int = DEFAULT_MCP_TOOLS_LIST_MAX_BYTES,
    request_id: Any = _TOOLS_LIST_ID_PLACEHOLDER,
) -> list[dict[str, Any]]:
    """Produce a compact ``tools/list`` manifest that stays below Devin's tool-output truncation cap.

    Preserves every tool name and full contract-preserving ``inputSchema``, progressively trimming
    prose descriptions only when needed so late-alphabet tools (``read_file``, ``terminal``,
    ``tool_describe``) are never cut off.
    """
    _validate_max_tools_list_bytes(max_total_bytes)
    if not manifest:
        return []

    for max_desc, include_cat in ((120, True), (60, True), (32, False), (0, False)):
        candidate = _build_compact_entries(manifest, max_desc=max_desc, include_catalog=include_cat)
        if _tools_list_response_bytes(candidate, request_id=request_id) <= max_total_bytes or max_desc == 0:
            return candidate
    return _build_compact_entries(manifest, max_desc=0, include_catalog=False)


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
        *,
        max_tools_list_bytes: int = DEFAULT_MCP_TOOLS_LIST_MAX_BYTES,
    ) -> None:
        _validate_max_tools_list_bytes(max_tools_list_bytes)
        self.manifest = list(manifest)
        self._max_tools_list_bytes = max_tools_list_bytes
        self._min_compact_entries: list[dict[str, Any]] | None = None
        self._min_compact_item_sizes: list[int] | None = None
        self._min_compact_suffix_sizes: list[int] | None = None
        self._max_single_tool_overhead: tuple[int, int] | None = None
        self._compact_pages_cache: list[list[dict[str, Any]]] | None = None
        self._compact_manifest_cache: list[dict[str, Any]] | None = None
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

    def _ensure_min_compact_index(
        self,
    ) -> tuple[list[dict[str, Any]], list[int], list[int], tuple[int, int]]:
        with self._lock:
            if (
                self._min_compact_entries is None
                or self._min_compact_item_sizes is None
                or self._min_compact_suffix_sizes is None
                or self._max_single_tool_overhead is None
            ):
                entries = _build_compact_entries(
                    self.manifest, max_desc=0, include_catalog=False
                )
                item_sizes = [len(_encode_json_bytes(entry)) for entry in entries]
                total = len(entries)
                suffix_sizes = [0] * (total + 1)
                for i in range(total - 1, -1, -1):
                    suffix_sizes[i] = suffix_sizes[i + 1] + item_sizes[i]
                max_overhead = _compute_max_single_tool_overhead(item_sizes)
                self._min_compact_entries = entries
                self._min_compact_item_sizes = item_sizes
                self._min_compact_suffix_sizes = suffix_sizes
                self._max_single_tool_overhead = max_overhead
            return (
                self._min_compact_entries,
                self._min_compact_item_sizes,
                self._min_compact_suffix_sizes,
                self._max_single_tool_overhead,
            )

    def _ensure_compact_views(self) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
        with self._lock:
            if self._compact_pages_cache is None or self._compact_manifest_cache is None:
                try:
                    pages = paginate_tool_manifest(
                        self.manifest, max_total_bytes=self._max_tools_list_bytes
                    )
                    flat = [tool for page in pages for tool in page]
                except ToolManifestBudgetError:
                    pages = []
                    flat = compact_tool_manifest(
                        self.manifest, max_total_bytes=self._max_tools_list_bytes
                    )
                self._compact_pages_cache = pages
                self._compact_manifest_cache = flat
            return self._compact_pages_cache, self._compact_manifest_cache

    @property
    def compact_pages(self) -> list[list[dict[str, Any]]]:
        pages, _ = self._ensure_compact_views()
        return pages

    @property
    def compact_manifest(self) -> list[dict[str, Any]]:
        _, flat = self._ensure_compact_views()
        return flat

    def _get_tools_list_page(
        self,
        req_id: Any,
        *,
        start_offset: int,
    ) -> tuple[list[dict[str, Any]], str | None]:
        min_entries, min_item_sizes, min_suffix_sizes, max_overhead = self._ensure_min_compact_index()
        return _pack_tools_list_page(
            self.manifest,
            start_offset=start_offset,
            max_total_bytes=self._max_tools_list_bytes,
            request_id=req_id,
            min_entries=min_entries,
            min_item_sizes=min_item_sizes,
            min_suffix_sizes=min_suffix_sizes,
            max_single_tool_overhead=max_overhead,
        )

    def _start_server(self) -> _ThreadingHTTPServer:
        owner = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
                raw = _encode_json_bytes(payload)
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
                    params = msg.get("params")
                    if params is None:
                        params = {}
                    elif not isinstance(params, dict):
                        self._send_json(
                            _build_bounded_error_payload(
                                req_id,
                                code=-32602,
                                message="Invalid params: expected object",
                                max_bytes=owner._max_tools_list_bytes,
                            )
                        )
                        return
                    cursor = params.get("cursor")
                    if cursor is None:
                        start_offset = 0
                    else:
                        start_offset = _parse_tools_list_cursor(cursor, len(owner.manifest))
                        if start_offset is None:
                            self._send_json(
                                _build_bounded_error_payload(
                                    req_id,
                                    code=-32602,
                                    message="Invalid cursor",
                                    max_bytes=owner._max_tools_list_bytes,
                                )
                            )
                            return
                    try:
                        page_tools, next_cursor = owner._get_tools_list_page(
                            req_id,
                            start_offset=start_offset,
                        )
                    except ToolManifestBudgetError:
                        self._send_json(
                            _build_bounded_error_payload(
                                req_id,
                                code=-32000,
                                message=_TOOLS_LIST_BUDGET_ERROR_MESSAGE,
                                max_bytes=owner._max_tools_list_bytes,
                            )
                        )
                        return
                    list_result: dict[str, Any] = {"tools": page_tools}
                    if next_cursor is not None:
                        list_result["nextCursor"] = next_cursor
                    response_payload = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": list_result,
                    }
                    if len(_encode_json_bytes(response_payload)) > owner._max_tools_list_bytes:
                        self._send_json(
                            _build_bounded_error_payload(
                                req_id,
                                code=-32000,
                                message=_TOOLS_LIST_BUDGET_ERROR_MESSAGE,
                                max_bytes=owner._max_tools_list_bytes,
                            )
                        )
                        return
                    self._send_json(response_payload)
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
                    with owner._lock:
                        if owner._closed.is_set():
                            registered = False
                        else:
                            owner._in_flight.add(call)
                            registered = True
                    if not registered:
                        call.abort("Hermes MCP server is closed.")
                    else:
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
        with self._lock:
            if self._closed.is_set():
                return
            self._closed.set()
            calls = tuple(self._in_flight)
        for call in calls:
            call.abort("Hermes MCP server closed.")
        with contextlib.suppress(Exception):
            self._server.shutdown()
        with contextlib.suppress(Exception):
            self._server.server_close()
        self._thread.join(timeout=2.0)
