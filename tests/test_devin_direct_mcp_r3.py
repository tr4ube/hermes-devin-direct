"""Regression tests for Astra r3 Medium #1, #2, and #3 in ``hermes_plugin/devin-direct/mcp_server.py``."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MCP_SERVER_PATH = REPO_ROOT / "hermes_plugin" / "devin-direct" / "mcp_server.py"


@pytest.fixture(scope="module")
def mcp_mod():
    mod_name = "devin_direct_mcp_server_r3_under_test"
    spec = importlib.util.spec_from_file_location(mod_name, MCP_SERVER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(mod_name, None)


def _post_raw(url: str, payload: dict[str, Any]) -> tuple[int, bytes, dict[str, Any]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        raw = resp.read()
        parsed = json.loads(raw.decode("utf-8")) if raw.strip() else {}
        return resp.status, raw, parsed


def _make_tool(name: str, *, description: str = "Desc.", parameters: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters
            or {
                "type": "object",
                "properties": {"arg": {"type": "string"}},
                "required": ["arg"],
            },
        },
    }


# --- Medium #1: Contract-preserving JSON Schema compaction --------------------------------


def test_compact_input_schema_preserves_full_json_schema_contract_and_strips_only_prose(mcp_mod):
    raw_schema = {
        "type": "object",
        "title": "Root Title",
        "description": "Root prose description",
        "$comment": "Internal root comment",
        "examples": [{"description": "hello"}],
        "additionalProperties": False,
        "minProperties": 1,
        "maxProperties": 10,
        "$defs": {
            "Node": {
                "title": "Node Title",
                "description": "Recursive node",
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Node identifier",
                        "pattern": "^[a-z][a-z0-9_-]*$",
                        "minLength": 2,
                        "maxLength": 64,
                    },
                    "next": {"$ref": "#/$defs/Node", "description": "Next pointer"},
                },
                "required": ["id"],
                "additionalProperties": {"type": "string", "title": "Extra", "minLength": 1},
            },
            "title": {
                "type": "string",
                "title": "A def literally named title",
                "minLength": 1,
            },
        },
        "definitions": {
            "description": {
                "type": "integer",
                "description": "A legacy definition literally named description",
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 100,
                "multipleOf": 5,
            }
        },
        "properties": {
            # Property names that collide with stripped prose keywords MUST be kept!
            "description": {
                "type": "string",
                "description": "Prose about the description field",
                "title": "Description field",
                "examples": ["sample"],
                "minLength": 1,
            },
            "title": {
                "type": "string",
                "title": "Title prose",
                "$comment": "Comment prose",
                "maxLength": 80,
            },
            "$comment": {"type": "string", "$comment": "strip me", "pattern": "^\\S+$"},
            "examples": {
                "type": "array",
                "examples": [["a"]],
                "uniqueItems": True,
                "items": {"type": "string", "description": "item prose"},
            },
            "forbidden_field": False,
            "any_field": True,
            "node_ref": {"$ref": "#/$defs/Node", "description": "ref prose"},
            "union_val": {
                "description": "union prose",
                "anyOf": [
                    {"type": "string", "minLength": 3, "description": "branch 1"},
                    {"type": "integer", "exclusiveMinimum": 0, "title": "branch 2"},
                    False,
                ],
            },
            "exclusive_choice": {
                "oneOf": [
                    {"const": {"description": "preserve const payload", "title": "keep"}},
                    {"type": "number", "multipleOf": 0.5, "examples": [1.5]},
                ]
            },
            "all_of_check": {
                "allOf": [
                    {"$ref": "#/definitions/description"},
                    {"not": {"const": 50, "description": "never 50"}},
                ]
            },
            "tuple_2020": {
                "type": "array",
                "prefixItems": [
                    {"type": "string", "description": "first"},
                    {"type": "integer", "description": "second"},
                ],
                "items": False,
            },
            "tuple_draft7": {
                "type": "array",
                "items": [
                    {"type": "string", "title": "k"},
                    {"type": "boolean", "description": "v"},
                ],
                "additionalItems": False,
            },
            "default_with_prose_keys": {
                "type": "object",
                "description": "strip this outer description",
                "default": {"description": "keep default value", "title": "keep"},
                "enum": [{"examples": [1, 2], "$comment": "keep enum value"}],
            },
        },
        "patternProperties": {
            "^x-": {"type": "string", "description": "extension header", "pattern": "^[A-Z]+$"},
            "description": {"type": "boolean", "title": "pattern named description"},
        },
        "dependentSchemas": {
            "description": {
                "title": "dep schema",
                "required": ["title"],
            }
        },
        "dependencies": {
            "title": ["description"],
            "node_ref": {"properties": {"extra": {"type": "boolean", "description": "drop"}}, "not": False},
        },
        "propertyNames": {"pattern": "^[a-zA-Z0-9_$-]+$", "description": "key pattern"},
        "contains": {"type": "string", "description": "contains prose"},
        "if": {"properties": {"title": {"const": "special", "description": "cond"}}},
        "then": {"required": ["node_ref"], "description": "then prose"},
        "else": {"not": {"required": ["forbidden_field"]}, "title": "else prose"},
    }
    snapshot = copy.deepcopy(raw_schema)

    compacted = mcp_mod.compact_input_schema(raw_schema)

    # Original schema must not be mutated.
    assert raw_schema == snapshot

    # Root prose stripped.
    for prose_key in ("title", "description", "$comment", "examples"):
        assert prose_key not in compacted

    # Root constraints preserved.
    assert compacted["additionalProperties"] is False
    assert compacted["minProperties"] == 1
    assert compacted["maxProperties"] == 10

    # Property names colliding with prose keywords are preserved, while their nested prose is stripped.
    props = compacted["properties"]
    assert props["description"] == {"type": "string", "minLength": 1}
    assert props["title"] == {"type": "string", "maxLength": 80}
    assert props["$comment"] == {"type": "string", "pattern": "^\\S+$"}
    assert props["examples"] == {"type": "array", "uniqueItems": True, "items": {"type": "string"}}

    # Boolean schemas preserved verbatim.
    assert props["forbidden_field"] is False
    assert props["any_field"] is True
    assert props["tuple_2020"]["items"] is False
    assert props["tuple_draft7"]["additionalItems"] is False
    assert props["union_val"]["anyOf"][2] is False

    # $defs, definitions, $ref, and validation keywords preserved.
    assert compacted["$defs"]["Node"]["properties"]["id"] == {
        "type": "string",
        "pattern": "^[a-z][a-z0-9_-]*$",
        "minLength": 2,
        "maxLength": 64,
    }
    assert compacted["$defs"]["Node"]["properties"]["next"] == {"$ref": "#/$defs/Node"}
    assert compacted["$defs"]["Node"]["additionalProperties"] == {"type": "string", "minLength": 1}
    assert compacted["$defs"]["title"] == {"type": "string", "minLength": 1}
    assert compacted["definitions"]["description"] == {
        "type": "integer",
        "exclusiveMinimum": 0,
        "exclusiveMaximum": 100,
        "multipleOf": 5,
    }
    assert props["node_ref"] == {"$ref": "#/$defs/Node"}

    # Combinators, not, tuple items, and data keywords (const/default/enum) preserved.
    assert props["union_val"] == {
        "anyOf": [
            {"type": "string", "minLength": 3},
            {"type": "integer", "exclusiveMinimum": 0},
            False,
        ]
    }
    assert props["exclusive_choice"] == {
        "oneOf": [
            {"const": {"description": "preserve const payload", "title": "keep"}},
            {"type": "number", "multipleOf": 0.5},
        ]
    }
    assert props["all_of_check"] == {
        "allOf": [
            {"$ref": "#/definitions/description"},
            {"not": {"const": 50}},
        ]
    }
    assert props["tuple_2020"]["prefixItems"] == [{"type": "string"}, {"type": "integer"}]
    assert props["tuple_draft7"]["items"] == [{"type": "string"}, {"type": "boolean"}]
    assert props["default_with_prose_keys"] == {
        "type": "object",
        "default": {"description": "keep default value", "title": "keep"},
        "enum": [{"examples": [1, 2], "$comment": "keep enum value"}],
    }

    # patternProperties, dependentSchemas, dependencies, propertyNames, contains, if/then/else preserved.
    assert compacted["patternProperties"] == {
        "^x-": {"type": "string", "pattern": "^[A-Z]+$"},
        "description": {"type": "boolean"},
    }
    assert compacted["dependentSchemas"] == {"description": {"required": ["title"]}}
    assert compacted["dependencies"] == {
        "title": ["description"],
        "node_ref": {"properties": {"extra": {"type": "boolean"}}, "not": False},
    }
    assert compacted["propertyNames"] == {"pattern": "^[a-zA-Z0-9_$-]+$"}
    assert compacted["contains"] == {"type": "string"}
    assert compacted["if"] == {"properties": {"title": {"const": "special"}}}
    assert compacted["then"] == {"required": ["node_ref"]}
    assert compacted["else"] == {"not": {"required": ["forbidden_field"]}}


def test_compact_input_schema_root_and_non_root_booleans(mcp_mod):
    assert mcp_mod.compact_input_schema(None, is_root=True) == {"type": "object", "properties": {}}
    assert mcp_mod.compact_input_schema(False, is_root=True) == {"type": "object", "properties": {}}
    assert mcp_mod.compact_input_schema(True, is_root=True) == {"type": "object", "properties": {}}
    assert mcp_mod.compact_input_schema(False, is_root=False) is False
    assert mcp_mod.compact_input_schema(True, is_root=False) is True
    assert mcp_mod.compact_input_schema(None, is_root=False) == {}


def test_compact_type_expr_handles_booleans_refs_and_combinators(mcp_mod):
    expr = mcp_mod._compact_type_expr
    assert expr(False) == "never"
    assert expr(True) == "any"
    assert expr({"$ref": "#/$defs/FilterSpec"}) == "FilterSpec"
    assert expr({"$ref": "#/definitions/User"}) == "User"
    assert expr({"anyOf": [{"type": "string"}, {"type": "integer"}]}) == "string|integer"
    assert expr({"oneOf": [{"$ref": "#/$defs/A"}, False, True]}) == "A|never|any"
    assert expr({"allOf": [{"$ref": "#/$defs/Base"}, {"type": "object"}]}) == "Base&object"
    assert expr({"type": "array", "items": False}) == "array<never>"
    assert expr({"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}]}) == "[string, integer]"
    assert (
        expr(
            {
                "type": "object",
                "properties": {
                    "banned": False,
                    "free": True,
                    "ref": {"$ref": "#/$defs/Item"},
                },
                "required": ["ref"],
            }
        )
        == "{banned:never, free:any, ref*:Item}"
    )

    sig = mcp_mod.format_tool_signature(
        {
            "name": "complex_tool",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target": {"anyOf": [{"type": "string"}, {"$ref": "#/$defs/Node"}]},
                    "never_ok": False,
                },
                "required": ["target"],
            },
        }
    )
    assert sig == "- `complex_tool`(target*:string|Node, never_ok:never)"


# --- Medium #2: Compact wire serialization & MCP tools/list pagination --------------------


def test_send_json_uses_compact_wire_encoding_matching_helper(mcp_mod):
    tools = [_make_tool("alpha", description="First tool.")]
    manifest, _h2m, m2h, _sig = mcp_mod.build_tool_manifest(tools)
    srv = mcp_mod.HermesMCPServer(manifest, m2h, on_tool_call=lambda _c: None)
    try:
        status, raw, parsed = _post_raw(
            srv.url, {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        )
        assert status == 200
        assert raw == mcp_mod._encode_json_bytes(parsed)
        assert b": " not in raw
        assert b", " not in raw
        assert "nextCursor" not in parsed["result"]
    finally:
        srv.close()


def test_tools_list_paginates_200_tools_within_7500_byte_wire_limit_without_dropping_any(mcp_mod):
    tools = [
        _make_tool(
            f"tool_{i:03d}",
            description=f"Tool {i} summary.\n" + ("Extra prose " * 20),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1, "description": "Search query " * 10},
                    "limit": {"type": "integer", "exclusiveMinimum": 0},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        )
        for i in range(200)
    ]
    manifest, _h2m, m2h, _sig = mcp_mod.build_tool_manifest(tools)

    # Confirm the full 200-tool manifest exceeds 7,500 bytes even after max description compaction.
    unpaginated = mcp_mod.compact_tool_manifest(manifest)
    assert len(unpaginated) == 200
    assert mcp_mod._tools_list_response_bytes(unpaginated) > mcp_mod.DEFAULT_MCP_TOOLS_LIST_MAX_BYTES

    pages = mcp_mod.paginate_tool_manifest(manifest)
    assert len(pages) > 1
    assert [t["name"] for page in pages for t in page] == [t["name"] for t in manifest]

    srv = mcp_mod.HermesMCPServer(manifest, m2h, on_tool_call=lambda _c: None)
    try:
        # Backward-compatible flat compact_manifest contains all 200 tools.
        assert len(srv.compact_manifest) == 200
        assert srv.compact_pages == pages

        # Walk all pages with both integer IDs and 36-char UUID IDs; every single wire response <= 7500 bytes!
        for req_id_factory in (lambda n: n, lambda n: f"550e8400-e29b-41d4-a716-{n:012d}"):
            collected: list[dict[str, Any]] = []
            cursor: str | None = None
            page_num = 0
            while True:
                params = {"cursor": cursor} if cursor is not None else {}
                status, raw, parsed = _post_raw(
                    srv.url,
                    {"jsonrpc": "2.0", "id": req_id_factory(page_num + 1), "method": "tools/list", "params": params},
                )
                assert status == 200
                assert "error" not in parsed
                assert len(raw) <= mcp_mod.DEFAULT_MCP_TOOLS_LIST_MAX_BYTES, (
                    f"Page {page_num} wire payload was {len(raw)} bytes > {mcp_mod.DEFAULT_MCP_TOOLS_LIST_MAX_BYTES}"
                )
                result = parsed["result"]
                collected.extend(result["tools"])
                page_num += 1
                if "nextCursor" in result:
                    assert result["nextCursor"] == str(page_num)
                    cursor = result["nextCursor"]
                else:
                    break

            assert page_num == len(pages)
            assert [t["name"] for t in collected] == [f"tool_{i:03d}" for i in range(200)]
            # Contract keywords survived compaction & pagination on every tool.
            assert collected[0]["inputSchema"]["additionalProperties"] is False
            assert collected[-1]["inputSchema"]["properties"]["query"] == {"type": "string", "minLength": 1}
            assert collected[-1]["inputSchema"]["properties"]["limit"] == {"type": "integer", "exclusiveMinimum": 0}
    finally:
        srv.close()


def test_tools_list_invalid_cursors_and_empty_manifest_and_oversized_single_tool(mcp_mod):
    # (a) Empty manifest: page 0 is [], no nextCursor, invalid cursors -> -32602.
    empty_pages = mcp_mod.paginate_tool_manifest([])
    assert empty_pages == []
    srv_empty = mcp_mod.HermesMCPServer([], {}, on_tool_call=lambda _c: None)
    try:
        st, _raw, res = _post_raw(srv_empty.url, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert st == 200
        assert res["result"] == {"tools": []}
        assert "nextCursor" not in res["result"]

        for bad_cursor in ("1", "-1", "abc", "", "01", 1, True):
            st_err, _raw, err_res = _post_raw(
                srv_empty.url,
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"cursor": bad_cursor}},
            )
            assert st_err == 200
            assert err_res["error"]["code"] == -32602

        st_bad_params, _raw, bad_params_res = _post_raw(
            srv_empty.url,
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": ["not-a-dict"]},
        )
        assert st_bad_params == 200
        assert bad_params_res["error"]["code"] == -32602
    finally:
        srv_empty.close()

    # (b) Oversized single tool: placed alone on its own page so pagination makes forward progress.
    huge_props = {f"field_{i:03d}": {"type": "string", "pattern": "^[a-z0-9]+$"} for i in range(250)}
    tools = [
        _make_tool("before_small"),
        _make_tool("huge_tool", parameters={"type": "object", "properties": huge_props}),
        _make_tool("after_small"),
    ]
    manifest, _h2m, m2h, _sig = mcp_mod.build_tool_manifest(tools)
    pages = mcp_mod.paginate_tool_manifest(manifest, max_total_bytes=7500)
    assert [[t["name"] for t in p] for p in pages] == [["before_small"], ["huge_tool"], ["after_small"]]

    srv = mcp_mod.HermesMCPServer(manifest, m2h, on_tool_call=lambda _c: None, max_tools_list_bytes=7500)
    try:
        names = []
        cursor = None
        for expected_idx in range(3):
            params = {"cursor": cursor} if cursor is not None else {}
            st, raw, res = _post_raw(srv.url, {"jsonrpc": "2.0", "id": expected_idx + 1, "method": "tools/list", "params": params})
            assert st == 200
            names.extend(t["name"] for t in res["result"]["tools"])
            if expected_idx != 1:  # non-oversized pages strictly fit
                assert len(raw) <= 7500
            cursor = res["result"].get("nextCursor")
        assert cursor is None
        assert names == ["before_small", "huge_tool", "after_small"]

        # Out-of-range cursor equal to len(pages) returns -32602.
        st_oor, _raw, oor = _post_raw(srv.url, {"jsonrpc": "2.0", "id": 99, "method": "tools/list", "params": {"cursor": "3"}})
        assert st_oor == 200
        assert oor["error"]["code"] == -32602
    finally:
        srv.close()


# --- Medium #3: Manifest signature includes original Hermes name mapping ------------------


def test_build_tool_manifest_signature_distinguishes_aliased_name_from_literal_alias(mcp_mod):
    long_name = "very_long_hermes_tool_name_that_exceeds_fifty_characters_for_sig_test_70"
    assert len(long_name) >= 70

    manifest_long, h2m_long, m2h_long, sig_long = mcp_mod.build_tool_manifest([_make_tool(long_name)])
    alias = h2m_long[long_name]
    assert len(alias) <= 50
    assert m2h_long == {alias: long_name}

    # Build a second toolset whose literal Hermes name IS the generated alias, with identical desc & params.
    manifest_literal, h2m_literal, m2h_literal, sig_literal = mcp_mod.build_tool_manifest([_make_tool(alias)])

    # The MCP-facing manifest payloads are identical, yet mcp_to_hermes differs!
    assert manifest_long == manifest_literal
    assert h2m_literal == {alias: alias}
    assert m2h_literal == {alias: alias}
    assert sig_long != sig_literal

    # Deterministic when called again with the exact same toolset.
    _, _, _, sig_long_again = mcp_mod.build_tool_manifest([_make_tool(long_name)])
    _, _, _, sig_literal_again = mcp_mod.build_tool_manifest([_make_tool(alias)])
    assert sig_long == sig_long_again
    assert sig_literal == sig_literal_again
