"""Regression tests for Astra r3/r4 findings in ``hermes_plugin/devin-direct/mcp_server.py``."""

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


def _make_tool(name: str, *, description: str = "Desc.", parameters: Any = None) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": (
                parameters
                if parameters is not None
                else {
                    "type": "object",
                    "properties": {"arg": {"type": "string"}},
                    "required": ["arg"],
                }
            ),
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
    assert mcp_mod.compact_input_schema(False, is_root=True) == {"type": "object", "properties": {}, "not": {}}
    assert mcp_mod.compact_input_schema(True, is_root=True) == {
        "type": "object",
        "properties": {},
        "additionalProperties": True,
    }
    assert mcp_mod.compact_input_schema(False, is_root=False) is False
    assert mcp_mod.compact_input_schema(True, is_root=False) is True
    assert mcp_mod.compact_input_schema(None, is_root=False) == {}


def test_normalize_and_manifest_preserve_root_booleans_and_combinators_end_to_end(mcp_mod):
    # Root boolean schemas preserve reject-all / accept-all semantics as object-root JSON Schemas.
    assert mcp_mod.normalize_input_schema(False) == {"type": "object", "properties": {}, "not": {}}
    assert mcp_mod.normalize_input_schema(True) == {
        "type": "object",
        "properties": {},
        "additionalProperties": True,
    }
    assert mcp_mod.normalize_input_schema(None) == {"type": "object", "properties": {}}
    assert mcp_mod.normalize_input_schema("not-a-dict") == {"type": "object", "properties": {}}

    one_of_schema = {
        "type": "object",
        "description": "Require exactly one of a or b",
        "properties": {
            "a": {"type": "string", "description": "Option A"},
            "b": {"type": "string", "description": "Option B"},
            "opt": {
                "anyOf": [{"type": "string", "minLength": 1}, {"type": "null"}],
                "description": "Optional string",
            },
            "guarded_union": {
                "minLength": 3,
                "anyOf": [{"type": "string"}, {"type": "null"}],
            },
            "bool_union": {
                "anyOf": [False, {"type": "null"}],
            },
            "literal_const": {
                "const": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            },
        },
        "oneOf": [{"required": ["a"]}, {"required": ["b"]}],
    }
    typeless_combinators = {
        "oneOf": [{"required": ["a"]}, {"required": ["b"]}],
        "allOf": [{"not": {"required": ["forbidden"]}}],
        "if": {"properties": {"mode": {"const": "strict"}}},
        "then": {"required": ["a"]},
        "else": {"required": ["b"]},
    }
    root_nullable_combinator = {
        "type": "object",
        "properties": {"x": {"type": "string"}},
        "anyOf": [{"required": ["x"]}, {"type": "null"}],
    }
    one_of_snapshot = copy.deepcopy(one_of_schema)

    tools = [
        _make_tool("reject_all", description="Never accepts any input.", parameters=False),
        _make_tool("accept_all", description="Accepts any object.", parameters=True),
        _make_tool("choice_tool", description="Pick a or b.", parameters=one_of_schema),
        _make_tool("typeless_tool", description="Missing root type.", parameters=typeless_combinators),
        _make_tool("root_nullable", description="Root anyOf with null.", parameters=root_nullable_combinator),
    ]

    manifest, _h2m, m2h, _sig = mcp_mod.build_tool_manifest(tools)
    # Input schemas must not be mutated.
    assert one_of_schema == one_of_snapshot

    by_name = {item["name"]: item["inputSchema"] for item in manifest}
    assert by_name["reject_all"] == {"type": "object", "properties": {}, "not": {}}
    assert by_name["accept_all"] == {"type": "object", "properties": {}, "additionalProperties": True}
    assert by_name["choice_tool"]["oneOf"] == [{"required": ["a"]}, {"required": ["b"]}]
    # Pure nested nullable union collapses cleanly while guarded/bool/const/root shapes stay intact.
    assert by_name["choice_tool"]["properties"]["opt"] == {
        "type": "string",
        "minLength": 1,
        "description": "Optional string",
    }
    assert by_name["choice_tool"]["properties"]["guarded_union"] == {
        "minLength": 3,
        "anyOf": [{"type": "string"}, {"type": "null"}],
    }
    assert by_name["choice_tool"]["properties"]["bool_union"] == {"anyOf": [False, {"type": "null"}]}
    assert by_name["choice_tool"]["properties"]["literal_const"] == {
        "const": {"anyOf": [{"type": "string"}, {"type": "null"}]}
    }
    assert by_name["typeless_tool"]["type"] == "object"
    assert by_name["typeless_tool"]["properties"] == {}
    assert by_name["typeless_tool"]["oneOf"] == [{"required": ["a"]}, {"required": ["b"]}]
    assert by_name["typeless_tool"]["allOf"] == [{"not": {"required": ["forbidden"]}}]
    assert by_name["typeless_tool"]["if"] == {"properties": {"mode": {"const": "strict"}}}
    assert by_name["typeless_tool"]["then"] == {"required": ["a"]}
    assert by_name["typeless_tool"]["else"] == {"required": ["b"]}
    assert by_name["root_nullable"] == root_nullable_combinator

    # Verify preservation through compact_tool_manifest.
    compacted = mcp_mod.compact_tool_manifest(manifest)
    compacted_by_name = {item["name"]: item["inputSchema"] for item in compacted}
    assert compacted_by_name["reject_all"] == {"type": "object", "properties": {}, "not": {}}
    assert compacted_by_name["accept_all"] == {"type": "object", "properties": {}, "additionalProperties": True}
    assert compacted_by_name["choice_tool"]["oneOf"] == [{"required": ["a"]}, {"required": ["b"]}]
    assert compacted_by_name["choice_tool"]["properties"]["opt"] == {"type": "string", "minLength": 1}
    assert compacted_by_name["typeless_tool"]["oneOf"] == [{"required": ["a"]}, {"required": ["b"]}]

    # Verify preservation through live HermesMCPServer tools/list.
    srv = mcp_mod.HermesMCPServer(manifest, m2h, on_tool_call=lambda _c: None)
    try:
        st, raw, parsed = _post_raw(
            srv.url, {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        )
        assert st == 200
        assert len(raw) <= mcp_mod.DEFAULT_MCP_TOOLS_LIST_MAX_BYTES
        listed_by_name = {item["name"]: item["inputSchema"] for item in parsed["result"]["tools"]}
        assert listed_by_name["reject_all"] == {"type": "object", "properties": {}, "not": {}}
        assert listed_by_name["accept_all"] == {"type": "object", "properties": {}, "additionalProperties": True}
        assert listed_by_name["choice_tool"]["oneOf"] == [{"required": ["a"]}, {"required": ["b"]}]
        assert listed_by_name["typeless_tool"]["oneOf"] == [{"required": ["a"]}, {"required": ["b"]}]
        assert listed_by_name["root_nullable"] == root_nullable_combinator
    finally:
        srv.close()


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

        # Walk all pages with integer IDs, 36-char UUID IDs, AND 256-char IDs; every wire response <= 7500 bytes!
        for req_id_factory, expect_default_page_count in (
            (lambda n: n, True),
            (lambda n: f"550e8400-e29b-41d4-a716-{n:012d}", True),
            (lambda n: ("r" * 244) + f"-{n:011d}", False),
        ):
            collected: list[dict[str, Any]] = []
            cursor: str | None = None
            page_num = 0
            while True:
                req_id = req_id_factory(page_num + 1)
                if not expect_default_page_count:
                    assert len(req_id) == 256
                params = {"cursor": cursor} if cursor is not None else {}
                status, raw, parsed = _post_raw(
                    srv.url,
                    {"jsonrpc": "2.0", "id": req_id, "method": "tools/list", "params": params},
                )
                assert status == 200
                assert "error" not in parsed
                assert parsed["id"] == req_id
                assert len(raw) <= mcp_mod.DEFAULT_MCP_TOOLS_LIST_MAX_BYTES, (
                    f"Page {page_num} wire payload was {len(raw)} bytes > {mcp_mod.DEFAULT_MCP_TOOLS_LIST_MAX_BYTES}"
                )
                result = parsed["result"]
                collected.extend(result["tools"])
                page_num += 1
                if "nextCursor" in result:
                    assert result["nextCursor"] == str(len(collected))
                    cursor = result["nextCursor"]
                else:
                    break

            if expect_default_page_count:
                assert page_num == len(pages)
            else:
                assert page_num >= len(pages)
            assert [t["name"] for t in collected] == [f"tool_{i:03d}" for i in range(200)]
            # Contract keywords survived compaction & pagination on every tool.
            assert collected[0]["inputSchema"]["additionalProperties"] is False
            assert collected[-1]["inputSchema"]["properties"]["query"] == {"type": "string", "minLength": 1}
            assert collected[-1]["inputSchema"]["properties"]["limit"] == {"type": "integer", "exclusiveMinimum": 0}

        # Out-of-range cursor and huge 5,000-digit cursor return -32602 with fixed "Invalid cursor".
        for bad_cursor in (str(len(manifest)), "9" * 5000):
            st_bad, raw_bad, bad_res = _post_raw(
                srv.url,
                {"jsonrpc": "2.0", "id": 99, "method": "tools/list", "params": {"cursor": bad_cursor}},
            )
            assert st_bad == 200
            assert len(raw_bad) <= mcp_mod.DEFAULT_MCP_TOOLS_LIST_MAX_BYTES
            assert bad_res["error"] == {"code": -32602, "message": "Invalid cursor"}

        # An absurdly huge request_id that cannot even fit in 7500 bytes fails cleanly with -32000 and id=None.
        st_huge_id, raw_huge_id, huge_id_res = _post_raw(
            srv.url,
            {"jsonrpc": "2.0", "id": "z" * 10000, "method": "tools/list", "params": {}},
        )
        assert st_huge_id == 200
        assert len(raw_huge_id) <= mcp_mod.DEFAULT_MCP_TOOLS_LIST_MAX_BYTES
        assert huge_id_res["id"] is None
        assert huge_id_res["error"]["code"] == -32000
    finally:
        srv.close()


def test_tools_list_invalid_cursors_and_empty_manifest_and_oversized_single_tool(mcp_mod):
    # (a) Empty manifest: page 0 is [], no nextCursor, invalid cursors (including 5,000 digits) -> -32602.
    empty_pages = mcp_mod.paginate_tool_manifest([])
    assert empty_pages == []
    assert mcp_mod._parse_tools_list_cursor("9" * 5000, 1) is None
    assert mcp_mod._parse_tools_list_cursor("9" * 5000, 100) is None
    srv_empty = mcp_mod.HermesMCPServer([], {}, on_tool_call=lambda _c: None)
    try:
        st, _raw, res = _post_raw(srv_empty.url, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert st == 200
        assert res["result"] == {"tools": []}
        assert "nextCursor" not in res["result"]

        for bad_cursor in ("1", "-1", "abc", "", "01", 1, True, "9" * 5000):
            st_err, raw_err, err_res = _post_raw(
                srv_empty.url,
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"cursor": bad_cursor}},
            )
            assert st_err == 200
            assert len(raw_err) <= mcp_mod.DEFAULT_MCP_TOOLS_LIST_MAX_BYTES
            assert err_res["error"] == {"code": -32602, "message": "Invalid cursor"}

        st_bad_params, _raw, bad_params_res = _post_raw(
            srv_empty.url,
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": ["not-a-dict"]},
        )
        assert st_bad_params == 200
        assert bad_params_res["error"]["code"] == -32602
    finally:
        srv_empty.close()

    # (b) Oversized single tool (250 properties, ~13.6 KB): paginate_tool_manifest raises
    # ToolManifestBudgetError, HermesMCPServer.__init__ still succeeds, and tools/list fails
    # explicitly with JSON-RPC -32000 in a strictly bounded <= 7500-byte wire response.
    huge_props = {f"field_{i:03d}": {"type": "string", "pattern": "^[a-z0-9]+$"} for i in range(250)}
    tools = [
        _make_tool("before_small"),
        _make_tool("huge_tool", parameters={"type": "object", "properties": huge_props}),
        _make_tool("after_small"),
    ]
    manifest, _h2m, m2h, _sig = mcp_mod.build_tool_manifest(tools)
    with pytest.raises(mcp_mod.ToolManifestBudgetError):
        mcp_mod.paginate_tool_manifest(manifest, max_total_bytes=7500)

    srv = mcp_mod.HermesMCPServer(manifest, m2h, on_tool_call=lambda _c: None, max_tools_list_bytes=7500)
    try:
        st, raw, res = _post_raw(srv.url, {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
        assert st == 200
        assert "result" not in res
        assert res["id"] == 1
        assert res["error"]["code"] == -32000
        assert "wire byte budget" in res["error"]["message"]
        assert len(raw) <= 7500

        # Even if the caller also sends a huge request_id, the error response remains strictly <= 7500 bytes.
        st_huge, raw_huge, res_huge = _post_raw(
            srv.url, {"jsonrpc": "2.0", "id": "q" * 9000, "method": "tools/list", "params": {}}
        )
        assert st_huge == 200
        assert "result" not in res_huge
        assert res_huge["id"] is None
        assert res_huge["error"]["code"] == -32000
        assert len(raw_huge) <= 7500
    finally:
        srv.close()


def test_tools_list_256_char_request_id_repaginates_boundary_catalog_strictly_within_7500_bytes(mcp_mod):
    # Build a catalog that lands right near the 7500-byte single-page ceiling for short IDs,
    # so a 256-char request_id would overflow 7500 bytes unless pagination accounts for the actual id.
    tools = [
        _make_tool(
            f"tight_{i:02d}",
            description="",
            parameters={
                "type": "object",
                "properties": {"payload": {"type": "string", "minLength": 1}},
                "required": ["payload"],
            },
        )
        for i in range(60)
    ]
    manifest, _h2m, m2h, _sig = mcp_mod.build_tool_manifest(tools)
    # Trim tool count until single-page response with id=1 sits in (7300, 7500].
    while len(manifest) > 1 and mcp_mod._tools_list_response_bytes(
        mcp_mod.compact_tool_manifest(manifest, request_id=1), request_id=1
    ) > 7480:
        manifest.pop()
    assert 7300 < mcp_mod._tools_list_response_bytes(
        mcp_mod.compact_tool_manifest(manifest, request_id=1), request_id=1
    ) <= 7480

    long_id = "x" * 256
    # Naive unpaginated response with the 256-char id would exceed 7500 bytes.
    assert mcp_mod._tools_list_response_bytes(
        mcp_mod.compact_tool_manifest(manifest, request_id=1), request_id=long_id
    ) > 7500

    long_pages = mcp_mod.paginate_tool_manifest(manifest, max_total_bytes=7500, request_id=long_id)
    assert len(long_pages) >= 2

    srv = mcp_mod.HermesMCPServer(manifest, m2h, on_tool_call=lambda _c: None, max_tools_list_bytes=7500)
    try:
        collected: list[str] = []
        cursor: str | None = None
        pages_seen = 0
        while True:
            params = {"cursor": cursor} if cursor is not None else {}
            st, raw, parsed = _post_raw(
                srv.url,
                {"jsonrpc": "2.0", "id": long_id, "method": "tools/list", "params": params},
            )
            assert st == 200
            assert "error" not in parsed
            assert parsed["id"] == long_id
            assert len(raw) <= 7500
            collected.extend(t["name"] for t in parsed["result"]["tools"])
            pages_seen += 1
            cursor = parsed["result"].get("nextCursor")
            if cursor is None:
                break
        assert pages_seen == len(long_pages)
        assert collected == [t["name"] for t in manifest]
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


# --- Astra r5 regressions: offset cursor continuity, logical-constraint unions, min cap ---


def test_tools_list_alternating_request_id_lengths_never_omits_or_duplicates_tools(mcp_mod):
    """Astra r5 Medium #1: changing JSON-RPC id length across pages preserves exact tool order."""
    tools = [
        _make_tool(
            f"tool_{i:03d}",
            description="",
            parameters={
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
            },
        )
        for i in range(180)
    ]
    manifest, _h2m, m2h, _sig = mcp_mod.build_tool_manifest(tools)
    srv = mcp_mod.HermesMCPServer(manifest, m2h, on_tool_call=lambda _c: None, max_tools_list_bytes=7500)
    try:
        # Alternate between a 256-char id and short integer ids across continuation requests.
        id_sequence = ["x" * 256, 2, "y" * 256, 4, "z" * 256, 6]
        collected: list[str] = []
        page_lengths: list[int] = []
        cursor: str | None = None
        step = 0
        while True:
            req_id = id_sequence[step % len(id_sequence)]
            params = {"cursor": cursor} if cursor is not None else {}
            st, raw, parsed = _post_raw(
                srv.url,
                {"jsonrpc": "2.0", "id": req_id, "method": "tools/list", "params": params},
            )
            assert st == 200
            assert "error" not in parsed
            assert parsed["id"] == req_id
            assert len(raw) <= 7500
            batch = [t["name"] for t in parsed["result"]["tools"]]
            page_lengths.append(len(batch))
            collected.extend(batch)
            cursor = parsed["result"].get("nextCursor")
            if cursor is None:
                break
            assert cursor == str(len(collected))
            step += 1

        assert len(page_lengths) >= 2
        assert collected == [f"tool_{i:03d}" for i in range(180)]
    finally:
        srv.close()


def test_nullable_union_preserved_under_logical_constraints_and_defs(mcp_mod):
    """Astra r5 Medium #2: nullable collapsing must never broaden logical constraints like ``not``."""
    raw_schema = {
        "type": "object",
        "$defs": {
            "MaybeStr": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        },
        "properties": {
            "banned_str_or_null": {
                "not": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            },
            "conditional_field": {
                "if": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "then": {"const": "ok"},
            },
            "ordinary_nullable": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "description": "Regular nullable property.",
            },
        },
    }
    manifest, _h2m, m2h, _sig = mcp_mod.build_tool_manifest(
        [_make_tool("logic_tool", parameters=raw_schema)]
    )
    srv = mcp_mod.HermesMCPServer(manifest, m2h, on_tool_call=lambda _c: None)
    try:
        st, _raw, parsed = _post_raw(
            srv.url, {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        )
        assert st == 200
        schema = parsed["result"]["tools"][0]["inputSchema"]
        # Under `not`, `if`, and `$defs`, the nullable union MUST be preserved verbatim.
        assert schema["properties"]["banned_str_or_null"] == {
            "not": {"anyOf": [{"type": "string"}, {"type": "null"}]}
        }
        assert schema["properties"]["conditional_field"] == {
            "if": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "then": {"const": "ok"},
        }
        assert schema["$defs"]["MaybeStr"] == {"anyOf": [{"type": "string"}, {"type": "null"}]}
        # Ordinary positive property nullable union still simplifies safely.
        assert schema["properties"]["ordinary_nullable"] == {"type": "string"}
    finally:
        srv.close()


def test_rejects_max_tools_list_bytes_below_minimum_error_envelope(mcp_mod):
    """Astra r5 Low #1: reject configured caps below the shortest bounded JSON-RPC error."""
    min_cap = mcp_mod.MIN_MCP_TOOLS_LIST_MAX_BYTES
    assert min_cap > 64

    for bad_cap in (64, min_cap - 1, 0, -1, True):
        with pytest.raises(ValueError):
            mcp_mod.paginate_tool_manifest([], max_total_bytes=bad_cap)
        with pytest.raises(ValueError):
            mcp_mod.compact_tool_manifest([], max_total_bytes=bad_cap)
        with pytest.raises(ValueError):
            mcp_mod._build_bounded_error_payload(1, code=-32000, message="too long", max_bytes=bad_cap)
        with pytest.raises(ValueError):
            mcp_mod.HermesMCPServer([], {}, on_tool_call=lambda _c: None, max_tools_list_bytes=bad_cap)

    # At the exact minimum accepted cap, the shortest fallback error fits strictly <= min_cap.
    for code in (-32000, -32602):
        err = mcp_mod._build_bounded_error_payload("r" * 200, code=code, message="Longer error message", max_bytes=min_cap)
        assert len(mcp_mod._encode_json_bytes(err)) <= min_cap


def test_local_ref_to_nullable_property_preserves_full_contract(mcp_mod):
    """Astra r6 Medium: local ``$ref`` targeting another property must never narrow its contract."""
    raw_schema = {
        "type": "object",
        "properties": {
            "source": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "target": {"not": {"$ref": "#/properties/source"}},
        },
    }
    manifest, _h2m, m2h, _sig = mcp_mod.build_tool_manifest(
        [_make_tool("ref_logic_tool", parameters=raw_schema)]
    )
    pages = mcp_mod.paginate_tool_manifest(manifest)
    assert len(pages) == 1
    assert pages[0][0]["inputSchema"] == raw_schema

    srv = mcp_mod.HermesMCPServer(manifest, m2h, on_tool_call=lambda _c: None)
    try:
        st, _raw, parsed = _post_raw(
            srv.url, {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        )
        assert st == 200
        assert parsed["result"]["tools"][0]["inputSchema"] == raw_schema
    finally:
        srv.close()


def test_paginate_tool_manifest_scales_linearly_for_large_single_tool_per_page_catalog(mcp_mod, monkeypatch):
    """Astra r6/r7 Low: precomputed single-tool overhead keeps 1-tool-per-page pagination O(n)."""
    tools = [
        _make_tool(
            f"t_{i:04d}",
            description="",
            parameters={"type": "object", "properties": {"a": {"type": "string"}}},
        )
        for i in range(1000)
    ]
    manifest, _h2m, _m2h, _sig = mcp_mod.build_tool_manifest(tools)
    # Pick a tight cap where exactly 1 tool fits per page.
    one_tool_size = mcp_mod._tools_list_response_bytes(
        mcp_mod._build_compact_entries([manifest[-1]], max_desc=0, include_catalog=False),
        next_cursor="1000",
    )
    tight_cap = one_tool_size + 10

    # Deterministic work bound #1: overhead scan helper runs O(1) times across 1,000 pages.
    overhead_calls = 0
    orig_compute = mcp_mod._compute_max_single_tool_overhead

    def _counting_compute(sizes):
        nonlocal overhead_calls
        overhead_calls += 1
        return orig_compute(sizes)

    monkeypatch.setattr(mcp_mod, "_compute_max_single_tool_overhead", _counting_compute)
    pages = mcp_mod.paginate_tool_manifest(manifest, max_total_bytes=tight_cap)
    assert len(pages) == 1000
    assert [p[0]["name"] for p in pages] == [f"t_{i:04d}" for i in range(1000)]
    assert overhead_calls <= 2

    # Deterministic work bound #2: counting item_sizes visits across all 1,000 continuation pages
    # directly rejects any O(n^2) per-page rescan (~1,000,000 visits vs <= 4,000 linear visits).
    class _CountingList(list):
        def __init__(self, iterable):
            super().__init__(iterable)
            self.visits = 0

        def __iter__(self):
            for item in super().__iter__():
                self.visits += 1
                yield item

        def __getitem__(self, idx):
            self.visits += 1
            return super().__getitem__(idx)

    min_entries = mcp_mod._build_compact_entries(manifest, max_desc=0, include_catalog=False)
    raw_sizes = [len(mcp_mod._encode_json_bytes(e)) for e in min_entries]
    suffix = [0] * (len(raw_sizes) + 1)
    for i in range(len(raw_sizes) - 1, -1, -1):
        suffix[i] = suffix[i + 1] + raw_sizes[i]
    max_overhead = orig_compute(raw_sizes)
    counted_sizes = _CountingList(raw_sizes)

    offset = 0
    seen_pages = 0
    while offset < len(min_entries):
        page, next_cursor = mcp_mod._pack_tools_list_page(
            manifest,
            start_offset=offset,
            max_total_bytes=tight_cap,
            min_entries=min_entries,
            min_item_sizes=counted_sizes,
            min_suffix_sizes=suffix,
            max_single_tool_overhead=max_overhead,
        )
        assert len(page) == 1
        seen_pages += 1
        if next_cursor is None:
            break
        offset = int(next_cursor)

    assert seen_pages == 1000
    assert counted_sizes.visits < 4 * len(min_entries)
