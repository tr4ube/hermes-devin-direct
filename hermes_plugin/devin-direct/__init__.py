"""Devin Subscription (Direct) provider for Hermes Agent.

Runs a persistent, isolated ``devin acp --process-model in-process`` session per
conversation with Devin's built-in tools disabled and Hermes' tools exposed over a
loopback HTTP MCP server using parked turns. Authentication stays inside the
official Devin CLI.
"""

from __future__ import annotations

import dataclasses as _dc
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

try:
    from .client import (
        ARGS_ENV_VAR,
        COMMAND_ENV_VARS,
        DEFAULT_ARGS,
        DEFAULT_COMMAND,
        STATS_ENV_VAR,
        DevinDirectClient,
    )
    from .errors import (
        DevinAuthError,
        DevinCancelledError,
        DevinCLIMissingError,
        DevinDirectError,
        DevinProcessError,
        DevinRateLimitError,
        DevinRefusalError,
        DevinTimeoutError,
        classify_api_error,
    )
    from .mcp_server import (
        MCP_SERVER_NAME,
        MCP_TOOL_PREFIX,
        HermesMCPServer,
        build_tool_manifest,
        compact_input_schema,
        compact_tool_manifest,
        format_inline_tool_catalog,
        format_tool_instructions,
    )
    from .session import (
        BUILTIN_DENY_RULES,
        BUILTIN_DISABLED_TOOLS,
        DevinSession,
        build_devin_config,
    )
except ImportError:
    from client import (
        ARGS_ENV_VAR,
        COMMAND_ENV_VARS,
        DEFAULT_ARGS,
        DEFAULT_COMMAND,
        STATS_ENV_VAR,
        DevinDirectClient,
    )
    from errors import (
        DevinAuthError,
        DevinCancelledError,
        DevinCLIMissingError,
        DevinDirectError,
        DevinProcessError,
        DevinRateLimitError,
        DevinRefusalError,
        DevinTimeoutError,
        classify_api_error,
    )
    from mcp_server import (
        MCP_SERVER_NAME,
        MCP_TOOL_PREFIX,
        HermesMCPServer,
        build_tool_manifest,
        compact_input_schema,
        compact_tool_manifest,
        format_inline_tool_catalog,
        format_tool_instructions,
    )
    from session import (
        BUILTIN_DENY_RULES,
        BUILTIN_DISABLED_TOOLS,
        DevinSession,
        build_devin_config,
    )

__all__ = [
    "ARGS_ENV_VAR",
    "BUILTIN_DENY_RULES",
    "BUILTIN_DISABLED_TOOLS",
    "COMMAND_ENV_VARS",
    "DEFAULT_ARGS",
    "DEFAULT_COMMAND",
    "MCP_SERVER_NAME",
    "MCP_TOOL_PREFIX",
    "PROVIDER_ID",
    "STATS_ENV_VAR",
    "DevinAuthError",
    "DevinCLIMissingError",
    "DevinCancelledError",
    "DevinDirectClient",
    "DevinDirectError",
    "DevinProcessError",
    "DevinRateLimitError",
    "DevinRefusalError",
    "DevinSession",
    "DevinTimeoutError",
    "HermesMCPServer",
    "build_devin_config",
    "build_tool_manifest",
    "classify_api_error",
    "compact_input_schema",
    "compact_tool_manifest",
    "devin_direct",
    "format_inline_tool_catalog",
    "format_tool_instructions",
    "resolve_command",
]

PROVIDER_ID = "devin-direct"
LOGIN_ARGS: tuple[str, ...] = ("auth", "login")
CLI_TIMEOUT_SECONDS = 8.0
CATALOG_TTL_SECONDS = 300.0
CATALOG_FAILURE_TTL_SECONDS = 60.0

_TEXT_MODEL_LINE = re.compile(r"^ {2}(\S+)(?: {2,}(.*\S))?\s*$")
_TEXT_FAMILY_HEADER = re.compile(r"^\S.* \(([^\s()]+)\)\s*$")
_LOGGED_OUT_MARKERS = ("not logged in", "not authenticated", "auth login")
_ID_KEYS = ("model_uid", "id", "slug", "model_id", "model", "name")
_LABEL_KEYS = ("display_name", "displayName", "label", "title", "name")
_NOTE_KEYS = ("note", "description", "aliases")
_EFFORT_SUFFIX = re.compile(r"-(none|minimal|low|medium|high|xhigh|max|thinking)((?:-(?:fast|priority|lightning|1m))*)$")
_EFFORT_LABEL = re.compile(
    r"\s+(?:No Thinking|(?:Minimal|Low|Medium|High|XHigh|Max)(?: Thinking)?|Thinking)\b",
    re.IGNORECASE,
)


def resolve_command() -> str:
    """Executable name or path, honoring the override environment variables."""
    for var in COMMAND_ENV_VARS:
        value = os.getenv(var, "").strip()
        if value:
            return value
    return DEFAULT_COMMAND


def run_cli(
    args: list[str] | tuple[str, ...],
    *,
    timeout: float = CLI_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess[str] | None:
    """Run ``devin <args>`` with Hermes' sanitized subprocess environment."""
    command = shutil.which(resolve_command())
    if not command:
        return None
    from agent.acp_client import _build_subprocess_env

    try:
        return subprocess.run(
            [command, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=_build_subprocess_env(),
        )
    except (OSError, subprocess.SubprocessError):
        return None


def parse_auth_status(output: str, returncode: int) -> bool:
    """``devin auth status`` exits 0 even when logged out, so the verdict comes from its text."""
    text = (output or "").strip()
    if returncode != 0 or not text:
        return False
    lowered = text.lower()
    return not any(marker in lowered for marker in _LOGGED_OUT_MARKERS)


def _first_str(entry: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if key == "aliases" and isinstance(value, list):
            aliases = [str(v).strip() for v in value if str(v).strip()]
            if aliases:
                return "aliases: " + ", ".join(aliases)
    return ""


def _holds_objects(value: Any) -> bool:
    return isinstance(value, dict) or (
        isinstance(value, list) and any(isinstance(item, (dict, list)) for item in value)
    )


def _walk_model_entries(node: Any, rows: list[dict[str, str]], *, family_slug: str = "") -> None:
    if isinstance(node, list):
        for item in node:
            _walk_model_entries(item, rows, family_slug=family_slug)
        return
    if not isinstance(node, dict):
        return
    variants = node.get("variants")
    if isinstance(variants, list):
        _walk_model_entries(variants, rows, family_slug=_first_str(node, ("slug", "family_uid")))
        return
    before = len(rows)
    for child in node.values():
        if _holds_objects(child):
            _walk_model_entries(child, rows, family_slug=family_slug)
    if len(rows) > before:
        return
    model_id = _first_str(node, _ID_KEYS)
    if model_id:
        label = _first_str(node, _LABEL_KEYS) or model_id
        row = {"id": model_id, "label": label, "note": _first_str(node, _NOTE_KEYS)}
        if "." in family_slug:
            row["family_slug"] = family_slug
        rows.append(row)


def _dedupe(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    unique: list[dict[str, str]] = []
    for row in rows:
        if row["id"] not in seen:
            seen.add(row["id"])
            unique.append(row)
    return unique


def parse_models_json(output: str) -> list[dict[str, str]]:
    try:
        payload = json.loads(output or "")
    except ValueError:
        return []
    rows: list[dict[str, str]] = []
    if isinstance(payload, list) and payload and all(isinstance(item, str) for item in payload):
        rows = [{"id": item.strip(), "label": item.strip(), "note": ""} for item in payload if item.strip()]
    else:
        _walk_model_entries(payload, rows)
    return _dedupe(rows)


def parse_models_text(output: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    family_slug = ""
    for line in (output or "").splitlines():
        if header := _TEXT_FAMILY_HEADER.match(line):
            family_slug = header[1]
            continue
        match = _TEXT_MODEL_LINE.match(line)
        if not match:
            continue
        model_id = match.group(1)
        if model_id.endswith(":"):
            continue
        row = {"id": model_id, "label": (match.group(2) or model_id).strip(), "note": ""}
        if "." in family_slug:
            row["family_slug"] = family_slug
        rows.append(row)
    return _dedupe(rows)


@dataclass
class ModelFamily:
    row: dict[str, str]
    default_id: str
    variants: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelCatalog:
    command: str
    fetched_at: float
    families: dict[str, ModelFamily]
    failed: bool = False


@dataclass(frozen=True)
class _FallbackCostResult:
    amount_usd: Decimal | None
    status: str
    source: str
    label: str
    fetched_at: Any = None
    pricing_version: str | None = None
    notes: tuple[str, ...] = ()


def group_model_variants(rows: list[dict[str, str]]) -> dict[str, ModelFamily]:
    """Fold effort into the reasoning selector while keeping speed, context, and sidekick choices."""
    families: dict[str, ModelFamily] = {}
    model_ids = {row["id"] for row in rows}
    for row in rows:
        model_id = row["id"]
        primary, separator, sidekick = model_id.partition("-sidekick-")
        suffix = _EFFORT_SUFFIX.search(primary)
        family_id = (
            primary[: suffix.start()] + suffix[2] + separator + sidekick if suffix else model_id
        )
        if family_id not in families:
            family_row = row
            if suffix:
                head, joiner, partner = row["label"].partition(" + ")
                label = (
                    family_id
                    if row["label"] == model_id
                    else _EFFORT_LABEL.sub("", head, count=1) + joiner + partner
                )
                family_row = {**row, "id": family_id, "label": label}
            families[family_id] = ModelFamily(row=family_row, default_id=model_id)
        family = families[family_id]
        if suffix:
            level = "high" if suffix[1] == "thinking" else suffix[1]
            family.variants[level] = model_id
            if suffix[1] == "thinking" and family_id in model_ids:
                family.variants.setdefault("none", family_id)
        else:
            family.row = row
            family.default_id = model_id
            label_suffix = _EFFORT_SUFFIX.search(row["label"].lower().replace(" ", "-"))
            if label_suffix and label_suffix[1] != "thinking":
                family.variants.setdefault(label_suffix[1], model_id)

    for family_id, family in families.items():
        slug = family.row.get("family_slug", "")
        uid_prefix = slug.replace(".", "-")
        if slug and (family_id == uid_prefix or family_id.startswith(uid_prefix + "-")):
            picker_id = slug + family_id[len(uid_prefix) :]
            label = family.row["label"]
            family.row = {**family.row, "id": picker_id, "label": picker_id if label == family_id else label}

    return families


def _status(*, available: bool, logged_in: bool, detail: str, login_command: list[str]) -> dict[str, Any]:
    return {
        "available": available,
        "logged_in": logged_in,
        "plan": "Devin subscription" if logged_in else "",
        "detail": detail,
        "login_command": login_command,
    }


class DevinDirectProfile(ProviderProfile):
    """Direct Devin CLI provider: persistent sessions + Hermes-owned tools over loopback MCP."""

    _catalog: ModelCatalog | None = None

    def create_client(self, **client_kwargs: Any) -> Any:
        return DevinDirectClient(**client_kwargs)

    def get_model_context_length(self, model: str) -> int | None:
        """Return a known context window for Devin CLI models so Hermes skips HTTP /models probes."""
        name = (model or "").strip().lower()
        if not name:
            return None
        primary = name.partition("-sidekick-")[0]
        base = primary.rsplit("/", 1)[-1]
        if base.endswith(("[1m]", "-1m")):
            return 1_000_000
        if base.startswith("gemini") or "gemini" in base:
            return 1_000_000
        if base.startswith(("claude", "sonnet", "opus", "haiku")):
            return 200_000
        if base.startswith("swe"):
            return 256_000
        return 256_000

    def get_usage_cost(self, model: str, usage: Any) -> Any:
        """Report Devin subscription usage as included ($0) without probing HTTP endpoints."""
        try:
            from agent.usage_pricing import CostResult
        except ImportError:
            CostResult = _FallbackCostResult  # type: ignore[assignment,misc]
        return CostResult(
            amount_usd=Decimal(0),
            status="included",
            source="none",
            label="included",
            pricing_version="included-route",
            notes=("Devin subscription-included; no provider invoice for usage",),
        )

    def invalidate_catalog_cache(self) -> None:
        """Drop in-process catalog memos (called by ``/model --refresh``)."""
        self._catalog = None

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: dict[str, Any] | None = None,
        model: str | None = None,
        **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        base_extra, base_top = super().build_api_kwargs_extras(
            reasoning_config=reasoning_config,
            model=model,
            **context,
        )
        extra = dict(base_extra)
        top = dict(base_top)

        # Prefer physical ``session_id`` over ``cache_scope_id`` because ``cache_scope_id``
        # can be shared across forks or delegated sibling subagents.
        raw_session_id = context.get("session_id")
        raw_cache_scope = context.get("cache_scope_id")
        session_id = (
            raw_session_id.strip()
            if isinstance(raw_session_id, str) and raw_session_id.strip()
            else (
                raw_cache_scope.strip()
                if isinstance(raw_cache_scope, str) and raw_cache_scope.strip()
                else ""
            )
        )
        if session_id:
            top["hermes_session_id"] = session_id
        # Hermes' main chat_completions transport always passes ``session_id`` and
        # ``cache_scope_id`` (even when None), whereas Hermes' auxiliary client passes
        # ``supports_reasoning`` without either session key (or callers pass ``task``).
        if context.get("task") is not None or (
            "supports_reasoning" in context
            and "session_id" not in context
            and "cache_scope_id" not in context
        ):
            top["hermes_auxiliary"] = True

        if not model or model == PROVIDER_ID:
            return extra, top
        if _EFFORT_SUFFIX.search(model.partition("-sidekick-")[0]):
            return extra, top

        config = reasoning_config or {}
        effort = "none" if config.get("enabled") is False else config.get("effort")
        if isinstance(effort, str):
            effort = effort.strip() or None
        # Do not block Turn 1 with a synchronous ``devin models list`` when no effort
        # mapping is requested; Devin CLI resolves base aliases natively.
        if not effort:
            return extra, top

        command = resolve_command()
        catalog = self._catalog
        ttl = (
            CATALOG_FAILURE_TTL_SECONDS
            if (catalog is not None and catalog.failed)
            else CATALOG_TTL_SECONDS
        )
        if (
            catalog is None
            or catalog.command != command
            or time.monotonic() - catalog.fetched_at >= ttl
        ):
            self.discover_models()
            catalog = self._catalog
        family = None
        if catalog and catalog.command == command:
            family = catalog.families.get(model)
            if family is None and "." in model:
                candidate = catalog.families.get(model.replace(".", "-"))
                if candidate is not None and candidate.row["id"] == model:
                    family = candidate
        if family is None:
            return extra, top

        if effort != "none" and effort not in family.variants:
            from agent.reasoning_effort import clamp_effort

            effort = clamp_effort(effort, tuple(family.variants))
        top["model"] = family.variants.get(effort, family.default_id)
        return extra, top

    def setup_status(self, **kwargs: Any) -> dict[str, Any]:
        command = resolve_command()
        resolved = shutil.which(command)
        login_command = [resolved or command, *LOGIN_ARGS]
        if not resolved:
            detail = f"Devin CLI '{command}' was not found. Install it from https://cli.devin.ai/install.sh"
            return _status(available=False, logged_in=False, detail=detail, login_command=login_command)
        completed = run_cli(("auth", "status"))
        if completed is None:
            detail = (
                f"`{command} auth status` did not respond within {CLI_TIMEOUT_SECONDS:g}s. "
                "Run it manually to inspect the CLI."
            )
            return _status(available=False, logged_in=False, detail=detail, login_command=login_command)
        logged_in = parse_auth_status(f"{completed.stdout}\n{completed.stderr}", completed.returncode)
        detail = (
            "Devin CLI is authenticated."
            if logged_in
            else f"Devin CLI is not authenticated. Run: {command} auth login"
        )
        return _status(available=True, logged_in=logged_in, detail=detail, login_command=login_command)

    def _fetch_model_rows(self, *, timeout: float = CLI_TIMEOUT_SECONDS) -> list[dict[str, str]] | None:
        completed = run_cli(("models", "list", "--format", "json"), timeout=timeout)
        if completed is None:
            return None
        if completed.returncode == 0:
            rows = parse_models_json(completed.stdout)
            if rows:
                return rows
        plain = run_cli(("models", "list"), timeout=timeout)
        if plain is None or plain.returncode != 0:
            return None
        return parse_models_text(plain.stdout) or None

    def discover_models(self, **kwargs: Any) -> list[dict[str, Any]] | None:
        command = resolve_command()
        timeout = kwargs.get("timeout", CLI_TIMEOUT_SECONDS)
        rows = self._fetch_model_rows(timeout=timeout)
        if not rows:
            self._catalog = ModelCatalog(command, time.monotonic(), {}, failed=True)
            return None
        families = group_model_variants(rows)
        self._catalog = ModelCatalog(command, time.monotonic(), families, failed=False)
        return [
            {key: family.row[key] for key in ("id", "label", "note")}
            for family in families.values()
        ]

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = CLI_TIMEOUT_SECONDS,
    ) -> list[str] | None:
        rows = self.discover_models(timeout=timeout)
        return [row["id"] for row in rows] if rows else None


def _supports_field(field_name: str) -> bool:
    try:
        return field_name in {f.name for f in _dc.fields(ProviderProfile)}
    except TypeError:
        return True


_compat_kwargs: dict[str, Any] = {}
if _supports_field("login_args"):
    _compat_kwargs["login_args"] = LOGIN_ARGS
if _supports_field("classify_api_error"):
    _compat_kwargs["classify_api_error"] = classify_api_error

devin_direct = DevinDirectProfile(
    name=PROVIDER_ID,
    aliases=("devin-direct-subscription",),
    display_name="Devin Subscription (Direct)",
    description="Devin CLI models directly with persistent sessions and Hermes-owned tools",
    signup_url="https://app.devin.ai/",
    api_mode="chat_completions",
    env_vars=(),
    auth_type="external_process",
    base_url="process://devin-direct",
    supports_health_check=False,
    process_command=DEFAULT_COMMAND,
    process_args=DEFAULT_ARGS,
    process_command_env_vars=COMMAND_ENV_VARS,
    process_args_env_var=ARGS_ENV_VAR,
    **_compat_kwargs,
    fallback_models=("swe-2.1", "swe-2", "sonnet", "opus", "gpt", "gemini"),
)
devin_direct.supports_streaming = True
devin_direct.unsupported_response_formats = ("json_schema", "json_object")

register_provider(devin_direct)
