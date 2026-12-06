"""Round-4 integration tests for DevinDirectProfile, error classification, and install.sh."""

from __future__ import annotations

import importlib.util
import os
import shutil
import stat
import subprocess
import sys
import types
from decimal import Decimal
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DIRECT_PLUGIN_DIR = REPO_ROOT / "hermes_plugin" / "devin-direct"
INSTALL_SH = REPO_ROOT / "install.sh"


def _load_direct_plugin(module_name: str = "devin_direct_r4_under_test"):
    spec = importlib.util.spec_from_file_location(
        module_name,
        DIRECT_PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(DIRECT_PLUGIN_DIR)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def direct_module_r4(monkeypatch):
    from tests.conftest import StrictProviderProfile

    registered = []
    providers = types.ModuleType("providers")
    providers.register_provider = registered.append
    providers_base = types.ModuleType("providers.base")

    class DirectStandInProfile(StrictProviderProfile):
        def __init__(self, **settings):
            classify = settings.pop("classify_api_error", None)
            super().__init__(**settings)
            self.classify_api_error = classify

    providers_base.ProviderProfile = DirectStandInProfile
    agent = types.ModuleType("agent")
    acp_client = types.ModuleType("agent.acp_client")
    acp_client._build_subprocess_env = lambda: dict(os.environ)
    monkeypatch.setitem(sys.modules, "providers", providers)
    monkeypatch.setitem(sys.modules, "providers.base", providers_base)
    monkeypatch.setitem(sys.modules, "agent", agent)
    monkeypatch.setitem(sys.modules, "agent.acp_client", acp_client)
    for var in (
        "HERMES_DEVIN_DIRECT_COMMAND",
        "HERMES_DEVIN_ACP_COMMAND",
        "DEVIN_CLI_PATH",
        "HERMES_DEVIN_DIRECT_ARGS",
    ):
        monkeypatch.delenv(var, raising=False)
    for mod in [k for k in list(sys.modules) if k.startswith("devin_direct_r4_under_test")]:
        sys.modules.pop(mod, None)
    module = _load_direct_plugin()
    module.registered_profiles = registered
    yield module
    for mod in [k for k in list(sys.modules) if k.startswith("devin_direct_r4_under_test")]:
        sys.modules.pop(mod, None)


def _load_real_hermes_direct(hermes_root, tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    shutil.copytree(DIRECT_PLUGIN_DIR, home / "plugins" / "model-providers" / "devin-direct")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_PROFILE", raising=False)
    for name in [
        m
        for m in list(sys.modules)
        if m == "providers" or m.startswith(("providers.", "hermes_provider_plugin_"))
    ]:
        monkeypatch.delitem(sys.modules, name)

    import providers

    profile = providers.get_provider_profile("devin-direct")
    assert profile is not None
    return profile


# --- 1. Context length & pricing (Lane 2 H1) ---------------------------------------------


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("swe-2.1", 256_000),
        ("swe-2-1-medium", 256_000),
        ("swe-2", 256_000),
        ("swe", 256_000),
        ("swe-2.1-sidekick-sonnet", 256_000),
        ("claude-sonnet-4-6", 200_000),
        ("anthropic/claude-opus-4-6", 200_000),
        ("sonnet", 200_000),
        ("opus-high", 200_000),
        ("haiku", 200_000),
        ("claude-sonnet-4-6-1m", 1_000_000),
        ("claude-opus-4-6[1m]", 1_000_000),
        ("gemini", 1_000_000),
        ("gemini-2.5-pro", 1_000_000),
        ("gpt", 256_000),
        ("devin-direct", 256_000),
        ("custom-model-x", 256_000),
    ],
)
def test_get_model_context_length_returns_known_positive_int(direct_module_r4, model, expected):
    ctx = direct_module_r4.devin_direct.get_model_context_length(model)
    assert type(ctx) is int
    assert ctx == expected


def test_get_model_context_length_returns_none_for_blank_model(direct_module_r4):
    assert direct_module_r4.devin_direct.get_model_context_length("") is None
    assert direct_module_r4.devin_direct.get_model_context_length("   ") is None


def test_get_usage_cost_core_free_returns_subscription_included(direct_module_r4):
    cost = direct_module_r4.devin_direct.get_usage_cost(
        "swe-2-1-medium",
        types.SimpleNamespace(input_tokens=1000, output_tokens=200),
    )
    assert cost.status == "included"
    assert cost.amount_usd == Decimal(0)
    assert cost.source == "none"
    assert cost.label == "included"


def test_hermes_context_length_and_pricing_trigger_zero_http_probes(
    hermes_root, tmp_path, monkeypatch, caplog
):
    profile = _load_real_hermes_direct(hermes_root, tmp_path, monkeypatch)

    def _forbid_http(*args, **kwargs):
        raise AssertionError(f"Unexpected HTTP probe: args={args!r} kwargs={kwargs!r}")

    import urllib.request

    import httpx

    monkeypatch.setattr(httpx, "get", _forbid_http)
    monkeypatch.setattr(httpx, "request", _forbid_http)
    monkeypatch.setattr(httpx.Client, "send", _forbid_http)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_http)

    from agent.model_metadata import get_model_context_length
    from agent.usage_pricing import CanonicalUsage, CostResult, estimate_usage_cost

    with caplog.at_level("WARNING"):
        assert (
            get_model_context_length(
                "swe-2-1-medium",
                base_url="process://devin-direct",
                provider="devin-direct",
            )
            == 256_000
        )
        assert (
            get_model_context_length(
                "sonnet",
                base_url="process://devin-direct",
                provider="devin-direct",
            )
            == 200_000
        )
        assert (
            get_model_context_length(
                "gemini",
                base_url="process://devin-direct",
                provider="devin-direct",
            )
            == 1_000_000
        )

    assert not any("defaulting to" in rec.getMessage().lower() for rec in caplog.records)

    cost = estimate_usage_cost(
        "swe-2-1-medium",
        CanonicalUsage(input_tokens=1200, output_tokens=300),
        provider="devin-direct",
        base_url="process://devin-direct",
    )
    assert isinstance(cost, CostResult)
    assert cost.status == "included"
    assert cost.amount_usd == Decimal(0)
    assert cost.label == "included"
    assert profile.unsupported_response_formats == ("json_schema", "json_object")


# --- 2. Profile UX & lifecycle completeness (Lane 2 M1, M2 & Astra #1) -------------------


def test_unsupported_response_formats_blocks_json_schema_and_json_object(direct_module_r4):
    formats = direct_module_r4.devin_direct.unsupported_response_formats
    assert "json_schema" in formats
    assert "json_object" in formats


def test_build_api_kwargs_extras_prefers_physical_session_id_over_cache_scope_id(direct_module_r4):
    profile = direct_module_r4.devin_direct

    _, top_both = profile.build_api_kwargs_extras(
        model="swe-2-1-medium",
        session_id="physical-session-1",
        cache_scope_id="shared-fork-scope",
    )
    assert top_both["hermes_session_id"] == "physical-session-1"

    _, top_blank_session = profile.build_api_kwargs_extras(
        model="swe-2-1-medium",
        session_id="   ",
        cache_scope_id="fallback-scope",
    )
    assert top_blank_session["hermes_session_id"] == "fallback-scope"

    _, top_cache_only = profile.build_api_kwargs_extras(
        model="swe-2-1-medium",
        session_id=None,
        cache_scope_id="cache-only-scope",
    )
    assert top_cache_only["hermes_session_id"] == "cache-only-scope"


def test_turn1_hot_path_skips_discover_models_without_effort_request(direct_module_r4, monkeypatch):
    profile = direct_module_r4.devin_direct
    profile.invalidate_catalog_cache()
    calls = []
    monkeypatch.setattr(profile, "discover_models", lambda **kw: calls.append(kw) or None)

    # No reasoning_config at all -> must NOT run synchronous CLI discovery.
    _, top1 = profile.build_api_kwargs_extras(model="swe-2.1", session_id="s1")
    assert "model" not in top1
    assert calls == []

    # Empty or effort-less reasoning_config -> must NOT run discovery.
    _, top2 = profile.build_api_kwargs_extras(
        model="swe-2.1",
        reasoning_config={"enabled": True},
        session_id="s1",
    )
    assert "model" not in top2
    assert calls == []

    # Explicit effort suffix already on model -> must NOT run discovery even with effort set.
    _, top3 = profile.build_api_kwargs_extras(
        model="swe-2-1-medium",
        reasoning_config={"effort": "high"},
        session_id="s1",
    )
    assert "model" not in top3
    assert calls == []


def test_invalidate_catalog_cache_and_negative_failure_ttl(direct_module_r4, monkeypatch):
    profile = direct_module_r4.devin_direct
    profile.invalidate_catalog_cache()

    fake_now = [1000.0]
    monkeypatch.setattr(direct_module_r4.time, "monotonic", lambda: fake_now[0])

    fetch_results = [
        None,  # 1st call fails
        [
            {"id": "swe-2-1-medium", "label": "SWE 2.1 Medium", "note": "", "family_slug": "swe-2.1"},
            {"id": "swe-2-1-high", "label": "SWE 2.1 High", "note": "", "family_slug": "swe-2.1"},
        ],  # 2nd call succeeds after failure TTL or invalidate
        [
            {"id": "swe-2-1-medium", "label": "SWE 2.1 Medium", "note": "", "family_slug": "swe-2.1"},
            {"id": "swe-2-1-high", "label": "SWE 2.1 High", "note": "", "family_slug": "swe-2.1"},
            {"id": "swe-2-1-low", "label": "SWE 2.1 Low", "note": "", "family_slug": "swe-2.1"},
        ],  # 3rd call after invalidate_catalog_cache()
    ]
    fetch_calls = []

    def _fake_fetch(*, timeout=direct_module_r4.CLI_TIMEOUT_SECONDS):
        fetch_calls.append(timeout)
        return fetch_results[len(fetch_calls) - 1]

    monkeypatch.setattr(profile, "_fetch_model_rows", _fake_fetch)

    # First effort-mapped call triggers discovery and fails -> cached as failed for 60s.
    _, top_fail1 = profile.build_api_kwargs_extras(
        model="swe-2.1",
        reasoning_config={"effort": "high"},
        session_id="s1",
    )
    assert "model" not in top_fail1
    assert len(fetch_calls) == 1

    # Within negative TTL (30s later), must NOT re-query CLI.
    fake_now[0] += 30.0
    _, top_fail2 = profile.build_api_kwargs_extras(
        model="swe-2.1",
        reasoning_config={"effort": "high"},
        session_id="s1",
    )
    assert "model" not in top_fail2
    assert len(fetch_calls) == 1

    # After negative TTL expires (total 61s), re-queries and succeeds!
    fake_now[0] += 31.0
    _, top_ok = profile.build_api_kwargs_extras(
        model="swe-2.1",
        reasoning_config={"effort": "high"},
        session_id="s1",
    )
    assert top_ok["model"] == "swe-2-1-high"
    assert len(fetch_calls) == 2

    # Cached positive catalog avoids re-querying within CATALOG_TTL_SECONDS.
    fake_now[0] += 10.0
    _, top_cached = profile.build_api_kwargs_extras(
        model="swe-2.1",
        reasoning_config={"effort": "medium"},
        session_id="s1",
    )
    assert top_cached["model"] == "swe-2-1-medium"
    assert len(fetch_calls) == 2

    # invalidate_catalog_cache() clears the memo so next lookup re-queries immediately.
    profile.invalidate_catalog_cache()
    assert profile._catalog is None
    _, top_refreshed = profile.build_api_kwargs_extras(
        model="swe-2.1",
        reasoning_config={"effort": "low"},
        session_id="s1",
    )
    assert top_refreshed["model"] == "swe-2-1-low"
    assert len(fetch_calls) == 3


# --- 3. Error classification for DevinCLIMissingError (Lane 2 M3) ------------------------


def test_cli_missing_error_classification_avoids_overloaded_copy(direct_module_r4):
    verdict = direct_module_r4.classify_api_error(
        direct_module_r4.DevinCLIMissingError("Devin CLI 'devin' was not found.")
    )
    assert verdict is not None
    assert verdict["reason"] == "unknown"
    assert verdict["reason"] != "overloaded"
    assert verdict["retryable"] is False
    assert verdict["should_fallback"] is True


def test_hermes_cli_missing_classification_is_nonretryable_and_keeps_message(
    hermes_root, tmp_path, monkeypatch
):
    _load_real_hermes_direct(hermes_root, tmp_path, monkeypatch)
    import providers
    from agent.error_classifier import RETRYABLE_CLIENT_REASONS, classify_api_error
    from agent.turn_failure_copy import nonretryable_copy

    profile = providers.get_provider_profile("devin-direct")
    err_mod = sys.modules[profile.classify_api_error.__module__]
    err = err_mod.DevinCLIMissingError(
        "Devin CLI 'devin' was not found. Install it from https://cli.devin.ai/install.sh"
    )
    classified = classify_api_error(err, provider="devin-direct", model="swe-2.1")
    assert classified.retryable is False
    assert classified.should_fallback is True
    assert classified.reason not in RETRYABLE_CLIENT_REASONS
    copy = nonretryable_copy(
        classified,
        provider="devin-direct",
        model="swe-2.1",
        summary=str(err),
    )
    assert "cli.devin.ai/install.sh" in copy
    assert "overloaded" not in copy.lower()


# --- 4. install.sh safe backup-and-restore (Astra Low) -----------------------------------


def test_install_sh_syntax_is_valid():
    proc = subprocess.run(["bash", "-n", str(INSTALL_SH)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_install_sh_restores_existing_plugin_when_staging_move_fails(tmp_path):
    hermes_home = tmp_path / "hermes-home"
    plugin_target = hermes_home / "plugins" / "model-providers" / "devin-direct"
    plugin_target.mkdir(parents=True)
    sentinel = plugin_target / "sentinel.txt"
    sentinel.write_text("existing-plugin-must-survive\n", encoding="utf-8")

    # Fake devin binary that reports authenticated.
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    fake_devin = fake_bin / "devin"
    fake_devin.write_text("#!/usr/bin/env bash\necho 'Logged in as tester'\n", encoding="utf-8")
    fake_devin.chmod(0o755)

    # Wrapper `mv` that fails ONLY when moving the staging directory onto $plugin_target,
    # while allowing moving $plugin_target to backup AND restoring backup -> $plugin_target.
    real_mv = shutil.which("mv")
    assert real_mv
    fake_mv = fake_bin / "mv"
    fake_mv.write_text(
        f"""#!/usr/bin/env bash
src="$1"
dst="$2"
if [[ "$dst" == "{plugin_target}" && "$(basename "$src")" == .devin-direct.* ]]; then
  echo "simulated mv failure" >&2
  exit 1
fi
exec "{real_mv}" "$@"
""",
        encoding="utf-8",
    )
    fake_mv.chmod(stat.S_IRWXU)

    env = dict(os.environ)
    env["HERMES_HOME"] = str(hermes_home)
    env["HERMES_DEVIN_DIRECT_COMMAND"] = str(fake_devin)
    env["PATH"] = f"{fake_bin}{os.pathsep}{env.get('PATH', '')}"

    proc = subprocess.run(
        ["bash", str(INSTALL_SH), "--direct"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode != 0
    assert sentinel.is_file()
    assert sentinel.read_text(encoding="utf-8") == "existing-plugin-must-survive\n"

    # No stray backup or staging temp directories left behind.
    parent_entries = [p.name for p in plugin_target.parent.iterdir()]
    assert parent_entries == ["devin-direct"]


def test_install_sh_cleanly_replaces_existing_plugin_on_success(tmp_path):
    hermes_home = tmp_path / "hermes-home"
    plugin_target = hermes_home / "plugins" / "model-providers" / "devin-direct"
    plugin_target.mkdir(parents=True)
    old_file = plugin_target / "stale.txt"
    old_file.write_text("old\n", encoding="utf-8")

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    fake_devin = fake_bin / "devin"
    fake_devin.write_text("#!/usr/bin/env bash\necho 'Logged in as tester'\n", encoding="utf-8")
    fake_devin.chmod(0o755)

    env = dict(os.environ)
    env["HERMES_HOME"] = str(hermes_home)
    env["HERMES_DEVIN_DIRECT_COMMAND"] = str(fake_devin)

    proc = subprocess.run(
        ["bash", str(INSTALL_SH), "--direct"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert not old_file.exists()
    assert (plugin_target / "__init__.py").is_file()
    assert (plugin_target / "errors.py").is_file()
    parent_entries = [p.name for p in plugin_target.parent.iterdir()]
    assert parent_entries == ["devin-direct"]


def test_install_sh_preserves_backup_and_reports_path_when_rollback_also_fails(tmp_path):
    hermes_home = tmp_path / "hermes-home"
    plugin_target = hermes_home / "plugins" / "model-providers" / "devin-direct"
    plugin_target.mkdir(parents=True)
    (plugin_target / "__init__.py").write_text("# WORKING_BACKUP_SENTINEL\n", encoding="utf-8")

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    fake_devin = fake_bin / "devin"
    fake_devin.write_text("#!/usr/bin/env bash\necho 'Logged in as tester'\n", encoding="utf-8")
    fake_devin.chmod(0o755)

    # First `mv` (target -> backup) succeeds; second (staging -> target) AND third (backup -> target) both fail!
    real_mv = shutil.which("mv") or "/bin/mv"
    mv_counter = tmp_path / "mv-count"
    fake_mv = fake_bin / "mv"
    fake_mv.write_text(
        f"#!/usr/bin/env bash\n"
        f"count=0\n"
        f"[[ -f '{mv_counter}' ]] && count=$(cat '{mv_counter}')\n"
        f"count=$((count + 1))\n"
        f"printf '%s' \"$count\" > '{mv_counter}'\n"
        f"if [[ \"$count\" -ge 2 ]]; then\n"
        f"  echo 'simulated mv failure' >&2\n"
        f"  exit 1\n"
        f"fi\n"
        f"exec '{real_mv}' \"$@\"\n",
        encoding="utf-8",
    )
    fake_mv.chmod(0o755)

    env = dict(os.environ)
    env["HERMES_HOME"] = str(hermes_home)
    env["HERMES_DEVIN_DIRECT_COMMAND"] = str(fake_devin)
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"

    proc = subprocess.run(
        ["bash", str(INSTALL_SH), "--direct"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode != 0
    assert "rollback failed" in proc.stderr
    assert "preserved at" in proc.stderr
    # Backup directory MUST still exist with the original working plugin intact.
    bak_dirs = [p for p in plugin_target.parent.iterdir() if ".devin-direct.bak." in p.name]
    assert len(bak_dirs) == 1
    preserved_init = bak_dirs[0] / "devin-direct" / "__init__.py"
    assert preserved_init.is_file()
    assert "WORKING_BACKUP_SENTINEL" in preserved_init.read_text(encoding="utf-8")
