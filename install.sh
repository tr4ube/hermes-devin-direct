#!/usr/bin/env bash
set -euo pipefail

repository="raffr85/hermes-devin-acp"
version="${HERMES_DEVIN_ACP_VERSION:-v0.3.2}"
hermes_root="${HERMES_HOME:-$HOME/.hermes}"
hermes_agent="${HERMES_AGENT_ROOT:-$hermes_root/hermes-agent}"
plugin_parent="$hermes_root/plugins/model-providers"
devin_cmd="${HERMES_DEVIN_DIRECT_COMMAND:-${HERMES_DEVIN_ACP_COMMAND:-${DEVIN_CLI_PATH:-devin}}}"
provider="devin-acp"

usage() {
  cat <<'EOF'
Usage: install.sh [--direct | --acp | --all | --provider <devin-acp|devin-direct|all>]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --direct)
      provider="devin-direct"
      shift
      ;;
    --acp)
      provider="devin-acp"
      shift
      ;;
    --all)
      provider="all"
      shift
      ;;
    --provider)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      provider="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'Unknown option: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$provider" in
  devin-acp|devin-direct|all) ;;
  *)
    printf 'Unsupported provider: %s (expected devin-acp, devin-direct, or all)\n' "$provider" >&2
    exit 2
    ;;
esac

script_dir=""
if script_dir="$(cd "$(dirname "${BASH_SOURCE[0]:-.}")" 2>/dev/null && pwd)"; then
  :
fi
staging=""
backup_dir=""
backup_target=""
backup_entry=""

cleanup() {
  local restore_failed=0
  if [[ -n "$backup_entry" && ( -e "$backup_entry" || -L "$backup_entry" ) && -n "$backup_target" && ! -e "$backup_target" && ! -L "$backup_target" ]]; then
    if ! mv "$backup_entry" "$backup_target"; then
      restore_failed=1
      printf 'hermes-devin: warning: failed to restore backup to %s; preserved at %s\n' "$backup_target" "$backup_entry" >&2
    fi
  fi
  if [[ "$restore_failed" == 0 && -n "$backup_dir" && -d "$backup_dir" ]]; then
    rm -rf -- "$backup_dir"
  fi
  if [[ -n "$staging" && -d "$staging" ]]; then
    rm -rf -- "$staging"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

fail() {
  printf 'hermes-devin: %s\n' "$1" >&2
  exit 1
}

warn() {
  printf 'hermes-devin: warning: %s\n' "$1" >&2
}

command -v "$devin_cmd" >/dev/null 2>&1 || fail "Devin CLI '$devin_cmd' was not found. Install it from https://cli.devin.ai/install.sh"

# `devin auth status` exits 0 when logged out; the verdict is in its output.
auth_output="$("$devin_cmd" auth status 2>&1 || true)"
if [[ -z "$auth_output" ]] || printf '%s' "$auth_output" | grep -qiE 'not logged in|not authenticated|auth login'; then
  warn "Devin CLI is not authenticated. Run: $devin_cmd auth login"
fi

install_one() {
  local target_name="$1"
  local display_name="$2"
  shift 2
  local plugin_files=("$@")
  local plugin_target="$plugin_parent/$target_name"
  local local_source="$script_dir/hermes_plugin/$target_name"

  if [[ "$target_name" == "devin-acp" ]]; then
    local min_hermes_release="v0.23.2"
    if [[ -d "$hermes_agent" ]]; then
      local profile_contract="$hermes_agent/providers/base.py"
      local acp_client="$hermes_agent/agent/acp_client.py"
      if ! grep -qs "login_args:" "$profile_contract" || ! grep -qs "^class ACPClient" "$acp_client" \
        || ! grep -qs "auth_required_hint:" "$acp_client"; then
        fail "Hermes Agent at $hermes_agent is older than $min_hermes_release, which devin-acp requires. Run: hermes update"
      fi
    else
      warn "Hermes Agent checkout not found at $hermes_agent; skipping contract check (requires Hermes >= $min_hermes_release)."
    fi
  else
    if [[ -d "$hermes_agent" ]]; then
      local profile_contract="$hermes_agent/providers/base.py"
      if ! grep -qs "def create_client" "$profile_contract"; then
        fail "Hermes Agent at $hermes_agent is missing ProviderProfile.create_client, which devin-direct requires."
      fi
    fi
  fi

  mkdir -p "$plugin_parent"
  staging="$(mktemp -d "$plugin_parent/.${target_name}.XXXXXX")"

  local local_complete=1
  for file in "${plugin_files[@]}"; do
    [[ -f "$local_source/$file" ]] || local_complete=0
  done

  if [[ "$local_complete" == 1 ]]; then
    for file in "${plugin_files[@]}"; do
      cp "$local_source/$file" "$staging/"
    done
  elif [[ "$target_name" == "devin-acp" ]]; then
    command -v curl >/dev/null 2>&1 || fail "curl is required for remote installation"
    local base_url="https://raw.githubusercontent.com/$repository/$version/hermes_plugin/$target_name"
    for file in "${plugin_files[@]}"; do
      curl --fail --silent --show-error --location "$base_url/$file" --output "$staging/$file"
    done
  else
    fail "Local source files for $target_name were not found at $local_source"
  fi

  for file in "${plugin_files[@]}"; do
    [[ -s "$staging/$file" ]] || fail "Plugin file $file is missing or empty"
  done
  if command -v python3 >/dev/null 2>&1; then
    for file in "${plugin_files[@]}"; do
      if [[ "$file" == *.py ]]; then
        python3 -c 'import ast, sys; ast.parse(open(sys.argv[1], encoding="utf-8").read())' "$staging/$file" \
          || fail "Plugin module $file does not parse with $(command -v python3)"
      fi
    done
  fi

  if [[ -e "$plugin_target" || -L "$plugin_target" ]]; then
    backup_dir="$(mktemp -d "$plugin_parent/.${target_name}.bak.XXXXXX")"
    backup_target="$plugin_target"
    backup_entry="$backup_dir/$target_name"
    mv "$plugin_target" "$backup_entry"
  fi

  if ! mv "$staging" "$plugin_target"; then
    local saved_backup="$backup_entry"
    if [[ -n "$backup_entry" && ( -e "$backup_entry" || -L "$backup_entry" ) && ! -e "$plugin_target" && ! -L "$plugin_target" ]]; then
      if mv "$backup_entry" "$plugin_target"; then
        backup_entry=""
        backup_target=""
        if [[ -n "$backup_dir" && -d "$backup_dir" ]]; then
          rm -rf -- "$backup_dir"
        fi
        backup_dir=""
        fail "Failed to install $target_name into $plugin_target (restored previous installation)"
      else
        # Preserve backup_dir untouched so the user can recover manually.
        backup_entry=""
        backup_target=""
        backup_dir=""
        fail "Failed to install $target_name into $plugin_target and rollback failed; previous plugin preserved at $saved_backup"
      fi
    fi
    backup_entry=""
    backup_target=""
    if [[ -n "$backup_dir" && -d "$backup_dir" ]]; then
      rm -rf -- "$backup_dir"
    fi
    backup_dir=""
    fail "Failed to install $target_name into $plugin_target"
  fi
  staging=""
  backup_entry=""
  backup_target=""
  if [[ -n "$backup_dir" && -d "$backup_dir" ]]; then
    rm -rf -- "$backup_dir"
  fi
  backup_dir=""

  printf 'Installed %s provider at %s\n' "$display_name" "$plugin_target"
  printf 'Restart Hermes and run /model, then pick "%s".\n' "$display_name"
}

if [[ "$provider" == "devin-acp" || "$provider" == "all" ]]; then
  install_one "devin-acp" "Devin Subscription" __init__.py plugin.yaml
fi

if [[ "$provider" == "devin-direct" || "$provider" == "all" ]]; then
  install_one "devin-direct" "Devin Subscription (Direct)" \
    __init__.py client.py errors.py mcp_server.py process_tree.py session.py plugin.yaml README.md
fi
