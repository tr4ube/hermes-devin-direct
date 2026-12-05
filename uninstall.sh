#!/usr/bin/env bash
set -euo pipefail

hermes_root="${HERMES_HOME:-$HOME/.hermes}"
provider="devin-acp"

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
      [[ $# -ge 2 ]] || { echo "Usage: uninstall.sh [--direct | --acp | --all | --provider <devin-acp|devin-direct|all>]" >&2; exit 2; }
      provider="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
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

remove_one() {
  local name="$1"
  local plugin_target="$hermes_root/plugins/model-providers/$name"
  if [[ -d "$plugin_target" ]]; then
    rm -rf "$plugin_target"
    echo "Removed $plugin_target"
  else
    echo "Provider $name is not installed."
  fi
}

if [[ "$provider" == "devin-acp" || "$provider" == "all" ]]; then
  remove_one "devin-acp"
fi
if [[ "$provider" == "devin-direct" || "$provider" == "all" ]]; then
  remove_one "devin-direct"
fi
