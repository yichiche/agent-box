#!/usr/bin/env bash
# Install the global identity guard for THIS environment (idempotent).
# Applies to every git repo here (including aiter/sglang you don't maintain) via
# core.hooksPath, and sets the required identity. Writes the global config shared
# by the host and every container (${HOST_HOME}/.gitconfig via GIT_CONFIG_GLOBAL),
# so it survives container destroy / re-create.
set -euo pipefail
AGENT_BOX="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$AGENT_BOX/env.sh"
export GIT_CONFIG_GLOBAL="${GIT_CONFIG_GLOBAL:-$AGENT_BOX_GITCONFIG}"
DIR="$AGENT_BOX/.githooks-global"

_set() {
  [ "$(git config --global --get "$1" 2>/dev/null)" = "$2" ] || git config --global "$1" "$2"
}
_set core.hooksPath "$DIR"
_set user.name  "jacky.cheng"
_set user.email "yichiche@amd.com"
agent_box_own "$GIT_CONFIG_GLOBAL"
echo "OK: core.hooksPath=$DIR  (in $GIT_CONFIG_GLOBAL)"
echo "OK: global identity = jacky.cheng <yichiche@amd.com>"
echo "NOTE: agent-box keeps its own repo-local .githooks (local overrides global)."
