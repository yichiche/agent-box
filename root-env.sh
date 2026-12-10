#!/usr/bin/env bash
# agent-box/root-env.sh — record where agent-box lives on this machine (idempotent).
#
# The clone location is the only source of truth: AGENT_BOX_DIR is this repo,
# HOST_HOME is its parent (see env.sh). Nothing in agent-box hardcodes either.
# This script makes that location reachable from shells and docs:
#   1. ~/.bashrc managed block exporting HOST_HOME and AGENT_BOX_DIR.
#   2. ~/agent-box -> AGENT_BOX_DIR when the clone is not already there
#      (containers, where HOME=/root, or a clone outside $HOME). Docs and
#      skills therefore write paths as ~/agent-box/... and work everywhere.
#
# Run by setup-hooks.sh on the host and by container-dep.sh in containers.
# Containers must mount HOST_HOME at the same path (-v "$HOST_HOME:$HOST_HOME")
# so absolute paths written into shared files (e.g. ~/.gitconfig) hold on both sides.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/env.sh"

link="${HOME}/agent-box"
if [ "$(readlink -f "$link" 2>/dev/null)" != "$AGENT_BOX_DIR" ]; then
  if [ -e "$link" ] && [ ! -L "$link" ]; then
    echo "[root-env] WARNING: $link exists and is not agent-box — ~/agent-box paths in docs will not resolve here"
  else
    ln -sfn "$AGENT_BOX_DIR" "$link"
    echo "[root-env] linked $link -> $AGENT_BOX_DIR"
  fi
fi

BASHRC="${HOME}/.bashrc"
MARKER_BEGIN="# >>> agent-box root (agent-box managed) >>>"
MARKER_END="# <<< agent-box root (agent-box managed) <<<"
touch "$BASHRC"
tmp="${BASHRC}.root-env.tmp"
{
  echo "$MARKER_BEGIN"
  echo "# Managed by agent-box/root-env.sh — do not edit between these markers."
  echo "export HOST_HOME=\"${HOST_HOME}\""
  echo "export AGENT_BOX_DIR=\"${AGENT_BOX_DIR}\""
  echo "$MARKER_END"
  awk -v begin="$MARKER_BEGIN" -v end="$MARKER_END" '
    $0 == begin { skip=1; next }
    $0 == end { skip=0; next }
    !skip { print }
  ' "$BASHRC"
} >"$tmp" && mv "$tmp" "$BASHRC"
echo "[root-env] HOST_HOME=${HOST_HOME}  AGENT_BOX_DIR=${AGENT_BOX_DIR}  (exported in $BASHRC)"
