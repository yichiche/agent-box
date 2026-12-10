#!/usr/bin/env bash
# One-time setup after cloning agent-box on a new machine. The directory you
# cloned into becomes HOST_HOME (the root path) — nothing is hardcoded.
set -uo pipefail
DIR="$(cd "$(dirname "$0")" && pwd -P)"
cd "$DIR"

# Record the root path: exports HOST_HOME / AGENT_BOX_DIR, links ~/agent-box
bash "$DIR/root-env.sh"

# Initialize submodules and activate local git hooks
git submodule update --init
git config core.hooksPath .githooks
git config submodule.recurse true
chmod +x .githooks/*

# Link skills into Claude Code and Codex (one symlink per skill)
bash "$DIR/skills/sync-to-agents.sh"

# Symlink workflows into Claude Code config
WORKFLOWS_SRC="$DIR/workflow"
WORKFLOWS_DST="$HOME/.claude/workflows"
mkdir -p "$HOME/.claude"
if [ -L "$WORKFLOWS_DST" ]; then
    echo "Workflows symlink already exists: $WORKFLOWS_DST -> $(readlink "$WORKFLOWS_DST")"
elif [ -d "$WORKFLOWS_DST" ]; then
    echo "Warning: $WORKFLOWS_DST is a directory (not a symlink). Back it up and re-run, or manually replace with:"
    echo "  rm -rf $WORKFLOWS_DST && ln -s $WORKFLOWS_SRC $WORKFLOWS_DST"
else
    ln -s "$WORKFLOWS_SRC" "$WORKFLOWS_DST"
    echo "Workflows symlinked: $WORKFLOWS_DST -> $WORKFLOWS_SRC"
fi

echo "Setup complete: root path recorded, submodules initialized, git hooks activated, skills linked, workflows linked."
echo "Open a new shell (or: source ~/.bashrc) to pick up HOST_HOME / AGENT_BOX_DIR."
echo "Containers: mount the root at the same path, e.g. -v \"$(dirname "$DIR"):$(dirname "$DIR")\""
