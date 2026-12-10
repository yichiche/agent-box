#!/usr/bin/env bash
# agent-box/gh-setup.sh — runs on Docker container launch (container-dep.sh) and
# from gh-host-login.sh on the host.
#
# What it does (idempotent):
#   1. Installs `gh` (pinned version) to ${HOST_HOME}/bin/gh so the binary is
#      persistent across container destroy / re-create — host-mounted, downloaded once.
#   2. Points gh at the shared, host-owned login in ${HOST_HOME}/.gh and git at the
#      shared ${HOST_HOME}/.gitconfig. It never runs `gh auth login`: every login
#      mints a new OAuth token, and GitHub keeps only the 10 newest per user/app/scope,
#      so logging in per container silently revoked the tokens of older containers.
#      Log in once per machine on the host instead: bash gh-host-login.sh
#   3. Writes a managed block at the *start* of ~/.bashrc (prepend) so
#      `source ~/.bashrc` in non-interactive bash (e.g. docker bash -c init) still
#      adds PATH before Debian's "if not interactive, return" guard.
#      Does NOT export GH_TOKEN — that env var overrides the stored login.
#
# Usage:
#   - Container init (container-dep.sh): bash .../gh-setup.sh
#   - Existing shell (immediate gh): source .../gh-setup.sh

set -euo pipefail

# True when sourced (e.g. `source gh-setup.sh`), false when executed as a subprocess.
_GH_SETUP_SOURCED=false
if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
  _GH_SETUP_SOURCED=true
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

GH_VERSION="${GH_VERSION:-2.62.0}"
GH_BIN_DIR="${HOST_HOME}/bin"
GH_BIN="${GH_BIN_DIR}/gh"
GH_URL="https://github.com/cli/cli/releases/download/v${GH_VERSION}/gh_${GH_VERSION}_linux_amd64.tar.gz"
GH_HOST="${GH_HOST:-github.com}"
GH_CONFIG_DIR="${GH_CONFIG_DIR:-${AGENT_BOX_GH_CONFIG_DIR}}"
GIT_CONFIG_GLOBAL="${GIT_CONFIG_GLOBAL:-${AGENT_BOX_GITCONFIG}}"

echo "[gh-setup] start"

_gh_apply_shell_env() {
  case ":$PATH:" in
    *":${GH_BIN_DIR}:"*) ;;
    *) export PATH="${GH_BIN_DIR}:$PATH" ;;
  esac
  export GH_CONFIG_DIR GIT_CONFIG_GLOBAL
  unset GH_TOKEN
}

_gh_link() {
  local link="$1" target="$2"
  [ "$(readlink -f "$link" 2>/dev/null)" = "$(readlink -f "$target")" ] && return 0
  if [ -d "$link" ] && [ ! -L "$link" ]; then
    echo "[gh-setup] $link is a real directory — left alone"
    return 0
  fi
  if [ -f "$link" ] && [ ! -L "$link" ]; then
    mv "$link" "${link}.bak-agent-box"
    echo "[gh-setup] moved old $link to ${link}.bak-agent-box"
  fi
  mkdir -p "$(dirname "$link")"
  ln -sfn "$target" "$link"
  echo "[gh-setup] linked $link -> $target"
}

_gh_link_defaults() {
  # Non-interactive shells (agents via `docker exec bash -c`) never read
  # ~/.bashrc, so they only see the default locations. Point those at the
  # shared host files; git writes through the symlink to the target.
  _gh_link "${HOME}/.config/gh" "$GH_CONFIG_DIR"
  _gh_link "${HOME}/.gitconfig" "$GIT_CONFIG_GLOBAL"
}

_gh_fix_credential_helper() {
  # `gh auth login --git-protocol https` writes the git credential helper
  # itself, as a bare `!<abs-path>/gh auth git-credential` with no environment.
  # That is right for gh's default config location and wrong for ours: any git
  # run by a process that did not export GH_CONFIG_DIR invoked the helper
  # blind, got nothing back, and died with
  #
  #   fatal: could not read Username for 'https://github.com'
  #
  # Pin the helper with its own environment so it depends on no shell init.
  local host helper want
  helper="!GH_CONFIG_DIR=${GH_CONFIG_DIR} GH_TOKEN= ${GH_BIN} auth git-credential"
  want="$(printf '\n%s' "$helper")"
  for host in "https://${GH_HOST}" "https://gist.${GH_HOST}"; do
    [ "$(git config --global --get-all "credential.${host}.helper" 2>/dev/null)" = "$want" ] && continue
    git config --global --unset-all "credential.${host}.helper" 2>/dev/null || true
    # Empty value first, so a helper inherited from /etc/gitconfig cannot also
    # answer and win. Same convention gh itself uses.
    git config --global --add "credential.${host}.helper" ""
    git config --global --add "credential.${host}.helper" "$helper"
  done
  echo "[gh-setup] credential helper pinned to GH_CONFIG_DIR=${GH_CONFIG_DIR} in ${GIT_CONFIG_GLOBAL}"
}

# ---------------------------------------------------------------------------
# 1) Install gh persistently to ${HOST_HOME}/bin/gh
# ---------------------------------------------------------------------------
if [ -x "$GH_BIN" ]; then
  echo "[gh-setup] gh already at $GH_BIN ($("$GH_BIN" --version | head -1))"
else
  mkdir -p "$GH_BIN_DIR"
  tmp="$(mktemp -d)"
  echo "[gh-setup] downloading gh v${GH_VERSION}"
  curl -fsSL "$GH_URL" -o "$tmp/gh.tar.gz"
  tar -xzf "$tmp/gh.tar.gz" -C "$tmp"
  cp "$tmp/gh_${GH_VERSION}_linux_amd64/bin/gh" "$GH_BIN"
  chmod +x "$GH_BIN"
  rm -rf "$tmp"
  echo "[gh-setup] installed $GH_BIN"
fi

# ---------------------------------------------------------------------------
# 2) Managed PATH block at start of ~/.bashrc
#    Inside docker, $HOME is typically /root; on host it's the user home.
# ---------------------------------------------------------------------------
BASHRC="${HOME}/.bashrc"
MARKER_BEGIN="# >>> gh-setup (agent-box managed) >>>"
MARKER_END="# <<< gh-setup (agent-box managed) <<<"

_gh_remove_bashrc_block() {
  if [ -f "$BASHRC" ] && grep -qF "$MARKER_BEGIN" "$BASHRC"; then
    local tmp="${BASHRC}.gh-setup.tmp"
    awk -v begin="$MARKER_BEGIN" -v end="$MARKER_END" '
      $0 == begin { skip=1; next }
      $0 == end { skip=0; next }
      !skip { print }
    ' "$BASHRC" >"$tmp" && mv "$tmp" "$BASHRC"
  fi
}

_gh_write_bashrc_block() {
  _gh_remove_bashrc_block
  mkdir -p "$(dirname "$BASHRC")"
  [ -f "$BASHRC" ] || touch "$BASHRC"
  local tmp="${BASHRC}.gh-setup.tmp"
  {
    echo "${MARKER_BEGIN}"
    echo "# Managed by agent-box/gh-setup.sh — do not edit between these markers."
    echo "# Prepended so \`source ~/.bashrc\` applies PATH even in non-interactive bash (e.g. docker init)."
    echo "# GitHub login and global git config are shared with the host (gh-host-login.sh)."
    echo "export PATH=\"${GH_BIN_DIR}:\$PATH\""
    echo "export GH_CONFIG_DIR=\"${GH_CONFIG_DIR}\""
    echo "export GIT_CONFIG_GLOBAL=\"${GIT_CONFIG_GLOBAL}\""
    echo "unset GH_TOKEN"
    echo "${MARKER_END}"
    echo ""
    cat "$BASHRC"
  } >"$tmp" && mv "$tmp" "$BASHRC"
  echo "[gh-setup] wrote managed block to start of $BASHRC"
}

_gh_write_bashrc_block

# ---------------------------------------------------------------------------
# 3) Shared login + git config, then verify (non-fatal)
# ---------------------------------------------------------------------------
_gh_apply_shell_env
mkdir -p "$GH_CONFIG_DIR"
chmod 700 "$GH_CONFIG_DIR"
touch "$GIT_CONFIG_GLOBAL"
_gh_link_defaults || echo "[gh-setup] could not link default gh/git config (non-fatal)"
_gh_fix_credential_helper || echo "[gh-setup] could not pin credential helper (non-fatal)"
agent_box_own "$GH_CONFIG_DIR" "$GIT_CONFIG_GLOBAL"

_gh_rc=0
if gh auth status -h "$GH_HOST" >/dev/null 2>&1; then
  echo "[gh-setup] verified: gh auth status OK (${GH_HOST}, shared login in ${GH_CONFIG_DIR})"
else
  echo "[gh-setup] NOT logged in to ${GH_HOST}. Log in once on the HOST (not in a container):"
  echo "[gh-setup]   bash ${SCRIPT_DIR}/gh-host-login.sh"
  _gh_rc=1
fi

if "$_GH_SETUP_SOURCED"; then
  echo "[gh-setup] finished (current shell ready — try: gh auth status)"
  return "$_gh_rc"
fi
echo "[gh-setup] finished"
exit "$_gh_rc"
