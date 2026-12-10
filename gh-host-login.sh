#!/usr/bin/env bash
# agent-box/gh-host-login.sh — run ONCE per machine, on the host, as yourself.
#
# Sets up the single GitHub login that the host (Cursor, host shells) and every
# container on this machine share:
#   - ${HOST_HOME}/.gh       gh login (OAuth token), owned by you, mode 700
#   - ${HOST_HOME}/.gitconfig identity guard + credential helper pointing at it
# Containers pick both up through the bind-mounted home (gh-setup.sh symlinks
# /root/.config/gh and /root/.gitconfig to them), so they never log in themselves.
#
# Your home must stay mode 700: on a shared host that is what keeps other users
# from reading the token. sudo users and docker-group members can still read it.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

if [ -f /.dockerenv ] || [ "$(id -u)" = 0 ]; then
  echo "gh-host-login: run this on the host as your own user, not as root / in a container." >&2
  exit 1
fi

GH_BIN="${HOST_HOME}/bin/gh"
export GH_CONFIG_DIR="$AGENT_BOX_GH_CONFIG_DIR"
export GIT_CONFIG_GLOBAL="$AGENT_BOX_GITCONFIG"
unset GH_TOKEN

me="$(id -u):$(id -g)"
for p in "$GH_CONFIG_DIR" "$GIT_CONFIG_GLOBAL"; do
  if [ -e "$p" ] && [ -n "$(find "$p" ! -user "$(id -u)" -print -quit)" ]; then
    echo "gh-host-login: $p has files written by container root — taking ownership (sudo)"
    sudo chown -R "$me" "$p"
  fi
done

home_mode="$(stat -c %a "$HOST_HOME")"
if [ "${home_mode: -2}" != "00" ]; then
  echo "gh-host-login: WARNING $HOST_HOME is mode $home_mode — other users can reach your token."
  echo "gh-host-login:   fix with: chmod 700 $HOST_HOME"
fi

# Installs gh, pins the credential helper, writes the ~/.bashrc block.
bash "${SCRIPT_DIR}/gh-setup.sh" || true

if "$GH_BIN" auth status -h github.com >/dev/null 2>&1; then
  echo "gh-host-login: already logged in — reusing the existing token"
else
  "$GH_BIN" auth login --hostname github.com --git-protocol https --web
  # `gh auth login` rewrites the credential helper without GH_CONFIG_DIR; re-pin it.
  bash "${SCRIPT_DIR}/gh-setup.sh"
fi

bash "${SCRIPT_DIR}/setup-global-identity-guard.sh"
chmod 700 "$GH_CONFIG_DIR"
chmod 600 "$GH_CONFIG_DIR"/*.yml "$GIT_CONFIG_GLOBAL" 2>/dev/null || true

"$GH_BIN" auth status -h github.com
echo "gh-host-login: done. New containers (run_docker.sh) and Cursor on this host share this login."
