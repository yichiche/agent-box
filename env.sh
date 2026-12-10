# env.sh — source this from any agent-box script
# The clone location defines the root: HOST_HOME is whatever directory agent-box
# was cloned into. -P resolves the ~/agent-box symlink (root-env.sh) to the real path.
AGENT_BOX_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
HOST_HOME="${AGENT_BOX_HOST_HOME:-$(dirname "$AGENT_BOX_DIR")}"
export AGENT_BOX_DIR HOST_HOME

# Default homes for agent-CREATED files — keep $HOST_HOME root clean.
#   AGENT_SCRATCH_DIR — ad-hoc scripts / logs / reports the agent writes (summarize_*.py,
#                       *_driver.sh, tmp_*.log, *_report.md, one-off analysis). NEVER $HOME root.
#   AGENT_RUNS_DIR    — structured run outputs (traces, sweeps) already organized per model.
# Canonical, human-owned files (e.g. ~/run_*.sh model scripts) stay at $HOST_HOME.
AGENT_SCRATCH_DIR="${AGENT_SCRATCH_DIR:-$HOST_HOME/agent-scratch}"
AGENT_RUNS_DIR="${AGENT_RUNS_DIR:-$HOST_HOME/agent-runs}"
export AGENT_SCRATCH_DIR AGENT_RUNS_DIR

# GitHub auth + global git config are shared by the host and every container:
# one `gh auth login` per machine (gh-host-login.sh), never one per container.
AGENT_BOX_GH_CONFIG_DIR="$HOST_HOME/.gh"
AGENT_BOX_GITCONFIG="$HOST_HOME/.gitconfig"

# Containers run as root and git/gh rewrite files via rename, which leaves them
# root-owned and unreadable for the host user. Hand them back after writing.
agent_box_own() {
  [ "$(id -u)" = 0 ] || return 0
  local owner
  owner="$(stat -c '%u:%g' "$HOST_HOME")"
  [ "${owner%%:*}" = 0 ] && return 0
  chown -R "$owner" "$@" 2>/dev/null || true
}

# Jira REST creds (amd.atlassian.net) for track_jira.py --fetch / discover.js jira source.
# File holds `export JIRA_EMAIL=... JIRA_API_TOKEN=...`; keep it chmod 600.
if [ -z "${JIRA_API_TOKEN:-}" ] && [ -f "$HOST_HOME/.jira_credentials" ] \
   && ! grep -q "REPLACE_WITH" "$HOST_HOME/.jira_credentials"; then
  . "$HOST_HOME/.jira_credentials"
fi
