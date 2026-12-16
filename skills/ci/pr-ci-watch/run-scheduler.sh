#!/usr/bin/env bash
# Resident scheduler for pr-ci-watch, for hosts/containers with no crontab.
#
# Claude's own cron (CronCreate) only fires while a REPL is open and idle and
# dies after 7 days. This loop lives in the shell instead, so sweeps keep
# running with no Claude session attached. Each tick is a headless
# `claude -p` turn via cron-claude-sweep.sh, so red PRs still get /ci-analysis.
#
#   run-scheduler.sh start   start in the background (idempotent)
#   run-scheduler.sh stop
#   run-scheduler.sh status
#
# high    every 2h at :23   (even UTC hours)
# regular daily 09:17 Taipei (01:17 UTC)
#
# It runs under whatever Claude auth the shell has. In a container that must be
# the API-key setup (claude-container-auth.sh), never the personal subscription.
# A container restart kills the loop; run `start` again.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${PR_CI_WATCH_DIR:-${AGENT_SCRATCH_DIR:-$(dirname "$(dirname "$(dirname "$(dirname "$HERE")")")")/agent-scratch}/pr-ci-watch}"
PIDFILE="$LOG_DIR/scheduler.pid"
LOG="$LOG_DIR/scheduler.log"
mkdir -p "$LOG_DIR"

loop() {
  echo "scheduler up pid=$$ $(date -u +%FT%TZ)" >>"$LOG"
  while true; do
    read -r h m < <(date -u +"%-H %-M")
    if [ "$m" = 23 ] && [ $((h % 2)) = 0 ]; then
      echo "$(date -u +%FT%TZ) fire high" >>"$LOG"
      "$HERE/cron-claude-sweep.sh" high >/dev/null 2>&1 &
    fi
    if [ "$h" = 1 ] && [ "$m" = 17 ]; then
      echo "$(date -u +%FT%TZ) fire regular" >>"$LOG"
      "$HERE/cron-claude-sweep.sh" regular >/dev/null 2>&1 &
    fi
    # Wake just after the next minute boundary so a tick is never skipped.
    sleep $((61 - $(date -u +%-S)))
  done
}

running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

case "${1:-status}" in
  __loop) loop ;;
  start)
    if running; then echo "already running (pid $(cat "$PIDFILE"))"; exit 0; fi
    (setsid nohup "$0" __loop </dev/null >/dev/null 2>&1 & echo $! >"$PIDFILE")
    sleep 1
    running && echo "started (pid $(cat "$PIDFILE")), log: $LOG" || { echo "failed to start" >&2; exit 1; }
    # The "tagged me on GitHub" poller lives and dies with the scheduler.
    python3 "$HERE/mentions.py" start || true
    ;;
  stop)
    if running; then kill "$(cat "$PIDFILE")" && echo "stopped"; else echo "not running"; fi
    rm -f "$PIDFILE"
    python3 "$HERE/mentions.py" stop || true
    ;;
  status)
    if running; then echo "running (pid $(cat "$PIDFILE"))"; tail -3 "$LOG"; else echo "not running"; fi
    ;;
  *) echo "usage: $0 start|stop|status" >&2; exit 2 ;;
esac
