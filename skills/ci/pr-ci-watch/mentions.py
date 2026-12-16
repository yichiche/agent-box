#!/usr/bin/env python3
"""Who tagged me on a GitHub PR, and an opt-in auto /approve-ci.

Part of pr-ci-watch: the poller writes into the same data dir as the watchlist,
and `dashboard.py` renders `render_mentions_panel()` on its one page — there is
no second dashboard.

    mentions.py start | stop | status     background poller (like run-scheduler.sh)
    mentions.py run [--loop N]            poll in the foreground
    mentions.py run --since ISO           read-only look back: never comments, saves nothing
    mentions.py mode dry|live             what to do with /approve-ci (default: dry)

Files in $DATA_DIR: mentions.json (one entry per tagging comment),
mentions_config.json, mentions_state.json (poll cursor), mentions_status.json,
mentions.log, mentions.pid.

/approve-ci is commented only when the repo and the commenter are allowlisted,
the tag is newer than `max_age_hours`, the PR was not already approved since the
tag, and the mode is `live`. The first run records "now" and ignores older tags.

Comments are read from the repo (`issues/comments` and `pulls/comments`), not
from the notification inbox: that inbox only contains CI activity here, so an
@mention never arrives through it. A comment counts only when its own text tags you.

This is the one place pr-ci-watch posts a comment on the user's request rather
than from a sweep; it runs as its own process, never inside the dashboard.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from watch import DATA_DIR, gh_env, now, parse_ts, tw  # noqa: E402

HERE = Path(__file__).resolve().parent
MENTIONS = DATA_DIR / "mentions.json"
CONFIG = DATA_DIR / "mentions_config.json"
STATE = DATA_DIR / "mentions_state.json"
STATUS = DATA_DIR / "mentions_status.json"
LOG = DATA_DIR / "mentions.log"
PIDFILE = DATA_DIR / "mentions.pid"

DEFAULT_CONFIG = {
    "mode": "dry",  # dry = record + say what it would do; live = post /approve-ci
    "authors": [a.strip() for a in os.environ.get("ALLOWED_AUTHORS", "chuyeh").split(",") if a.strip()],
    "repos": [r.strip() for r in os.environ.get("ALLOWED_REPOS", "sgl-project/sglang").split(",") if r.strip()],
    "max_age_hours": 72,
}
APPROVE_BODY = "/approve-ci"
MENTION_REASONS = {"mention", "team_mention"}
MAX_ATTEMPTS = 3
STALE_POLL = timedelta(minutes=5)
SHOW_ROWS = 20


class GhError(RuntimeError):
    pass


# --- small utils -----------------------------------------------------------


def read_json(path: Path, default):
    """Unlike watch.load(), a bad file here is not fatal to the dashboard."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)  # atomic: the dashboard reads these concurrently


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as fh:
        fh.write(f"{now()} {msg}\n")
    if sys.stdout.isatty():  # in the background, stdout *is* the log file
        print(msg, flush=True)


def config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(read_json(CONFIG, {}))
    return cfg


def set_mode(mode: str) -> None:
    if mode not in ("dry", "live"):
        return
    cfg = config()
    cfg["mode"] = mode
    write_json(CONFIG, cfg)
    log(f"mode set to {mode}")


LOGIN_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")


def update_authors(action: str, name: str) -> str:
    """Add or remove one login in the /approve-ci allowlist; returns a note.

    Only edits mentions_config.json. It applies to tags seen from now on: a tag
    already recorded as "skipped" stays skipped, so adding someone never
    approves old PRs behind your back.
    """
    login = (name or "").strip().lstrip("@").strip()
    if not LOGIN_RE.fullmatch(login):
        return f"'{name}' is not a valid GitHub login"
    cfg = config()
    authors = list(cfg["authors"])
    have = {a.lower(): a for a in authors}
    if action == "add":
        if login.lower() in have:
            return f"@{login} is already allowed"
        authors.append(login)
    elif action == "remove":
        if login.lower() not in have:
            return f"@{login} was not in the list"
        authors = [a for a in authors if a.lower() != login.lower()]
    else:
        return "unknown action"
    cfg["authors"] = authors
    write_json(CONFIG, cfg)
    log(f"allowlist {action} @{login} -> {', '.join(authors) or '(nobody)'}")
    return ""


def gh_json(path: str):
    try:
        proc = subprocess.run(
            ["gh", "api", "-H", "Accept: application/vnd.github+json", path],
            capture_output=True, text=True, env=gh_env(), timeout=60,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        raise GhError(str(e))
    if proc.returncode != 0:
        raise GhError(proc.stderr.strip()[:300] or "gh api failed")
    return json.loads(proc.stdout or "null")


_ME: str | None = None


def my_login() -> str:
    global _ME
    if _ME is None:
        _ME = os.environ.get("PR_CI_WATCH_SELF_LOGIN") or gh_json("/user")["login"]
    return _ME


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def api_path(url: str) -> str | None:
    if "api.github.com" not in (url or ""):
        return None
    return url.split("api.github.com", 1)[1]


def tags_me(body: str, me: str, reason: str) -> bool:
    if re.search(rf"(?<![\w/-])@{re.escape(me)}(?![\w-])", body or "", re.I):
        return True
    return reason == "team_mention" and bool(re.search(r"@[\w.-]+/[\w.-]+", body or ""))


# --- the poller ------------------------------------------------------------


def comments_since(repo: str, since: str) -> list[dict]:
    """Issue comments and review comments updated after `since`."""
    found: list[dict] = []
    for kind in ("issues", "pulls"):
        for page in range(1, 11):
            batch = gh_json(
                f"/repos/{repo}/{kind}/comments?since={since}&per_page=100"
                f"&page={page}&sort=updated&direction=asc"
            )
            if not isinstance(batch, list) or not batch:
                break
            found.extend(batch)
            if len(batch) < 100:
                break
    return found


def entry_from_comment(repo: str, comment: dict, me: str, prs: dict) -> dict | None:
    """A mention record, or None unless this comment itself tags me on a PR."""
    author = (comment.get("user") or {}).get("login") or ""
    body = comment.get("body") or ""
    if not author or author.lower() == me.lower() or not tags_me(body, me, ""):
        return None
    thread = comment.get("issue_url") or comment.get("pull_request_url") or ""
    number = thread.rstrip("/").rsplit("/", 1)[-1]
    if not number.isdigit():
        return None
    if thread not in prs:
        try:
            data = gh_json(api_path(thread) or "")
        except GhError:
            data = {}
        # An issue comment URL points at the issue; only PRs carry pull_request.
        prs[thread] = data if data.get("pull_request") or data.get("merged") is not None else None
        if "/pulls/" in thread:
            prs[thread] = data
    pr = prs.get(thread)
    if not pr:
        return None
    return {
        "repo": repo,
        "pr": int(number),
        "title": pr.get("title", ""),
        "author": author,
        "reason": "mention",
        "snippet": " ".join(body.split())[:240],
        "url": comment.get("html_url") or "",
        "mentioned_at": comment.get("created_at") or comment.get("submitted_at"),
        "recorded_at": now(),
        "auto_state": None,
        "auto_note": "",
        "attempts": 0,
    }


def post_approve(repo: str, pr: int) -> tuple[bool, str]:
    proc = subprocess.run(
        ["gh", "pr", "comment", str(pr), "-R", repo, "--body", APPROVE_BODY],
        capture_output=True, text=True, env=gh_env(), timeout=60,
    )
    return proc.returncode == 0, (proc.stdout if proc.returncode == 0 else proc.stderr).strip()[:300]


def decide(key: str, entry: dict, entries: dict, cfg: dict, dry: bool) -> None:
    """Set auto_state/auto_note; comments only for a live, allowlisted tag."""
    if entry.get("auto_state") in ("approved", "skipped"):
        return
    if entry.get("auto_state") == "failed" and entry.get("attempts", 0) >= MAX_ATTEMPTS:
        return
    repo, pr = entry["repo"], entry["pr"]
    mentioned = parse_ts(entry.get("mentioned_at")) or utc_now()

    def skip(note: str) -> None:
        entry["auto_state"], entry["auto_note"] = "skipped", note

    if repo not in cfg["repos"]:
        return skip(f"{repo} not allowlisted")
    # An empty list means nobody, never "anyone": removing the last name must
    # not turn /approve-ci on for the whole world.
    if entry["author"].lower() not in {a.lower() for a in cfg["authors"]}:
        return skip(f"@{entry['author']} not allowlisted")
    if utc_now() - mentioned > timedelta(hours=float(cfg["max_age_hours"])):
        return skip(f"older than {cfg['max_age_hours']}h")
    for other_key, other in entries.items():
        if other_key != key and other.get("repo") == repo and other.get("pr") == pr:
            done = parse_ts(other.get("approved_at"))
            if done and done >= mentioned:
                return skip(f"already approved {tw(other['approved_at'])}")
    if dry or cfg["mode"] != "live":
        entry["auto_state"], entry["auto_note"] = "dry_run", "would comment /approve-ci"
        return
    ok, message = post_approve(repo, pr)
    entry["attempts"] = entry.get("attempts", 0) + 1
    if ok:
        entry["auto_state"], entry["auto_note"], entry["approved_at"] = "approved", message, now()
        log(f"commented /approve-ci on {repo}#{pr} (tagged by @{entry['author']})")
    else:
        entry["auto_state"], entry["auto_note"] = "failed", message
        log(f"/approve-ci failed on {repo}#{pr}: {message}")


def poll_once(since_override: str | None = None) -> None:
    cfg = config()
    me = my_login()
    state = read_json(STATE, {})
    if since_override is None and not state.get("since"):
        write_json(STATE, {"since": now()})
        write_json(STATUS, {"last_poll": now(), "me": me, "error": "", "pid": os.getpid()})
        log(f"baseline {now()}: older tags are ignored")
        return

    preview = since_override is not None  # read-only look back
    cursor = since_override or state["since"]
    entries = read_json(MENTIONS, {})
    newest = cursor
    prs: dict = {}
    for repo in cfg["repos"]:
        for comment in comments_since(repo, cursor):
            newest = max(newest, comment.get("updated_at") or comment.get("created_at") or cursor)
            key = comment.get("html_url") or str(comment.get("id"))
            if key in entries:
                continue
            entry = entry_from_comment(repo, comment, me, prs)
            if entry:
                entries[key] = entry
                log(f"tagged: {entry['repo']}#{entry['pr']} by @{entry['author']} at {entry['mentioned_at']}")

    for key, entry in entries.items():
        before = entry.get("auto_state")
        decide(key, entry, entries, cfg, dry=preview)
        if entry.get("auto_state") != before and entry["auto_state"] != "approved":
            log(f"  {entry['repo']}#{entry['pr']}: {entry['auto_state']} {entry['auto_note']}")

    if preview:
        print(f"preview only: {len(entries)} tag(s); nothing saved, nothing commented")
        return
    write_json(MENTIONS, entries)
    write_json(STATE, {"since": newest})
    write_json(STATUS, {"last_poll": now(), "me": me, "error": "", "pid": os.getpid()})


def run(loop: int | None, since: str | None) -> None:
    while True:
        try:
            poll_once(since)
        except GhError as e:
            log(f"gh error: {e}")
            prev = read_json(STATUS, {})
            prev.update(error=str(e), last_poll=prev.get("last_poll", ""), pid=os.getpid())
            write_json(STATUS, prev)
            if not loop:
                raise SystemExit(1)
        if not loop or since:
            return
        try:  # the 14-day ledger rides on this process; it never comments
            import tagged
            tagged.refresh_if_due()
        except Exception as e:  # noqa: BLE001 - must not stop the approve poller
            log(f"tagged ledger error: {e}")
        time.sleep(loop)


# --- background control ----------------------------------------------------


def running() -> int | None:
    try:
        pid = int(PIDFILE.read_text().strip())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def cmd_start(interval: int) -> None:
    pid = running()
    if pid:
        print(f"already running (pid {pid})")
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = LOG.open("a")
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "run", "--loop", str(interval)],
        stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True,
    )
    PIDFILE.write_text(str(proc.pid))
    time.sleep(1)
    print(f"started (pid {proc.pid}), mode {config()['mode']}, log: {LOG}")


def cmd_stop() -> None:
    pid = running()
    if pid:
        os.kill(pid, 15)
        print(f"stopped (pid {pid})")
    else:
        print("not running")
    PIDFILE.unlink(missing_ok=True)


def cmd_status() -> None:
    pid = running()
    cfg, st = config(), read_json(STATUS, {})
    print(f"{'running (pid %d)' % pid if pid else 'not running'}; mode={cfg['mode']} "
          f"authors={','.join(cfg['authors']) or '(nobody)'} repos={','.join(cfg['repos'])}")
    print(f"last poll: {tw(st.get('last_poll'))}  error: {st.get('error') or '-'}")


# --- the dashboard panel ---------------------------------------------------


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


def _c(kind: str, text: str) -> str:
    return f'<span style="color:var(--{kind})">{text}</span>'


def _auto_cell(e: dict) -> str:
    state, note = e.get("auto_state"), esc(e.get("auto_note", ""))
    if state == "approved":
        return _c("ok", f"/approve-ci posted {esc(tw(e.get('approved_at')))}")
    if state == "dry_run":
        return _c("warn", "dry run &mdash; would post /approve-ci")
    if state == "failed":
        return _c("bad", f"failed ({e.get('attempts', 0)}x): {note}")
    if state == "skipped":
        return _c("dim", f"skipped: {note}")
    return _c("dim", "pending")


def _ci_cell(e: dict, wl: dict, st: dict) -> str:
    pr = str(e["pr"])
    meta = wl.get(pr)
    if meta and meta.get("repo", e["repo"]) == e["repo"]:
        s = st.get(pr, {})
        bits = [f"<b>watching</b> &middot; {esc(meta.get('track', ''))}"]
        if meta.get("group"):
            bits.append(esc(meta["group"]))
        if s.get("last_action"):
            bits.append(f"action: {esc(s['last_action'])}")
        if s.get("mergeable"):
            bits.append(esc(str(s["mergeable"]).lower()))
        return _c("ok", " &middot; ".join(bits))
    if e["repo"] not in config()["repos"]:
        return _c("dim", "other repo")
    return (
        '<form class="inline" method="post" action="/api/add">'
        f'<input type="hidden" name="ref" value="{esc(pr)}">'
        '<input type="hidden" name="track" value="regular">'
        '<input type="hidden" name="group" value="mentioned">'
        '<button type="submit" title="Add to the watchlist. The scheduled sweeps may then '
        're-run CI or post a conflict notice on this PR.">Watch</button></form>'
    )


def render_mentions_panel(wl: dict, st: dict) -> str:
    entries = sorted(read_json(MENTIONS, {}).values(),
                     key=lambda e: e.get("mentioned_at") or "", reverse=True)
    cfg, status = config(), read_json(STATUS, {})
    at = utc_now()
    live = cfg["mode"] == "live"

    polled = parse_ts(status.get("last_poll"))
    if polled and at - polled < STALE_POLL and not status.get("error"):
        health = _c("ok", f"poller OK &middot; last poll {esc(tw(status['last_poll']))}")
    elif status.get("error"):
        health = _c("bad", f"poller error: {esc(status['error'])}")
    else:
        health = _c("bad", "poller not running &mdash; start it with "
                    '<span class="mono">python3 mentions.py start</span>')

    rows = []
    for e in entries[:SHOW_ROWS]:
        who = esc(e["author"])
        rows.append(
            "<tr>"
            f"<td>{esc(tw(e.get('mentioned_at')))}</td>"
            f'<td><a href="https://github.com/{who}" target="_blank">@{who}</a></td>'
            f'<td><a href="{esc(e.get("url"))}" target="_blank"><b>#{e["pr"]}</b></a>'
            f'<div class="sub">{esc(e.get("title"))}</div></td>'
            f'<td class="sub">{esc(e.get("snippet"))}</td>'
            f"<td>{_auto_cell(e)}</td>"
            f"<td>{_ci_cell(e, wl, st)}</td></tr>"
        )
    more = (f'<div class="sub" style="margin-top:6px">showing the latest {SHOW_ROWS} of '
            f"{len(entries)}; all of them are in mentions.json</div>") if len(entries) > SHOW_ROWS else ""
    body = "".join(rows) or (
        '<tr><td colspan="6" class="sub">No one has tagged you since the poller started. '
        "A new tag shows up here within about a minute.</td></tr>")

    target = "dry" if live else "live"
    confirm = ("" if live else
               " onclick=\"return confirm('Go LIVE? The poller will comment /approve-ci "
               "on PRs when an allowlisted author tags you.')\"")
    mode_btn = (
        '<form class="inline" method="post" action="/api/mentions-mode">'
        f'<input type="hidden" name="mode" value="{target}">'
        f'<button class="{"on" if live else ""}" type="submit"{confirm}>'
        f'{"Auto-approve LIVE &mdash; click for dry run" if live else "DRY RUN &mdash; click to go live"}'
        "</button></form>")
    chips = "".join(
        '<form class="inline" method="post" action="/api/mentions-authors" '
        'style="display:inline-flex;gap:2px;align-items:center;margin-right:8px">'
        '<input type="hidden" name="action" value="remove">'
        f'<input type="hidden" name="name" value="{esc(a)}">'
        f'<a href="https://github.com/{esc(a)}" target="_blank"><b>@{esc(a)}</b></a>'
        f'<button type="submit" title="Remove @{esc(a)} from the allowlist" '
        'onclick="return confirm(\'Stop auto-approving for this person?\')">&times;</button></form>'
        for a in cfg["authors"]
    ) or _c("bad", "nobody &mdash; /approve-ci will not be posted for anyone")
    allow = (
        '<div style="margin:0 0 10px;display:flex;flex-wrap:wrap;align-items:center;gap:6px">'
        '<span class="sub">Allowed to tag me for /approve-ci:</span>'
        f"<span>{chips}</span>"
        '<form class="inline" method="post" action="/api/mentions-authors" '
        'style="display:inline-flex;gap:4px">'
        '<input type="hidden" name="action" value="add">'
        '<input name="name" placeholder="GitHub login, e.g. chuyeh" required maxlength="40" '
        'pattern="@?[A-Za-z0-9][A-Za-z0-9\\-]*" autocomplete="off" style="width:200px">'
        '<button type="submit">Add</button></form></div>'
    )
    return (
        '<div class="panel tabbed"><h2 style="display:flex;gap:14px;align-items:center;flex-wrap:wrap">'
        "Tagged me on GitHub"
        f'<span style="flex:1"></span>{mode_btn}</h2>'
        f'<div class="sub" style="margin-bottom:8px">{health} &middot; {len(entries)} tag(s) '
        f"&middot; /approve-ci only in {esc(', '.join(cfg['repos']))}, "
        f"within {esc(cfg['max_age_hours'])}h of the tag</div>"
        f"{allow}"
        '<table style="table-layout:auto;min-width:900px"><thead><tr><th>Tagged</th><th>Who</th>'
        "<th>PR</th><th>Comment</th><th>Auto /approve-ci</th>"
        f"<th>pr-ci-watch</th></tr></thead><tbody>{body}</tbody></table>{more}</div>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="GitHub tag tracker for pr-ci-watch")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("start", "stop", "status"):
        s = sub.add_parser(name)
        if name == "start":
            s.add_argument("--interval", type=int, default=60)
    s = sub.add_parser("run")
    s.add_argument("--loop", type=int, metavar="SECONDS")
    s.add_argument("--since", help="ISO time; read-only look back")
    s = sub.add_parser("mode")
    s.add_argument("mode", choices=["dry", "live"])
    args = parser.parse_args()

    if args.cmd == "start":
        cmd_start(args.interval)
    elif args.cmd == "stop":
        cmd_stop()
    elif args.cmd == "status":
        cmd_status()
    elif args.cmd == "mode":
        set_mode(args.mode)
    else:
        run(args.loop, args.since)


if __name__ == "__main__":
    main()
