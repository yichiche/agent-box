#!/usr/bin/env python3
"""Everyone who tagged me on GitHub in the last 14 days, and whether I replied.

The other panel (`mentions.py`) is about a few allowlisted authors and acts on
them. This one is only a ledger: it never comments. It answers "who tagged me
and did I get back to them", for any author in any repo.

How it finds them: GitHub search (`mentions:<me> updated:>=<14 days ago>`) lists
the threads, then each thread's comments, review comments and reviews are read.
A tag is a comment (or the PR/issue description) whose own text contains
`@<me>`; it counts as answered once I have posted any comment or review on that
thread after it. Emoji reactions are not visible through that, so they do not
count. A thread is only re-read when its `updated_at` changed.

    tagged.py refresh [--force]    run one refresh in the foreground
    tagged.py status

mentions.py's poller calls `refresh_if_due()` every few minutes, so there is no
second process. State: $DATA_DIR/tagged.json.
"""
from __future__ import annotations

import argparse
import re
import sys
import urllib.parse
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from watch import DATA_DIR, now, parse_ts, tw  # noqa: E402
import mentions as m  # noqa: E402

TAGGED = DATA_DIR / "tagged.json"
# A tag whose point is "please re-run CI" (the /tag-and-rerun-ci or run-ci ask).
# Those are CI chores, not someone wanting a reply, so the ledger leaves them out.
# /approve-ci is a different ask and stays.
RERUN_CI_RE = re.compile(r"/tag-and-rerun-ci|(?<![\w-])run-ci(?![\w-])|re-?run(?:\s+the)?\s+ci", re.I)
WINDOW_DAYS = 14
REFRESH_EVERY = timedelta(minutes=10)
SHOW_ROWS = 100
MAX_PAGES = 5


def paged(path: str) -> list[dict]:
    out: list[dict] = []
    sep = "&" if "?" in path else "?"
    for page in range(1, MAX_PAGES + 1):
        batch = m.gh_json(f"{path}{sep}per_page=100&page={page}")
        if not isinstance(batch, list) or not batch:
            break
        out.extend(batch)
        if len(batch) < 100:
            break
    return out


def search_threads(me: str, since_day: str) -> list[dict]:
    q = urllib.parse.quote(f"mentions:{me} updated:>={since_day}", safe=":>=")
    items: list[dict] = []
    for page in range(1, 11):
        res = m.gh_json(f"/search/issues?q={q}&per_page=100&page={page}&sort=updated&order=desc")
        batch = (res or {}).get("items") or []
        items.extend(batch)
        if len(batch) < 100:
            break
    return items


def read_thread(item: dict, me: str) -> dict:
    """Tags of me and my own activity on one issue/PR."""
    repo = item["repository_url"].split("/repos/", 1)[1]
    number = item["number"]
    is_pr = bool(item.get("pull_request"))
    merged = bool((item.get("pull_request") or {}).get("merged_at"))
    base = f"/repos/{repo}"

    # (time, url, login, user type, text) for everything said on the thread.
    said = [(item.get("created_at"), item.get("html_url"), (item.get("user") or {}).get("login", ""),
             (item.get("user") or {}).get("type", ""), item.get("body"))]
    for c in paged(f"{base}/issues/{number}/comments"):
        said.append((c.get("created_at"), c.get("html_url"), (c.get("user") or {}).get("login", ""),
                     (c.get("user") or {}).get("type", ""), c.get("body")))
    if is_pr:
        for c in paged(f"{base}/pulls/{number}/comments"):
            said.append((c.get("created_at"), c.get("html_url"), (c.get("user") or {}).get("login", ""),
                         (c.get("user") or {}).get("type", ""), c.get("body")))
        for r in paged(f"{base}/pulls/{number}/reviews"):
            if r.get("submitted_at"):
                said.append((r["submitted_at"], r.get("html_url"), (r.get("user") or {}).get("login", ""),
                             (r.get("user") or {}).get("type", ""), r.get("body")))

    tags, mine = [], []
    for at, url, login, kind, body in said:
        if not at or not login:
            continue
        if login.lower() == me.lower():
            # The description is me opening the thread, not answering anyone.
            if url != item.get("html_url"):
                mine.append({"at": at, "url": url})
        elif m.tags_me(body or "", me, ""):
            tags.append({"at": at, "url": url, "author": login, "bot": kind == "Bot",
                         "snippet": " ".join((body or "").split())[:240]})
    return {
        "repo": repo, "number": number, "pr": is_pr, "title": item.get("title", ""),
        "state": "merged" if merged else item.get("state", ""),
        "updated_at": item.get("updated_at"), "url": item.get("html_url"),
        "tags": sorted(tags, key=lambda t: t["at"]), "mine": sorted(mine, key=lambda t: t["at"]),
    }


def refresh(force: bool = False) -> bool:
    """One refresh; False if it was not due yet."""
    data = m.read_json(TAGGED, {})
    last = parse_ts(data.get("refreshed_at"))
    if not force and last and m.utc_now() - last < REFRESH_EVERY:
        return False

    me = m.my_login()
    since_day = (m.utc_now() - timedelta(days=WINDOW_DAYS)).strftime("%Y-%m-%d")
    old = data.get("threads", {})
    threads: dict = {}
    failed = []
    for item in search_threads(me, since_day):
        key = f"{item['repository_url'].split('/repos/', 1)[1]}#{item['number']}"
        if key in old and old[key].get("updated_at") == item.get("updated_at"):
            threads[key] = old[key]
            continue
        try:
            threads[key] = read_thread(item, me)
        except m.GhError as e:
            failed.append(f"{key}: {e}")
            if key in old:
                threads[key] = old[key]
    error = f"{len(failed)} thread(s) failed, e.g. {failed[0]}" if failed else ""
    m.write_json(TAGGED, {"refreshed_at": now(), "me": me, "error": error, "threads": threads})
    m.log(f"tagged refresh: {len(threads)} thread(s), {sum(len(t['tags']) for t in threads.values())} tag(s)"
          + (f"; {error}" if error else ""))
    return True


def refresh_if_due() -> None:
    try:
        refresh()
    except m.GhError as e:
        data = m.read_json(TAGGED, {})
        data["error"] = str(e)
        data["refreshed_at"] = now()  # retry in REFRESH_EVERY, not on every poll
        m.write_json(TAGGED, data)
        m.log(f"tagged refresh failed: {e}")


# --- the dashboard panel ---------------------------------------------------


def rows_from(data: dict) -> list[dict]:
    cutoff = (m.utc_now() - timedelta(days=WINDOW_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for t in data.get("threads", {}).values():
        for tag in t["tags"]:
            text = tag.get("snippet") or ""
            if tag["at"] < cutoff or RERUN_CI_RE.search(text):
                continue
            if t.get("state") in ("merged", "closed"):  # nothing left to do on it
                continue
            reply = next((a for a in t["mine"] if a["at"] > tag["at"]), None)
            if reply:  # already answered: nothing left to do on it
                continue
            rows.append({**tag, "thread": t, "reply": reply})
    rows.sort(key=lambda r: r["at"], reverse=True)
    return rows


def render_tagged_panel() -> str:
    data = m.read_json(TAGGED, {})
    esc = m.esc
    rows = rows_from(data)
    waiting = sum(1 for r in rows if not r["reply"])

    refreshed = parse_ts(data.get("refreshed_at"))
    if data.get("error"):
        health = m._c("bad", f"refresh problem: {esc(data['error'])}")
    elif refreshed and m.utc_now() - refreshed < REFRESH_EVERY * 3:
        health = m._c("ok", f"refreshed {esc(tw(data['refreshed_at']))}")
    else:
        health = m._c("bad", "not refreshed yet &mdash; the poller does it (restart with "
                      '<span class="mono">python3 mentions.py stop; python3 mentions.py start</span>)')

    body = []
    for r in rows[:SHOW_ROWS]:
        t = r["thread"]
        who = esc(r["author"])
        bot = ' <span class="sub">(bot)</span>' if r.get("bot") else ""
        if r["reply"]:
            reply = m._c("ok", f'<a href="{esc(r["reply"]["url"])}" target="_blank">replied</a> '
                               f'{esc(tw(r["reply"]["at"]))}')
        else:
            reply = m._c("bad", "<b>not yet</b>")
        state = esc(t["state"])
        body.append(
            "<tr>"
            f"<td>{esc(tw(r['at']))}</td>"
            f'<td><a href="https://github.com/{who}" target="_blank">@{who}</a>{bot}</td>'
            f'<td><a href="{esc(r["url"])}" target="_blank"><b>{esc(t["repo"].split("/")[-1])}'
            f'#{t["number"]}</b></a> <span class="sub">{state}</span>'
            f'<div class="sub">{esc(t["title"])}</div></td>'
            f'<td class="sub">{esc(r["snippet"])}</td>'
            f"<td>{reply}</td></tr>"
        )
    more = (f'<div class="sub" style="margin-top:6px">showing {SHOW_ROWS} of {len(rows)}</div>'
            if len(rows) > SHOW_ROWS else "")
    empty = '<tr><td colspan="5" class="sub">Nothing yet. The first refresh runs when the poller starts.</td></tr>'
    return (
        '<div class="panel tabbed"><h2>Everyone who tagged me &mdash; last 14 days</h2>'
        f'<div class="sub" style="margin-bottom:8px">{health} &middot; {len(rows)} tag(s) &middot; '
        f"{m._c('bad', f'<b>{waiting}</b> not replied yet') if waiting else m._c('ok', 'all replied')}"
        " &middot; any author, any repo, no auto action &middot; newest first. "
        "Left out: requests to re-run CI (<span class=\"mono\">/tag-and-rerun-ci</span>, "
        "<span class=\"mono\">run-ci</span>), tags you already replied to, and PRs or issues "
        "that are merged or closed. "
        "Replied = a comment or review of yours after the tag (emoji reactions are not counted).</div>"
        '<table style="table-layout:auto;min-width:900px"><thead><tr><th>Tagged</th><th>Who</th>'
        "<th>Where</th><th>Comment</th><th>My reply</th></tr></thead>"
        f"<tbody>{''.join(body) or empty}</tbody></table>{more}</div>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="14-day tag ledger for pr-ci-watch")
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("refresh")
    s.add_argument("--force", action="store_true")
    sub.add_parser("status")
    args = parser.parse_args()
    if args.cmd == "refresh":
        print("refreshed" if refresh(force=args.force) else "not due yet (use --force)")
    data = m.read_json(TAGGED, {})
    rows = rows_from(data)
    print(f"last refresh {tw(data.get('refreshed_at'))}; {len(rows)} tag(s) in {WINDOW_DAYS}d, "
          f"{sum(1 for r in rows if not r['reply'])} not replied; error: {data.get('error') or '-'}")


if __name__ == "__main__":
    main()
