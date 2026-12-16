#!/usr/bin/env python3
"""One-call CI fact sheet for a PR: which reds are real, and what to do.

    ci_triage.py N [--repo owner/repo] [--json] [--no-logs]

Collects in parallel what /ci-triage would otherwise gather by hand:
  * every check on the PR head, bucketed as root / cascade / rollup / pending
  * for each root job: failed test file(s) + first error line from the log
  * #17050 lookup (known_failure.py) per test file and per job
  * how far the PR is behind main, and whether it conflicts
  * whether the PR itself touches the failing test file

It prints a suggested action per failure and one overall action:
    fix code  |  merge main  |  re-run  |  wait

The suggestion is a starting point. The agent still owns two checks the script
cannot do: does the error match the recorded signature, and does the PR touch
the code under the test.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ci-analysis"))
import known_failure as kf  # noqa: E402

DEFAULT_REPO = "sgl-project/sglang"
RED = {"FAILURE", "TIMED_OUT", "STARTUP_FAILURE", "ACTION_REQUIRED"}
ROLLUP = re.compile(r"(^|/\s*)(finish|pr-gate)\b|-finish$|test results|^wait-for-|^call-gate", re.I)
TEST_RE = re.compile(r"([\w./-]*test_[\w.-]+\.py)")
SIGNAL = re.compile(
    r"Failed test files|❌|FAILED |AssertionError|Error:|Traceback|Memory access fault|"
    r"CUDA error|devices? (is|are)? ?busy|SIGTERM|exit code|UnicodeDecodeError", re.I)
STATIC = re.compile(r"title|lint|pre-?commit|format|label|dco|license|check-changes|typos?|ruff|mypy", re.I)
SKIPPED_MSG = re.compile(r"Tests were skipped|lacks the 'run-ci'", re.I)
ROOT_FAIL_LINE = re.compile(r"(Failed test files|❌ Test failed|✗ FAILED|^FAILED )", re.I)
ANSI = re.compile(r"\x1b\[[0-9;]*m")
ERR_LINE = re.compile(r"^(\w+\.)*\w*(Error|Exception|Timeout)\b|^Memory access fault|^.*(devices? (is|are) busy|busy or unavailable)")


def gh(args: list[str]) -> tuple[int, str]:
    env = dict(os.environ)
    env.setdefault("GH_CONFIG_DIR", str(kf.HOST_HOME / ".gh"))
    p = subprocess.run(["gh", *args], capture_output=True, text=True, env=env, timeout=180)
    return p.returncode, p.stdout


def gh_json(args: list[str]):
    rc, out = gh(args)
    if rc != 0 or not out.strip():
        return None
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return None


def platform_of(name: str) -> str:
    n = name.lower()
    if re.search(r"mi3\d\d|mi35|rocm|amd|aiter", n):
        return "amd"
    if re.search(r"npu|ascend|\ba[23]\b", n):
        return "npu"
    for p in ("mlx", "xpu", "musa"):
        if p in n:
            return p
    if re.search(r"b200|h100|h200|gb300|gb200|cuda|gpu", n):
        return "nvidia"
    return "cpu" if "cpu" in n else "other"


PLAT_ORDER = ["nvidia", "amd", "npu", "mlx", "xpu", "musa", "cpu", "other"]


def inspect_job(repo: str, link: str, want_logs: bool) -> dict:
    m = re.search(r"/job/(\d+)", link or "")
    out = {"step": "", "secs": None, "tests": [], "error": "", "fastfail_root": ""}
    if not m:
        return out
    jid = m.group(1)
    meta = gh_json(["api", f"repos/{repo}/actions/jobs/{jid}"])
    if meta:
        fails = [s["name"] for s in meta.get("steps", []) if s.get("conclusion") == "failure"]
        out["step"] = fails[0] if fails else ""
        try:
            from datetime import datetime
            f = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))
            out["secs"] = int((f(meta["completed_at"]) - f(meta["started_at"])).total_seconds())
        except Exception:
            pass
    cascade = "check-pr-test-health" in out["step"]
    if want_logs:
        rc, log = gh(["api", f"repos/{repo}/actions/jobs/{jid}/logs"])
        if rc == 0:
            lines = [re.sub(r"^\S+Z\s", "", ANSI.sub("", ln)) for ln in log.splitlines()]
            if cascade:
                for ln in lines:
                    if "root cause job" in ln:
                        out["fastfail_root"] = ln.strip()[:200]
                        break
            else:
                tests = []
                for i, ln in enumerate(lines):
                    if ROOT_FAIL_LINE.search(ln):
                        tests += TEST_RE.findall(" ".join(lines[i:i + 3]))
                out["tests"] = list(dict.fromkeys(Path(t).name for t in tests))
                for ln in lines:
                    if ERR_LINE.match(ln):
                        out["error"] = ln.strip()[:200]
                        break
                if not out["error"]:
                    for ln in lines:
                        if "##[error]" in ln:
                            out["error"] = ln.replace("##[error]", "").strip()[:200]
                            break
    out["cascade"] = cascade
    return out


def suggest(job: dict, table: dict, touched: set[str], behind: int | None) -> tuple[str, str, str]:
    """-> (action, related, why). Action: fix code | merge main | re-run | wait."""
    tests = job["tests"]
    if any(t in touched for t in tests):
        return "fix code", "yes", "PR changes the failing test file itself"
    recs = [(t, table.get(t)) for t in tests]
    if not tests:
        rec = kf.match_job(table, job["name"])
        recs = [(job["name"], rec)]
    for _, rec in recs:
        if rec and rec["state"] == "fixed":
            if behind == 0:
                return "re-run", "no", f"#17050: main fixed it {rec['date']}, branch already has main"
            return "merge main", "no", f"#17050: main fixed it {rec['date']}"
    for t, rec in recs:
        if rec and rec["state"] == "ongoing":
            pct = rec.get("fail_pct")
            if pct is not None and pct >= 100:
                return "wait", "no", f"#17050: {t} fails 100% on main"
            tail = f"{pct}% fail on main" if pct is not None else "open on main"
            return "re-run", "no", f"#17050 known flake, {tail}"
    return "?", "?", "not in #17050: compare the error to the PR diff and decide"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pr")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-logs", action="store_true", help="skip log reads (metadata only)")
    a = ap.parse_args()
    pr = a.pr.rstrip("/").split("/")[-1]
    repo = a.repo
    m = re.search(r"github\.com/([^/]+/[^/]+)/pull/", a.pr)
    if m:
        repo = m.group(1)

    view = gh_json(["pr", "view", pr, "--repo", repo, "--json",
                    "title,state,isDraft,headRefOid,baseRefName,mergeable,files,statusCheckRollup"])
    if not view:
        sys.exit(f"cannot read PR {pr} on {repo}")
    sha, base = view["headRefOid"], view["baseRefName"]
    touched = {Path(f["path"]).name for f in view["files"]}
    touched_paths = [f["path"] for f in view["files"]]

    behind = gh_json(["api", f"repos/{repo}/compare/{base}...{sha}", "--jq", "{behind: .behind_by}"])
    behind_by = (behind or {}).get("behind")
    table = kf.parse(kf.fetch())

    latest: dict[tuple, dict] = {}
    for c in view["statusCheckRollup"]:
        if c.get("__typename") != "CheckRun":
            continue
        k = (c.get("workflowName"), c["name"])
        if k not in latest or (c.get("startedAt") or "") >= (latest[k].get("startedAt") or ""):
            latest[k] = c
    checks = list(latest.values())
    pending = [c for c in checks if c["status"] != "COMPLETED"]
    red = [c for c in checks if c.get("conclusion") in RED]
    no_run_ci = not checks

    with ThreadPoolExecutor(8) as ex:
        infos = list(ex.map(lambda c: inspect_job(repo, c.get("detailsUrl", ""), not a.no_logs), red))

    roots, cascades, rollups, statics = [], [], [], []
    for c, info in zip(red, infos):
        name = c["name"]
        rec = {"name": name, "url": c.get("detailsUrl", ""), "platform": platform_of(name),
               "workflow": c.get("workflowName", ""), **info}
        if info.get("cascade"):
            cascades.append(rec)
        elif ROLLUP.search(name) and not info["tests"]:
            rollups.append(rec)
        elif STATIC.search(name) and not info["tests"]:
            statics.append(rec)
        else:
            roots.append(rec)
    skipped_ci = False
    if not roots and rollups and not a.no_logs:
        for r in rollups[:2]:
            jm = re.search(r"/job/(\d+)", r["url"])
            rc, log = gh(["api", f"repos/{repo}/actions/jobs/{jm.group(1)}/logs"]) if jm else (1, "")
            if rc == 0 and SKIPPED_MSG.search(log):
                skipped_ci = True
                break
    roots.sort(key=lambda r: PLAT_ORDER.index(r["platform"]))
    for r in roots:
        r["action"], r["related"], r["why"] = suggest(r, table, touched, behind_by)

    actions = [r["action"] for r in roots]
    if view["mergeable"] == "CONFLICTING":
        overall, why = "merge main", "branch conflicts with base"
    elif skipped_ci:
        overall, why = "approve CI", "tests were skipped: draft / no run-ci label / head not approved (comment /tag-and-rerun-ci)"
    elif "fix code" in actions or statics:
        overall, why = "fix code", ("static check failed: " + ", ".join(x["name"] for x in statics)
                                    if statics and "fix code" not in actions
                                    else "a failing test is in the PR's own diff")
    elif "?" in actions:
        overall, why = "judge", "at least one failure is not in #17050; read it against the diff"
    elif "merge main" in actions:
        overall, why = "merge main", "main already fixed a failing test"
    elif "re-run" in actions:
        overall, why = "re-run", "all reds are known flakes or unrelated"
    elif "wait" in actions:
        overall, why = "wait", "main is broken on it; a re-run cannot clear it"
    elif pending:
        overall, why = "wait", f"{len(pending)} checks still running"
    elif rollups and not roots:
        overall, why = "judge", "rollup is red but no root job found in this PR's checks (other workflow run?)"
    elif no_run_ci:
        overall, why = "re-run", "no CI has run: add the run-ci label / push"
    else:
        overall, why = "none", "CI is green"
    if not roots and not red and pending:
        overall, why = "wait", f"{len(pending)} checks still running"

    result = {"pr": pr, "repo": repo, "head": sha[:8], "behind_main": behind_by,
              "mergeable": view["mergeable"], "pending": len(pending), "overall": overall,
              "why": why, "roots": roots, "static": [x["name"] for x in statics], "cascade_count": len(cascades),
              "rollup_count": len(rollups)}
    if a.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    print(f"## CI triage — PR #{pr} ({repo}) head {sha[:8]}")
    print(f"behind {base}: {behind_by}   mergeable: {view['mergeable']}   "
          f"pending: {len(pending)}   red: {len(red)} "
          f"(root {len(roots)}, static {len(statics)}, cascade {len(cascades)}, rollup {len(rollups)})")
    print(f"\n**Action: {overall}** — {why}\n")
    if roots:
        print("| Platform | Job | Test | Error | Related | Action | Why |")
        print("|---|---|---|---|---|---|---|")
        for r in roots:
            t = ", ".join(r["tests"]) or "-"
            print(f"| {r['platform']} | [{r['name']}]({r['url']}) | {t} | "
                  f"{r['error'].replace('|', '/')[:90] or '-'} | {r['related']} | "
                  f"{r['action']} | {r['why']} |")
    for x in statics:
        print(f"\nstatic check red: [{x['name']}]({x['url']}) -> fix code (title/lint), not a re-run")
    for c in cascades[:3]:
        print(f"\ncascade (never ran tests): {c['name']} <- {c['fastfail_root'] or 'see root job'}")
    if touched_paths and roots:
        print("\nPR files: " + ", ".join(touched_paths[:12]) + (" ..." if len(touched_paths) > 12 else ""))
    if any(r["action"] == "?" for r in roots):
        print("\n`?` rows: compare the error to the PR diff, then pick fix code / re-run.")


if __name__ == "__main__":
    main()
