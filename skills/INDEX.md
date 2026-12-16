# Skills Index

> Category routing for all slash-command skills. A skill is a directory with
> `SKILL.md`. Most sit directly under `skills/`. Related skills can sit one
> level down in a group folder that has no `SKILL.md` of its own
> (`skills/ci/ci-analysis/`). Each SKILL.md carries a `category:` (and, for
> `research`, a `data_sources:`) frontmatter field; this file is the grouped
> view. External data sources are registered in
> [`_shared/data-sources.md`](_shared/data-sources.md).

## Categories

| category      | purpose                                            |
|---------------|----------------------------------------------------|
| **research**  | **Fetch external reference data** (MCP growth surface) |
| **kernel-opt**| Implement / optimize a kernel                      |
| **measure**   | Benchmark, profile, quantify                       |
| **deliver**   | Git / PR delivery                                  |
| **infra**     | GPU / container / environment plumbing             |
| **meta**      | Memory, self-improvement, reporting                |

---

## research — get reference data for kernel optimization ⭐

> When optimizing a kernel and you need prior art, upstream impls, or in-flight work,
> **these skills fetch it.** Each declares `data_sources:` → resolve via
> [`_shared/data-sources.md`](_shared/data-sources.md). New MCP integrations land here.

| skill | fetches | data_sources |
|-------|---------|--------------|
| [`/compare-kernels`](compare-kernels/SKILL.md) | Kernel category/timing diff between two traces + `--refs` upstream/Jira prior-art finder (Step 8) | `trace-xlsx`, `aiter-upstream`, `sglang-upstream`, `jira-amd` |
| [`/qwen35-jira-track`](qwen35-jira-track/SKILL.md) | Jira tickets from MoE/Quark/a16w4 watchlist, analyzed for transferability | `jira-amd` |
| [`/atom-progress`](atom-progress/SKILL.md) | ATOM engine benchmark trend + relevant-to-SGLang flags | `atom-upstream` |
| [`/inferencex-table`](inferencex-table/SKILL.md) | InferenceX benchmark numbers by model/hw/framework or run URL | `inferencex` |

## kernel-opt — do the optimization

| skill | does |
|-------|------|
| [`/implement-kernel`](implement-kernel/SKILL.md) | Design → implement → validate → commit a kernel change (MI355/ROCm) |
| [`/optimize-moe-kernel`](optimize-moe-kernel/SKILL.md) | Diagnose and optimize routed MoE pipelines across shapes, EP imbalance, stages, and dtypes |
| [`/gfx950-asm-development`](gfx950-asm-development/SKILL.md) | Write, build, validate, and tune hand-written gfx950 `.s` kernels (HIP code-object load, rocprofv3 counters) |
| [`/mono-kernel-draft`](mono-kernel-draft/SKILL.md) | Draft an sgl-amd-mono monokernel for a model, or speed up an existing one: launch budget, fused AR/norm/quant boundaries, split-K GEMV, gates, three-arm bench |
| `kernel-fusion-pipeline` | Orchestration scripts only — **no SKILL.md yet**, not a registered slash command |

## measure — benchmark & profile

| skill | does |
|-------|------|
| [`/validate`](validate/SKILL.md) | Baseline + accuracy + profile + after benchmark for a change |
| [`/benchmark`](benchmark/SKILL.md) | Before/after e2e benchmark of a change |
| [`/perf-sweep`](perf-sweep/SKILL.md) | Accuracy-gated concurrency sweep |
| [`/inferencex-benchmark`](inferencex-benchmark/SKILL.md) | Run the InferenceMax standard locally (fixed-seq 8k1k or agent trace replay) by executing the upstream InferenceX recipe |
| [`/pr-ab-benchmark`](pr-ab-benchmark/SKILL.md) | Before/after A/B benchmark of an aiter/sglang PR |
| [`/validate-pr`](validate-pr/SKILL.md) | Validate a PR: conc4 kernel before/after (profiling) + gsm8k accuracy + before/after benchmark (conc4~256) → perf table |
| [`/generate-profile`](generate-profile/SKILL.md) | Capture Chrome-compatible trace |
| [`/inferencex-agent-profile`](inferencex-agent-profile/SKILL.md) | Profile an AgentX (agent-mode) replay via SGLang's /start_profile sidecar — agent mode has no client `--profile` |
| [`/parse-trace`](parse-trace/SKILL.md) | Run trace_module_analyzer (prefill/decode) |
| [`/perf-summary`](perf-summary/SKILL.md) | Summarize kernel perf into status + action items |

## deliver — git & PR

| skill | does |
|-------|------|
| [`/commit`](commit/SKILL.md) | Stage, branch, commit per repo conventions |
| [`/commit-push`](commit-push/SKILL.md) | Commit + push to fork |
| [`/commit-push-pr`](commit-push-pr/SKILL.md) | Commit + push + PR in one flow |
| [`/pr`](pr/SKILL.md) | Create a GitHub PR (HackMD draft first) |
| [`/pr-merge-triage`](pr-merge-triage/SKILL.md) | The whole pre-review, including code path and test seam. Copy this one folder. Scores a PR: affected scope, AMD guard, unit-test quality, flags, split. Leaves the full review feedback; CI is `/ci-triage` |
| [`/pr-code-path`](pr-merge-triage/pr-code-path/SKILL.md) | Inside `/pr-merge-triage`. Draw common-path edits, NVIDIA impact at execution/interface/numerical layers, and affected AMD hardware scope. When execution or the interface is not identical, prove the numerical result with a before/after value trace in code |
| [`/pr-test-seam`](pr-merge-triage/pr-test-seam/SKILL.md) | Inside `/pr-merge-triage`. Judge whether tests enter through the production interface that owns the changed behavior |
| [`/sglang-pr-review`](sglang-pr-review/SKILL.md) | Review an sglang PR for correctness, confirm scope with `/pr-code-path`, and judge whether tests enter through the changed interface |
| [`/ci-triage`](ci/ci-triage/SKILL.md) | Fast CI-only decision for a PR: one script call → `fix code` / `merge main` / `re-run` (or `approve CI` / `wait`) |
| [`/ci-analysis`](ci/ci-analysis/SKILL.md) | Triage PR CI failures: root cause vs fast-fail cascade, PR-related or not, merge verdict |
| [`/pr-conflict-fix`](ci/pr-conflict-fix/SKILL.md) | Resolve a conflicting PR inside a throwaway container, push the merge back |
| [`/pr-ci-watch`](ci/pr-ci-watch/SKILL.md) | Watch a PR list on two cadences: `/ci-analysis`-gated NVIDIA CI re-runs + once-per-SHA conflict notice, with a local dashboard |

## infra — GPU / container / environment

| skill | does |
|-------|------|
| [`/gpu-status`](gpu-status/SKILL.md) | Free AMD GPUs + correct CUDA_VISIBLE_DEVICES |
| [`/gpu-to-containers`](gpu-to-containers/SKILL.md) | Map GPUs → owning containers |
| [`/codex-backend`](codex-backend/SKILL.md) | Point Codex CLI at a local SGLang server |
| [`/remote-bridge`](remote-bridge/SKILL.md) | Host ↔ container agent bridge |

## meta — memory, self-improvement, reporting

| skill | does |
|-------|------|
| [`/memory-capture`](memory-capture/SKILL.md) | Save gotcha/config/workflow into memory vault |
| [`/memory-consolidate`](memory-consolidate/SKILL.md) | Distill vault → AGENTS.md / CLAUDE.md |
| [`/skill-suggest`](skill-suggest/SKILL.md) | Draft skill/workflow stubs from journal themes |
| [`/standup`](standup/SKILL.md) | Generate / formalize daily standup |
| [`/inferencex-plot`](inferencex-plot/SKILL.md) | Benchmark output → import-ready CSV for the InferenceX Curve site |
| [`/prompt-to-goal-command`](prompt-to-goal-command/SKILL.md) | Rewrite prompts into goal-style commands |

---

## Conventions

- **Add a skill:** create `skills/<name>/SKILL.md` with `category:` frontmatter, then add a
  row to the matching section here. Related skills that are one workflow may live
  under a group folder: `skills/<group>/<name>/SKILL.md`.
- **`category`** is a single controlled value from the table above.
- **`research` skills** additionally declare `data_sources: [key, ...]` matching
  [`_shared/data-sources.md`](_shared/data-sources.md).
- Shared assets (templates, registry, repo config) live in [`_shared/`](_shared/).
