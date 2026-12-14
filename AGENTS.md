# AGENTS.md

## Agent skills

### Issue tracker

Issues and specs live as GitHub issues on `maithreyanprabhu2907-prog/keisanpp` (via the `gh` CLI). See `docs/agents/issue-tracker.md`.

### Triage labels

Canonical five-role triage vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context repo (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.

### Pre-commit gate

Commits run `.githooks/pre-commit` (configured via `git config core.hooksPath .githooks`), which executes deterministic static conflict-marker checks, ASan+UBSan+LSan (`pointer-compare,pointer-subtract,implicit-conversion,bounds,local-bounds,nullability` + `_GLIBCXX_ASSERTIONS`), Clang TSan on unit tests and examples, deterministic fuzz corpus replay (`fuzz_replay_*`), `clang-tidy-diff`, and the full 18-target macro-matrix (`KEISAN_STRICT_ZERO_MALLOC`, `KEISAN_NO_EXCEPTIONS`, `KEISAN_NO_CHECKS`, `KEISAN_NO_INTRINSICS`).

If `git commit` fails with `[AGENT_ACTION_REQUIRED]`, read the inline diagnostic block (and `.git/keisan-precommit-last-report.md` for full details), fix the root cause, re-stage, and re-run `git commit`. Never bypass with `--no-verify`.

### Warning & analyzer integrity

Never suppress compiler warnings or static-analyzer diagnostics (`#pragma GCC diagnostic ignored`, `#pragma clang diagnostic ignored`, `-Wno-*` flags, or `NOLINT` comments). Fix the underlying code instead. `.githooks/pre-commit` enforces this deterministically on every staged diff.

### Pre-push gate

Pushes run `.githooks/pre-push` (via `core.hooksPath .githooks`), which runs local CI checks (GCC Release, differential `-O0`/`-O3`/`-O3 no-alias` oracle, Eigen 5.0.0 suite, ASan+UBSan+LSan + `fuzz_replay_*`, and full 18-target macro-matrix). If any check fails, the push is aborted with `[AGENT_ACTION_REQUIRED]` and `.git/keisan-prepush-last-report.md`. Never bypass with `--no-verify`.
