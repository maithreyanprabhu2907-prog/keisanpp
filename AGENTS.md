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
