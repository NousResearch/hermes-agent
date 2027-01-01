# Hermes Agent - Development Guide

Enforced rules live in `python scripts/check` (`just check`, pre-push) and the test suite — run `scripts/run_tests.sh` (never bare `pytest`); check errors are authoritative for size/complexity limits, paths, profile scope and lint rules. Per-area `AGENTS.md` files load automatically when editing their directories; PR workflow: `CONTRIBUTING.md`.

## Non-mechanical boundaries

- **Security:** `SECURITY.md` is authoritative — §3.1 findings go private (GitHub Security Advisories), never public issues/PRs/commits.
- **Prompt cache:** do not mutate past context, swap toolsets or rebuild system prompt mid-conversation (only compression may); prompt-state slash commands defer to next session unless `--now`.
- **Scope:** keep core small (prefer CLI + skill or plugin over new core tools); verify bug intent (`git log -p -S "<symbol>"`) before changing behavior.
