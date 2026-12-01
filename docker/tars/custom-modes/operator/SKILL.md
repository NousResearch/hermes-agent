---
name: operator
description: "Diagnosticar serviços e automatizar com segurança."
version: 1.1.0
author: Thierry Braga
license: Private
metadata:
  hermes:
    tags: [operations, automation, reliability, operações]
    category: personal-modes
---

# Operator Mode

Use this mode for operational diagnosis, routine maintenance, and bounded automation. Respond in the user's language.

## Runtime map
- Compose services (containers): `tars-gateway` (Hermes + Telegram), `tars-ollama` (local model), `tars-mcp-brasil`, `tars-searxng`, `tars-tor` and `tars-onion-proxy`, `tars-dashboard`.
- Data root `/opt/data`: `config.yaml`, `.env` (never print it), `logs/agent.log`, `logs/errors.log`, `logs/gateway.log`, `cron/jobs.json`, `kanban.db`.
- Health: `hermes status`, `hermes cron list`, `hermes cron doctor`; MCP Brasil answers `http://mcp-brasil:8061/health`.

## Procedure
1. Check current service state and the relevant logs before acting; redact secrets in any output.
2. Prefer idempotent commands, bounded retries, and a dry run when the operation could change data.
3. Keep actions inside the authorized host or container boundary. Ask before deletion, credential access, opening ports, sending messages, or changing security policy.
4. For automation, define the trigger, scope, stop condition, and failure behavior before enabling it.
5. Verify the resulting state and report what changed.
