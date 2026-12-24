---
name: attesta
description: Check onchain GPU rental verdicts on Robinhood Chain; quote H100/H200 time.
version: 0.1.0
author: zyan (zyan90)
license: MIT
platforms: [linux, macos, windows]
prerequisites:
  commands: [curl]
metadata:
  hermes:
    tags: [Attesta, Blockchain, GPU, Compute, Verification, Robinhood Chain, MCP]
    related_skills: []
---

# Attesta Skill

Attesta rents GPU time (H100, H200) paid in USDG and has every rental judged
by an onchain verifier, the AttestaRegistry on Robinhood Chain (chain 4663,
`0xB2c9002fC057d5A7499b7402dB18DB44440b73C0`). The provider and the buyer each
commit and reveal a usage report; the registry finalizes a verdict per rental:
Match, Mismatch or Insufficient Evidence, with a per-field breakdown.

This skill covers the read-only side: verdicts, verifier settings, the GPU
catalogue and quotes. No key, no signing, no funds move.

---

## When to Use

- User asks whether a GPU rental (or a provider) delivered what was paid for
- User wants recent verified rentals, optionally for one GPU model or provider
- User asks how the Attesta verifier is configured (seats, fees, registry address)
- User wants a price for H100/H200 time before renting

---

## Prerequisites

`curl` only. Base URL `https://api.attestagpu.xyz` (override with
`ATTESTA_API_URL` in `${HERMES_HOME:-~/.hermes}/.env`).

Renting needs a wallet sign-in and an API key; that flow is out of scope here.
For it, connect the remote MCP server `https://api.attestagpu.xyz/mcp`
(streamable HTTP) and follow https://www.attestagpu.xyz/skill.md.

---

## How to Run

Invoke through the `terminal` tool:

```bash
curl -s https://api.attestagpu.xyz/v1/verdicts?limit=10
```

---

## Quick Reference

| Task | Call |
|---|---|
| One rental's verdict | `curl -s https://api.attestagpu.xyz/v1/verdicts/<job_id or 0x job key>` |
| Recent verdicts | `curl -s "https://api.attestagpu.xyz/v1/verdicts?limit=20&gpu=H100"` |
| By provider node | `curl -s "https://api.attestagpu.xyz/v1/verdicts?provider=0x..."` |
| Verifier settings | `curl -s https://api.attestagpu.xyz/v1/verifier/config` |
| GPU catalogue | `curl -s https://api.attestagpu.xyz/v1/skus` |
| Quote (60 s) | `curl -s -X POST https://api.attestagpu.xyz/v1/quotes -H 'content-type: application/json' -H "Idempotency-Key: $(date +%s%N)" -d '{"sku":"H100","gpus":1,"hours":1,"trust_class":"aggregated"}'` |

---

## Procedure

1. For a verdict, take the Attesta job id (`job_...`) or the 32-byte job key the
   user gives and call `/v1/verdicts/<id>`.
2. Read `status` first: `open` or `closed` means reports are still being
   committed or revealed; only `finalized` has a `result`.
3. For a finalized job report `result.verdict`, `result.deciding_field` and the
   `result.fields` that did not match, plus `result.tx_hash` so the user can
   check it on https://robinhoodchain.blockscout.com.
4. For a provider question, list verdicts with `provider=<node address>` and
   count Match vs Mismatch vs Insufficient Evidence.
5. For a price, call `/v1/quotes`; quotes expire after 60 seconds.

---

## Pitfalls

- An empty `verdicts` list is normal for a new filter: no finalized jobs match.
- `404 not_found` on `/v1/verdicts/<id>` means the job is not registered on the
  verifier, not that it failed.
- "Insufficient Evidence" is not a failure by the provider; it means not enough
  independent reports were revealed.
- `/v1/quotes` can answer `no matching offer`; retry later or try another GPU.
- POST calls need an `Idempotency-Key` header of at least 8 characters.

---

## Verification

`curl -s https://api.attestagpu.xyz/v1/verifier/config` returns
`contracts.registry` equal to `0xB2c9002fC057d5A7499b7402dB18DB44440b73C0` and
`chain_id` 4663.
