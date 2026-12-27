---
name: aismond-mcp
description: Audit attack surface, OSINT app risk, CVEs, and open ports.
version: 1.0.0
author: AISMOND
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [Security, Attack-Surface, OSINT, Port-Scan, CVE, MCP]
    related_skills: []
---

# AISMOND Exposure Management MCP

Connect to AISMOND's stateless Streamable HTTP MCP server for external attack surface management, OSINT software vetting, CISA KEV advisories, and non-destructive active port verification.

## Prerequisites

- **MCP endpoint:** `https://api.aismond.com/api/mcp` (Streamable HTTP, JSON-RPC 2.0, unauthenticated `initialize` and `tools/list`).
- **Free public sandbox token (no signup):** Mint a 24h `asmd_sbx_*` Bearer token (`30 req/hr`) for `aismond_vet_app` and `aismond_check_cve_advisory` via `POST https://api.aismond.com/api/mcp/tokens/sandbox`.
- **Pro+ live token:** Create a scoped `asmd_live_*` Bearer token at `https://app.aismond.com/settings` to unlock all 8 fleet exposure, identity auditing, and active verification tools.
- Pass the token in `Authorization: Bearer <token>` (or `X-API-Key: <token>`).
- Docs and Glama listing: `https://www.aismond.com/mcp` and `https://glama.ai/mcp/connectors/com.aismond/aismond-mcp`.

## When to Use

- Vet an installer or installed application for Shadow RMM risk, CISA KEV/EPSS exposure, end-of-life status, Shadow AI flags, and containment commands.
- Look up CVE advisory metadata, CISA KEV status, common target ports, severity, and remediation guidance.
- List tenant companies and inspect external attack surface metrics, live-open ports, OSINT CVE counts, and risky assets.
- Audit non-human and AI agent identities (Entra OAuth grants, Shadow MCP configs, exposed local LLMs).
- Queue an authorized non-destructive active port scan and CVE verification job using dedicated EU cloud scanners on verified tenant-owned IPs.

## Tools

| Tool | Tier | Scope | Purpose |
| --- | --- | --- | --- |
| `aismond_vet_app` | Free Sandbox & Pro+ | `read:apps` | OSINT risk score (0–100), Shadow RMM/KEV/EOL detection, and silent WinGet/PowerShell containment commands. |
| `aismond_check_cve_advisory` | Free Sandbox & Pro+ | `read:exposures` | CVE advisory metadata, CISA KEV status, affected default ports, severity, and remediation guidance. |
| `aismond_list_companies` | Pro+ | `read:exposures` | List scoped companies with device, public IP, risk score, and exposed port metrics. |
| `aismond_get_exposure_summary` | Pro+ | `read:exposures` | External attack surface summary, active port scan results, live-open ports, and EOL/KEV app counts for one company. |
| `aismond_get_recent_risks` | Pro+ | `read:exposures` | Newly opened ports, newly first-seen risky IPs, and newly surfaced risky apps from the last 1–30 days. |
| `aismond_check_cve_impact` | Pro+ | `read:exposures` | Multi-tenant CVE blast radius across companies, public IPs, authorized ranges, and installed apps. |
| `aismond_audit_identities` | Pro+ | `read:agents` | Audit non-human and AI agent cybersecurity identities across the scoped tenant. |
| `aismond_trigger_verification` | Pro+ | `trigger:validation` | Queue non-destructive active port scan and CVE verification using dedicated EU cloud scanners for owned IPs. |

## Workflow

### 1. Instant 2-Call Sandbox Check (No Signup)

1. Mint a sandbox token via `POST https://api.aismond.com/api/mcp/tokens/sandbox`.
2. Call `aismond_vet_app` with `{"app_name": "AnyDesk"}` or `aismond_check_cve_advisory` with `{"cve_id": "CVE-2024-6387"}`.
3. Present the returned risk score, evidence chips, and containment or remediation commands verbatim.

### 2. Fleet Triage and Active Verification (Pro+)

1. Call `aismond_list_companies` to enumerate scoped tenants and highest risk scores.
2. Call `aismond_get_exposure_summary` and `aismond_get_recent_risks` (`days: 7`) to identify live-open ports and recent exposure changes.
3. Call `aismond_check_cve_impact` for active KEV advisories or `aismond_audit_identities` for AI/OAuth identity exposure.
4. For any unverified tenant-owned IP requiring confirmation, call `aismond_trigger_verification` (strictly non-destructive, owned assets only).
