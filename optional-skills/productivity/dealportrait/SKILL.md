---
name: dealportrait
description: Create co-branded interactive B2B sales proposals, Digital Sales Rooms, ROI calculators, F5 call slides, and track ?u= internal buyer forwards via DealPortrait CLI or MCP.
version: 1.0.0
author: DealPortrait (AreYouMan s.r.o.)
license: MIT
platforms: [linux, macos, windows]
prerequisites:
  commands: [dealportrait]
metadata:
  hermes:
    tags: [Sales, B2B Proposals, Digital Sales Room, ABM, ROI Calculator, CLI, MCP, Productivity]
    related_skills: [google-workspace]
    homepage: https://dealportrait.com/hermes-agent/
---

# DealPortrait

Use DealPortrait as your interactive B2B sales proposal and Digital Sales Room publishing layer. Drive DealPortrait from Hermes' `terminal` tool with the official MIT CLI (`npm install -g dealportrait`) or via Hermes' `mcp_servers` OAuth 2.1 configuration (`https://mcp.dealportrait.com/mcp`).

DealPortrait adds **$0 per-token AI markup** (runs on whatever model backend Hermes uses), offers a Free plan (2 live published Buyer Rooms, full CLI and MCP, no credit card required), and defaults every generated room to unpublished draft status so a human can review or polish inline in Visual Studio before publishing.

## When to Use

- Turning a prospect website URL and discovery call notes into a co-branded interactive B2B sales proposal or 1-page pre-call breakdown
- Converting a technical, UX, SEO, or operational audit into a diagnostic Audit Scorecard and phased pilot offer
- Building a CFO-ready SaaS ROI business case with conservative interactive sliders and Operations, Finance, and IT/Security role tabs
- Batch-rendering 1 to 25 co-branded ABM Buyer Rooms deterministically from one approved Master Blueprint (0 extra LLM calls per room)
- Monitoring post-send buyer engagement signals (section dwell time and `?u=` internal forward classification) and drafting calm follow-ups for human approval

## Setup

### Option A: Official MIT CLI (Lowest Token Overhead, Recommended for Cron & Headless Runs)

Requires Node.js 20+:

```bash
npm install -g dealportrait

# Interactive OAuth 2.1 login (browser)
dealportrait login

# Or headless / server authentication (create key in DealPortrait Studio -> Settings -> MCP Access)
export DEALPORTRAIT_API_KEY="dpmcp_user_YOUR_KEY"

# Verify connection, workspace, and scopes
dealportrait doctor --json
```

### Option B: Hosted Streamable HTTP MCP Server (24 Tools, OAuth 2.1)

Add DealPortrait to your Hermes `mcp_servers` YAML configuration:

```yaml
mcp_servers:
  dealportrait:
    url: "https://mcp.dealportrait.com/mcp"
    auth: oauth
```

Hermes exposes the tools as `mcp_dealportrait_<tool>` and opens a browser once for OAuth 2.1 login.

## Core Workflow

Always ground proposals in real seller and prospect facts. Never invent customer logos, testimonials, pricing, or unverified ROI metrics.

### 1. Ground Your Seller Playbook Once

Inspect or update your saved company profile, verified pricing tiers, services, and booking link before drafting:

```bash
dealportrait playbook get --json
# Update from a JSON file when first onboarding a workspace:
dealportrait playbook set --file seller-playbook.json --json
```

### 2. Extract the Prospect's Brand Kit

Scrape the target company's public website to extract logos, WCAG-checked brand accents, and public positioning:

```bash
dealportrait prospects create --name "Acme Corp" --website https://acme.example --wait --json
```

### 3. Create a Draft Buyer Room (Pre-Call 1-Pager or Post-Call Proposal)

Generate a starter payload or pipe structured JSON straight over stdin (`--file -`):

```bash
# Inspect starter template schema (swiss_editorial_proposal, executive_monograph, modern_saas_room, diagnostic_audit_brief, obsidian_telemetry)
dealportrait decks create --example swiss_editorial_proposal > proposal.json

# Create unpublished draft from stdin
cat proposal.json | dealportrait decks create --file - --json
```

**Commercial framing guardrail:**
- **Before discovery (permission-based pre-call brief):** Keep it to a crisp 1-page breakdown anchored on the prospect's real context. Omit pricing tiers and ROI calculators until after the call.
- **After discovery (closing proposal):** Upgrade the exact same Buyer Room URL with conservative ROI sliders, Operations/Finance/IT role tabs, and click-to-accept scope sign-off (timestamped SHA-256 Acceptance Certificate).
- **Live calls:** Every published room works both as a responsive web page and as fullscreen **F5** presentation slides on the exact same URL.

### 4. Lint, Screenshot QA, and Human Review

Before publishing or sharing any link, run automated contrast, F5 slide density, and client-name leak checks plus desktop/mobile captures:

```bash
dealportrait decks lint <deck_id> --json
dealportrait decks screenshot <deck_id> --out ./captures
```

Hand the DealPortrait Studio edit URL to the user for quick visual fine-tuning before publishing:

```bash
# Publish only after human approval
dealportrait decks publish <deck_id> --json
```

### 5. Deterministic Cohort ABM Batching (1 to 25 Accounts)

Once the user polishes and locks ONE Master Blueprint in Visual Studio:

```bash
dealportrait blueprints dry-run <blueprint_id> --file accounts.json --json
dealportrait blueprints render <blueprint_id> --file accounts.json --batch-name "Q2 Wave 1" --json
```

Rendering is deterministic (zero extra LLM calls per room) and collects all generated 1200x630 covers into a Draft Contact Sheet for review and CSV export.

### 6. Monitor `?u=` Internal Forwards (Great for Hermes Cron Jobs)

Poll live rooms for returning visits, pricing dwell time, and likely internal forwards (direct visitor IPs are omitted by design):

```bash
dealportrait decks signals <deck_id> --json
```

When a likely internal forward or deep Pricing read is detected, draft a concise 3-line follow-up for the user's approval rather than auto-sending.

## Privacy & Safety Defaults

- All generated rooms start as unpublished drafts.
- Private Buyer Rooms block search engines and AI crawlers by default (`noindex`, dynamic `robots.txt`, and HTTP 403 rejection for AI fetchers) while keeping Slack, LinkedIn, and WhatsApp link previews intact.
- For additional specialized playbooks (`b2b-sales-proposal`, `agency-retainer-pitch`, `audit-to-offer`, `saas-roi-business-case`, `abm-proposal-campaign`, `proposal-autopilot`), install the full open MIT pack: `npx skills add dealportrait/skills -g`.

## References

- Hermes Agent Guide: https://dealportrait.com/hermes-agent/
- Official CLI Docs & Repo: https://dealportrait.com/docs/cli/ | https://github.com/dealportrait/cli
- Hosted MCP Server Reference: https://dealportrait.com/docs/mcp-server/
- Open Agent Skills Repo (MIT): https://github.com/dealportrait/skills
