---
name: hermes-plugin-sdk
description: Build or migrate Hermes plugins that pass catalog checks.
version: 0.1.3
author: Sahil Saghir (Sahil-SS9), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [plugins, sdk, migration, validation, catalog]
    category: software-development
    related_skills: [hermes-agent-skill-authoring]
    upstream:
      repo: Sahil-SS9/hermes-plugin-sdk-builder-and-migration-skill
      path: skills/hermes-plugin-sdk
---

# Hermes Plugin SDK (upstream-maintained)

> **Catalog stub.** This entry is maintained upstream at
> [Sahil-SS9/hermes-plugin-sdk-builder-and-migration-skill](https://github.com/Sahil-SS9/hermes-plugin-sdk-builder-and-migration-skill):
> the repository ships the skill directory (`skills/hermes-plugin-sdk/`) with
> the build and migration guides, a 55-event hook reference, the catalog gate
> fixes, the `preflight.py` checker and the `inventory.py`, `port_tools.py` and
> `compare.py` migration scripts. `hermes skills install official/software-development/hermes-plugin-sdk`
> pulls the current tree live from that repo (quarantined and scanned like any
> hub install) — this directory holds only the catalog metadata, so the vendored
> copy can never go stale.

Build a Hermes plugin on the Python SDK (`hermes_sdk`), or move an existing
`register(ctx)` plugin to it, and run the Hermes plugin catalog's own checks
before submitting. The scripts clone Hermes into a private folder and run
Hermes' validator and the catalog's extra checks on the plugin, so a plugin
passes the catalog gates the first time.

## Prerequisites

- Git, Python 3.11 or newer, and a network connection. The first run downloads
  Hermes and its packages into a private cache (about 2 GB).
- The skill drives its own private copy of Hermes; the installed Hermes is not
  used or changed.

Full documentation: https://github.com/Sahil-SS9/hermes-plugin-sdk-builder-and-migration-skill
