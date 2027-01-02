---
sidebar_label: "Skill catalog providers"
title: "Plugin-served skill catalogs"
description: "Expose a plugin catalog in Skills with provider-owned consent and installation"
---

# Plugin-served skill catalogs

:::caution[Not covered by the Python SDK yet]
`hermes_sdk` does not cover `ctx.register_skill_catalog` yet. The catalog deadline applies to plugins that use it too: starting January 31, 2027, plugin catalog CI rejects Python plugins that do not use the [Python SDK](./plugins/sdk-guide.md). If your plugin needs this API, [ask for a seam now](./plugins/sdk-guide.md#outside-the-current-sdk).
:::

:::caution[Experimental]
`ctx.register_skill_catalog` and `SkillCatalogProvider` are experimental, including their wire fields. Registration can return `None`. Both in-process plugins and `plugins.isolation: host` are supported.
:::

Declare `skills.catalog` in `plugin.yaml` and obtain its ordinary operator grant. Subclass `hermes_cli.skill_catalog.SkillCatalogProvider` with literal `name`, `label` and `implementation_revision` strings, then call `ctx.register_skill_catalog(provider)`. Registration publishes only after a successful plugin load and disappears on unload.

## Synchronous methods

Each method receives one plain JSON request and returns `{"ok": true, "data": ...}` or `{"ok": false, "error": {"code": ..., "message": ...}}`. Unsupported methods return code `unsupported`.

| Method | Input (in addition to context) | Success |
| --- | --- | --- |
| `availability` | none | `state: ready\|hidden\|sign_in_required\|unavailable`, `message` |
| `search` | `query`, `limit` (1–100), nullable opaque `cursor` | `items`, `next_cursor` |
| `inspect` | `id`, nullable `version` | `entry`, `skill_md`, `files`, `preview_complete` |
| `installed` | `limit`, nullable `cursor` | local installation `items`, `next_cursor` |
| `check` | `ids`, nullable `cursor` | update `items`, `next_cursor` |
| `review` | `action: install\|update\|uninstall`, `id`, nullable `version` | exact consent plan |
| `confirm` | `action`, `id`, opaque `review_token`, unique `acknowledgements` | operation outcome |

Core supplies `context.profile_key`, `plugin_key`, `request_id`, `deadline_ms`. Callers cannot select another home or supply authority. Sources are `plugin.<sha256(exact-plugin-key)>.<catalog-name>`, and identifiers append `:<item-id>`. Core stamps source/provider identity and community trust on discovery rows.

Calls run synchronously in Starlette's request threads, outside the event loop and its default executor. At most four catalog calls run at once across all profiles in a process. Further calls fail with `busy` before dispatch. Aggregate routes keep stock results; an unavailable inventory contributes no actions. A stalled provider can hold an admitted request and its slot until it returns, even if the client disconnects.

The per-call budgets are 10 seconds for `availability` and `installed`, 15 for `search`, 20 for `inspect` and `check`, and 60 for `review` and `confirm`. In-process providers must honor the deadline cooperatively. Host isolation bounds response waits, not arbitrary blocking transport writes or plugin execution. No hard cancellation is promised.

## Reviews and outcomes

A review includes `review_id,action,identifier,version,installation_revision,target_relative_path,summary,files,preview_complete,scan,acknowledgements_required,policy_revision,content_digest,setup_guidance,confirmable,review_token,expires_at_ms`. Files describe path, size and add/replace/remove/unchanged. Scanner findings carry stable IDs, severity, category, file/line, description and acknowledgement requirement. A confirmable plan is complete, scan policy is allow/acknowledge, and the required IDs match exactly.

The provider owns durable receipts, exact version/content/policy/owner binding, token expiry, exact acknowledgements, idempotency and pending-operation resume. Revalidate consent before effects. Core stores no review tokens or operation journal and never retries confirmation. A lost confirmation response is `outcome_unknown`, not proof of failure. A subsequent ordinary review must bind to the provider's existing pending operation, and confirm resumes that receipt rather than starting another effect.

Outcomes retain `operation_id,identifier,action,state,outcome,managed_state,message,installation_revision`. State is pending/completed/failed/unknown. Pending and unknown have null outcome. There is no operation polling, settlement endpoint, separate scan/reviewed method or mutation facade.

## HTTP composition

- `/api/skills/hub/official` optionally adds `provider_sources`; `/sources` adds descriptors and installed identity mapping.
- `/hub/search` accepts a provider `source` and opaque cursor. Only providers that report `ready` receive the query. All-source search skips non-ready providers and merges bounded first pages with public results, without a core pagination cache.
- `/hub/preview`, `/hub/review` and `/hub/confirm` route provider identifiers directly. Existing install/update/uninstall aliases require reviewed confirmation.
- `/hub/updates` adds update candidates and source-scoped `provider_errors`, including unsupported checks. Update all does not apply provider updates.
- `/api/skills` joins provider records by installed path and exposes provider provenance, versions, revision and actions. Failed inventory does not make the entire local list unavailable.

Provider identifiers never enter the public bundle installer. With no catalog configured, stock routes keep their normal responses. Catalog metadata does not change model prompts or tool definitions.

## Skill-local provenance

Publish `.hermes-catalog.json` inside each installed skill directory, beside its `SKILL.md`, in the same atomic rename as its files. Only that file is a marker: the same name below a skill root (a reference, a plugin tree kept under `templates/` with its own sidecar, even beside a nested `SKILL.md`) or at the skills root is an ordinary path. Install provider skills at a skill root, never inside another skill's folder.

```json
{"schema_version":1,"plugin_id":"my-plugin","source":"plugin.<digest>.team","identifier":"plugin.<digest>.team:item"}
```

Use the existing public `tools.skill_usage.skill_file_lock` on `<profile>/skills/.locks/catalog.lock` around the short final path/name check and filesystem effect. Complete network and scanner work before taking the lock. Uninstall removes the skill directory and marker together. Never return a core permit or lock through RPC.

Create refuses a marked skill name clash regardless of edit policy. The provider may set marker `local_edits: "allow"|"refuse"` (absent means allow). Local edit/delete/archive/relocate and hub writes honor that policy while the owning plugin is installed with `skills.catalog` declared in its manifest, even when disabled or unavailable. Removing the plugin, or a marker naming a plugin that declares no catalog, makes readable markers ordinary local skills. An unreadable marker refuses only that skill with a repair message. Hub and URL installs drop any marker the bundle ships, so only a provider can mark a skill. An unrelated local write never depends on provider availability. Existing native installations may be marked locally and idempotently by their provider on load. Failed adoption leaves that one installation under ordinary stock guards.

The provider owns its file-integrity and recovery checks. Exclude its marker from package content hashes and uploads. This API has no core projection, ownership lease, background recovery, migration journal or automatic release command. CLI delegation, ratings, payments, ranking and automatic installation are outside scope.
