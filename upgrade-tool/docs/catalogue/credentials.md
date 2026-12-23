# Catalogue: credentials

## 1. Data in this area

Paths are relative to the owning home. Enumerate live homes, not exported profiles, snapshots, backups, working directories, or the user's other CLI installations. `F` means `v2026.8.3`, `Z` means `v1.0.2`. In source references `P` = `agent/credential_pool.py`, `G` = `hermes_cli/auth_oauth_grants.py`, `A` = `hermes_cli/auth.py`, `C` = `hermes_cli/config.py`, `S` = `tools/mcp/auth/storage.py`, `M` = `tools/mcp_oauth.py`. A range in a variant table is inclusive in **data** order. “Floor” in tables means the first *supported* release 0.20.0, not introduction at that release.

|Datum|Scope; first present in chain; enumeration and lifetime|
|---|---|
|`.env`|Each-home, floor–1.0.2. Only backfill *named* homes; never create root dotenv for symmetry. `.op.env` is a separate 1Password bootstrap, not another member (`F:hermes_cli/env_loader.py:211–216,494–504`). `.env.lock` serializes writers from 0.21.6 (`v0.21.6:C:2545ff`).|
|`auth.json`, `auth.lock`, `auth.json.corrupt`|Each-home, floor–1.0.2. Versioned envelope but **not a release stamp**. Enumerate `providers` by key, `credential_pool` by provider key and list members, `suppressed_sources` by provider key. A fallback reader is not a second owner. `F:A:1172–1258,1674–1716`; `Z:A:720–790,1116–1177`. `plugin_oauth` contains independent grants, not pool rows (first 0.22.3, `v0.22.3:hermes_cli/plugin_oauth.py:236–275`).|
|`.anthropic_oauth.json`; `shared/nous_auth.json`; `.copilot_jwt.json`|PKCE singleton each-home; shared Nous mirror root; Copilot exchange cache each-home. All present at floor (`F:agent/anthropic_adapter.py:1477`, `F:A:5207–5226`, `F:hermes_cli/copilot_auth.py:328`). Separate authorities, not renamed copies of `auth.json`. Copilot's core exchange-cache reader is last carried at 0.22.5, removed at 0.22.6 (`git show 1da2eb42dc6`; `Z:hermes_cli/profiles.py:186` still excludes the filename from export). Preserve it, do not convert it to a manual pool credential; any replacement plugin must operate under its own authority. Shared Nous can be redirected by `HERMES_SHARED_AUTH_DIR`: never follow a guessed override (`Z:hermes_cli/auth_nous.py:463–489`). `.anthropic_oauth.json.hermes-spent-rotations.json` is failure evidence from 0.21.0 (`v2026.8.31:agent/anthropic_credentials.py:136–193`); analogous external sidecars are out of scope.|
|`cache/oauth_heal_clean.json`|Each named home, 0.21.2–1.0.2. Provider → filesystem signatures, **not** grants (`v2026.9.11:G:150–249`, `Z:G:353–440`).|
|`mcp-tokens/<safe>.json`, `.client.json`, `.meta.json`|Each-home, floor–1.0.2. Token, client registration, cached authorization-server metadata respectively. For each configured OAuth server use `re.sub(r'[^\w\-]', '_', name).strip('_')[:128] or 'default'`; identify colliding names before acting. Not every JSON is a token. `F:M:196–198,429–529`; `Z:S:173–182,272–280`. Durable CIMD refusal `<safe>.cimd-off` from 0.20.5 (`git log -S _cimd_rejected_path -- tools/mcp_oauth.py`, commit `0b588cb3a42`); refresh-fence `.json.refresh.lock` is not a grant.|
|`mcp-tokens/<safe>.client-binding.json`, `.client-binding.lock`|Each-home, 1.0.1–1.0.2: old sign-in evidence or a settled client/issuer binding. Not metadata and not deleted on an ordinary login wipe (`v1.0.1:S:276–296,472–542`).|
|`pairing/*.json`, `platforms/pairing/*.json`|Each-home, floor–1.0.2. Direct regular JSON files including `<platform>-approved.json`, `<platform>-pending.json`, `_rate_limits.json`; not recursive and **not restricted to those basenames** (`F:gateway/pairing.py:340–376,410–447`, `Z:gateway/pairing.py:293–313,336–355`).|

|Datum (H = each-home; R = root)|First release (F = 0.20.0)|Owner / evidence|
|---|---|---|
|H google_token.json, google_client_secret.json, google_oauth_pending.json; slack_tokens.json|0.20.0|`v1.0.2:skills/productivity/google-workspace/scripts/google_api.py:43`; `v1.0.2:plugins/platforms/slack/adapter.py:6646–6651` `v2026.8.3:skills/productivity/google-workspace/scripts/{google_api.py:42–43,setup.py:44–45}`; `v2026.8.3:plugins/platforms/slack/adapter.py:1819`.|
|H google_chat_user_token.json, google_chat_user_tokens/, google_chat_user_client_secret.json, google_chat_user_oauth_pending{,.json}|F (legacy and per-user helpers already present)|`v2026.8.3:plugins/platforms/google_chat/oauth.py:122–138`; `v1.0.2:plugins/platforms/google_chat/oauth.py:66–86`|
|H vault/ including vault.key, vault.json.enc, vault.keyref|0.21.2; keyref 0.22.6|`v2026.9.11:agent/vault_store.py:187–210,240–259`; `v0.22.6:agent/vault_store.py:274–287`|
|R gateway-connection-tokens.json|0.23.1|`v1.0.2:hermes_cli/gateway_connections.py:354–393,408–432`|
|H webhook_subscriptions.json, teams_pipeline_store.json, feishu_comment_pairing.json, workspace/meetings/{auth,nodes,node_token}.json, weixin/accounts/|0.20.0: webhook, Teams, Feishu, Meet node token; other first writers UNKNOWN|`v1.0.2:hermes_cli/profiles.py:177–185`; `v1.0.2:hermes_cli/left_core_migration/rows.py:176`; `v1.0.2:gateway/platforms/webhook.py:66` `v2026.8.3:gateway/platforms/webhook.py:132`; `v2026.8.3:plugins/teams_pipeline/store.py:18`; `v2026.8.3:plugins/platforms/feishu/feishu_comment_rules.py:33`; `v2026.8.3:plugins/google_meet/node/server.py:38`.|
|H whatsapp/session/ and platforms/whatsapp/session/, provider auth/, webapp/{native-sign-in-tokens,sign-in-registration}.json; browser-profiles/, browser_profiles/, browser_auth/|0.20.0: WhatsApp legacy and browser_auth; 0.22.6: both webapp files; other introductions UNKNOWN|`v2026.8.3:hermes_cli/gateway.py:5468`; `v1.0.2:hermes_cli/home_data_layout.py:32–55`; `v1.0.2:hermes_cli/webapp_sign_in.py:193–217` `v2026.8.3:tools/browser_camofox_state.py:18`; `v0.22.6:hermes_cli/{webapp_sign_in.py:49,webapp_access.py:32}`.|
|H proxy/ including mappings.json; distinct proxy_token caller credential|F for proxy/, UNKNOWN for caller token|`v2026.8.3:agent/proxy_sources/iron_proxy.py:1389–1441`; `v1.0.2:hermes_cli/home_data_layout.py:42–44` Caller token declared by `v1.0.1:hermes_cli/home_data_layout.py:44`; first writer UNKNOWN.|
|Each-home Matrix store and `browser-profile/`|0.20.0; browser snapshots 0.20.6|Sensitive directories: see other-stores §6 for SDK/Chromium data; no bulk move. `v2026.8.3:hermes_constants.py:247–282`; `v1.0.2:plugins/platforms/matrix/adapter.py:831–894`.|
|Each-home `honcho.json`, `hindsight/config.json`, `mem0.json`|0.20.0|Provider-specific settings; other-stores §6 for Honcho/Hindsight, home-layout §6 for Mem0. `v1.0.2:hermes_cli/memory_provider_migration.py:46–53`.|

## 2. Floor

There is **no positive pre-floor discriminator** for these unversioned/independently updated representations. Use installation evidence, not “missing key/file ⇒ old release.” `0.20.0__0.20.1.files.md:L153–162,L167,L183`; `0.20.0__0.20.1.stores.md:L189–193` concerns SDK-owned databases, not an auth database.

- `.env`: ordinary assignments/comments/blank lines; absent or empty named file, repairable whitespace/encoding and ambiguous concatenation can survive. No header required (`F:C:2150–2169,3723–3786`; `F:hermes_cli/env_loader.py:355–453`; `F:hermes_cli/profiles.py:1229–1278`).
- `auth.json`: modern `version:1, providers:{...}`, optionally `active_provider`, pool, suppression, `updated_at`; `systems:{nous_portal:...}` and pool-only map are accepted at floor. Modern branch wins, even if `systems` also exists. Invalid JSON is corruption, not an earlier schema (`F:A:1172–1258`). Shared Nous `_schema:1` is a different file (`F:A:5207–5226`).
- Pool: array per provider, `id,label,auth_type,priority,source,access_token` plus optional tokens/status/expiry/extra; imported secret material and stale auth type can remain. Suppression can be a map rather than a list; floor may never have tried editing it (`F:P:156–267,2960–3032`, `F:A:1674–1716`).
- Anthropic singleton is a JSON object with camel-case `accessToken,refreshToken,expiresAt`; Copilot cache, MCP metadata, token (relative-only `expires_in` permitted) and client registration are independent; absent issuer, configured flag, clean cache or binding does not date a grant (`F:agent/anthropic_adapter.py:1477ff`, `F:hermes_cli/copilot_auth.py:328ff`, `F:M:429–545`).
- Pairing: filename → map, not a row array; approved identities, pending salt/hash and rate limits may be split across both paths. Neither populated legacy directory nor plaintext pending data proves an old installation. Do not approve a legacy code during upgrade (`F:gateway/pairing.py:340–376,410–465,620–655,695–711`).

## 3. Routines

**Shared implementation contract (applies to every entry below).** Scope each-home unless noted. `needed` compares the indicated projection **on the original/read-only overlay**, not file presence alone; when inputs are missing or ambiguous leave just those rows and report owed without secrets. Do not use the running user's env/SDK/keyring, call a plugin, start a process, acquire a Hermes lock, rotate a token or emit payloads. Clocks/IDs: none unless specified. `auth.json` writes use the target store writer (version 1, fresh UTC ISO `updated_at`, private JSON, file 0600, protected parent; compare timestamp shape, not value); stage only when work changes disk output. Omit logging, cache invalidation, locks, temp files and process publication, not the transformations. In every routine **completion ≠ release marker** unless explicitly stated. Absence, an already valid secret method, a manually supplied address, a sorted list or a header is never unique release evidence. Sources: `F:A:1241–1281`, `Z:A:766–790`, `Z:P:2778–2854`, DESIGN §§4–6.

**Verified** (for every table): in `RELEASES` order read `git show $tag:$path`, comparing function bodies via Python `ast.walk`, dropping function docstrings and hashing `ast.dump` with SHA-256; inspect changes in callers, helper constants and `git log --no-merges $from..$to -- <owners>` (not just blob equality). `git grep -n <function> $tag -- '*.py' ':!tests'` finds moved owners. Dated tag mapping: DESIGN §2. Spec lines cited under “absorbs” identify the research names, not an alternative to tagged source.

### dotenv-seed-profile

**Inputs (A01).** Installation data: profile roster, tombstones, root dotenv. Release constants: identity rules. Unavailable: creation era. Machine facts: filesystem identity and platform mode support. `v0.22.5:hermes_cli/profiles.py:1557` · `v0.22.6:hermes_cli/profiles.py:1481` · `v1.0.2:hermes_cli/profiles.py:1489` · `v1.0.2:hermes_cli/update_cmd_maint.py:1096`. `v2026.8.3:hermes_cli/profiles.py:1229-1278` · `v2026.8.31:hermes_cli/profiles.py:1419-1470` · `v2026.9.21:hermes_cli/profiles.py:333-350` · `v0.23.4:hermes_cli/profiles.py:485-511`.

1. Roster evaluated in situ, path aliases by physical identity, source bytes before sanitation. For competing undatable variants publish only common outcomes; never place a placeholder over a possible pending copy. Test a missing profile file with root bytes in last copy and first header releases: copy2 versus literal header; existing empty file survives both.

Preserve undecidable rows and their dependent proof. Report `credentials-profile-settings` only under PASSES.md §4.

Residual (A01): Do not let the header writer occupy an unresolved old pathname. Establish historical roster, inherited source and target era first. Do not skip copying in a proved old variant. See `credentials-profile-settings` in PASSES.md §4.

Fresh branch (FRESH.md §3, Files and directories): Freeze sibling eligibility and original root source before sanitation or skeleton changes. Create the private parent and seed only a qualifying missing named file as specified in FRESH.md §6.

- Datum/scope: `profiles/<name>/.env` / root roster; update tail, **before** root sanitation. Introduced before 0.20.0; last carried 1.0.2.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|0.20.6|Sorted direct dirs, regex `^[a-z0-9][a-z0-9_-]{0,63}$`, exclude literal `default`. Missing file: copy default regular `.env` with `copy2`, else header. `F:hermes_cli/profiles.py:1229–1278`|
|0.21.0|0.21.3|Also exclude tombstoned dirs, not just invalid ids (`v2026.8.31:hermes_cli/profiles.py:1419–1470`).|
|0.21.4|0.22.5|Require identity file or symlink (even dangling): `config.yaml,.env,SOUL.md,profile.yaml,auth.json,state.db`; ghost shells no longer receive secrets. `v2026.9.21:hermes_cli/profiles.py:333–350,1280ff`; `v2026.9.21:hermes_constants.py:271–288`. Still copies at **both** 0.22.2 and 0.22.1.|
|0.22.6|0.23.3|Placeholder only, no root read for content (`v0.22.6:hermes_cli/profiles.py:1481–1500`). Existing copies not scrubbed.|
|0.23.4|1.0.2|Denied roster traversal: recover only own entitled profile, otherwise propagate denial. Live-only selection; never seed an incomplete delete. `v0.23.4:hermes_cli/profiles.py:485–511`.|

1. Select eligible directories by target's roster; needed iff at least one lacks `.env` (`exists`, not a size check). Never seed root. Record unresolved unreadable/aliased targets rather than assuming an empty file.
2. Newest: UTF-8 literal `# Per-profile secrets for this Hermes profile.\n# API keys and tokens set here override the shell environment.\n# Behavioral settings belong in config.yaml, not here.\n`; POSIX chmod 0600. Marker: destination exists. Old copy uses original root bytes/metadata before root is rewritten. No lock; old copy2 timestamps follow source. No process-based entitlement inference.
3. Fixtures: root `X=PLACEHOLDER\n`, eligible missing child → exact root bytes through 0.22.5, exact header thereafter; missing root → header throughout; empty existing child → empty throughout. Tombstone skipped from 0.21.0; identity-less dir skipped from 0.21.4. `Z:hermes_cli/profiles.py:108–115,1489–1505`.
- Absorbs: `0.20.0__0.20.1.files.md:L139`, `0.20.6__0.21.0.files.md:L44`, `0.21.3__0.21.4.files.md:L43`, `0.22.0__0.22.2.md:L33`, `0.22.2__0.22.1.files.md:L26`, `0.22.1__0.22.3.files.md:L21`, `0.22.3__0.22.4.md:L47`, `0.22.4__0.22.5.md:L46`, `0.22.5__0.22.6.files.md:L34`, `1.0.1__1.0.2.md:L111`. Correct the “already placeholder” lead: `git diff v0.22.5 v0.22.6 -- hermes_cli/profiles.py`.

### dotenv-normalize-lines

Damaged input (A02): the release handles “BOM, NUL or undecodable/managed input” as follows: Final pre-reader skips UTF-32, rewrites decodable UTF-16, sanitizes supported lines; read failures return without repair. See `v1.0.2:hermes_cli/env_loader.py:800–855`; the tool applies the target rule: Apply target sanitation and exact binding editor where lossless. Preserve inaccessible file; do not shadow it or delete related keys. Managed-only access is an access error, not proof of corruption. Successful repair leaves no hold; held back: datum only on unresolved input (File and dependent settings).

- Datum `.env`; update tail, config-pass entry; before numbered config edits. Introduced before 0.20.0; last carried 1.0.2. Not rung 13 or 49.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|0.21.0|Sanitize before version check, including a pass that later refuses config (`F:C:2150–2174,3723–3787`).|
|0.21.1|0.23.6|Strict YAML/stamp check precedes this side effect; malformed YAML no longer triggers it (`v2026.9.7:C:1308–1324`). From 0.21.6 writer serialized with `.env.lock`, same logical output (`v0.21.6:C:2545ff`).|
|1.0.0|1.0.2|Ignored user config bypasses even the check (`v1.0.0:C:1171–1189`; `Z:C:1160–1177`).|

1. Applicable pass and existing readable file: decode UTF-8-sig, replacement errors, universal newlines. Remove CR/LF from end of each physical line; preserve original body of blanks and comments (`body.strip().startswith('#')`); otherwise strip both ends. Append LF to each. Do not tokenize/split values, interpolate, or deduplicate keys.
2. Needed iff decoded line arrays differ; private UTF-8 replacement only then. BOM/CRLF alone do not trigger. Marker: no logical difference. Newlines in rewrite follow writer platform. Stopped `.env.lock` never blocks. Owe when pass/managed backend depends on unavailable settings.
3. Fixture `  # c  \n X=aY=b \nZ=q` → `  # c  \nX=aY=b\nZ=q\n`; same input with malformed YAML only this **config** pass stops changing it at 0.21.1 (startup is independent). Ignore-config after 1.0.0 → unchanged.
- Absorbs: `0.20.0__0.20.1.files.md:L139`, `0.21.0__0.21.1.files.md:L52,L61`, `0.21.5__0.21.6.files.md:L67`, `0.23.6__1.0.0.files.md:L47`, `1.0.0__1.0.1.files.md:L33`, `1.0.1__1.0.2.md:L114`.

### dotenv-repair-encoding

Damaged input (A02): the release handles “BOM, NUL or undecodable/managed input” as follows: Final pre-reader skips UTF-32, rewrites decodable UTF-16, sanitizes supported lines; read failures return without repair. See `v1.0.2:hermes_cli/env_loader.py:800–855`; the tool applies the target rule: Apply target sanitation and exact binding editor where lossless. Preserve inaccessible file; do not shadow it or delete related keys. Managed-only access is an access error, not proof of corruption. Successful repair leaves no hold; held back: datum only on unresolved input (File and dependent settings).

**Inputs (A02).** Installation data: dotenv bytes. Release constants: decoder. Unavailable: managed backend. Machine facts: none beyond the shared writer. `v1.0.2:hermes_cli/env_loader.py:800` · `v1.0.2:hermes_cli/config.py:2238`. `v1.0.2:hermes_cli/env_loader.py:800-855`. If the target cannot resolve the affected input, preserve it and report the scoped A02 error, not a §4 notice.

- Datum `.env`; start of credential-loading surface, independent of config-pass eligibility. Introduced before 0.20.0; last carried 1.0.2.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|1.0.2|BOM sniff + NUL strip + same logical line transform (`F:hermes_cli/env_loader.py:355–453`; `Z:hermes_cli/env_loader.py:800–867`).|

1. Read bytes. Refuse UTF-32 LE/BE **before** testing UTF-16 BOM; strict BOM-bearing UTF-16 decode with universal newlines, stop if invalid; otherwise UTF-8-sig with replacement, stop if first decoded line starts U+FFFD. Never use `splitlines()` on Unicode line separators.
2. Strip all NULs, then same line transform as above. Needed iff UTF-16 successfully decoded or decoded line lists differ. Stage clean UTF-8; no write for UTF-8 BOM alone. Marker: no accepted repair left. No lock; owe unreadable/unsupported encoding; do not extend to release/project or 1Password dotenv. Compare physical newlines for target platform.
3. Fixture BOM UTF-16LE `A=PLACEHOLDER\r\n` → UTF-8 `A=PLACEHOLDER\n` on POSIX; `A=\0X` → `A=X\n`. UTF-32 BOM and malformed UTF-16 → same bytes.
- Absorbs: `1.0.0__1.0.1.files.md:L109`, `0.20.0__0.20.1.files.md:L159,L183`.

### auth-normalize-envelope

Damaged input (A03): the release handles “Broken JSON, unsupported shape or read error” as follows: Final parse failure tries copy2 to .json.corrupt and returns empty in memory; unsupported shape returns empty, systems is translated, OSError propagates. See `v1.0.2:hermes_cli/auth.py:720–764`; the tool applies the target rule: Outside a held home, stage the tagged best-effort diagnostic copy with source bytes, mode and `copy2` access/modification times, even for an existing same-byte sidecar with stale metadata. Protect original and prior sidecar in rollback. A held home receives no copy. Translate recognized legacy shape; never serialize empty fallback as recovery. Stop joins on unreadable input. Successful repair leaves no hold; held back: datum only on unresolved input (Participating auth stores).

**Inputs (A03).** Installation data: auth envelope. Release constants: legacy formats. Machine facts: none beyond the shared writer. `v1.0.2:hermes_cli/auth.py:720` · `v2026.8.3:hermes_cli/auth.py:1194` · `v1.0.2:hermes_cli/auth.py:737` · `v1.0.2:hermes_cli/auth.py:1384`. `v1.0.2:hermes_cli/auth.py:720-764`. If the target cannot resolve the affected input, preserve it and report the scoped A03 error, not a §4 notice.

Left for Hermes (A23): Leave the unowned Google Chat token at its legacy path outside auth consolidation. Only anonymous lookup finds it; named discovery uses per-user pending and token paths after explicit sign-in.

Left for Hermes (A06): Keep source and Nous mirror distinct. Do not broadcast guest identity or invent a current login. On demand an eligible profile can adopt or publish to an empty mirror.

Fresh branch (FRESH.md §3, Files and directories): An absent sign-in store is created only when stored evidence proves a modeled START reaches its tagged seed/save with applicable material; otherwise leave absent and report it once by home/store name when an owed seed cannot be established (audit A31). A read of absent `auth.json` returns an in-memory empty store (`v1.0.2:hermes_cli/auth.py:716–723`); do not report an unused optional file as a failed seed or invent a sign-in.

- Datum `auth.json`; open of auth store, persisted on next save. Introduced before 0.20.0; last carried 1.0.2. Before every other auth projection.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|0.20.0|UTF-8; BOM is not accepted JSON (`F:A:1172–1240`).|
|0.20.1|1.0.2|UTF-8-sig, including BOM-prefixed systems object (`v2026.8.13:A:1253–1320`; `Z:A:720–763`).|

1. Decode a real local object. Modern if `providers` **or** `credential_pool` is a dict: only `setdefault('providers',{})`, never replace a present null/scalar, preserve unrelated keys and `systems`. Needed in modern branch iff missing `providers`.
2. Else iff `systems` is a dict: replace with `{version:1,providers:{},active_provider:null}`. If key `nous_portal` present (even null), use `providers:{nous:<value>}`, active `nous`. Old extra fields not copied. Marker = modern branch with providers key. Neither invalid I/O nor an unrecognized object is permission to write an empty store. Private writer/UTC as above; auth lock stopped.
3. Fixture `{systems:{nous_portal:null,other:1}}` → `{version:1,providers:{nous:null},active_provider:'nous'}` plus writer time; `{credential_pool:{},systems:{}}` → original plus `providers:{}` and writer fields. BOM variant only from 0.20.1.
- Absorbs: `0.20.0__0.20.1.files.md:L140,L160`, `0.21.3__0.21.4.files.md:L95`, `1.0.1__1.0.2.md:L265`.

- Absorbs: `0.22.1__0.22.3.files.md:L85`; `0.22.2__0.22.1.files.md:L65`; `0.22.5__0.22.6.files.md:L61`.

### auth-normalize-nous-url

- Datum `auth.json`; open of modern envelope, durable on save, after envelope conversion (old `systems` branch itself does not call it). Introduced before 0.20.0; last carried 1.0.2.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|1.0.2|Exact parsed stale hostname replacement, not a DNS check. Envelope decoder gate above applies. `F:A:2184–2210`; `Z:hermes_cli/auth_nous.py:80,167–175`.|

1. Needed iff `providers.nous` is mapping, stripped `portal_base_url` nonempty and `urlparse(...).hostname` in `{api.nousresearch.com}`. Malformed non-string not an inferred URL.
2. Replace **entire** value with `https://portal.nousresearch.com`; preserve other provider fields. Completion: no stale URL; no version evidence. Same auth writer/time/lock. Fixture `https://API.nousresearch.com/old` → constant; `https://localhost/old` unchanged.
- Absorbs: `0.20.0__0.20.1.files.md:L140`, `1.0.1__1.0.2.md:L265`.

- Absorbs: `0.22.1__0.22.3.files.md:L85`; `0.22.2__0.22.1.files.md:L65`; `0.22.5__0.22.6.files.md:L61`.

### auth-normalize-suppression

- Datum `auth.json`; open during suppression edit, before pool seeding. Introduced 0.20.1; last carried 1.0.2.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.1|1.0.2|Convert mapping keys to list on mutation; plain query never writes (`v2026.8.13:A:1755–1820`; `Z:A:1116–1177`).|

1. Needed iff recognized local `suppressed_sources` dict has a provider with dict value. For each project `[str(k) for k in mapping]` in JSON insertion order. Do not append/remove a source, simulate suppress/unsuppress, sort, or prune empty mappings as if user just unsuppressed one.
2. Marker: array not dict; auth writer/time/lock. Fixture `{p:{b:false,a:null},q:{},r:['x']}` → `{p:['b','a'],q:[],r:['x']}`. Scalars/lists untouched, even if malformed.
- Absorbs: `0.20.0__0.20.1.files.md:L37,L140`, `1.0.1__1.0.2.md:L269`.

### nous-grandfather-welcome-guest

**Inputs (H13).** Installation data: recorded launch evidence, profile/root auth, shared Nous account, sessions and messages. Release constants: guest criteria. Unavailable: launch selection. Machine facts: writer time. `v0.22.0:hermes_cli/welcome_trial.py:132` · `v0.22.4:hermes_cli/welcome_trial.py:132` · `v1.0.2:hermes_cli/anon_auth.py:632` · `v1.0.2:hermes_cli/welcome_trial.py:142`. `v0.22.4:hermes_cli/anon_auth.py:202` · `v0.22.4:hermes_cli/anon_auth.py:995-1023` · `v0.22.4:hermes_cli/welcome_trial.py:136-165` · `v0.22.0:hermes_cli/auth_nous.py:435-498`.

1. On proved local Desktop backend only, evaluate deduplicated launch/root candidates; if alternatives all imply identical owner and write, that result is determinate. Otherwise retain all unresolved candidates. Copy source selection, GUEST_MODEL and shared projection at TO. Recheck under auth then shared transaction; abort on mismatch. Only H12 writes the machine marker for this transition. H30 is independent and runs first. Test missing key plus real message versus false flag, no message or conflicting shared identity.

Preserve undecidable rows and their dependent proof. Report `credentials-welcome-owner` only under PASSES.md §4.

- H owning `auth.json` plus R `shared/nous_auth.json`, Desktop **local backend** startup. 0.22.0–0.22.4 including branch order 0.22.2 then 0.22.1; dropped at 0.22.5. Coordinate with credentials, one write sequence only. (1) Require known local Desktop launch; resolve effective Nous state and actual source (launch first, root fallback; not a shared-only grant). `auth_method=='anonymous'`, `welcome_claim` key absent, including false/null **not eligible**. (2) Search launch then root DB, de-duplicated: `SELECT 1 FROM sessions s WHERE s.model=? AND EXISTS(SELECT 1 FROM messages m WHERE m.session_id=s.id) LIMIT 1`, binding `nous/welcome`; missing or unreadable DB → no. (3) Recheck identity with shared store; different guest/account wins, no write. (4) Set `welcome_claim:true` at source; publish only permitted schema-1 projection with real timestamp, not a clone of auth. Never mint a grant or fabricate history. On success run H12 within the same transaction. Treat auth/shared locks as stopped, preserve transaction order. An unknown launch does not authorize stamping every profile; apply `credentials-welcome-owner` only on the stated disagreement. Fixture guest plus positive conversation plus same shared identity → true at source and qualifying mirror; shared mismatch or no messages → unchanged. Neither `true` nor `false` alone proves grandfathering (new guests also carry the key).
- Single variant: `v0.22.0:hermes_cli/welcome_trial.py:132–168`, `hermes_cli/anon_auth.py:995–1023`, `hermes_cli/auth_nous.py:435–498`; removal `git diff v0.22.4 v0.22.5 -- hermes_cli/{welcome_trial,free_tier_bootstrap}.py`. Absorbs `0.21.7__0.22.0.md:L28`, `0.22.2__0.22.1.files.md:L80`.

### pool-merge-custom-key

Ownership (C12): Raw list conversion does not require a live credential. Preserve unresolved pool bindings, suppressions and candidates; do not prune without proof. No provider-list notice applies.

Left for Hermes (A11): Keep the old list and blanks without the applicable auth add or entry-scoped use. Only the actual unambiguous owner can bind manual rows; withhold rather than delete for shared or missing addresses.

- Datum `auth.json`; on `auth add` before adding the new credential, not ordinary `load_pool`. Introduced 0.20.6; last carried 1.0.2.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.6|1.0.2|Merge historical list into actual keyed provider; no blanket removal of `custom:` (`v2026.8.27:hermes_cli/auth_commands.py:124–154,254`; `Z:hermes_cli/auth_commands.py:60–85,144–169,482–494`).|

1. Resolve exact durable configured provider and *its* legacy pool key, not display name/hostname alone. Needed iff distinct keys and old locally owned list nonempty. If ambiguous which provider would receive it or plugin dispatch owns add, owe; do not prompt/login.
2. Start with current list or `[]`. Track truthy IDs on dict rows. In old list order append every id-less item (even non-dict) and first unseen truthy id, remembering it. Replace target list; delete old key. No cache invalidation needed offline. Auth writer/time/lock. Marker: old list gone. Fixture `[id:A]` + legacy `[id:A,id:B,id:B,{},{}]` → `[id:A,id:B,{},{}]` only under target.
- Absorbs: `1.0.1__1.0.2.md:L270`.

### oauth-consolidate-forks

**Inputs (A09).** Installation data: both pools and singleton files. Release constants: builtin set. Unavailable: executed provider profile. Machine facts: original filesystem identity and stat metadata. `v1.0.2:hermes_cli/auth_oauth_grants.py:550` · `v1.0.2:hermes_cli/auth_oauth_grants.py:790` · `v1.0.2:agent/credential_pool.py:2818` · `v1.0.2:hermes_cli/auth_oauth_grants.py:30`. `v0.23.6:hermes_cli/auth_oauth_grants.py:27-75` · `v1.0.2:hermes_cli/auth_oauth_grants.py:27-39` · `v1.0.2:hermes_cli/auth_oauth_grants.py:573-610` · `v1.0.2:hermes_cli/auth_oauth_grants.py:680-747`. See the [target Machine facts and stock defaults](MACHINE-FACTS.md).

1. Only 0.23.6 onward for plugin branch. Copy builtin declaration set anthropic, openai-codex, xai-oauth, nous. An installed plugin manifest alone is not the return of get_provider_profile. A proved static equivalent declaration and owner may take the ordinary pool path. If unavailable, keep both candidates and skip dependent prune/seed and clean signature for that provider. Test a declared builtin and unregistered lookalike; only builtin reconciles. Clone hygiene is a different caller.

Preserve undecidable rows and their dependent proof. Report `credentials-plugin-grant` only under PASSES.md §4.

**Inputs (A08).** Installation data: root/profile grants and singletons. Release constants: old matching order. Unavailable: era. Machine facts: original filesystem identity and stat metadata. `v2026.9.7:hermes_cli/auth_oauth_grants.py:186` · `v2026.9.11:hermes_cli/auth_oauth_grants.py:270` · `v1.0.2:hermes_cli/auth_oauth_grants.py:748`. `v2026.9.7:hermes_cli/auth_oauth_grants.py:150-231` · `v2026.9.7:hermes_cli/auth_oauth_grants.py:324-444` · `v2026.9.7:hermes_cli/auth_oauth_grants.py:461-529`.

1. Narrow delta: only 0.21.1 uses broad last-resort matching. Require eligible source era before that destructive fallback. Test two unlabelled unrelated tokens: at proved early target apply historical winner selection, next target or undatable fallback retains distinct grants. Do not publish staged mtime cache. Read all roots and profiles before removing a loser.

Preserve undecidable rows and their dependent proof. Report `credentials-grant-era` only under PASSES.md §4. A proved 0.21.1 consolidation of two sign-ins for one account reproduces the tagged fold and reports the affected provider by name after commit (A32 committed result diagnostic; not A08, which reports preservation on unknown era). Never print grant IDs, claims, account identifiers or material (`v2026.9.7:hermes_cli/auth_oauth_grants.py:186–231,341–377,446–458,506–533`).

Residual (A09): Freeze only the affected provider across root, profile and singleton files. Do not prune or generate a clean signature. Revisit owner seeds after resolution. See `credentials-plugin-grant` in PASSES.md §4.

Damaged input (A03): the release handles “Broken JSON, unsupported shape or read error” as follows: Final parse failure tries copy2 to .json.corrupt and returns empty in memory; unsupported shape returns empty, systems is translated, OSError propagates. See `v1.0.2:hermes_cli/auth.py:720–764`; the tool applies the target rule: Outside a held home, stage the tagged best-effort diagnostic copy with source bytes, mode and `copy2` access/modification times, even for an existing same-byte sidecar with stale metadata. Protect original and prior sidecar in rollback. A held home receives no copy. Translate recognized legacy shape; never serialize empty fallback as recovery. Stop joins on unreadable input. Successful repair leaves no hold; held back: datum only on unresolved input (Participating auth stores).

Left for Hermes (A07): Leave unproved clean signatures stale or absent. Never publish staged fingerprints or skip a grant based on them, since a cache miss forces authoritative rescan.

- Datum `auth.json` and optionally `.anthropic_oauth.json` in named and root homes; each-home (skip root itself); open of single-use provider pool **before** reading pool rows. Introduced 0.21.1; last carried 1.0.2. Root and profile writes must be one transaction.

|First|Last|Behaviour / source|
|---|---|---|
|0.21.1|0.21.1|Anthropic, Codex, xAI. Same-id → matching decoded account/sub/email → shared refresh/access token → first candidate without contradictory identity. Blocks reject contradicting identified accounts. Score max comparable expiry-ms/expiry/last_refresh else JWT exp. In-memory fingerprint only `(profile path,profile mtime_ns,profile singleton mtime_ns)`. `v2026.9.7:G:150–231,274–300,324–444,461–529`.|
|0.21.2|0.21.3|Drop identity-only/fallback-to-first matching for rows: id or shared token; carry row lineage into block heal, otherwise common token. Add persisted per-provider clean mark over *both* homes, both paths and their `(mtime_ns,size)` or null, before locking. `v2026.9.11:G:255–315,345–400,548–625`. Unmatched independent grants survive; cannot restore a grant earlier coalesced.|
|0.21.4|0.21.5|Each signature now `(mtime_ns,size,ino,ctime_ns)`, invalidates v2-field mark (`v2026.9.21:G:387–395`; `v2026.9.21:utils.py:37–49`).|
|0.21.6|0.22.5|Add Nous; flat or nested block tokens, require profile refresh, keep agent-key-only Nous rows. Unmatched `manual:hermes_pkce` is a profile's independent login, unlike bare `hermes_pkce`. `v0.21.6:G:26–68,507–545,604ff`; `git log v2026.9.24..v0.21.6 -- hermes_cli/auth_oauth_grants.py`.|
|0.22.6|0.23.5|Issue time rather than largest expiry decides freshness; same-second JWT issue time breaks ties only with local issue stamp, not expiry. `v0.22.6:G:417–458`.|
|0.23.6|1.0.2|Also declared plugin `single_use_refresh_token` providers; not every plugin OAuth row. Missing declaration inaccessible offline → owed. `v0.23.6:G:26–75,550–569,790ff`.|

1. Distinct actual auth stores only (`samefile` including hardlinks); same check separately for singleton files. Classic/no root source → skip. Never infer identity from equal bytes. Missing stores may be treated as empty to compare; I/O error is not absence. Filter raw pool list by OAuth type, nonempty refresh, or `sk-ant-oat` prefix; Nous row additionally needs nonblank flat refresh. Needed when a **dry run** of steps 2–5 changes authoritative bytes or removes a singleton, not just when cache is missing. Compare current data rather than copying a signature from a backup.
2. For each profile OAuth row pick first eligible root OAuth row by truthy equal id, else same nonempty refresh then access token. Adopt candidate only when strictly fresher (`Z:G:454–495`): both JWT `iat` compare then both `last_refresh`/`obtained_at` then tie; otherwise compare available issue stamps then expiry, finally stamped beats unstamped. Copy exactly `access_token,refresh_token,expires_at,expires_at_ms,last_refresh`, dropping missing/None winner fields; set `_POOL_STATUS_FIELDS` null (`last_status,last_status_at,last_error_code,last_error_reason,last_error_message,last_error_reset_at`; also `status_cleared_at` from 0.21.6, `git show a564f777469 -- hermes_cli/auth.py`, `Z:A:952–954`). Preserve root row identity/metadata. Strip matched profile row even if root won. A bare profile `hermes_pkce` row can instead match root singleton **only when root has no OAuth rows**. Unmatched/manual API rows stay. Delete provider list key if no retained rows (not empty local shadow).
3. For device blocks (`openai-codex,xai-oauth,nous`) require profile dict with refresh and nonempty root dict; prefer dict `tokens`, else flat. If pool lineage or common nonempty token, fresher profile replaces root *block*; always remove matched profile block. For Anthropic, if profile singleton decodes with nonblank access, root has grant, and files not aliases: adopt fresher into root singleton else first root PKCE-suffix OAuth row when it exists; remove profile singleton. This path does **not** require a pool-row ID match. `Z:G:573–610,680–747`.
4. If adopted, synchronize root singleton and first exact `hermes_pkce` root row using same ordering. Stage changed root auth, adopted root singleton via camel-case writer, changed existing profile auth; never leave profile deletion without winning root material. `Z:G:748–769,846–877`. Stopped auth locks: profile then root in production; no wait, no OS lock artifacts in stage.
5. Completion = no remaining eligible fork, not a refresh test. Clean-pass cache (from 0.21.2) is private `{provider:[profile_path,sig,anthropic_singleton_sig,root_path,sig,anthropic_singleton_sig]}`; missing sig = null; filter old mark keys to strings with list values. New marks only for clean/absent/alias path, not dirty pass until next clean pass (`Z:G:402–440,821–859`). Paths/stat tied to **committed** originals, never stage/fake values. Compare stat arity, structure and actual file identity, not fixed inode/clock. Two-field authentic mark suggests ≥0.21.2, four-field ≥0.21.4, datum cache only. Missing cache is not work on auth.
6. Fixtures: same ID, root older, profile newer → preserve root ID, newest pair, null statuses, remove profile provider slice. Different IDs, unrelated tokens, no identity → merged at 0.21.1, distinct thereafter. Old/fresh signature same size+mtime, replaced inode → 2-field versus 4-field cache behavior. Agent-key-only Nous vs identical refresh-bearing row at 0.21.6 → former retained, latter consolidated. Compare earlier `iat` and longer expiry against later `iat` and shorter expiry → latter wins from 0.22.6. Plugin-only provider positive declaration at 0.23.6 → same matching as built-ins; unknown declaration → untouched/owed. Alias both auth files → no strip. Multiple equally fresh profiles without ordering evidence: never invent last rotation.
- Absorbs: `0.21.0__0.21.1.files.md:L43,L160`, `0.21.1__0.21.2.md:L92,L98`, `0.21.3__0.21.4.files.md:L44,L150`, `0.21.7__0.22.0.md:L163`, `0.22.1__0.22.3.files.md:L90`, `0.23.5__0.23.6.files.md:L59`, `1.0.1__1.0.2.md:L266`.

- Absorbs: `0.22.1__0.22.3.files.md:L85`; `0.22.2__0.22.1.files.md:L72`; `0.22.5__0.22.6.files.md:L61`.

### pool-normalize-auth-type

- Datum `auth.json`; open pool, after grant heal and before discarding secret-bearing input. Introduced before 0.20.0; last carried 1.0.2.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|1.0.2|`F:P:156–164,2960–3000`; `Z:P:204–210,2793–2807`.|

1. For locally owned dict row, effective raw type = value with default `api_key` for absence. Project `oauth` if provider `anthropic` and string access token begins `sk-ant-oat`; otherwise `str(auth_type or 'api_key')`. Needed iff projected type differs from effective raw type. No action to materialize absent default alone. Compare before borrowed scrub, never look at a redacted token to guess type.
2. Marker: no mismatches. Example manual Anthropic `sk-ant-oat-PLACEHOLDER`, `api_key` → `oauth`; other provider stays `api_key`; explicit null on ordinary row → `api_key`. Auth writer/lock; no new id for a valid row. Absorbs: `0.20.0__0.20.1.files.md:L53,L141`, `1.0.1__1.0.2.md:L268`.

- Absorbs: `0.22.1__0.22.3.files.md:L85`.

### pool-strip-borrowed-secrets

- Datum `auth.json`; every load / serialization of owned pool slice, and of the root fallback rows a profile loads when its own slice for the provider is empty, whether already empty or emptied by the strict heal (for a single-use provider the borrower's changed load is saved to the root by ID; `v2026.9.21:agent/credential_pool.py:857–922,2985–2996`, `hermes_cli/auth.py:870–894`); after type projection; apply again to every *new* seeded row on serialization. Introduced before 0.20.0; last carried 1.0.2.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|1.0.2|Reference-only except manual/owned pairs; `F:agent/credential_persistence.py:16–174`; `Z:agent/credential_persistence.py:16–116`.|

1. Normalize source/provider by strip+lower. Empty, `manual`, `manual:*`, or `(anthropic,hermes_pkce),(minimax-oauth,oauth),(nous,device_code),(openai-codex,device_code),(xai-oauth,device_code)` → unchanged. Else needed iff sanitizer(raw,provider) differs. **Not recursive**: classify top-level keys, normalize camelCase, hyphens and dots, lower; preserve allowlisted metadata; remove secret exact names/suffixes (copy exact tables from pointer).
2. Fingerprint first nonempty from `agent_key,access_token,refresh_token,api_key,token,secret`, then first classified secret value in insertion order, else keep prior string starting `sha256:`. Use str, UTF-8 `surrogatepass`, SHA-256 first 16 hex with prefix `sha256:`. Leave refs, status and counters. No external secret required. Auth lock/time; marker: sanitized equality, not existence of hash for every row.
3. Fixture `source:env:TEST,access_token:PLACEHOLDER,client_id:x` → same source/client_id, no access_token, `secret_fingerprint:sha256:83acce8cff053ecb` (`printf %s PLACEHOLDER | sha256sum`); exact same payload with `source:manual` keeps token. Absorbs: `0.20.0__0.20.1.files.md:L141`, `1.0.1__1.0.2.md:L267`.

- Absorbs: `0.22.1__0.22.3.files.md:L85`.

### pool-reconcile-seeds

**One round in each release pair.** Visit each modeled home/provider pool once, never a fixed-point loop or an extra root typed load from a borrower visit. Within a visit run the tagged raw healer, root/singleton/local publication order, then typed load from the staged result, seed/prune/rank and save once if changed. A subsequent migration may run another independent round. At strict lineage targets, distinguish a surviving independent local grant from the previous load's shared-material seed: the healer can strip the latter while leaving the former, and the still-owning local pool then re-seeds from the effective root provider block with a fresh ID. This can rotate on each reached named-profile load while those predicates remain true; do not make a blanket “stable ID” claim or force rotation when the seed row survives. Verified at 0.21.4 `v2026.9.21:hermes_cli/auth_oauth_grants.py:272–294,441–466`, `agent/credential_pool.py:2393–2405,2719–2744,2985–3057` (strict matching from 0.21.2; `v2026.9.11:hermes_cli/auth_oauth_grants.py:270–292,439–464`).

**Unknown visit order (A33 scoped diagnostic).** Partition interacting home-local grant slices (row identity/material, applicable block and singleton nodes, source dedup, borrower write-through, effective fallback and any coupled priority changes) into connected components. Include possible matches after staged adoption and root reseeding; unrelated rows that happen to share an auth file do not create an edge. On supplied order use that order. Otherwise prove order independence per component, by tagged commuting transitions or bounded enumeration of each once-only order; compare stored associations, values and side effects, ignoring only nonsemantic allocated IDs/stamps when safe. Hold only cross-home changes and dependent projections in components where order dependence cannot be excluded. Independent local/component work proceeds. Report once per provider by name only, without account, grant ID or material. No unproved universal ordering, no second visit to “settle.” Neither A08 nor A32 serves as this diagnostic.

**OAuth dotenv input:** a needed but missing OAuth value in the owning home's `.env` is unknown at every target. Do not equate it with a proved absent source, copy it from another home, guess a process env, prune on that absence or issue sign-in. Declared outside-home stock defaults do not supply in-home evidence.

Damaged input (A30): the release handles duplicate Anthropic IDs by mapping each ID to the last list slot in priority normalization, which can overwrite another row or keep rewriting without a stable result (`v2026.8.27:agent/credential_pool.py:2530–2561,3244–3257`); the tool applies the target rule: If the tagged normalization has no fixed point for the duplicate IDs, report damage and publish nothing for that provider slice. Do not silently deduplicate or keep publishing priority changes.

Residual (A09): Freeze only the affected provider across root, profile and singleton files. Do not prune or generate a clean signature. Revisit owner seeds after resolution. See `credentials-plugin-grant` in PASSES.md §4.

Left for Hermes (A10): Preserve source references, suppressions, unknown-backed rows and fingerprints rather than borrowed plaintext. Real sessions can rehydrate or withhold seeds; missing values do not prove opt-out.

- Datum `auth.json`; open of noncustom pool; singleton then env then stale prune then priority. Introduced before 0.20.0; last carried 1.0.2. Needed iff at least one **determinate** allowed source contributes a disk-different row, duplicate of same source, or explicit deletion under singleton rules below. A missing process secret cannot be used to prove a deletion.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|0.20.0|Source dedup/upsert without status reset (`F:P:2250–2301,2337–2851`).|
|0.20.1|0.20.6|When incoming access token differs and prior `last_status` not null, clear six status/error fields. `v2026.8.13:P:2391–2450`.|
|0.21.0|0.21.0|If stored access empty and nonempty `extra.secret_fingerprint`, compare fingerprint instead; no false unbench for unchanged borrowed token. `v2026.8.31:P:2774–2825`.|
|0.21.1|0.21.3|After fork heal, protect inherited disk rows in the pruning pass; Codex/xAI singleton seeder still reads effective provider state **without** a source-path guard (`v2026.9.7:P:2475–2534,2712–2784`).|
|0.21.4|0.21.5|External-login opt-out; include stored `env:` names and contiguous numbered siblings. `v2026.9.21:P:2511–2564,2866–2936`.|
|0.21.6|0.21.7|Guard Nous and Codex/xAI singletons borrowed from root if profile owns rows. `v0.21.6:P:2641–2678,2798–2816`; `git show bf23bccef38`.|
|0.22.0|0.22.1|Nous guest without free-tier inference no longer seeds inference pool even with a bearer (`v0.22.0:P:2640–2675`; `v0.22.0:hermes_cli/anon_auth.py:228–232`).|
|0.22.3|0.22.5|Config reads can be frozen per session (`git show cb54b6bcd6b -- agent/credential_pool.py`); do not override a known session snapshot with launch config.|
|0.22.6|0.23.6|Profile seeding through declared provider hook taking values; plugin/exchanged/ambient values owed, no generic env override for such provider (`v0.22.6:P:2599ff,2741ff,2860ff`).|
|1.0.0|1.0.2|Changed token clears model benches/kinds too, including if only model cooldowns set (`v1.0.0:P:2236–2294`; commit `b3c481af9a1`).|

1. Local recognized seed inputs only. On the exact tagged upsert missing-ID allocation use `machine.new_uuid_hex()[:6]`; `PooledCredential.from_dict` also defaults an absent ID for the typed snapshot. Preserve present IDs even if falsey, and persist the typed default only when that snapshot has an eligible save (`v2026.8.13:agent/credential_pool.py:226–240,2391–2407`; `v1.0.2` same path `:255–275,2233–2245`). Then use target source→provider mapping, skip suppressed sources. For explicit Anthropic: API-key-only preference drops `hermes_pkce,claude_code`; else `hermes_pkce` from camel-case home singleton, optional external Claude login (do not access); opt-out drops `claude_code`. For Nous: guard root-source/nonempty local rows; truthy state without usable inference material removes `device_code,manual:device_code` only; else `device_code` with fields/labels exactly at `Z:P:2405–2439`. No role for guessed guest eligibility. Codex/xAI use nested `tokens.access_token`, copy refresh, last_refresh, provider base URL; honor Codex suppression. MiniMax from local state with ISO expiry → epoch ms, bad expiry → None; Qwen external CLI and profile hook require external authority. `Z:P:2351–2569`.
2. Env: configured provider registry API-key names, special OpenRouter, Anthropic order `ANTHROPIC_TOKEN,CLAUDE_CODE_OAUTH_TOKEN,ANTHROPIC_API_KEY`. Prefer explicit dotenv value; `op://` with no known resolved scope → owe. Numbered `BASE_2...` until first missing; additionally existing `env:NAME`. Compute target source/label/base URL and provenance only when known. Do not fabricate values for all registry providers. `Z:P:2571–2587,2604–2702`.
3. Upsert by exact `source` in list order; first matching row survives, remove later duplicates. New: `uuid4().hex[:6]`, max priority+1 (empty→0), label fallback source. Existing: skip id, priority, None and nonempty old label, update eligible fields/extras; genuine token change resets `last_status,last_status_at,last_error_code,last_error_reason,last_error_message,last_error_reset_at` and newest model benches as above. Compare *disk-safe* exports before deciding to write; serialize via borrowed sanitizer. Exact payload mapping/serializer at `Z:P:253–298,2229–2284,2327–2350`. Preserve existing IDs; test generated ids by uniqueness/6 hex, timestamp as shared contract. Auth store locks stopped.
4. Marker: all determinate active sources represented once, with matching disk-safe material. Fixtures: duplicated `device_code` → first id retained; new singleton → one row not a second singleton; changed token + exhausted row → status unaffected at floor, null from 0.20.1; same borrowed fingerprint → not cleared from 0.21.0. External opt-out → drop only adopted Claude row. `_2` and `_4` with missing `_3` → seed `_2`, not `_4` unless persisted `env:` reference. Nous guest/non-free with valid token → remove device-code sources from 0.22.0; leave singleton and unrelated manual row. Model-benched rotated row at 1.0.0 → benches cleared. Unresolved live inputs → leave affected rows/owe.
- Absorbs: `0.20.0__0.20.1.files.md:L53,L141`, `0.20.6__0.21.0.files.md:L46,L54`, `0.21.3__0.21.4.files.md:L45`, `0.21.7__0.22.0.md:L53,L165`, `0.22.2__0.22.1.files.md:L129`, `1.0.1__1.0.2.md:L268`.

- Absorbs: `0.22.1__0.22.3.files.md:L85`.

### pool-seed-custom

Ownership (C12): Raw list conversion does not require a live credential. Preserve unresolved pool bindings, suppressions and candidates; do not prune without proof. No provider-list notice applies.

- Datum `auth.json`; open `custom:` pool, alternative to noncustom seed; introduced before 0.20.0; last carried 1.0.2. Shares source upsert/status rules of preceding routine at same target (not a second upsert implementation).

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|0.20.0|Match one key returned by `get_custom_provider_pool_key` (`F:P:2887–2958`), no rotation-status reset.|
|0.20.1|0.20.6|Upsert clears six status fields on access change and prior non-null status (`v2026.8.13:P:2391–2450`). At 0.20.6, resolve entries through the merged compatible custom-provider view, retaining name normalization and single-key selection (`v2026.8.27:P:455–483,3122–3161`).|
|0.21.0|0.21.0|Same sources; compare stored fingerprint instead of empty borrowed token on rehydration (`v2026.8.31:P:2774–2825`).|
|0.21.1|0.22.1|Accept all candidate keys of matching URL (durable slug and legacy name) (`v2026.9.7:P:2664–2711`; `git show b81383ec215`).|
|0.22.3|0.23.5|Use effective frozen config when supplied (`git show cb54b6bcd6b -- agent/credential_pool.py`).|
|0.23.6|0.23.6|Placeholder `api_key` beside `key_env,api_key_env,key_cmd` no longer seeds/keeps a config row. `v0.23.6:P:2755–2802`; `Z:P:2730–2775`.|
|1.0.0|1.0.2|Genuine key change on an existing row also clears model cooldowns/kinds (`v1.0.0:P:2236–2284`), even if no provider-wide status. For rotation fixtures use `pool-reconcile-seeds` with source `config:alpha`.|

1. Needed iff projecting applicable non-suppressed config sources changes disk-safe rows. For custom entry strip key/name, normalize URL (strip and rstrip slash). Seed `config:<name>` when key truthy and (`has_usable_secret(key)` or none of the reference fields truthy), API key type and label stripped name or source. Next for model mapping `provider` trimmed lowercase `custom`, nonempty base URL and first nonblank string `api_key` then `api`, seed `model_config` iff normalized pool key matches candidate(s) for model URL. No command execution or reference interpolation. Reuse upsert, strip borrowed raw key before write, feed active set to prune. Auth lock/time/id as preceding routine.
2. Marker: equal projected config sources. Fixture matching configured alpha and custom model, both nonblank literal dummy values → one `config:alpha` and one `model_config`, normalized URL, labels and fingerprints; existing manual row unchanged. Candidate alias only accepted from 0.21.1; conflicting frozen views owe. Placeholder plus `key_env` after 0.23.6 → no config seed, old stale reference can be pruned; no unconditional deletion of unrelated source.
- Absorbs: `0.23.5__0.23.6.files.md:L60,L119`, `0.22.2__0.22.1.files.md:L129`.

- Absorbs: `0.22.1__0.22.3.files.md:L85`.

### pool-prune-borrowed-grants

Residual (A09): Freeze only the affected provider across root, profile and singleton files. Do not prune or generate a clean signature. Revisit owner seeds after resolution. See `credentials-plugin-grant` in PASSES.md §4.

Damaged input (A03): the release handles “Broken JSON, unsupported shape or read error” as follows: Final parse failure tries copy2 to .json.corrupt and returns empty in memory; unsupported shape returns empty, systems is translated, OSError propagates. See `v1.0.2:hermes_cli/auth.py:720–764`; the tool applies the target rule: Outside a held home, stage the tagged best-effort diagnostic copy with source bytes, mode and `copy2` access/modification times, even for an existing same-byte sidecar with stale metadata. Protect original and prior sidecar in rollback. A held home receives no copy. Translate recognized legacy shape; never serialize empty fallback as recovery. Stop joins on unreadable input. Successful repair leaves no hold; held back: datum only on unresolved input (Participating auth stores).

- Datum `auth.json`; pool open, after applicable seed(s). Introduced before 0.20.0; last carried 1.0.2. This removes obsolete *source representations*, not expired tokens.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|0.21.0|Filter all loaded entries against available singleton/env sources; ordinary pool preserves env sources, custom doesn't (`F:P:2852–2885,2990–3032`).|
|0.21.1|0.21.5|Protect existing IDs read by single-use provider fallback; apply pruning only to others in that case, owner prunes its own. `v2026.9.7:P:2712–2784`; `Z:P:2703–2727,2812–2835`.|
|0.21.6|0.23.5|Also protect borrowed Nous fallback rows. `v0.21.6:G:26–68`; `git show 6a3db7c4874`.|
|0.23.6|1.0.2|Also protect declared single-use plugin providers, never guess declaration for a missing plugin (`v0.23.6:G:26–42`; `v0.23.6:P:2803ff`).|

1. Keep manual and active sources, then remove only if prunable: `env:` iff prune_env_sources (true for custom); else borrowed source per sanitizer or exact `hermes_pkce`. No pruning a noncustom env reference merely because missing from current process. In fallback preserve existing disk IDs, not every newly introduced row. Never interpret absent external keychain/CLI evidence as a negative. Needed = known removable IDs not protected; verify removed ids absent, no other row lost. Auth lock/time.
2. Fixtures: obsolete custom `config:x` removed, manual peer stays. Ordinary `env:X` lacking value stays. Missing local PKCE backing in borrowing profile: pre-0.21.1 pruning could lose inherited row; from 0.21.1 do not delete root's live row. Unknown external backing → owe. No unique release marker.
- Absorbs: `0.21.0__0.21.1.files.md:L55,L62`, `0.21.1__0.21.2.md:L203`, `0.21.3__0.21.4.files.md:L97`.

- Absorbs: `0.22.1__0.22.3.files.md:L85`.

### pool-normalize-priorities

- Datum `auth.json`; end of pool open, after both seed/prune branches. Introduced before 0.20.0; last carried 1.0.2.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|1.0.0|Post-seed rank actual Anthropic entries, persist changed rows. `F:P:2303–2335,2990–3032`.|
|1.0.1|1.0.2|Check pre-seed list copy for stored reorder; post-seed order guard preserves disk order on mere seed/prune, actual removed IDs. `v1.0.1:P:2285–2315,2778–2852`; `v1.0.1:agent/credential_pool_selection.py:367–380`.|

1. Only provider `anthropic`. Manual/manual:* (strip lowercase predicate) stable sort by old priority; seed sort by `(source rank,priority,label)` in order `env:ANTHROPIC_TOKEN,env:CLAUDE_CODE_OAUTH_TOKEN,hermes_pkce,claude_code,env:ANTHROPIC_API_KEY`, unknown last. Enumerate manuals then seeds zero-based, replace priority in row's slot via ID index. Needed iff priority differs; nonunique/missing IDs require target `from_dict` semantics, never reorder by lexical credential ID. No new gaps. Preserve other providers, ownership and concurrent-save guards (preflight removes concurrency); auth lock/time.
2. Marker canonical priorities, not necessarily raw array sort. Fixture `hermes_pkce(4),manual:a(8),env:ANTHROPIC_TOKEN(2)` → ranks `2,0,1` by identity. Already canonical after seed-only addition: preserve saved order at 1.0.1. Absorbs: `0.20.0__0.20.1.files.md:L53`, `1.0.0__1.0.1.files.md:L46`, `1.0.1__1.0.2.md:L268`.

- Absorbs: `0.22.1__0.22.3.files.md:L85`.

### pool-bind-custom-address

Damaged input (A12): the release handles “Address normalizes to empty” as follows: Reader strips trailing slashes; cannot establish a valid binding. See `v1.0.2:agent/custom_entry_pool.py:148–169`; the tool applies the target rule: Use same normalized view, retain unbindable row without borrowing another endpoint; no repeated dirty write. Successful repair leaves no hold; held back: datum only on unresolved input (One pool entry).

**Inputs (A12).** Installation data: custom endpoint text. Release constants: URL normalization. Machine facts: none beyond the shared writer. `v1.0.2:agent/custom_entry_pool.py:62` · `v1.0.2:agent/custom_entry_pool.py:148`. If the target cannot resolve the affected input, preserve it and report the scoped A12 error, not a §4 notice.

Left for Hermes (A11): Keep the old list and blanks without the applicable auth add or entry-scoped use. Only the actual unambiguous owner can bind manual rows; withhold rather than delete for shared or missing addresses.

- Datum `auth.json`, read config; open selected custom endpoint, **after** ordinary pool reconciliation. Introduced 0.23.2; last carried 1.0.2.

|First|Last|Behaviour / source|
|---|---|---|
|0.23.2|1.0.2|Bind unrecorded owned manual rows once, before filtering runtime view (`v0.23.2:agent/custom_entry_pool.py:42–75,126–166`; `Z:agent/custom_entry_pool.py:62,148–166`).|

1. `needed`: unambiguous active configured entry with nonblank stripped **entry** base_url, actual owning non-built-in pool, row source manual/manual:* and blank stripped recorded URL. `builtin_pool_address` returning **empty string** also excludes a built-in; only `None` means custom alone. Do not use caller's override target or guess between endpoints sharing one pool.
2. Set only those `base_url` to entry address with trailing `/` stripped; persist owner only. Runtime view then filters by provenance and origin, but **never delete withheld rows**. Marker: bound rows no longer blank, not evidence of 0.23.2 (earlier writers can also bind). Auth writer/lock; no external discovery. Slash-only input leaves an empty normalized view, not a new owner. Preserve the row and report A12 without repeated saves.
3. Fixture `custom:a` manual blank + `env:X` blank + manual already `https://old.invalid`: config `https://new.invalid/path/` → only first gets `https://new.invalid/path`. Root fallback, ambiguous frozen address, plugin registry uncertain → do not write to borrower. Absorbs: `0.23.1__0.23.2.files.md:L19,L21,L51`.

### pairing-merge-directories

Damaged input (A13): the release merges each alternate file on its own (`v0.21.6:gateway/pairing.py:305–312`). An active file it would rewrite while its read is denied (read as `{}`, so its content would be lost) or a link it would replace: that file only is left byte-identical and reported once as `pairing-unreadable-active:<active file>`; the other files are merged and published as the release publishes them (a scoped hold on the slot's reruns, never a whole-member hold). A settled readable link needs no write and is not damage. An alternate directory that cannot be listed: `Path.glob` yields nothing, so nothing is merged from it; reported once as `pairing-unlisted-alternate:<alternate directory>`, the pair continues. Where the tagged constructor raises (undecodable alternate, non-directory, unencodable before 0.21.3, a dangling or looping active path), nothing of the member is staged; reported once as `pairing-open` (state.stop). A link loop anywhere is what the native `exists()`/`is_file()` say of it: absent. Windows matches `*.json` case-insensitively, other platforms exactly.

Left for Hermes (A13): Keep both directories and active values. A valid profile open can merge direct maps again with active values winning and no marker. Reject path-like overrides under the 1.0.0 guard.

Fresh branch (FRESH.md §3, Files and directories): Resolve the active side against the original layout. Create that directory with its parents on construction even without merge candidates, then merge. A missing active directory alone qualifies on this branch. Never seed grants.

- Datum pairing JSON family; start of gateway/PairingStore constructor. Introduced before 0.20.0; last carried 1.0.2. No dependency on provider auth.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|0.20.5|Implicit `PAIRING_DIR` captured at import, explicit profile selects home (`F:gateway/pairing.py:59,340–376,431–447`).|
|0.20.6|0.21.2|Implicit selection at construction/call, explicit override retained (`v2026.8.27:gateway/pairing.py:59–89,396–406,454–477`).|
|0.21.3|0.21.5|Private writer escapes otherwise unencodable surrogate strings on change (`v2026.9.14:utils.py:299–313`) (`v2026.9.14:gateway/pairing.py:280–305`).|
|0.21.6|0.23.6|Accept UTF-8 BOM on both sides (`v0.21.6:gateway/pairing.py:259–265,292–312`).|
|1.0.0|1.0.2|Explicit name now validated via `get_profile_dir`: invalid path-like name rejected before I/O, default canonicalized; valid existing reserved names still recognized. `v1.0.0:gateway/pairing.py:345–355`; `v1.0.0:hermes_cli/profiles.py:443–455`.|

1. Resolve active via `get_hermes_dir('platforms/pairing','pairing',home=...)`: legacy with content wins even if new also has content; empty legacy stub doesn't shadow new. Alternate is opposite resolved location. Skip only the merge for absent alternate or equal resolved directories. Earlier implicit import/override under unknown launch home → owe, never guess outside profile. `F:hermes_constants.py:247–282`.
2. For direct regular `*.json` of alternate: load dict or `{}`, skip empty. Active basename map (missing/nonmapping/bad parse read by Hermes as `{}`); `merged=dict(alt);merged.update(active)`. Needed if merged differs. Private write only then; never remove source or deep-merge values. Do not treat denied read as safe overwrite. Directory-lock or pending code age is not a merge prerequisite. Marker: alternate contributes no absent key; no random salt/code generation or clock for this operation.
3. Fixtures: alt `{a:1,x:{left:1}}`, active `{x:{right:2}}` → `{a:1,x:{right:2}}`; source unchanged. BOM alternate accepted from 0.21.6. Aliased dirs → no-op; explicit `../x` refused at 1.0.0. An override or import-time scope changing active side affects which conflicting value survives.
- Absorbs: `0.20.0__0.20.1.files.md:L167`, `0.20.5__0.20.6.files.md:L54`, `0.21.2__0.21.3.md:L73`, `0.21.5__0.21.6.files.md:L70`, `0.22.0__0.22.2.md:L148`, `0.22.2__0.22.1.files.md:L58`, `0.22.1__0.22.3.files.md:L47`, `0.22.3__0.22.4.md:L201`, `0.22.4__0.22.5.md:L112`, `0.22.5__0.22.6.files.md:L57`, `0.23.6__1.0.0.files.md:L41,L49`, `1.0.1__1.0.2.md:L253`.

- Fixture: alternate `{a:1,b:2}` plus active `{b:3}` → `{a:1,b:3}`; changed active file private (0600), alternate untouched.

- Sources and absorbed entries: `v2026.8.3:gateway/pairing.py:340-376`; `v2026.8.27:gateway/pairing.py:80-86,451-477`; `v0.21.6:gateway/pairing.py:252-275`; `v2026.8.3:gateway/pairing.py:340-396`; `v2026.8.27:gateway/pairing.py:80-86,396-407,451-477`; `v0.21.6:gateway/pairing.py:252-275,292-312`.

### mcp-capture-client-evidence

Left for Hermes (A18): Preserve unresolved client, token, metadata, CIMD refusal and evidence. Capture before destructive handling and never fabricate or replace a binding, since an existing bad binding also suppresses capture. Actual discovery checks issuer and can demand login.

Fresh branch (FRESH.md §3, Files and directories): On a proved binding save create the private parent as needed, using only existing client and issuer evidence. Do not register or mint a grant.

- Datum `mcp-tokens/<safe>.client-binding.json`; start of configured OAuth provider, **before** preregistration/wipe could destroy old evidence. Introduced 1.0.1; last carried 1.0.2.

|First|Last|Behaviour / source|
|---|---|---|
|1.0.1|1.0.2|Capture old client ID and recorded issuer, not final binding. `v1.0.1:S:493–519`; `v1.0.1:tools/mcp/auth/flows.py:880–906,1062–1074`.|

1. Opened configured client with nonempty configured id; skip if other issuer already owns alternate registration. Needed iff **no binding path exists**, token file exists, and projection yields pair below. Existing malformed/other-client binding still suppresses creation. Never infer opened server from a stray sidecar.
2. Both cached client and tokens JSON mappings; require nonempty string *old stored* `client_id` (no strip). `recorded = tokens.hermes_issuer`; only when falsy use `str(valid_cached_metadata.issuer)`. Truthy non-string → no fallback. Require nonempty string; stage `{"client_id":old_id,"evidence":recorded}` 0600. Do not erase/change token/client/metadata, do not set `issuer` instead. Marker: Hermes-produced evidence binding shape ≥1.0.1, binding file alone insufficient. Binding lock stopped. No random/clock; no network to manufacture evidence.
3. Fixture client `id-old`, configured `id-new`, token issuer `https://a.invalid/as/` → evidence for `id-old` including trailing slash. Empty issuer + valid metadata → metadata issuer; absent client ID, existing corrupt binding or truthy numeric issuer → untouched. Absorbs: `1.0.0__1.0.1.files.md:L21–26`.

### mcp-normalize-client-method

- Datum `mcp-tokens/<safe>.client.json`; load cached registration (new registrations use same coercion on save). Introduced 0.20.2; last carried 1.0.2.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.2|0.21.0|Validate **before** coercion, then validate corrected payload again. `v2026.8.16:M:517–550`.|
|0.21.1|0.21.2|Coerce raw mapping before model validation; save only on successful validation (`v2026.9.7:M:295–318,344–365`).|
|0.21.3|0.21.5|Shared atomic/private JSON writer on actual write (`v2026.9.14:M:258–264,392–412`).|
|0.21.6|1.0.0|BOM reader now accepts valid registration after BOM (`v0.21.6:M:388–401,538–555`).|
|1.0.1|1.0.2|Remove `hermes_configured` before validating; preserve only literal true on coercive rewrite (`v1.0.1:S:398–434`).|

1. Need: target-readable SDK-equivalent valid registration whose `client_secret` truthy and raw method missing/null/`''`/`'none'`. Never infer from key presence alone. Preserve explicit `client_secret_basic` or any other supported explicit method. If unable to validate, owe; never print SDK error repr containing a secret.
2. Set only effective method before SDK projection; write `model_dump(mode='json',exclude_none=True)` (can add SDK defaults/remove fields, not just string replacement); newest puts `hermes_configured:true` back only when old value `is True`. If nothing coerced do not rewrite just to add/remove marker. Marker: method explicit; not release proof. No live transport, clock or lock needed.
3. Fixtures: valid registered id `test`, SDK-required fields, dummy secret `PLACEHOLDER`, omitted method → SDK dump + `client_secret_post`; explicit basic/secretless → unchanged; BOM only eligible from 0.21.6. True configured marker survives 1.0.1 rewrite; string `"true"` does not. Absorbs: `0.20.1__0.20.2.files.md:L36`, `0.21.2__0.21.3.md:L71`, `0.21.5__0.21.6.files.md:L70`, `1.0.0__1.0.1.files.md:L48`.

### mcp-bind-refresh-issuer

Left for Hermes (A17): Preserve the original mtime of every unchanged relative-only token file through staging, no-op publication and rollback. Without absolute expiry, Hermes computes expiry from mtime plus duration. A genuine issuer stamp or strip may change mtime; never infer issuance from it.

- Datum `mcp-tokens/<safe>.json`; start of OAuth surface after tokens + metadata restored, before refresh decision. Introduced 0.21.3; last carried 1.0.2.

|First|Last|Behaviour / source|
|---|---|---|
|0.21.3|0.21.5|Stamp legacy refresh token once, strip mismatch; `v2026.9.14:tools/mcp_oauth_provider.py:77–94,138–180`; `v2026.9.14:M:359–390`.|
|0.21.6|1.0.0|UTF-8-sig reader also admits BOM token/metadata (`v0.21.6:M:388–401`).|
|1.0.1|1.0.2|Metadata provenance/re-discovery can require fresh server evidence before deciding a conflict; do not decide ownership by hostname or stale cache. `v1.0.1:tools/mcp/auth/coordinator.py:127–139,346–414`; `git show 63430f5e845 -- tools/mcp/auth`.|

1. Only activated identified storage with SDK-acceptable current token, truthy refresh, effective valid metadata issuer. Normalize both issuer strings by removing trailing slashes (`or None`). Need iff current issuer known and stampable missing issuer or unequal nonempty stored issuer. No rewrite for equivalent strings. No eligible context → owed discovery if a grant awaits use. Do not infer server issuer from endpoint, ID, JWT, or metadata belonging to another resource.
2. Missing: re-read raw object, bail for truthy old stamp even if slash-only; otherwise add only `hermes_issuer` as normalized current string. Different: re-read, remove `refresh_token` **and** `hermes_issuer`; preserve access/expiry/unknown keys. Never refresh to check. Completion matching issuer or missing refresh after conflict; authentic stamped token suggests ≥0.21.3. Do not edit timestamp or expiry fields. Preserve original file mtime on unchanged images, including restore, but use genuine writer timing on a real rewrite; private write, skip refresh fence (no POST).
3. Fixtures: `{access_token:PLACEHOLDER,refresh_token:PLACEHOLDER}` + verified issuer `https://a.invalid/s/` → add `hermes_issuer:https://a.invalid/s`. Verified different issuer → remove only both keys above; path/case differences count, a trailing slash alone doesn't. Unverified conflict under new evidence rule → owe. Absorbs: `0.21.2__0.21.3.md:L52–59`, `1.0.1__1.0.2.md:L289,L320`.

### vault-file-key-mode

Left for Hermes (A20): Preserve file key, ciphertext and reference. The reader prefers the file and may repoint a moved keychain vault only after successful adoption.
- datum / scope: `vault/vault.key` / each-home; POSIX permission bits of the existing key only.
- trigger: a modeled START reaching the file-key reader of an existing encrypted vault. Mere presence or request-time use is insufficient. Introduced: 0.21.2. Last carried: 1.0.2.
- needed: known eligible file-key access, existing readable regular key and effective mode differs from 0600; never create a vault just to exercise the reader. A broken link/unreadable file or unknown target mode is not authorization to create a key. On a non-POSIX installation whose effective mode semantics are not established report, do not project Linux bits.
- completion marker: same key bytes and effective 0600 where supported; not a release marker.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.2|0.22.5|Read existing key bytes then best-effort chmod; pre-read failure cannot authorize chmod.|`v2026.9.11:agent/vault_store.py:240–259`|
|0.22.6|1.0.2|Existing file key takes precedence over keyref; best-effort chmod **before** reading; does not need keychain access.|`v0.22.6:agent/vault_store.py:273–287`; `v1.0.2:agent/vault_store.py:313–327`|

1. Resolve the real existing file using the home overlay and original link identity. Preserve ciphertext and reference; never open/decrypt data or stage keys in logs. Before 0.22.6 establish readability as the real reader would before changing mode.
2. Change only permission metadata in the transaction; on target-equivalent OSError leave unresolved and report. This does **not** reenact initial Fernet key generation. For the newer variant inability to read *after* a permitted mode repair is not evidence that the file should be replaced. `v1.0.2:agent/vault_store.py:319–328`.
- order: after target vault directory policy if provable, before a genuine vault read; independent of OAuth/pairing. Stopped-means-stale: none; never obtain live vault lock. Never-guess: Windows/foreign ownership or unresolved path → owe; no use of host keychain. Non-determinism: none. Markers: mode only, no positive era marker.
- absorbs: `0.21.1__0.21.2.md:L219`, `0.22.5__0.22.6.files.md:L113` (qualifies their unchanged-key conclusion: **bytes** stay unchanged).
- verified: `git log --diff-filter=A v1.0.2 -- agent/vault_store.py`; `git diff v0.22.5 v0.22.6 -- agent/vault_store.py`; `git grep -n 'chmod(self._key_path' TAG -- agent/vault_store.py`.
- fixtures: existing 0644 readable key → same bytes, 0600; already 0600 unchanged; absent file plus keyref → no file created. Old unreadable file: don't apply a later reader's chmod ordering. New readable file plus keyref: unchanged keyref. Membership follows the two spans above. Engine gap: need overlay stat/chmod that preserves file/link identity and journals metadata (DESIGN §5 HomeView has no chmod).

### proxy-directory-mode

Fresh branch (FRESH.md §3, Files and directories): Create the private directory offline only when a modeled START reaches the writable state helper. A request or status probe does not authorize creation.
- datum / scope: `proxy/` directory metadata / each-home; trigger: a modeled START that reaches the writable Iron Proxy state-directory helper, not a request or status-only probe. Introduced: before 0.20.0. Last carried: 1.0.2.
- needed: missing directory on eligible helper access, or an extant eligible proxy directory on a target with POSIX mode semantics and actual mode other than 0700. Completion marker: directory mode 0700; neither its existence nor the mode dates the installation.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.0|1.0.2|Best-effort chmod 0700 on the actual directory; the read-only path resolver does not tighten. No recursive chmod.|`v2026.8.3:agent/proxy_sources/iron_proxy.py:365–395,1423–1426`; `v1.0.2` same `:149–160,526–528`|

1. Enumerate existing H `proxy/` without reading secret values. Where a modeled START reaches the helper and target policy/physical target are established, compare original directory mode. Preserve every child and the directory identity; do not generate CA, edit the mapping or start the proxy.
2. Apply the eligible directory creation or mode effect through transaction metadata support. Unsupported or unauthorized chmod is tolerated by the real helper; report unresolved protection without marking it complete.
- order: before proxy mapping access; independent of .env normalization. Stopped-means-stale: none. Never-guess: if mode/link/OS semantics cannot be represented, leave/report. Non-determinism: none. Markers: no release marker. Absorbs: no directly named spec entry found. Verified: `git grep -nF 'd.chmod(0o700)' TAG -- agent/proxy_sources/iron_proxy.py` across the chain; pre-floor `v2026.7.30:agent/proxy_sources/iron_proxy.py:377–389`. Fixtures: existing 0755 proxy directory containing untouched mapping → 0700, identical content; 0700 → no-op; absent on modeled START reaching helper → create private directory; absent on probe → no change. Membership: 0.20.0 in all 32 target cells. Same engine metadata gap as the vault entry.

## 4. Order within the area

A total order for independent trigger groups, not a claim that the gateway must start after the CLI. Within a multi-row pool keep raw-row type evidence before borrowed-secret projection; aggregate steps into one owner save where possible (`Z:P:2778–2854`).

1. Update tail / config: `dotenv-seed-profile` → `dotenv-normalize-lines`; run numbered config rungs in config catalogue. A process that loads dotenv before the update can run `dotenv-repair-encoding` earlier; never retroactively sanitize bytes before an old-version backfill copies them.
2. Startup file load: `dotenv-repair-encoding`. Auth read/mutation: `auth-normalize-envelope` → `auth-normalize-nous-url` → `auth-normalize-suppression` → `welcome-settle-reservation` (home-layout, serve boot from 0.22.0) → `nous-grandfather-welcome-guest` then `welcome-mark-machine` on eligible successful local Desktop start (0.22.0–0.22.4) → `pool-merge-custom-key` for bound inputs. Auth store saves are conditional; never synthesize an interactive add.
3. Pool open: `oauth-consolidate-forks` → `pool-normalize-auth-type` → `pool-strip-borrowed-secrets` → `pool-reconcile-seeds` or `pool-seed-custom` → `pool-prune-borrowed-grants` → `pool-normalize-priorities` → `pool-bind-custom-address` on endpoint access. Root material adopted during a profile heal must be observed by later units; re-evaluate owner seeding to fixed point rather than snapshot root once.
4. Gateway: `pairing-merge-directories`. MCP: `mcp-capture-client-evidence` before preregistration may replace client data, then `mcp-normalize-client-method` on actual cached client and `mcp-bind-refresh-issuer` before refresh (`Z:tools/mcp/auth/flows.py:880–906`, `Z:tools/mcp/auth/coordinator.py:389–428`). Before introductions omit absent units; 0.21.1 moves strict config parse ahead of config-pass sanitizer; 1.0.1 adds pre-seed priority probe, not a second rank step.

5. Independent feature opens: `vault-file-key-mode` before an eligible file-key read; `proxy-directory-mode` before proxy mapping access. Neither opens an unused store.

Cross-area prerequisites (base = target state declarations before their deferred indexes; a dependency never authorizes creating an unused store):

|Consumer|Input|Phase / condition|
|---|---|---|
|pool-reconcile-seeds|config: provider preference/eligibility; credential and environment evidence|After dotenv preparation and known effective provider config for the original session. Never substitute launch preferences for a session snapshot. `git show cb54b6bcd6b -- agent/credential_pool.py`; `v1.0.2:agent/credential_pool.py:2351–2405,2547–2575,2662–2703`.|
|nous-grandfather-welcome-guest|sessions/messages H and R; auth authority|After base/auth-normalize-envelope, preserving true source and shared identity; no generic session backfill needed merely to find a prior message. `v0.22.0:hermes_cli/welcome_trial.py:132–168`.|
|pool-merge-custom-key, pool-seed-custom, pool-bind-custom-address|config provider identity/URL|After eligible config-rung-12 and config-model-canonicalize; address binding after ordinary pool reconciliation; no implicit operator auth-add. `v1.0.2:agent/credential_pool.py:2730–2810`; `git grep -nE 'def (_migrate_legacy_custom_pool_key\|entry_scoped_pool)' v1.0.2 -- '*.py'`.|
|mcp-capture-client-evidence, mcp-normalize-client-method, mcp-bind-refresh-issuer|config OAuth server selection or client settings|After config-rung-46 / config-mcp-disable-suspicious for configured enabled servers; capture original client evidence before any registration/wipe of that file. No network. `v1.0.1:tools/mcp/auth/storage.py:276–296,472–542`; `v1.0.2:tools/mcp/auth/storage.py:272–332`.|

## 5. Membership table

|routine|0.20.1|0.20.2|0.20.3|0.20.4|0.20.5|0.20.6|0.21.0|0.21.1|0.21.2|0.21.3|0.21.4|0.21.5|0.21.6|0.21.7|0.22.0|0.22.2|0.22.1|0.22.3|0.22.4|0.22.5|0.22.6|0.22.7|0.23.0|0.23.1|0.23.2|0.23.3|0.23.4|0.23.5|0.23.6|1.0.0|1.0.1|1.0.2|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|dotenv-seed-profile|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.23.4|0.23.4|0.23.4|0.23.4|0.23.4|0.23.4|
|dotenv-normalize-lines|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|1.0.0|1.0.0|1.0.0|
|dotenv-repair-encoding|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|auth-normalize-envelope|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|
|auth-normalize-nous-url|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|auth-normalize-suppression|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|
|pool-merge-custom-key||||||0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|
|oauth-consolidate-forks||||||||0.21.1|0.21.2|0.21.2|0.21.4|0.21.4|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.23.6|0.23.6|0.23.6|0.23.6|
|pool-normalize-auth-type|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|pool-strip-borrowed-secrets|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|pool-reconcile-seeds|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.21.0|0.21.1|0.21.1|0.21.1|0.21.4|0.21.4|0.21.6|0.21.6|0.22.0|0.22.0|0.22.0|0.22.3|0.22.3|0.22.3|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|1.0.0|1.0.0|1.0.0|
|pool-seed-custom|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.21.0|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.23.6|1.0.0|1.0.0|1.0.0|
|pool-prune-borrowed-grants|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.23.6|0.23.6|0.23.6|0.23.6|
|pool-normalize-priorities|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|1.0.1|1.0.1|
|pool-bind-custom-address|||||||||||||||||||||||||0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|
|pairing-merge-directories|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.6|0.20.6|0.20.6|0.20.6|0.21.3|0.21.3|0.21.3|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|1.0.0|1.0.0|1.0.0|
|mcp-capture-client-evidence|||||||||||||||||||||||||||||||1.0.1|1.0.1|
|mcp-normalize-client-method||0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.21.1|0.21.1|0.21.3|0.21.3|0.21.3|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|1.0.1|1.0.1|
|mcp-bind-refresh-issuer||||||||||0.21.3|0.21.3|0.21.3|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|1.0.1|1.0.1|
|nous-grandfather-welcome-guest|||||||||||||||0.22.0|0.22.0|0.22.0|0.22.0|0.22.0||||||||||||||
|vault-file-key-mode|||||||||0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|
|proxy-directory-mode|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|

## 6. Left to Hermes

|Verdict|Class, target owner, old-shape acceptance and consequence if deferred|
|---|---|
|pull in|Format cleanup formerly described as pruning: `pool-prune-borrowed-grants`. From 0.21.1 fallback rows no longer subject to destructive old pruning; deletion at wrong owner can revoke access. `Z:P:2818–2835`.|
|leave|MCP relative expiry: **read-time** RAM rebasing via `int(max(mtime+int(expires_in)-now,0))`, or stored absolute expiry; `expires_at=now+int(expires_in)` only on genuine token generation/save. Startup alone never persists rebased model. `F:M:456–512`; `Z:S:330–359`. Oldest relative-only file still accepted; no section 3 step needs a refresh. Don't give a grant a fresh full TTL.|
|A03: diagnostic copy only|Auth parse corruption recovery, `auth.json.corrupt` preservation; read errors propagate, not new empty credentials. Oldest unparseable input cannot be converted; no overwrite. `Z:A:720–751`. Spec: `0.22.1__0.22.3.files.md:L78`, `0.22.2__0.22.1.files.md:L65`, `0.22.5__0.22.6.files.md:L61`.|
|leave|Clone/restore grant hygiene is an explicit new clone/restore operation, not a signed-in profile heal. Original singleton/flat pool/blocks still accepted; no dependence on performing clone. `Z:G:79–221,266–345`.|
|leave|Refresh fences, spent generations, selection-driven status changes and shared Nous mirror reconciliation are runtime authority, not a second store upgrade. The tagged cooldown recency/expiry merge is part of an otherwise owed pool save, using the migration clock (EAGER); it is not a reason to synthesize a pool save. Old files/no sidecar accepted; no refresh or cache invalidation required to compare a fork. `Z:agent/anthropic_credentials.py:165ff`, `Z:hermes_cli/auth_nous.py:558ff`, `Z:S:67–135,532–542`. On demand adopt eligible shared identity or publish a shareable identity into an empty mirror; never broadcast a guest or copy renewal across accounts (`v2026.9.11:hermes_cli/anon_auth.py:250–255,290–359`; `v1.0.2:hermes_cli/anon_auth.py:632–700`). Spec: `0.21.1__0.21.2.md:L76`.|
|leave|Derived OAuth clean marks: missing/corrupt/wrong arity causes fresh authoritative scan at 1.0.2. Never claim upgraded data on the strength of the cache, never put staged inode/path in it. `Z:G:382–440,821–859`.|
|leave|Pending pairing expiry, lock, attempt limits, approval/revocation are runtime; hashed pending entries and split approved maps still read. Do not reissue codes or turn legacy plaintext into approved users. No merge depends on active code. `Z:gateway/pairing.py:278–291,326–343`; `git grep -nE 'def (approve|revoke|generate_code)' v1.0.2 -- gateway/pairing.py`.|
|leave|Opt-in legacy `.env` key cleanup: `doctor --fix` removes a conflicting `HERMES_MAX_ITERATIONS` when YAML `agent.max_turns` or legacy root value exists; absent/equal values ignored. Old ghost still recognized, may shadow config if boot bridge fails. Password changes/logouts/config unset remove explicit shadowing assignments on user request, not routine blanket deletes (`Z:hermes_cli/doctor_config.py:625–649`; `Z:hermes_cli/dashboard_password.py:282–313`; `Z:hermes_cli/credential_lifecycle.py:208–213`). `LLM_MODEL,OPENAI_MODEL` and Vercel runtime removals are numbered config work, **not here** (`Z:hermes_cli/config_migrations.py:253–263,935,1052`).|
|leave|Dashboard endpoint edit: old plaintext `api_key` still read; only on actual applicable save without a new key does editor lift it into an owned `.env` variable and set `key_env`. Raw `${...}` refs are not plaintext; 0.23.2 avoids clobbering cross-endpoint secrets. No startup or auth-store conversion requires inventing an edit. `0.23.1__0.23.2.files.md:L43`; `Z:hermes_cli/web_routers/config_env.py:749–755`.|
|leave|Outside home. Old encrypted blobs have policy-dependent handling; without keychain cannot guarantee every old secret decrypts, affected Desktop connections may need sign-in; no headless step depends on it. `Z:apps/desktop/electron/main.ts:7649ff,8014ff,17030ff`; `Z:apps/desktop/electron/secret-storage-policy.ts:82ff`; `Z:apps/desktop/electron/gateway-connections-store.ts:804–825`. Spec: `0.20.1__0.20.2.files.md:L42`. See `home-layout-desktop-secret`.|
|leave|CLI/keychain/1Password, OAuth refresh, plugin exchange, suppression opt-in, frozen/running secret scope or authority of a request cannot be simulated. Old refs accepted on real use; unresolved rows can remain unusable/offline. `Z:P:2351–2404,2441–2490,2547–2587,2662–2702`. Spec: `0.21.1__0.21.2.md:L76`. See `credentials-plugin-grant`.|
|leave|Real SDK discovery, registration, secret transport, binding settlement and CIMD refusal happen on use; legacy unstamped token/client still accepted subject to issuer checks, refusal can require login. Never post the secret or fill an issuer from a URL guess. In-memory transport fixup is deliberately not another file step: project SDK client info, coerce before authorization-code exchange or refresh request construction, then revalidate in memory (`v2026.8.16:M:1072ff`; `Z:tools/mcp/auth/coordinator.py:885–899,918`). If current/cached metadata would send a configured secret elsewhere, 1.0.1 discards that metadata from context and re-discovers before refusal (`v1.0.1:tools/mcp/auth/coordinator.py:524–561`). `Z:tools/mcp/auth/coordinator.py:290–414`; `Z:S:435–491`; `Z:tools/mcp/auth/flows.py:880–906`. See `credentials-mcp-proof`.|
|leave|Not a generic credential scrub; only comment old ATIF/ATOF env and add selector after validated TOML. Old input remains retryable; exporter behavior may remain legacy until then. `Z:hermes_cli/update_cmd_maint.py:1196`; `1.0.1__1.0.2.md:L156`. See `home-layout-relay-selector`.|

### Additional spec-entry crosswalk

The following execution-order entries are also absorbed by the routine(s) for their named datum in §3; aggregate pool lines cover type, reference-only serialization, seeding/pruning and priority together. These are pair-spec line numbers, not git line numbers.

|Spec|Dotenv|Auth envelope/suppression, grants and pools|Pairing / MCP|
|---|---|---|---|
|`0.20.0__0.20.1.files.md`|L67–68|L37,L52–53,L90–92|L93|
|`0.20.1__0.20.2.files.md`|L65–66|L91|L36,L92–93|
|`0.20.2__0.20.3.md`|L86–87|L155|L150,L156|
|`0.20.3__0.20.4.md`|L94–95|L162|L157,L163|
|`0.20.4__0.20.5.md`|L57–58|L126|L121|
|`0.20.5__0.20.6.files.md`|L68–69|L103|L54,L95,L104|
|`0.20.6__0.21.0.files.md`|L44,L52,L63–64|L46,L54,L96–97|L91|
|`0.21.0__0.21.1.files.md`|L52,L56,L61|L43,L55–56,L62|L56|
|`0.21.1__0.21.2.md`|L109,L113|L92,L98,L201–203|L188|
|`0.21.2__0.21.3.md`|L89,L92|L178–179|L52,L71,L73,L165,L180–181|
|`0.21.3__0.21.4.files.md`|L43,L61–62|L44–45,L95–97|L99–100|
|`0.21.4__0.21.5.md`|L90,L93|L185–187|L169|
|`0.21.5__0.21.6.files.md`|L67,L89–90|L129–130|L70,L131–132|
|`0.21.6__0.21.7.md`|L54,L57|L145–147|L130|
|`0.21.7__0.22.0.md`|L71,L74|L53,L162–165|L148|
|`0.22.2__0.22.1.files.md`|L26|L65 (recovery, §6), L72,L129|L58|
|`0.22.1__0.22.3.files.md`|L21|L78 (recovery, §6), L85,L109|L47,L125|
|`0.22.5__0.22.6.files.md`|L34|L61|L57|
|`0.23.3__0.23.4.md`|L36|—|—|
|`0.23.4__0.23.5.md`|L62,L64|L154|L155,L174|
|`0.23.5__0.23.6.files.md`|L77,L79|L59–60,L115–119|L123|
|`0.23.6__1.0.0.files.md`|L61,L63|L109|L41,L49,L110–111|
|`1.0.0__1.0.1.files.md`|L62,L65,L109|L111–114|L21,L48,L116,L119|
|`1.0.1__1.0.2.md`|L111,L114|L265–270|L253,L289|

|Class|Final reader, oldest shape and dependencies|Verdict|
|---|---|---|
|service tokens|Slack reads its original token list and combines it with configured tokens; Google Workspace scripts use the home token. Do not simulate auth, refresh outstanding requests or copy into `auth.json`. No §3 step requires network refresh. `v1.0.2:plugins/platforms/slack/adapter.py:6646–6651`; `v1.0.2:skills/productivity/google-workspace/scripts/{google_api.py:42–43,gws_bridge.py:23–42}`.|leave|
|Google Chat identity|With no email still selects legacy path; identified users use their own token/pending records. Discovery intentionally excludes the legacy file when its owner is unknown. A single legacy token is **not** evidence for a particular email. Enrollment remains explicit; no §3 prerequisite. `v1.0.2:plugins/platforms/google_chat/oauth.py:66–86,111–118,165,348`.|leave|
|keychain adoption and key relocation|Old file key wins. On reading a moved keychain-backed vault Hermes may create a new owned keychain entry and atomically repoint the ref; a failed write preserves the old entry, and the original entry may still serve another copy. Never emulate this with only local bytes. Explicit `vault key migrate` is separate. Ciphertext can remain inaccessible without original key. `v1.0.2:agent/vault_store.py:313–332,409–434,463–475`. File mode work below is not key migration.|Leave to the owner.|
|connection token cache|Python reads bound sets by id, falls back to unbound URL and checks normalized address; lookup does **not** persist that projection. Real issuance or re-point edits use the token writer. Electron import can require external userData and decrypt capability; only `home-layout-desktop-secret` can report an evidenced failure. `v1.0.2:hermes_cli/gateway_connections.py:377–393,408–432`; `v1.0.2:apps/desktop/electron/gateway-connections-store.ts:790–808`.|leave local lookup; do not infer import failure|
|adapter grants / extracted plugins|Keep opaque subscription and account files, do not move/merge approvals or mint new secrets. Core reads dynamic webhook subscriptions; Teams plugin explicitly retains original store. Reader compatibility for extracted Feishu, meetings and Weixin providers UNKNOWN. No general pool conversion consumes those payloads; feature-use checks may inspect them read-only. `v1.0.2:gateway/platforms/webhook.py:66,448`; `v1.0.2:hermes_cli/left_core_migration/rows.py:176`; `v1.0.2:hermes_cli/left_core_migration/platform_use.py:105`; `v1.0.2:hermes_cli/profiles.py:177–185`.|See `credentials-adapter-grants`.|
|login and client profile data|Keep every original path; distinguish a path selected in place from a directory move. Native web sign-ins are digest/expiry records accessed by the webapp; don't renew them offline. WhatsApp credentials require the owning client. Browser profile snapshots may contain cookies; do not remove or amalgamate them. Format compatibility of arbitrary external clients UNKNOWN. `v1.0.2:hermes_cli/webapp_sign_in.py:170–217`; `v1.0.2:hermes_cli/home_data_layout.py:32–55`; `v1.0.2:hermes_cli/browser_connect.py:460–535`.|`credentials-whatsapp-session`|
|proxy state|Read older mappings through the proxy parser, not as provider pool grants. Never regenerate CA, mappings or service tokens from secret names. Mapping changes require actual sandbox configuration; check directory tightening separately (below). `v2026.8.3:agent/proxy_sources/iron_proxy.py:1389–1445`; `v1.0.2` same `:151–158,521–528`; `v1.0.2:hermes_cli/home_data_layout.py:42–44`.|leave operational mapping/issuance|

The only user-facing notices for this area are `credentials-profile-settings`, `credentials-grant-era`, `credentials-mcp-proof`, `credentials-adapter-grants`, `credentials-whatsapp-session`, `credentials-copilot-cache`, `credentials-plugin-grant`, `credentials-welcome-owner` (PASSES.md §4). Apply the listed predicates, not mere file presence.

## 7. Capabilities and engine gaps

The historical welcome-guest check reads existing session/message rows with ordinary SQLite; no SQLite extension, FTS, JSON SQL or writable schema needed. Existing vault-key and proxy-directory mode repairs need journalled metadata-only chmod on the resolved object, not file replacement or recursive chmod. `engine/api.py:28–112,169–197` supplies bytes, glob, staged file/dir writes and cross-home views, **not** read-only stat/mtime/inode/ctime, samefile/resolve/lstat, dangling-link recognition, secure permission/parent creation policy or verbatim cross-home `copy2` metadata. These affect profile roster/seed, pairing alias/active selection, auth/singleton identity and OAuth clean marks. A content hash cannot replace samefile. Need final absolute paths/signatures for a portable clean-mark strategy; legitimate rename changes ctime/inode. Never mark staged files clean. `HomeView.write_text` retains BOM; use explicit byte output for rewrites which deliberately remove it. Historic logical newlines use the source writer's OS. Private file mode applies to stage/backup as well as result. Family-specific datum levels cannot be encoded by a single static `Step.datum` for all MCP names/pairing files; root+profile grant operation cannot be skipped based on only one home. Need family enumeration, per-target evidence and transactional dependent writes. `Evidence.level(home,datum)` is per concrete datum, not a registry of future provider identities. SDK-equivalent local validation/model projection must be version-pinned; no Hermes imports allowed.

**Two inputs cannot be dated by any credential predicate.** (1) A missing eligible named `.env` beside a populated root is byte-identical whether an old copy is overdue or a newer release owes only a placeholder. (2) Two same-provider independent grants with different IDs/tokens but no distinguishing identity are accepted as distinct from 0.21.2 onward, yet are collapsed by 0.21.1. On these inputs there is no `needed` that both reproduces the older release and is false for every later shape. Do not copy root secrets or discard a grant merely because the engine picked the earliest possible source. Scope a trusted `--from`/explicit decision to the unresolved case, or report it owed; a cache fingerprint on another datum is not proof of the writing release. See `v0.22.5:hermes_cli/profiles.py` versus `v0.22.6:hermes_cli/profiles.py:1481–1500`, `v2026.9.7:G:186–221` versus `v2026.9.11:G:270–295`, DESIGN §§5–6.

## 8. Unknowns

First writers not established for all extracted provider files or the proxy caller token. Compatibility of external clients and vault-directory/proxy-audit-file permission policy is UNKNOWN; the two mode routines do not extend to descendants.

- UNKNOWN: historic effective environment, secret manager/plugin answers, launch-home/import-time pairing override, first claimant among ambiguous endpoint mappings, external login ownership, backend permissions and original platform in a relocated installation. Owe affected rows; absence of external material is not a removal signal.
- UNKNOWN: final inode/path/ctime after engine rename and reliable cross-home link identity under the current API. Leave cache stale/missing rather than asserting a valid clean fingerprint; stop a destructive fork operation without identity evidence.
- UNKNOWN: exact serialized SDK defaults for every historical MCP SDK build and provider extension. Equivalent validation required before changing a marginal client/metadata object; no external package or network was used. Stray server names/collisions cannot establish activation.
- UNKNOWN: an earlier release from these credentials alone; mixed-format files, preexisting newer-looking keys, and missing private files do not establish release or consent. No synthetic home was run; evidence is release source, not a production grant test.
