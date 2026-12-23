# What survives a cumulative upgrade?

## 1. Decision table

**No blanket deferral is safe.** The final application does not rerun every historical update tail. In particular, a prefix receipt, an ADD COLUMN, a configuration stamp or a terminal queue status can close the only opportunity. Preserve the prerequisite **before** the closing write. One additional local write path belongs in the catalogue: J15. The other deterministic parts already have owners. This is a static audit of the specifications and tagged callers, not a claim that the engine implements them or that a live client has run.

184 distinct decisions: 61 STILL-WORKS, 61 STILL-WORKS-IF, 40 LOST, 21 BLOCKS, 1 PULL-IN. A decision is one independently actionable residual case, not a count of affected installations. A row for runtime-only work tests whether leaving it to its real trigger is safe; it does not promise a successful remote operation. LOST means no equivalent completion by the tool plus **core** 1.0.2 for that case, not necessarily deleted bytes. In particular, the behavior of third-party replacements is UNKNOWN. BLOCKS applies to the dependency described, not automatically to every home.

| ID | Item / data | Needs | Verdict | Reason |
|---|---|---|---|---|
| C01 | Unreadable live YAML | operator repair | BLOCKS | Effective load can use memory or newest good mapping, not migrate the broken document. |
| C02 | Config backup rings | real save and clock | STILL-WORKS | A qualifying load/save rotates by reason, skipping empty, equal or same-second collisions. |
| C03 | Quick snapshots and failure restore | backup or failure | STILL-WORKS | Explicit restore and failed boot migration use actual images; no generic newest-image rollback. |
| C04 | xAI retirement | operator choice | STILL-WORKS | Doctor reports listed retired IDs; only an authorized fix rewrites matching selections. |
| C05 | Template provisioning | release example and setup | STILL-WORKS-IF | Setup seeds only an absent config; defaults serve absent files. |
| C12 | Custom providers #12 | unresolved managed mapping only | BLOCKS | Raw list conversion itself is local, including literal placeholders; never resolve a key just to translate it. |
| C21 | Plugin enablement #21 | missing inventory | LOST | The unstamped activation sweep was withdrawn. |
| C34 | Personality reset #34 | hidden definitions | LOST | A later stamp suppresses comparison against previously hidden presets. |
| C45 | Connections #45 | plugin-only platform/toolset | LOST | Unknown allowlist membership prevents adding connections to explicit lists and existing known lists. |
| C49 | Vercel #49 | managed binding or failed edit | LOST | A readable node24 assignment is local. |
| C52 | Browser #52 and first save | launch env, PM roots, original cwd | LOST | A stamped file suppresses another browser adoption. |
| C53 | Still missing browser config | real launch | STILL-WORKS-IF | Keep file absent and unmanaged, with original dotenv, until stamp_missing_config runs. |
| C55 | Split-use proof #52/#55 | effective pre-split use | BLOCKS | A new stamp can erase the only evidence of eligibility. |
| C56 | Real failed config rung | fixed input | STILL-WORKS-IF | Retain unstamped status or stop at the last successful prefix, not 57. |
| A01 | Undated missing profile dotenv | none (retired, F5=B) | RETIRED | Owner ruling F5=B: the target's own sweep decides; no hold and no notice. |
| A02 | Unreadable or managed dotenv | original backend or valid encoding | BLOCKS | Startup independently repairs BOM UTF-16 and NULs, not UTF-32 or invalid encodings. |
| A03 | Corrupt auth envelope | repair and authority | BLOCKS | Read can preserve corrupt bytes but cannot reconstruct credentials. |
| A04 | Clone/restore grant hygiene | real clone | STILL-WORKS | Clone/restore checks singleton, flat pool and blocks when creating a copy. |
| A05 | Renewal fences and cooldown | live grant owner | STILL-WORKS | Use reads status and spent-generation evidence, tolerates absent sidecar and fences refresh. |
| A06 | Nous mirror | shareable identity and actual shared path | STILL-WORKS-IF | Keep distinct source and mirror, no broadcast of guest or invented current login. |
| A07 | OAuth clean cache | authoritative file signatures | STILL-WORKS-IF | Leave stale or absent; do not emit a staged fingerprint. |
| A08 | Undatable broad fork collapse | trusted lineage and era | LOST | 0.21.2 preserves distinct ambiguous grants, as does Z. |
| A09 | Plugin grant consolidation | provider declaration and ownership | BLOCKS | The heal still needs single-use declaration and both owners. |
| A10 | External pool seeds and suppression | CLI, command, keychain, plugin, frozen scope | STILL-WORKS-IF | Keep source refs, suppression state, unknown-backed rows and fingerprints, not borrowed plaintext. |
| A11 | Custom pool owner and endpoint | real selected entry | STILL-WORKS-IF | Keep old list and blanks; only applicable auth add migrates the old key, not generic boot. |
| A12 | Slash-only custom address | valid endpoint | LOST | Trailing slash removal leaves empty text, not a binding. |
| A13 | Pairing directory override | actual valid profile | STILL-WORKS-IF | Keep both directories and active values. |
| A14 | Pairing lifecycle | clock and operator | STILL-WORKS | Real approval, expiry, attempt and revocation logic reads hashed pending and approved maps. |
| A15 | Ghost env and deliberate cleanup | doctor or explicit unset | STILL-WORKS | Doctor fix compares max-turns keys; equal or absent ignored. |
| A16 | Endpoint inline key | applicable dashboard edit | STILL-WORKS | Plaintext remains readable. |
| A17 | MCP relative lifetime | original token mtime and clock | STILL-WORKS-IF | Keep relative-only file mtime on untouched/no-op paths, including staging and rollback; never refresh TTL just by copying. |
| A18 | MCP discovery, registration and transport | SDK and actual issuer | STILL-WORKS-IF | Keep old client, token, metadata, CIMD refusal and evidence; capture before wipe, never fabricate a binding. |
| A19 | Unrecoverable old MCP evidence | trusted old registration | LOST | An existing malformed binding suppresses initial evidence; absent valid client or ambiguous sanitized basename cannot identify a grant. |
| A20 | Vault key adoption and permissions | original OS user and keychain | STILL-WORKS-IF | Preserve file key, ciphertext and reference. |
| A21 | Proxy state and modes | sandbox owner and OS | STILL-WORKS | Writable directory lookup attempts 0700, read-only lookup does not; provisioning reads mappings and owns CA and token changes. |
| A22 | Slack and Workspace tokens | service use | STILL-WORKS | Adapter combines local and configured Slack token lists. |
| A23 | Google Chat user identity | identified account | STILL-WORKS-IF | Preserve unowned token at legacy path. |
| A24 | Local gateway token projection | connection selection | STILL-WORKS | Read bound set by ID then normalized unbound URL; no write on lookup. |
| A25 | Webhook subscriptions | adapter use | STILL-WORKS | Core webhook loads persisted subscriptions on real use. |
| A26 | Extracted adapter grants | Teams, Feishu, meetings or Weixin plugin | LOST | Core preserves artifacts and use probes, not a universal reader. |
| A27 | Web sign-in records | actual client and clock | STILL-WORKS | Digest and expiry gate native sign-in; an expired login is rejected, not a migration failure. |
| A28 | WhatsApp client session | original client | LOST | Layout retains original client path, not a Hermes conversion or guarantee of external reader compatibility. |
| A29 | Copilot JWT cache | provider exchange | LOST | Core cache reader leaves at 0.22.6; exclusion from exports is not a reader. |
| H01 | Catalog sidecar and successor | authoritative catalog | STILL-WORKS-IF | Keep installer record and sidecar, no fabricated catalog dict, even empty. |
| H02 | Default plugin policy | catalog, OS and consent | STILL-WORKS-IF | Do not mark unresolved entries settled. |
| H03 | Split install and scope retry | policy, feature evidence and network | STILL-WORKS-IF | Keep settings, proven _left_core_used for threshold rows, placement and disable evidence; no installed mark until scope kept. |
| H04 | Memory provider reinstall | selected provider and network | STILL-WORKS-IF | Keep memory.provider and choice metadata, not a generic installed marker. |
| H05 | Current bundled and optional skills | stock and hashes | STILL-WORKS-IF | Preserve manifest, edits, archives and hub lock. |
| H06 | Historical discontinued skill cleanup | historical stock list | LOST | New cleanup deliberately spares surviving copies. |
| H07 | Remote manifest opt-ins | remote service | LOST | Remote adoption disappears at 0.21.6. |
| H08 | Relay exporter conversion | compatible Relay validator | STILL-WORKS-IF | Keep active legacy assignments and absent selector and do not write partial TOML. |
| H09 | Blank Relay selector | operator correction | LOST | A blank existing assignment can pass eligibility yet suppress selector insertion. |
| H10 | GGUF relocation | serving policy and filesystem | STILL-WORKS-IF | Keep old files and identity, never overwrite a shared namesake. |
| H11 | llama.cpp presets | hardware and live budget | STILL-WORKS | Fresh launch generates for staged models; incumbent can reuse non-stale sections. |
| H12 | Welcome machine grandfather | OS user record | LOST | Removed at 0.22.5. |
| H13 | Ambiguous local guest claim | launch home and mirror authority | LOST | The only missing-flag grandfather branch was removed. |
| H14 | Malformed setup profile | repair metadata | LOST | If unreadable, cannot safely add role. |
| H15 | Returning user latch | launch selection | LOST | No attributable home means no setup_intro write. |
| H16 | Checkpoint archive collision | writable destination | STILL-WORKS-IF | Keep store absent and original children pending. |
| H17 | Achievements decode failure | readable original | STILL-WORKS-IF | Retain each failed source and keep its corresponding destination absent. |
| H18 | Skill usage | real use | STILL-WORKS | get_record enriches old map in memory. |
| H19 | Profile rename, checkpoint rebinding and tombstones | operator intent | STILL-WORKS | Explicit old/new identity changes drive rebind and deletion guards. |
| H20 | User memory and artifacts | user operation | STILL-WORKS | Builtin section text remains readable. |
| H21 | Host rendezvous | running process | STILL-WORKS | Legacy record parses with missing epoch empty; next publisher owns fresh state in lock directory. |
| H22 | Installation identity and hash salt | actual host use | STILL-WORKS | Valid existing ID retained; actual demand can mint, as for log salt. |
| H23 | Update receipts and fleet recovery | real update operator | STILL-WORKS | Reader checks root then historical profile paths and legacy kind. |
| H24 | Backend transition | explicit apply or rollback | STILL-WORKS | Manifest and sensitive images belong to gateway migrate --backends; ordinary boot is not an apply. |
| H25 | Archive and backup GC | retention or clear-legacy | STILL-WORKS | Checkpoint and skill archives, receipt rotation use actual retention triggers. |
| H26 | Host runtime trees | process owner | STILL-WORKS | Layout excludes recovery and lost+found. |
| H27 | Optional prefill file | operator | STILL-WORKS | Optional script owns its JSON and reference. |
| H28 | Telephony state | skill use | STILL-WORKS | Object loader defaults missing version in RAM. |
| H29 | Meet active pointer | original plugin process | LOST | Old process pointer cannot continue a stopped meeting. |
| D01 | Desktop registry and native token import | original userData and decryptor | STILL-WORKS-IF | Leave v1, envelopes, current registry, tokens and importedFrom untouched. |
| D02 | Desktop secret policy | unlocked original keychain | STILL-WORKS-IF | Leave policy, profile override, headers and encrypted blobs unchanged. |
| D03 | Locked one-shot secret rewrite | unlock before first launch | LOST | A failed decryption can consume the one-shot policy. |
| D04 | Active profile | original client roster | STILL-WORKS-IF | Keep root active_profile and external choice. |
| D05 | In-flight journal | original renderer storage | STILL-WORKS-IF | Leave aggregate and migration key untouched. |
| D06 | Rejected journal aggregate | valid bounded client data | LOST | Client claims migration and removes aggregate before size, JSON, version and snapshot checks. |
| D07 | Collapsed workspace set | renderer | STILL-WORKS-IF | Keep old array without manufacturing a modern key. |
| D08 | Keep-awake | renderer | STILL-WORKS | Store initialization accepts old boolean; actual changes use current representation. |
| D09 | Desktop metrics split | renderer | STILL-WORKS-IF | Keep today/pending and existing day keys. |
| D10 | Synced preferences | first contact per generation | STILL-WORKS-IF | Keep missing keys absent; seed cannot replace an existing value. |
| D11 | Desktop plugin lift and materialization | original enumeration, client files | STILL-WORKS-IF | Keep unresolved directories, no invented destination or provenance. |
| D12 | Managed SSH recovery journal | original transaction | STILL-WORKS | Owner-only validated journal records on startup drive actual recovery, not invented SSH operations. |
| J01 | Scheduling and retry | clock and worker | STILL-WORKS | Tick takes real admissions, claims and heartbeat decisions, can rearm recurring error and fast-forward. |
| J02 | Catch-up and diagnostics | actual missed tick | STILL-WORKS | Missing catch_up, grace or zone uses schedule and global fallbacks; once differs from recurring. |
| J03 | Occurrence and worker recovery | actual ledger and outcome | STILL-WORKS-IF | Keep pending_slot, scheduled identity and claims. |
| J04 | Retention, incidents, outputs and notes | live result and time | STILL-WORKS | Terminal execution and delivery pruning, tombstones, incident lifecycle, output retention and notepad CRUD use repaired schemas. |
| J05 | Monitors, preflight, suggestions and edits | operator or actual probe | STILL-WORKS | Legacy skill projections, suggestions and nullable fields remain readable. |
| J06 | Drift guard alert | old scheduler | LOST | 0.21.2 retires guard behavior, not a bulk flag cleanup. |
| J07 | Creation route and resnapshot | user routing choice | LOST | 0.21.4 removes snapshot routing and resnapshot. |
| J08 | Queued mail and warning policy | target profile, owner and receipt | STILL-WORKS-IF | Leave uncertain policy and deliverable output queued with original ID and target, do not claim. |
| J09 | Uncertain claimed delivery | external receipt | LOST | Claimed is not definitely unsent. |
| J10 | Missing or shifted next slot | actual clock, zone, cron evaluator | STILL-WORKS-IF | Keep eligible recurring job, raw next/last, pause and occurrence evidence. |
| J11 | Historical reanchor window | past clock and zone | LOST | The future-wall comparison expires and 0.22.6 excludes valid pinned zones from offset repair. |
| J12 | Remote legacy Bot routine pause | authoritative Desktop listing | STILL-WORKS-IF | Keep original tag, delegated prompt prefix and enabled bit. |
| J13 | Retained error text | actual redactor and outcome save | STILL-WORKS-IF | Keep stamps until scrub. |
| J14 | Malformed jobs document | readable jobs and identity | BLOCKS | Retrying a parse cannot restore broken bytes. |
| J15 | Local suppression write-back | terminal queue evidence only | PULL-IN | Suppression consumes the retry gate before the guarded jobs write. |
| J16 | Missed write-back with unavailable evidence | missing terminal evidence or policy | LOST | The drain ignores files already marked terminal. |
| J17 | Unorderable mail | valid sequence and record | BLOCKS | Sorting mixed sequence types fails before per-item isolation. |
| G01 | Legacy container intent | real argv and supervision | STILL-WORKS-IF | Keep root gateway_state absent until actual legacy invocation. |
| G02 | s6 desired state | actual slot and topology | STILL-WORKS-IF | Keep missing/null desired_state and old running/degraded/draining value. |
| G03 | Multiplex default | service and host facts | STILL-WORKS-IF | Keep alias/nested flag until resolve_multiplex_mode actually clears blockers. |
| G04 | Opaque routing scope and cold path | original sessions path and lock path | BLOCKS | DB and JSON mirror can overlap; retirement fences and locked/unlocked strip timing differ. |
| G05 | Unavailable platform and origin | actual registry | STILL-WORKS-IF | Retain DB and mirror raw entries including held rows, even on earlier full replacements; do not mark retired on parse failure. |
| G06 | Named main namespace | actual profile | STILL-WORKS-IF | Keep old agent:main: key and receipt. |
| G07 | Captured owner and ended peer | real routed owner | STILL-WORKS-IF | Retain candidate route, parent markers and competing rows. |
| G08 | Slack peer claim | scoped route request or pending handoff | STILL-WORKS-IF | Preserve old key for the real claimant. |
| G22 | Telegram topic migration | actual topic request or qualifying active read | STILL-WORKS-IF | Stock v1/v2 heal at 1.0.2; profiled non-canonical FK does not. No notice. |
| G09 | Unresolved handoff lane | actual platform registration | BLOCKS | Boot release precedes Bot title displacement. |
| G10 | Superseded Bot title alone | actual owner route | STILL-WORKS-IF | Keep exact canonical title, root and tip when route unproved. |
| G11 | Failed room import | readable legacy store | BLOCKS | Standalone opener checks source receipt, including explicit zero. |
| G12 | Standalone handoff | original install and host owner | STILL-WORKS-IF | Keep exact install identity, both stores and unreceipted source or fence. |
| G13 | Lost installation identity | old authority ID | LOST | Newly minted install ID need not match old local authority or handoff fence. |
| G14 | Room policy capacity | backend budget | STILL-WORKS-IF | Retain existing capacity and no guessed increase. |
| G15 | Room replay gap | complete event stream | BLOCKS | Z resumes v5 with lagging cursor, but nonadvancing pages or cursor beyond tip cannot prove full history. |
| G16 | Legacy room authority | matching creation request | STILL-WORKS-IF | Keep legacy gateway and roster, no synthetic event. |
| G17 | Native legacy session | authenticated owner and endpoint | STILL-WORKS-IF | Preserve unrouted eligible history without invented receipt. |
| G18 | Untracked compression receipt | verified namespace and principal | STILL-WORKS-IF | Keep policy and blank-scope route at same tip, revision unchanged. |
| G19 | Transcript rescue and exports | actual append or export | STILL-WORKS | Canonical replay reads state.db and repairs alternation in memory. |
| G20 | Runtime epochs, leases and admissions | live authority | STILL-WORKS | Actual boot fences old workers, interrupts steering and settles unattended unknowns; interactive unknowns remain for user. |
| G21 | Delivery ledger recovery and prune | adapter and retention clock | STILL-WORKS | The reached ledger opener accepts NULL adapter_profile. Scope schema setup to the launch home; no independent startup inferred from mux membership, and no offline claim, send or terminal outcome. |
| G22 | Inbox read and continuation | operator | STILL-WORKS | Finished run remains visible; actual continuation can change policy. |
| G23 | Room attachment, replica, lease and revoke lifecycle | live room service | STILL-WORKS | Old references and owed revokes remain after schema preparation. |
| G24 | Router claims | router call | STILL-WORKS | First use creates claims by room and discussion. |
| G25 | Routing preferences | platform selection | STILL-WORKS | Alias, voice and remembered thread readers use original artifacts. |
| G26 | Dead targets, pending flush and restart history | actual restart | STILL-WORKS | Boot/flush readers retain interrupted work and restart evidence; actual mark/clear changes negative cache. |
| K01 | Board damage | intact board | BLOCKS | Connect can check header, recover WAL or offer salvage. |
| K02 | Dispatch, reaping and worker cleanup | PID, host and actual admission | STILL-WORKS | Legacy NULL fingerprint stays representable; terminal sweep skips unverifiable identity. |
| K03 | Notification delivery and cursors | consumer | STILL-WORKS | Poll after reclaim uses integer cursors, routing metadata and retention. |
| K04 | Board management and workspace retention | operator | STILL-WORKS | Active and archived trees remain distinct. |
| K05 | Due scheduled wake | actual tick | STILL-WORKS | Tick rechecks parent gates and wakes scheduled_until at or before now; NULL is manual. |
| K06 | Naive parked deadline | original local zone | LOST | A later open never repeats the successful ADD. |
| K07 | Subscriber identity | actual duplicate subscribe | STILL-WORKS-IF | Keep blank IDs and original composite key until authoritative subscribe. |
| K08 | TUI stray owner | actual resumed session | STILL-WORKS-IF | Keep stray subscription and all candidate histories; no fabricated active owner. |
| K09 | Projects and selection | real checkout or user | STILL-WORKS | Project scan, junk filtering, cache invalidation, usage and selection tolerate empty registry. |
| S01 | Ambiguous Kanban worker source | actual default spawn, absolute prefix and dispatcher | BLOCKS | No offline retag. Preserve unresolved worker candidates and dependent refusal progress; see the §4 guard and existing notice. |
| S02 | Serving profile stamp | actual exclusive owner | STILL-WORKS-IF | Keep profile_name NULL or SQLite-blank. |
| S03 | Stranded history | actual requested recipient | STILL-WORKS-IF | Keep donor, destination miss and no false retirement. |
| S04 | Now-rejected stranded IDs | manual review | LOST | New importer refuses retired IDs or control characters even on request. |
| S05 | Git project root | original checkout | STILL-WORKS-IF | Keep cwd, blank root and eligible nonarchived seed. |
| S06 | Former compression edge | verified adoption | LOST | 0.23.6 excludes unadopted worker-created child under nonworker chat. |
| S07 | Invalid UID cursor | valid range checkpoint | BLOCKS | Text MAX problem ends at 0.22.3 via rowid, but malformed int cursor still raises before state-rung-30 and state-version-advance. |
| S08 | Retryable refusal queue | valid queue or repaired input | STILL-WORKS-IF | Leave done absent and last actually committed pending, cursor and scanned state on failure. |
| S09 | Nonunique message IDs | unambiguous row identity | BLOCKS | Display UPDATE by id can hit another session. |
| S10 | Unpageable display holes | data repair | LOST | Reconciliation starts at zero and walks increasing IDs. |
| S11 | Unwritable lineage JSON | tagged guarded reads/setter | INPUT-ERROR | Keep exact tagged skip, successful publication or operation failure; no extra hold. |
| S12 | New UID mint | new insert | STILL-WORKS | Writer and NULL insert trigger supply missing UID for new rows. |
| S13 | Display fallback | actual read | STILL-WORKS | Legacy paging and dedup project without slots. |
| S14 | In-flight compression and turn recovery | real owner | STILL-WORKS | Orphaned turns, locks and undrained accepts are reconciled on actual reopen. |
| S15 | Resumable subagents | owner recovery | STILL-WORKS | Running or claimed units are recovery input; empty ledger valid. |
| S16 | Parent metadata inheritance | real upsert | STILL-WORKS | Writes inherit available cwd, Git, profile and routing at actual edge creation. |
| S17 | Prompt hash, tools and cache clock | new write or usage read | STILL-WORKS | Inline prompts remain possible at floor, interning gate below 25 is not reopened. |
| S18 | Delegation replay and expiry | dead owner proof | STILL-WORKS | Recovery uses recorded child evidence, preserves unknown partial outcomes, replays eligible undelivered results or applies age cutoff. |
| S19 | API startup or terminal settlement not established | actual API gate/authority or settlement | STILL-WORKS-IF | Keep payload, digest, media and status when unproved. |
| S20 | Reset children before a real reopen | selected parent | STILL-WORKS-IF | No eager marker; apply inside actual reopen only. |
| S21 | Partial API image correspondence | one reached sweep | INPUT-ERROR | Apply the tagged partial result; report store only. |
| Q01 | Damaged main store and historical snapshot | verified recovery image | BLOCKS | Writable holder can attempt guarded repair, not guaranteed. |
| Q02 | Locks, pools and checkpoint | live connection | STILL-WORKS | Holder accepts rollback and WAL, manages contention and checkpoint on use. |
| Q03 | Reference schema cache | runtime probe | STILL-WORKS | Missing, stale or corrupt cache is derived again from canonical DDL. |
| Q04 | Journal policy | actual SQLite build and filesystem | STILL-WORKS-IF | Defer only the journal transition, not the open; preserve mode and re-evaluate on ordinary open, no notice. |
| F01 | Opt-in externalization | explicit optimizer and disk | STILL-WORKS | Inline and v1 trigram still recognized; explicit optimizer demotes, installs external layout and seeds cursors. |
| F02 | Trash, optimize and VACUUM | explicit maintenance | STILL-WORKS-IF | Keep trash and do not manufacture settlement. |
| F03 | Merge and query fallback | real query | STILL-WORKS | Incremental merge and LIKE/gap fallback operate on actual layout/frontier. |
| F04 | Damaged index or orphan shadows | safe rebuild and healthy source | BLOCKS | Z knows inline and modern detach, stale rebuild and doctor paths. |
| F05 | Native bigram rebuild | compatible release binary | LOST | 0.23.1 retires C entirely. |
| F06 | Unfinishable search cursor or trash collision | repairable frontier or free destination | BLOCKS | Explicit optimizer can recognize interrupted work, but malformed progress or collision cannot be assumed recoverable. |
| O01 | Response body eviction | real retention pressure | STILL-WORKS | From 0.22.1, the whole response constructor data unit runs on every recognized existing store, including dormant request-profile stores; D2 still gates creation and chmod to a modeled START. `put`/`get` mutations remain live. |
| O02 | Unsettled response identity | actual terminal proof | STILL-WORKS-IF | Retain queued identity, admission and tombstone evidence. |
| O03 | Run idempotency | actual owner, ACK and clock | STILL-WORKS | After ADD defaults legacy owners remain readable. |
| O04 | Verification ledger | enabled and permitted host | STILL-WORKS-IF | Keep gated store or absence. |
| O05 | Discord recovery | adapter and clock | STILL-WORKS | Old scan cursors and messages are inputs to real recovery, not an instruction to fetch. |
| O06 | Shared metrics lifecycle | consent, lease and delivery | STILL-WORKS | Packaging, expiry, retry and sender use normalized rows. |
| O07 | Matrix path | adapter selection | STILL-WORKS | Resolver selects populated old directory even alongside new. |
| O08 | Matrix SQLite crypto and repickle | mautrix and device key | STILL-WORKS-IF | Keep original DB, account and device. |
| O09 | Pre-SQLite Matrix pickle | original client recovery | LOST | The pickle can be deleted without an import. |
| O10 | Holographic shards and vectors | external provider and actual shard | LOST | Known local DDL already belongs to holographic-schema. |
| O11 | RetainDB replay | provider and online owner | LOST | Old opener selects oldest 200 by ID for enqueue. |
| O12 | Honcho pin and clone | selected host and wizard save | LOST | Interactive alias pinPeerName yielded to pinUserPeer and clone inherited default. |
| O13 | Honcho prior history | authorized remote tenant | LOST | migrate_local_history disappears at 0.21.1. |
| O14 | Honcho memory files | matching declared peer | LOST | 0.20.1 restricts transfer to known owner; MEMORY and USER go to user, SOUL to AI. |
| O15 | Hindsight config fallback | external mode, user-global source | LOST | Earlier profile then global then environment fallback narrows to nonempty mapping and disappears in core at 0.21.5. |
| O16 | Opaque plugin and SDK databases | owning implementation | LOST | Core offers path access, not caller DDL or a reader guarantee. |
| O17 | Browser snapshots | real browser operator | STILL-WORKS | Connect refreshes or removes copied images on request. |
| J18 | Interrupted delivery queue owner | real drain and incident policy | STILL-WORKS-IF | Keep delivering rows, job JSON, execution identity and tombstones. |
| H30 | Interrupted welcome reservation | original OS user reservation | STILL-WORKS-IF | Retain actual guest flag and reservation. |

## 2. Per-item findings

**Reading the evidence.** The source after the catalogue filename is a line number in that area; P = `PASSES.md`, R = `RECONCILE-coverage.md`. F = 0.20.0 (`v2026.8.3`), Z = 1.0.2. A plus means carried onward unless a delta is noted. Spans describe the relevant behavior, not necessarily the age of every helper. A same-path witness identifies a tagged source occurrence, not proof no earlier module handled it. A Z-only boundary without a previous conversion does not imply a removal. References without an end line point into a function; read its guards and callers, not only the indicated line. The four questions are combined in each finding: carrier/evidence (a), trigger and surviving data shape (b–c), and the later consumer or absence of one (d). For conditional rows **covered** means the cited contract keeps the gate, including by excluding external client data. It does not mean the external condition will occur. See §4 for additional holds where a different item blocks the same operation.

**How starts were compared.** Use `src/hermes_upgrade/__init__.py:8–40` in DATA order. For each row intersect its carrier window with the targets strictly after the selected source. For the predecessor of its first target, the first migration already has that opportunity. From F or 0.22.0, earlier eligible targets get the same opportunity before any narrowing. For a start at or beyond the last carrier, an old artifact can still be present, but no earlier operation is replayed. A higher per-datum level vetoes a historical rewrite in every case. The post-tool input for each finding is the stated residual shape, **not** a fresh install and not a claim that every optional feature was used. When the gate depends only on that shape, all starts giving it have the same Z result. Different histories that can close a gate have separate branches below. Sections 3–5 specify where this argument fails and what to do.

**Boot is not update.** `v1.0.2:hermes_cli/boot_bootstrap.py:271–347` can skip ignored configuration, unavailable install identity or a remotely served home. A known revision retries recorded owed steps and rechecks defaults, not every update hook. A new identity can run `BOOT_HOME_STEPS` (`v1.0.2:hermes_cli/post_update.py:345`); the standalone report is **not** that record. `v1.0.2:hermes_cli/post_update.py:89–101` tests missing file first, then currency and support floor. Current config does not re-enter arbitrary rungs. Do not mark a bootstrap completed, fake a plugin receipt or clear historical notices. See `DESIGN.md:270–279,319–327` and `PASSES.md:1130–1164,1454–1458`.

**Existing pull-ins are not new work.** This ledger counts only their residuals. Keep `config-model-snapshot-restore` (config:422), `pool-prune-borrowed-grants` (credentials:431), `cron-mail-disposition` (cron:409), `rooms-work-pending-schema` through 1.0.0 only (`v1.0.0:persistence/sqlite/gateway/_hosted_work.py:58–184` vs `v1.0.2:persistence/sqlite/gateway/_hosted_work.py:59–164`, gateway:552), `skills-import-sync-state`, `setup-adopt-named-profile`, `setup-latch-returning-user`, `nous-grandfather-welcome-guest`, `skills-clean-bundled-provenance` (home-layout:322–326), `kanban-synthesize-running-run`, `sessions-kanban-worker-source`, `kanban-tui-subscription-reclaim` (kanban:236–238), `messages-refusal-tail` (state-backfills:293), response replay/admission settlement and exported-body compaction (other-stores:239–245). Neither late search optimization nor display projection substitutes for the existing FTS or row backfills. Do not treat unresolved release inputs as a reason to skip the determinate siblings.

**History checks.** Compare consecutive tags, not lexical order. Reproduce removals with `git grep -nF SYMBOL OLD NEW -- PATH`, `git log -S SYMBOL OLD..NEW -- PATH` and `git diff OLD NEW -- PATH` (include moved modules). Useful deletion witnesses: `_adopt_manifest_opt_ins` 64ad33e32da, `settle_returning_user` b120ac575d5, `grandfather_existing_guest` 5e783bdef89, `resnapshot_job` 0469740ab33, `drift_alerted` 7e4d02fef5b, `.copilot_jwt.json` 2e30ce41c97, `cjk_unicode61` 0a0dab06867, Honcho history 64f430a0516 and pin 7e53b3ef82c, Hindsight 4cbf862abe4, RetainDB 8542222e56e. For S01 search calls including `(` outside tests: the definition survives. For extracted plugins compare the last bundled tree with the next tag and the Z replacement declaration; a manifest proves neither a working importer nor its authorization.

### C01 — Unreadable live YAML

**BLOCKS** · `config.md:423,284–296` · F+ · gateway / first applicable home or store open. Needs: operator repair.

Effective load can use memory or newest good mapping, not migrate the broken document. Config-migration cannot publish; left-core, pool-open, jobs-scan and topology cannot treat fallback defaults as the intended file. See the C01 hold in §4.

Evidence: `v1.0.2:hermes_cli/config.py:1912` · `v1.0.2:hermes_cli/config_backups.py:130` · `v1.0.2:hermes_cli/config.py:1160`.

### C02 — Config backup rings

**STILL-WORKS** · `config.md:424` · F+ · gateway / first applicable home or store open. Needs: reached effective file load; explicit backup requests remain live.

A qualifying load/save rotates by reason, skipping empty, equal or same-second collisions. Loose copies move first; 0.22.3 compares bytes and 1.0.1 protects a large good copy. From 0.21.3 the tool replays the whole `good` unit at the modeled load, including its actual reason-local prune, not a general archive cleanup.

Evidence: `v1.0.2:hermes_cli/config_backups.py:46` · `v1.0.2:hermes_cli/config_backups.py:96`.

### C03 — Quick snapshots and failure restore

**STILL-WORKS** · `config.md:425,422` · F+ · explicit action or maintenance. Needs: backup or failure.

Explicit restore and failed boot migration use actual images; no generic newest-image rollback. Protected-model already uses the same-run preimage, not this retention job.

Evidence: `v1.0.2:hermes_cli/backup.py:1133` · `v1.0.2:hermes_cli/backup.py:1422` · `v1.0.2:hermes_cli/post_update.py:105`.

**Scoped reports A31 / A32.** Absence of proved sign-in seeding and committed provider fold are distinct from notice predicates; see [triage](LEFT-TO-HERMES-TRIAGE.md#scoped-audit-reports-not-4-notices).

**Left for Hermes — updater snapshots (decided 2026-12-12).** The tool neither creates nor prunes pre-update quick snapshots or full ZIPs; later explicit readers still accept retained copies. No old-format conversion is lost and no notice is owed. See [WRITERS](WRITERS.md#updater-pre-update-snapshots--writer-inventory-and-exclusion).

**O01:** From 0.22.1, the whole response constructor data unit runs on every recognized existing store, including dormant request-profile stores; D2 still gates creation and chmod to a modeled START. `put`/`get` mutations remain live. No new notice or input problem.

### C04 — xAI retirement

**STILL-WORKS** · `config.md:426` · Z; same-path witness 0.20.0 · explicit action or maintenance. Needs: operator choice.

Doctor reports listed retired IDs; only an authorized fix rewrites matching selections. Unlisted or unfixed IDs can still fail remotely. No step requires successful inference.

Evidence: `v1.0.2:hermes_cli/xai_retirement.py:127` · `v1.0.2:hermes_cli/doctor_config.py:814` · `v2026.8.3:hermes_cli/xai_retirement.py:146`.

### C05 — Template provisioning

**STILL-WORKS-IF** · `config.md:427; P1134` · F+ · explicit action or maintenance. Needs: release example and setup.

Setup seeds only an absent config; defaults serve absent files. Keep missing unless real first-stamp work creates it (then explicit merge, not wholesale replacement). No downstream reader requires the example.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:hermes_cli/config.py:495` · `v1.0.2:hermes_cli/config_version_stamp.py:113`.

### C12 — Custom providers #12

**BLOCKS** · `config.md:87–96,428; P1135,1089` · F+ · gateway / first applicable home or store open. Needs: unresolved managed mapping only.

Raw list conversion itself is local, including literal placeholders; never resolve a key just to translate it. If even the effective identity or URL is hidden, stamp 57 cannot rerun #12. Compatibility list view is not proof of the owner for pool-merge-custom-key, pool-seed-custom or pool-bind-custom-address. See the C12 hold in §4.

Evidence: `v1.0.2:hermes_cli/config_migrations.py:192` · `v1.0.2:hermes_cli/config_providers.py:290` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`.

### C21 — Plugin enablement #21

**LOST** · `config.md:120,428; P1084,1135` · F–0.21.4 unstamped · gateway / first applicable home or store open. Needs: missing inventory.

Visible nonbundled eligible plugins already belong in the pass. The unstamped blanket grandfather ends at 0.21.5; #21 remains below the supported stamped floor. Missing enables are not implied by installed files; later default and split logic must respect actual disables.

**Notice:** “Review and explicitly enable trusted previously active plugins; legacy activation was not established.”

Evidence: `v2026.8.3:hermes_cli/config_migrations.py:311` · `v2026.9.24:hermes_cli/config_migrations.py:759` · `v1.0.2:hermes_cli/config_migrations.py:388` · `v1.0.2:hermes_cli/config_migrations.py:1103` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`.

### C34 — Personality reset #34

**LOST** · `config.md:148,428; P1135` · 0.20.1+ · gateway / first applicable home or store open. Needs: hidden definitions.

Builtin and file personalities are local, root definitions from 0.21.3. Only a genuinely unavailable managed match is owed. Later stamps retain an unresolved matching prompt as user text; no later pass depends on clearing it.

**Notice:** “Review the agent prompt for an unrecognized old preset. The visible display selection can be reset independently.”

Evidence: `v2026.8.13:hermes_cli/config_migrations.py:647` · `v1.0.2:hermes_cli/config_migrations.py:508` · `v1.0.2:hermes_cli/personality.py:47` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`.

### C45 — Connections #45

**LOST** · `config.md:212,428; P1084,1135` · 0.21.4+ · gateway / first applicable home or store open. Needs: plugin-only platform/toolset.

Unknown allowlist membership prevents adding connections to explicit lists and existing known lists. At 57 these remain explicit restrictions; the equality probe deliberately excludes #45. No later rung fills the omission.

**Notice:** “Review connections access on affected platform toolsets; no plugin membership was assumed.”

Evidence: `v1.0.2:hermes_cli/config_migrations.py:637` · `v1.0.2:hermes_cli/config_migrations.py:1113` · `v1.0.2:hermes_cli/config_migrations.py:1146`.

### C49 — Vercel #49

**LOST** · `config.md:230,428; P1083,1135` · 0.21.6+ · gateway / first applicable home or store open. Needs: managed binding or failed edit.

A readable node24 assignment is local. No on-disk binding means no file effect from shell alone. Failed removal can leave an overriding runtime even after the YAML key goes; effects do not roll back the stamp. No later removal pass.

**Notice:** “Check the legacy Vercel runtime override for fresh sandboxes; remove it if the managed image should win.”

Evidence: `v1.0.2:hermes_cli/config_migrations.py:731` · `v1.0.2:hermes_cli/config.py:1186` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`.

### C52 — Browser #52 and first save

**LOST** · `config.md:59–63,244–246,428; P1082,1135` · 0.22.6+ · gateway / first applicable home or store open. Needs: launch env, PM roots, original cwd.

On an unresolved PATH conversion (relative profile needing release cwd, unknown PM roots, or an executable not proved outside them), preserve the source and deciding dotenv bytes/mode and stop this home’s stamp before 52 (at most 51; leave an unstamped home unstamped if no eligible prefix was saved). Report C52 once as completed with data left behind: #52 and all later rungs of this home are owed to Hermes. Never lower an already higher stamp. At 52 or higher later releases do not requeue this rung; #52 is not stamp-independent (`v1.0.2:hermes_cli/config_migrations.py:1067–1069,1103–1113,1145–1148`). An executable inside a proved PM store is the tagged skip, not debt; the stamp can advance.

**Notice:** “Set browser paths, arguments, engine and headed mode explicitly; verify the original profile directory and any disabled backend.”

Evidence: `v1.0.2:hermes_cli/config_migrations_browser.py:22` · `v1.0.2:hermes_cli/config_migrations_browser.py:155` · `v1.0.2:hermes_cli/config_version_stamp.py:90` · `v1.0.2:hermes_cli/post_update.py:89` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`.

### C53 — Still missing browser config

**STILL-WORKS-IF** · `config.md:59–63,245; P1135` · 0.22.6+ · gateway / first applicable home or store open. Needs: real launch.

Keep file absent and unmanaged, with original dotenv, until stamp_missing_config runs. It writes only on actual moves; a first real stamped save also calls adoption. Otherwise see C52. No placeholder needed for pool-open. Missing configuration is not itself a boot trigger. A real first save or an eligible bootstrap must happen.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:hermes_cli/config_version_stamp.py:95` · `v1.0.2:hermes_cli/config_version_stamp.py:113` · `v1.0.2:hermes_cli/post_update.py:89` · `v1.0.2:hermes_cli/boot_bootstrap.py:271` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`.

### C57 — Removed browser backend-off selector

**NOTICE (a), save-result** · A committed #52 conversion removes the stored off selector without disabling the `browser` toolset. Report the actual result once; no preimage-only or rollback notice. See config §3 and PASSES §4. C52 remains once per home per invocation when a path hold leaves later rungs owed.

### C55 — Split-use proof #52/#55

**BLOCKS** · `config.md:59–63,246,264,428; P1082,1100,1135` · 0.22.6+; Labs 0.23.6+ · gateway / first applicable home or store open. Needs: effective pre-split use.

With neither original below-threshold stamp nor _left_core_used, _predates_split rejects a stamped Camofox or DingTalk/WeCom home. First-stamp excludes Labs intentionally. Lost proof suppresses later left-core-preserve-scope and left-core-record-existing-install even when secrets return; hints are not recovery. See the C55 hold in §4.

Evidence: `v1.0.2:hermes_cli/left_core_migration/migrate.py:130` · `v1.0.2:hermes_cli/left_core_migration/migrate.py:142` · `v1.0.2:hermes_cli/left_core_migration/migrate.py:294` · `v1.0.2:hermes_cli/config_migrations.py:844` · `v1.0.2:hermes_cli/config_version_stamp.py:92` · `v1.0.2:hermes_cli/config_migrations_browser.py:167` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`.

### C56 — Real failed config rung

**STILL-WORKS-IF** · `config.md:293–296` · 0.23.2+ · gateway / first applicable home or store open. Needs: fixed input.

Retain unstamped status or stop at the last successful prefix, not 57. On explicit migration or owed boot retry the next eligible rung runs. Earlier continue-and-stamp failures are not this branch. Suffix-dependent writes must await success. Only a supported prefix or eligible unstamped browser case is retryable. There is no general sub-floor retry; the tool must not forge a successful boot record.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:hermes_cli/config.py:1186` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/boot_bootstrap.py:329` · `v1.0.2:hermes_cli/post_update.py:94` · `v1.0.2:hermes_cli/config_migrations.py:1113`.

### A01 — Undated missing profile dotenv

**RETIRED** (was BLOCKS) · `credentials.md:47–59,490; P1120` · F–0.22.5 · gateway / first applicable home or store open. Needs: nothing (F5=B).

Retired by owner ruling F5=B (2026-12-16): the target's own sweep decides; no era contest, no hold and no `credentials-profile-settings` notice.

backfill_profile_envs is update work, not boot. At 0.22.6 it switches from copying root to a header; existing files always win. Missing inherited settings change #49/#52, split-use and pool-reconcile-seeds. A header can permanently suppress the old copy; under F5=B that is the target's own result, not a hold (§4 and §5 carry no active A01 handling).

Evidence: `v0.22.5:hermes_cli/profiles.py:1557` · `v0.22.6:hermes_cli/profiles.py:1481` · `v1.0.2:hermes_cli/profiles.py:1489` · `v1.0.2:hermes_cli/update_cmd_maint.py:1096`.

### A02 — Unreadable or managed dotenv

**BLOCKS** · `credentials.md:73,86; P1082–1083` · F+ · gateway / first applicable home or store open. Needs: original backend or valid encoding.

Startup independently repairs BOM UTF-16 and NULs, not UTF-32 or invalid encodings. Unreadable does not mean absent. Losing a binding can change config-rung-52, relay-convert-exporters or pool-prune-borrowed-grants. See the A02 hold in §4.

Evidence: `v1.0.2:hermes_cli/env_loader.py:800` · `v1.0.2:hermes_cli/config.py:2238`.

### A03 — Corrupt auth envelope

**BLOCKS** · `credentials.md:433,41; R33,41,61` · F+ · gateway / first applicable home or store open. Needs: repair and authority.

Read can preserve corrupt bytes but cannot reconstruct credentials. auth-normalize-envelope, oauth-consolidate-forks and pool-open must not replace the authoritative file with empty data or root fallback. See the A03 hold in §4.

Evidence: `v1.0.2:hermes_cli/auth.py:720` · `v2026.8.3:hermes_cli/auth.py:1194` · `v1.0.2:hermes_cli/auth.py:737` · `v1.0.2:hermes_cli/auth.py:1384`.

### A04 — Clone/restore grant hygiene

**STILL-WORKS** · `credentials.md:434` · Z; same-path witness 0.21.6 · explicit action or maintenance. Needs: real clone.

Clone/restore checks singleton, flat pool and blocks when creating a copy. Existing signed-in profile reads are not clone operations. No migration assumes a clone occurred.

Evidence: `v1.0.2:hermes_cli/auth_oauth_grants.py:79` · `v1.0.2:hermes_cli/auth_oauth_grants.py:266` · `v0.21.6:hermes_cli/auth_oauth_grants.py:66`.

### A05 — Renewal fences and cooldown

**STILL-WORKS** · `credentials.md:435,11; R28` · F+; spent sidecars 0.21.0+ · CLI, TUI or first feature use. Needs: live grant owner.

Use reads status and spent-generation evidence, tolerates absent sidecar and fences refresh. Fork comparison uses stored generations, not future rotation.

Evidence: `v1.0.2:agent/anthropic_credentials.py:165` · `v1.0.2:hermes_cli/auth_nous.py:558` · `v1.0.2:tools/mcp/auth/storage.py:67` · `v1.0.2:agent/anthropic_credentials.py:238`.

### A06 — Nous mirror

**STILL-WORKS-IF** · `credentials.md:435,11; R28` · 0.21.2+ · gateway / first applicable home or store open. Needs: shareable identity and actual shared path.

Keep distinct source and mirror, no broadcast of guest or invented current login. On demand an eligible profile adopts or publishes to empty mirror. Welcome-guest compares the actual existing identity; not conditional on a successful new login.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:hermes_cli/anon_auth.py:632` · `v1.0.2:hermes_cli/auth_nous.py:463`.

### A07 — OAuth clean cache

**STILL-WORKS-IF** · `credentials.md:436,497; P658` · 0.21.2+ · gateway / first applicable home or store open. Needs: authoritative file signatures.

Leave stale or absent; do not emit a staged fingerprint. Missing, broken or wrong-length signatures force rescan at heal; no later step may skip a grant based on this cache. P658 allows variant markers, but credentials:436 forbids using staged identity. Omit rather than publish an unproved cache hit.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:hermes_cli/auth_oauth_grants.py:382` · `v1.0.2:hermes_cli/auth_oauth_grants.py:821` · `v1.0.2:hermes_cli/auth_oauth_grants.py:550`.

### A08 — Undatable broad fork collapse

**LOST** · `credentials.md:490,153–167` · 0.21.1 only · gateway / first applicable home or store open. Needs: trusted lineage and era.

0.21.2 preserves distinct ambiguous grants, as does Z. The previous undifferentiated collapse will not recur. Neither pool seeding nor priority sorting requires deliberate destruction; retain both independent candidates and apply only proved same-lineage cases.

**Notice:** “Review potentially independent sign-ins with their owners; no ambiguous grant was discarded.”

Evidence: `v2026.9.7:hermes_cli/auth_oauth_grants.py:186` · `v2026.9.11:hermes_cli/auth_oauth_grants.py:270` · `v1.0.2:hermes_cli/auth_oauth_grants.py:748`.

### A09 — Plugin grant consolidation

**BLOCKS** · `credentials.md:160–167,253–256,441; P1137` · 0.23.6+ · CLI, TUI or first feature use. Needs: provider declaration and ownership.

The heal still needs single-use declaration and both owners. Missing declaration cannot prove that a fallback is obsolete. pool-prune-borrowed-grants or pool-reconcile-seeds can otherwise remove the only usable row or seed the losing generation. See the A09 hold in §4.

Evidence: `v1.0.2:hermes_cli/auth_oauth_grants.py:550` · `v1.0.2:hermes_cli/auth_oauth_grants.py:790` · `v1.0.2:agent/credential_pool.py:2818` · `v1.0.2:hermes_cli/auth_oauth_grants.py:30`.

### A10 — External pool seeds and suppression

**STILL-WORKS-IF** · `credentials.md:201–219,239,256,441; P1087,1137` · F+ · CLI, TUI or first feature use. Needs: CLI, command, keychain, plugin, frozen scope.

Keep source refs, suppression state, unknown-backed rows and fingerprints, not borrowed plaintext. On pool use the real session rehydrates or withholds seeds. Priority normalization sorts existing rows; no generated seed needed. Missing value is not proof of opt-out.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:agent/credential_pool.py:2351` · `v1.0.2:agent/credential_pool.py:2547` · `v1.0.2:agent/credential_pool.py:2662`.

### A11 — Custom pool owner and endpoint

**STILL-WORKS-IF** · `credentials.md:145,239,283–285; P1089` · 0.20.6+; binding 0.23.2+ · CLI, TUI or first feature use. Needs: real selected entry.

Keep old list and blanks; only applicable auth add migrates the old key, not generic boot. Entry-scoped use can bind unambiguous owner manual rows before filtering. Missing or shared address means withhold, not delete. Other consumers operate on observed owner only.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:hermes_cli/auth_commands.py:144` · `v1.0.2:hermes_cli/auth_commands.py:494` · `v1.0.2:agent/custom_entry_pool.py:148`.

### A12 — Slash-only custom address

**LOST** · `credentials.md:284` · 0.23.2+ · CLI, TUI or first feature use. Needs: valid endpoint.

Trailing slash removal leaves empty text, not a binding. Repetition never establishes origin and runtime may filter the row. No downstream migration requires a successful connection.

**Notice:** “Correct the custom endpoint address and recheck withheld credentials.”

Evidence: `v1.0.2:agent/custom_entry_pool.py:62` · `v1.0.2:agent/custom_entry_pool.py:148`.

### A13 — Pairing directory override

**STILL-WORKS-IF** · `credentials.md:296–301` · F+ · gateway / first applicable home or store open. Needs: actual valid profile.

Keep both directories and active values. Pairing open merges direct maps, active wins, no marker. Invalid path-like profile names rejected since 1.0.0 are not supported homes. No later conversion consumes code approval.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:gateway/pairing.py:293` · `v1.0.2:gateway/pairing.py:345`.

### A14 — Pairing lifecycle

**STILL-WORKS** · `credentials.md:437` · F+ · gateway / first applicable home or store open. Needs: clock and operator.

Real approval, expiry, attempt and revocation logic reads hashed pending and approved maps. Legacy plaintext is not an approval. Directory merge uses no approval events.

Evidence: `v1.0.2:gateway/pairing.py:278` · `v1.0.2:gateway/pairing.py:326`.

### A15 — Ghost env and deliberate cleanup

**STILL-WORKS** · `credentials.md:438` · Z; same-path witness 0.21.1 · explicit action or maintenance. Needs: doctor or explicit unset.

Doctor fix compares max-turns keys; equal or absent ignored. Password, logout and unset remove selected shadows only. Legacy settings can still override until acted on. No blanket prerequisite to dotenv normalization.

Evidence: `v1.0.2:hermes_cli/doctor_config.py:625` · `v1.0.2:hermes_cli/dashboard_password.py:282` · `v1.0.2:hermes_cli/credential_lifecycle.py:208` · `v2026.9.7:hermes_cli/doctor_config.py:330`.

### A16 — Endpoint inline key

**STILL-WORKS** · `credentials.md:439; R290` · 0.23.2+ safer sharing · explicit action or maintenance. Needs: applicable dashboard edit.

Plaintext remains readable; no notice is owed. Actual save without replacement lifts it to the owned environment reference; references are not plaintext and shared names are protected. The arm is present at every later tag: `hermes_cli/web_routers/config_env.py` `v0.23.2–v0.23.3:689–693`, `v0.23.4–v0.23.6:690–694`, `v1.0.0–v1.0.2:751–755`. The project owner ruled this a user save, not an offline conversion.

Evidence: `v1.0.2:hermes_cli/web_routers/config_env.py:749`.

### A17 — MCP relative lifetime

**STILL-WORKS-IF** · `credentials.md:432,346–348; R291` · F+ · CLI, TUI or first feature use. Needs: original token mtime and clock.

Keep relative-only file mtime on untouched/no-op paths, including staging and rollback; never refresh TTL just by copying. get_tokens uses absolute expiry else mtime plus duration, in RAM. Genuine issuer stamp/strip rewrites the file in Z and can itself shift that fallback; no migration may infer issuance from that new mtime. Not an absolute-expiry backfill.

**Gate in current entries:** GAP in the stage/rollback contract: the routine forbids an expiry edit, not an incidental mtime reset. Require identical original mtime for unchanged relative-only images, including restore. Keep real rewrite semantics distinct.

Evidence: `v1.0.2:tools/mcp/auth/storage.py:330` · `v1.0.2:tools/mcp/auth/storage.py:366` · `v1.0.2:tools/mcp/auth/storage.py:380`.

### A18 — MCP discovery, registration and transport

**STILL-WORKS-IF** · `credentials.md:310–348,442,498; P1090,1138` · F+; binding 1.0.1+ · CLI, TUI or first feature use. Needs: SDK and actual issuer.

Keep old client, token, metadata, CIMD refusal and evidence; capture before wipe, never fabricate a binding. On use discovery checks issuer, can discard metadata, strip conflicting refresh, coerce method or demand login. Existing bad binding prevents recapture. No downstream migration needs an exchange.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:tools/mcp/auth/storage.py:399` · `v1.0.2:tools/mcp/auth/storage.py:493` · `v1.0.2:tools/mcp/auth/coordinator.py:346` · `v1.0.2:tools/mcp/auth/coordinator.py:524` · `v1.0.2:tools/mcp/auth/flows.py:880`.

### A19 — Unrecoverable old MCP evidence

**LOST** · `credentials.md:316,332,498` · 1.0.1+ · CLI, TUI or first feature use. Needs: trusted old registration.

An existing malformed binding suppresses initial evidence; absent valid client or ambiguous sanitized basename cannot identify a grant. Discovery cannot prove a lost earlier association. No later pass should stamp or strip on guessed evidence.

**Notice:** “Review the affected MCP registration and sign in again if required; prior binding could not be verified.”

Evidence: `v1.0.2:tools/mcp/auth/storage.py:482` · `v1.0.2:tools/mcp/auth/storage.py:500`.

### A20 — Vault key adoption and permissions

**STILL-WORKS-IF** · `credentials.md:353–363,480; P1139` · 0.21.2+ · CLI, TUI or first feature use. Needs: original OS user and keychain.

Preserve file key, ciphertext and reference. Read favors file, can tighten accessible key and repoint moved keychain vault only after successful adoption. Explicit key migration separate. No downstream key rotation needed.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:agent/vault_store.py:313` · `v1.0.2:agent/vault_store.py:409` · `v1.0.2:agent/vault_store.py:463`.

### A21 — Proxy state and modes

**STILL-WORKS** · `credentials.md:374–378,484` · F+ · CLI, TUI or first feature use. Needs: sandbox owner and OS.

Writable directory lookup attempts 0700, read-only lookup does not; provisioning reads mappings and owns CA and token changes. No credential migration needs new issuance.

Evidence: `v1.0.2:agent/proxy_sources/iron_proxy.py:149` · `v1.0.2:agent/proxy_sources/iron_proxy.py:521` · `v1.0.2:agent/proxy_sources/iron_proxy.py:154` · `v1.0.2:agent/proxy_sources/iron_proxy.py:526`.

### A22 — Slack and Workspace tokens

**STILL-WORKS** · `credentials.md:478` · F+ · gateway / first applicable home or store open. Needs: service use.

Adapter combines local and configured Slack token lists. Workspace scripts retain home token path. No auth.json import or requirement to refresh.

Evidence: `v1.0.2:plugins/platforms/slack/adapter.py:6646` · `v1.0.2:skills/productivity/google-workspace/scripts/google_api.py:42`.

### A23 — Google Chat user identity

**STILL-WORKS-IF** · `credentials.md:479` · Z; same-path witness 0.21.1 · gateway / first applicable home or store open. Needs: identified account.

Preserve unowned token at legacy path. No-email lookup finds it; email discovery intentionally excludes it and uses per-user pending and token paths. Sign in explicitly, not an automatic binding. No pool merge uses this identity.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:plugins/platforms/google_chat/oauth.py:66` · `v1.0.2:plugins/platforms/google_chat/oauth.py:111` · `v2026.9.7:plugins/platforms/google_chat/oauth.py:63`.

### A24 — Local gateway token projection

**STILL-WORKS** · `credentials.md:481` · Z; same-path witness 0.23.1 · Desktop / original client. Needs: connection selection.

Read bound set by ID then normalized unbound URL; no write on lookup. Issuance or repoint writes later. Electron import is D01, not a prerequisite.

Evidence: `v1.0.2:hermes_cli/gateway_connections.py:377` · `v1.0.2:hermes_cli/gateway_connections.py:408` · `v0.23.1:hermes_cli/gateway_connections.py:66`.

### A25 — Webhook subscriptions

**STILL-WORKS** · `credentials.md:482; P1140` · Z; same-path witness 0.20.0 · gateway / first applicable home or store open. Needs: adapter use.

Core webhook loads persisted subscriptions on real use. Feature checks may inspect presence; no merge or replay is needed.

Evidence: `v1.0.2:gateway/platforms/webhook.py:448` · `v1.0.2:gateway/platforms/webhook.py:496` · `v2026.8.3:gateway/platforms/webhook.py:132`.

### A26 — Extracted adapter grants

**LOST** · `credentials.md:482; P1140` · bundled through 0.23.5 · gateway / first applicable home or store open. Needs: Teams, Feishu, meetings or Weixin plugin.

Core preserves artifacts and use probes, not a universal reader. Teams advertises continuity; actual external compatibility UNKNOWN. No general pool step consumes them. No automatic transfer of approval authority. The Meet, Teams pipeline, Feishu and Weixin trees are absent from 0.23.6.

**Notice:** “Verify preserved subscription and account files in the original integration; reauthorize if required.”

Evidence: `v1.0.2:hermes_cli/left_core_migration/rows.py:176` · `v1.0.2:hermes_cli/left_core_migration/platform_use.py:105` · `v1.0.2:hermes_cli/profiles.py:177` · `v1.0.2:hermes_cli/left_core_migration/rows.py:287` · `v1.0.2:hermes_cli/left_core_migration/rows.py:311` · `v0.23.5:plugins/platforms/weixin/__init__.py:1` · `v0.23.5:plugins/platforms/feishu/__init__.py:1` · `v0.23.5:plugins/teams_pipeline/__init__.py:1` · `v0.23.5:plugins/google_meet/__init__.py:1`.

### A27 — Web sign-in records

**STILL-WORKS** · `credentials.md:483` · Z; same-path witness 0.22.6 · CLI, TUI or first feature use. Needs: actual client and clock.

Digest and expiry gate native sign-in; an expired login is rejected, not a migration failure. No future pass needs a renewed session.

Evidence: `v1.0.2:hermes_cli/webapp_sign_in.py:170` · `v0.22.6:hermes_cli/webapp_sign_in.py:78` · `v1.0.2:hermes_cli/webapp_sign_in.py:78` · `v1.0.2:hermes_cli/webapp_sign_in.py:193`.

### A28 — WhatsApp client session

**LOST** · `credentials.md:483; P1137` · Z boundary · CLI, TUI or first feature use. Needs: original client.

Layout retains original client path, not a Hermes conversion or guarantee of external reader compatibility. No later credential step consumes session contents. External acceptance UNKNOWN.

**Notice:** “Open WhatsApp with its original session owner and relink if necessary; no client credentials were transferred.”

Evidence: `v1.0.2:hermes_cli/home_data_layout.py:32` · `v1.0.2:hermes_cli/profiles.py:177`.

### A29 — Copilot JWT cache

**LOST** · `credentials.md:11,441` · F–0.22.5 · CLI, TUI or first feature use. Needs: provider exchange.

Core cache reader leaves at 0.22.6; exclusion from exports is not a reader. No conversion requires a cached JWT; provider use can require new authorization.

**Notice:** “Reconnect Copilot through its provider; the previous exchange cache was not imported.”

Evidence: `v0.22.5:hermes_cli/copilot_auth.py:230` · `v1.0.2:hermes_cli/profiles.py:186`.

### H01 — Catalog sidecar and successor

**STILL-WORKS-IF** · `home-layout.md:172–180,327; P1141` · 0.21.6+; handoff 0.21.7+ · CLI, TUI or first feature use. Needs: authoritative catalog.

Keep installer record and sidecar, no fabricated catalog dict, even empty. read_catalog_sidecar prefers nested then legacy installer name, otherwise validates pinned SHA/repo or handoff. No later install may infer trust from tree alone.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:hermes_cli/plugins_cmd_catalog.py:131` · `v1.0.2:hermes_cli/plugins_cmd_catalog.py:168`.

### H02 — Default plugin policy

**STILL-WORKS-IF** · `home-layout.md:160–168,327; P1101,1141` · 0.23.2+ · gateway / first applicable home or store open. Needs: catalog, OS and consent.

Do not mark unresolved entries settled. Boot rechecks defaults even for known revision; installer respects both marker lists and exclusions. Existing removal is intentional, missing eligibility is not install success. Later left-core reads real placement.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:hermes_cli/default_plugins.py:97` · `v1.0.2:hermes_cli/default_plugins.py:127` · `v1.0.2:hermes_cli/default_plugins.py:815` · `v1.0.2:hermes_cli/boot_bootstrap.py:307`.

### H03 — Split install and scope retry

**STILL-WORKS-IF** · `home-layout.md:125–156,330; P1100,1142` · 0.21.6+ · gateway / first applicable home or store open. Needs: policy, feature evidence and network.

Keep settings, proven _left_core_used for threshold rows, placement and disable evidence; no installed mark until scope kept. Gateway and agent startup re-evaluate use, predates, backoff and catalog. Missing plugin means unavailable until installed. C55 covers lost proof, G09 affected lanes.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:gateway/run_startup.py:53` · `v1.0.2:agent/agent_init.py:973` · `v1.0.2:hermes_cli/left_core_migration/migrate.py:284` · `v1.0.2:hermes_cli/left_core_migration/migrate.py:620` · `v1.0.2:hermes_cli/boot_bootstrap.py:271`.

### H04 — Memory provider reinstall

**STILL-WORKS-IF** · `home-layout.md:331; P1143` · per extraction through Z · CLI, TUI or first feature use. Needs: selected provider and network.

Keep memory.provider and choice metadata, not a generic installed marker. Agent init retries listed former builtins only under lazy-install policy, failure backoff and lock. No home step requires a successful download. Installation does not prove provider data compatibility.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:agent/agent_init_memory_provider.py:74` · `v1.0.2:hermes_cli/memory_provider_migration.py:46` · `v1.0.2:hermes_cli/memory_provider_migration.py:476` · `v1.0.2:hermes_cli/memory_provider_migration.py:199`.

### H05 — Current bundled and optional skills

**STILL-WORKS-IF** · `home-layout.md:208–216,332; P1144` · F+ · gateway / first applicable home or store open. Needs: stock and hashes.

Preserve manifest, edits, archives and hub lock. Gateway, CLI and TUI sync actual stock independently of boot record. Optional backfill requires matching provenance, essential-only is not full cleanup. No migration assumes a downloaded skill.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:gateway/run_bootstrap.py:179` · `v1.0.2:hermes_cli/main.py:890` · `v1.0.2:hermes_cli/main_tui_launch.py:578` · `v1.0.2:tools/skills_sync.py:399` · `v1.0.2:tools/skills_sync_optional.py:193`.

### H06 — Historical discontinued skill cleanup

**LOST** · `home-layout.md:208–216,326,332; P1144` · F–0.21.5 · gateway / first applicable home or store open. Needs: historical stock list.

If authoritative list unavailable, 0.21.6 narrows cleanup to missing active AND archived copies. Z can retain obsolete stock provenance or never reconstruct an intermediate baseline. Subsequent skills-clean-bundled-provenance applies current rules only.

**Notice:** “Review old bundled-skill ownership against release stock; local skills and archives were preserved.”

Evidence: `v2026.9.24:tools/skills_sync.py:399` · `v0.21.6:tools/skills_sync.py:434` · `v1.0.2:tools/skills_sync.py:434`.

### H07 — Remote manifest opt-ins

**LOST** · `home-layout.md:222,333; P1145` · F–0.21.5 · explicit action or maintenance. Needs: remote service.

Remote adoption disappears at 0.21.6. Local skills-import-sync-state moves local structure only; neither state file is a remote opt-in or used by Z to restore it.

**Notice:** “Review remote skill preferences in a compatible client; remote opt-ins were not imported.”

Evidence: `v2026.9.24:tools/skills_sync_client.py:195` · `v2026.9.24:tools/skills_sync_client.py:440` · `v1.0.2:tools/skills_sync.py:399`.

### H08 — Relay exporter conversion

**STILL-WORKS-IF** · `home-layout.md:184–193,334; credentials:443; P1102,1146` · 0.21.4+ · explicit action or maintenance. Needs: compatible Relay validator.

Keep active legacy assignments and absent selector and do not write partial TOML. Z runtime ignores old flags; no boot retry. Explicit migrate relay still parses and validates. 0.21.6 exact validation, 0.21.7 OTEL off. No other step requires exporter output.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:hermes_cli/relay_plugin_migrate.py:123` · `v1.0.2:hermes_cli/relay_plugin_migrate.py:147` · `v1.0.2:hermes_cli/subcommands/migrate.py:31` · `v1.0.2:hermes_cli/update_cmd_maint.py:1196` · `v1.0.2:hermes_cli/relay_plugin_migrate.py:237`.

### H09 — Blank Relay selector

**LOST** · `home-layout.md:185,334; P1146` · 0.21.4+ · explicit action or maintenance. Needs: operator correction.

A blank existing assignment can pass eligibility yet suppress selector insertion. Once legacy lines are commented a second migration sees no active input. No step consumes the intended export.

**Notice:** “Verify the Relay selector points at the generated file; a blank selector may leave exports inactive.”

Evidence: `v1.0.2:hermes_cli/relay_plugin_migrate.py:164` · `v1.0.2:hermes_cli/relay_plugin_migrate.py:192`.

### H10 — GGUF relocation

**STILL-WORKS-IF** · `home-layout.md:278,335; P1147` · 0.21.6+ · CLI, TUI or first feature use. Needs: serving policy and filesystem.

Keep old files and identity, never overwrite a shared namesake. Enabled fresh runtime attempts sorted adoption before checking staged models. Cross-device failures stay at source. Preset generation sees only actually staged files.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:hermes_cli/local_runtime/bootstrap.py:93` · `v1.0.2:hermes_cli/local_runtime/bootstrap.py:410`.

### H11 — llama.cpp presets

**STILL-WORKS** · `home-layout.md:335; P1147` · 0.21.6+ · CLI, TUI or first feature use. Needs: hardware and live budget.

Fresh launch generates for staged models; incumbent can reuse non-stale sections. Failure may retain previous INI, idle refit can recompute. No data step consumes the INI.

Evidence: `v1.0.2:hermes_cli/local_runtime/bootstrap.py:146` · `v1.0.2:hermes_cli/local_runtime/bootstrap.py:236` · `v1.0.2:hermes_cli/local_runtime/bootstrap.py:445`.

### H12 — Welcome machine grandfather

**LOST** · `home-layout.md:338,325; credentials:134–135; P1150` · 0.22.0–0.22.4 · Desktop / original client. Needs: OS user record.

Removed at 0.22.5. OS-user machine record is not inferred from auth or message evidence. No later core grant routine needs this latch.

**Notice:** “Historical device trial state was not updated; verify eligibility with the original account.”

Evidence: `v0.22.4:hermes_cli/welcome_trial.py:132` · `v1.0.2:hermes_cli/anon_auth.py:632` · `v0.22.5:hermes_cli/welcome_trial.py:111` · `v1.0.2:hermes_cli/free_tier_bootstrap.py:234`.

### H13 — Ambiguous local guest claim

**LOST** · `home-layout.md:325; credentials:134–135; P1088` · 0.22.0–0.22.4 · Desktop / original client. Needs: launch home and mirror authority.

Only anonymous, absent-key and prior welcome message with matching identity qualified. No remaining grandfather call after 0.22.4. No pool step assumes the welcome_claim field; no entitlement can be promised.

**Notice:** “The previous guest claim could not be established; check the original Desktop account.”

Evidence: `v0.22.0:hermes_cli/welcome_trial.py:132` · `v0.22.4:hermes_cli/welcome_trial.py:132` · `v1.0.2:hermes_cli/anon_auth.py:632` · `v1.0.2:hermes_cli/welcome_trial.py:142`.

### H14 — Malformed setup profile

**LOST** · `home-layout.md:270,323` · 0.21.5 only · Desktop / original client. Needs: repair metadata.

If unreadable, cannot safely add role. Name stops proving guide identity at 0.21.6; subsequent setup-latch-returning-user checks new identity, not this role. Z has no name-adoption job.

**Notice:** “Inspect the old setup profile manually; no setup role was inferred.”

Evidence: `v2026.9.24:hermes_cli/setup_profile.py:52` · `v0.21.6:hermes_cli/setup_profile.py:153` · `v1.0.2:hermes_cli/onboarding_run.py:83`.

### H15 — Returning user latch

**LOST** · `home-layout.md:274,324; P1099` · 0.21.6–0.21.7 · Desktop / original client. Needs: launch selection.

No attributable home means no setup_intro write. 0.22.0 removes settle_returning_user; new onboarding is not a consumer of that latch. Loss is historical guide suppression only.

**Notice:** “Legacy setup-intro state could not be assigned; review current onboarding separately.”

Evidence: `v0.21.7:hermes_cli/setup_profile.py:153` · `v1.0.2:hermes_cli/onboarding_run.py:83` · `v0.21.6:hermes_cli/setup_profile.py:153`.

### H16 — Checkpoint archive collision

**STILL-WORKS-IF** · `home-layout.md:226–231` · F+ · CLI, TUI or first feature use. Needs: writable destination.

Keep store absent and original children pending. First init archives strays only without store; existing store blocks retry. Exclude refresh requires HEAD, not archived content. Never rely on later repair after a partial real init. Only the still-absent store case qualifies. Once an existing store gates off archival there is no retry; preserve remaining children for manual recovery.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:agent/checkpoints/manager.py:535` · `v1.0.2:agent/checkpoints/manager.py:590`.

### H17 — Achievements decode failure

**STILL-WORKS-IF** · `home-layout.md:249–255` · 0.20.4+ · CLI, TUI or first feature use. Needs: readable original.

Retain each failed source and keep its corresponding destination absent. Dashboard _data_file tries text copy on access; invalid JSON is distinct from invalid UTF. Existing destination wins, no cross-file prerequisite.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:plugins/hermes-achievements/dashboard/plugin_api.py:161`.

### H18 — Skill usage

**STILL-WORKS** · `home-layout.md:328; R283` · F+ · CLI, TUI or first feature use. Needs: real use.

get_record enriches old map in memory. Only real mutator saves, not a general default-fill pass. No stock conversion needs invented usage.

Evidence: `v1.0.2:tools/skill_usage.py:383` · `v1.0.2:tools/skill_usage.py:405`.

### H19 — Profile rename, checkpoint rebinding and tombstones

**STILL-WORKS** · `home-layout.md:329,340` · Z; same-path witness 0.23.3 · explicit action or maintenance. Needs: operator intent.

Explicit old/new identity changes drive rebind and deletion guards. Existing tombstones exclude dead profiles; roster never needs invented ones.

Evidence: `v1.0.2:agent/checkpoints/manager_profile_rename.py:79` · `v1.0.2:hermes_cli/profile_identity.py:173` · `v1.0.2:hermes_constants.py:447` · `v0.23.3:agent/checkpoints/manager_profile_rename.py:80`.

### H20 — User memory and artifacts

**STILL-WORKS** · `home-layout.md:339` · F+ · CLI, TUI or first feature use. Needs: user operation.

Builtin section text remains readable. Plans, instructions, exports, backups, history and skills remain user files, not a provisioning trigger. No migration consumes a recreated tree.

Evidence: `v1.0.2:tools/memory_tool.py:1` · `v1.0.2:hermes_cli/profiles.py:270` · `v1.0.2:tools/memory_tool.py:47` · `v1.0.2:tools/memory_tool_store.py:25`.

### H21 — Host rendezvous

**STILL-WORKS** · `home-layout.md:341` · F+; bootEpoch 0.22.2+ · gateway / first applicable home or store open. Needs: running process.

Legacy record parses with missing epoch empty; next publisher owns fresh state in lock directory. Neither install ID nor gateway intent can be inferred from it.

Evidence: `v1.0.2:gateway/host_rendezvous.py:122` · `v1.0.2:gateway/host_rendezvous.py:249` · `v1.0.2:gateway/status.py:320` · `v1.0.2:gateway/host_rendezvous.py:132`.

### H22 — Installation identity and hash salt

**STILL-WORKS** · `home-layout.md:342; R35,49,59` · Z; same-path witness 0.21.1 · gateway / first applicable home or store open. Needs: actual host use.

Valid existing ID retained; actual demand can mint, as for log salt. rooms-handoff-standalone needs matching historic identity, not a newly generated substitute (G12).

Evidence: `v1.0.2:hermes_cli/install_identity.py:55` · `v1.0.2:gateway/platforms/helpers.py:502` · `v2026.9.7:hermes_cli/install_identity.py:66` · `v1.0.2:hermes_cli/install_identity.py:61`.

### H23 — Update receipts and fleet recovery

**STILL-WORKS** · `home-layout.md:343` · Z; same-path witness 0.20.5 · explicit action or maintenance. Needs: real update operator.

Reader checks root then historical profile paths and legacy kind. Pending fleet restarts do not mean update success. No migration consumes replay.

Evidence: `v1.0.2:hermes_cli/update_receipt.py:234` · `v1.0.2:hermes_cli/update_receipt.py:1222` · `v2026.8.19:hermes_cli/update_receipt.py:126`.

### H24 — Backend transition

**STILL-WORKS** · `home-layout.md:344` · Z; same-path witness 0.23.4 · explicit action or maintenance. Needs: explicit apply or rollback.

Manifest and sensitive images belong to gateway migrate --backends; ordinary boot is not an apply. No conversion requires a fictitious switch.

Evidence: `v1.0.2:hermes_cli/backend_migration_marker.py:3` · `v1.0.2:hermes_cli/gateway_migrate_backends_apply.py:229` · `v0.23.4:hermes_cli/backend_migration_marker.py:3`.

### H25 — Archive and backup GC

**STILL-WORKS** · `home-layout.md:345` · Z; same-path witness 0.23.3 · explicit action or maintenance. Needs: retention or clear-legacy.

Checkpoint and skill archives, receipt rotation use actual retention triggers. A retained history file is not an active migration input.

Evidence: `v1.0.2:agent/checkpoints/maintenance.py:590` · `v1.0.2:agent/curator_backup.py:142` · `v1.0.2:hermes_cli/update_receipt.py:1131` · `v1.0.2:agent/curator_backup.py:226` · `v0.23.3:agent/checkpoints/maintenance.py:591`.

### H26 — Host runtime trees

**STILL-WORKS** · `home-layout.md:346` · Z; same-path witness 0.23.5 · gateway / first applicable home or store open. Needs: process owner.

Layout excludes recovery and lost+found. Registries, caches, locks, virtualenvs, checkouts, package runtimes, logs and build proofs have no general conversion; no pass executes them. This is safe exclusion, not binary compatibility.

Evidence: `v1.0.2:hermes_cli/home_data_layout.py:10` · `v0.23.5:hermes_cli/home_data_layout.py:12` · `v1.0.2:hermes_cli/home_data_layout.py:21`.

### H27 — Optional prefill file

**STILL-WORKS** · `home-layout.md:350` · Z; same-path witness 0.20.0 · explicit action or maintenance. Needs: operator.

Optional script owns its JSON and reference. No boot rewrite and no migration needs contents.

Evidence: `v1.0.2:optional-skills/security/godmode/scripts/auto_jailbreak.py:417` · `v2026.8.3:optional-skills/security/godmode/scripts/auto_jailbreak.py:410`.

### H28 — Telephony state

**STILL-WORKS** · `home-layout.md:351` · Z; same-path witness 0.20.0 · explicit action or maintenance. Needs: skill use.

Object loader defaults missing version in RAM. Only actual operation saves, no core consumer.

Evidence: `v1.0.2:optional-skills/productivity/telephony/scripts/telephony.py:148` · `v2026.8.3:optional-skills/productivity/telephony/scripts/telephony.py:145`.

### H29 — Meet active pointer

**LOST** · `home-layout.md:352` · F–0.23.5 · CLI, TUI or first feature use. Needs: original plugin process.

Old process pointer cannot continue a stopped meeting. External successor compatibility UNKNOWN; no step needs the PID and no new process is inferred. The bundled Meet tree ends at 0.23.5; 0.23.6 has no such core reader.

**Notice:** “Start a new meeting through the installed integration; no old process was resumed.”

Evidence: `v0.22.0:plugins/google_meet/process_manager.py:22` · `v1.0.2:hermes_cli/left_core_migration/rows.py:176` · `v1.0.2:hermes_cli/left_core_migration/rows.py:166` · `v0.23.5:plugins/google_meet/__init__.py:1` · `v0.23.5:plugins/google_meet/process_manager.py:22`.

### D01 — Desktop registry and native token import

**STILL-WORKS-IF** · `home-layout.md:336; credentials:440,481; P1136,1140,1148; R27` · 0.20.2+ · Desktop / original client. Needs: original userData and decryptor.

Leave v1, envelopes, current registry, tokens and importedFrom untouched. readFresh imports only without this userDataKey, merges into existing registry and quarantines overflow; tokens land before receipt. A01–A29 never require this import. Existing receipt is not a request to merge twice.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:apps/desktop/electron/gateway-connections-store.ts:690` · `v1.0.2:apps/desktop/electron/gateway-connections-store.ts:790` · `v1.0.2:apps/desktop/electron/gateway-connections-store.ts:829`.

### D02 — Desktop secret policy

**STILL-WORKS-IF** · `home-layout.md:336; credentials:440; P1136,1148` · Z; same-path witness 0.20.6 · Desktop / original client. Needs: unlocked original keychain.

Leave policy, profile override, headers and encrypted blobs unchanged. Opt-out plus not migrated runs one rewrite at startup; opted-in reads normally. No home step needs plaintext. Failure case D03.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:apps/desktop/electron/main.ts:7659` · `v1.0.2:apps/desktop/electron/main.ts:17034` · `v1.0.2:apps/desktop/electron/secret-storage-policy.ts:82` · `v2026.8.27:apps/desktop/electron/main.ts:8609`.

### D03 — Locked one-shot secret rewrite

**LOST** · `home-layout.md:336; credentials:440; P1136` · Z; same-path witness 0.20.6 · Desktop / original client. Needs: unlock before first launch.

Even on caught rewrite failure policy is marked migrated. An unreadable retained blob then reads unset; registry import can independently record completion without all tokens. No subsequent home migration repairs this.

**Notice:** “Unlock the original keychain before first Desktop start. If already skipped, review encryption settings and sign in again.”

Evidence: `v1.0.2:apps/desktop/electron/main.ts:7673` · `v1.0.2:apps/desktop/electron/main.ts:7690` · `v1.0.2:apps/desktop/electron/gateway-connections-store.ts:822` · `v2026.8.27:apps/desktop/electron/main.ts:8609`.

### D04 — Active profile

**STILL-WORKS-IF** · `home-layout.md:336; P1148` · 0.20.1+ · Desktop / original client. Needs: original client roster.

Keep root active_profile and external choice. Startup seeds only missing choice or repairs a heuristic _migrated choice; explicit selection wins. Do not equate this with a proven session owner.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:apps/desktop/electron/profile-migration.ts:168` · `v1.0.2:apps/desktop/electron/profile-migration.ts:271` · `v1.0.2:apps/desktop/electron/main.ts:11093`.

### D05 — In-flight journal

**STILL-WORKS-IF** · `home-layout.md:336; P1148` · Z; same-path witness 0.20.2 · Desktop / original client. Needs: original renderer storage.

Leave aggregate and migration key untouched. On access, absent claim and present aggregate trigger split into valid unexpired entries under remaining quota, bounded newest first. Existing per-session keys protected. No migration needs draft recovery.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:apps/desktop/src/lib/inflight-turn-journal.ts:543` · `v1.0.2:apps/desktop/src/lib/inflight-turn-journal.ts:595` · `v1.0.2:apps/desktop/src/lib/inflight-turn-journal.ts:621` · `v2026.8.16:apps/desktop/src/lib/inflight-turn-journal.ts:21`.

### D06 — Rejected journal aggregate

**LOST** · `home-layout.md:336; P1148` · Z; same-path witness 0.20.2 · Desktop / original client. Needs: valid bounded client data.

Client claims migration and removes aggregate before size, JSON, version and snapshot checks. Invalid, too large, expired or excess entries need not survive. No backend step consumes unsaved drafts.

**Notice:** “Back up original client storage before launch; invalid or excess in-flight drafts may not be recovered.”

Evidence: `v1.0.2:apps/desktop/src/lib/inflight-turn-journal.ts:554` · `v1.0.2:apps/desktop/src/lib/inflight-turn-journal.ts:568` · `v2026.8.16:apps/desktop/src/lib/inflight-turn-journal.ts:21`.

### D07 — Collapsed workspace set

**STILL-WORKS-IF** · `home-layout.md:336; R369` · Z; same-path witness 0.20.0 · Desktop / original client. Needs: renderer.

Keep old array without manufacturing a modern key. Layout reads legacy string array only absent new preference; explicit new state wins. No board migration reads it.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:apps/desktop/src/store/layout.ts:186` · `v2026.8.3:apps/desktop/src/store/layout.ts:106`.

### D08 — Keep-awake

**STILL-WORKS** · `home-layout.md:336; R369` · Z; same-path witness 0.21.6 · Desktop / original client. Needs: renderer.

Store initialization accepts old boolean; actual changes use current representation. No migration uses sleep policy.

Evidence: `v1.0.2:apps/desktop/src/store/keep-awake.ts:27` · `v1.0.2:apps/desktop/src/store/keep-awake.ts:67` · `v1.0.2:apps/desktop/src/store/keep-awake.ts:38` · `v0.21.6:apps/desktop/src/store/keep-awake.ts:13`.

### D09 — Desktop metrics split

**STILL-WORKS-IF** · `home-layout.md:336; R369` · 1.0.0+ · Desktop / original client. Needs: renderer and current UTC day.

Keep today/pending and existing day keys. Client preserves modern days and removes aggregate only after day/meta readback. Separate from home metrics-counter-resource-key.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:apps/desktop/src/store/desktop-metrics.ts:837` · `v1.0.0:apps/desktop/src/store/desktop-metrics.ts:834–867` · `v1.0.2:apps/desktop/src/store/desktop-metrics.ts:875`.

### D10 — Synced preferences

**STILL-WORKS-IF** · `home-layout.md:336; P1148; R287` · Z; same-path witness 0.22.6 · Desktop / original client. Needs: first contact per generation.

Keep missing keys absent; seed cannot replace an existing value. Real client fills only its missing keys. Empty seed does not create store, no other pass requires generation.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:hermes_cli/ui_preferences.py:305` · `v0.22.6:hermes_cli/ui_preferences.py:204`.

### D11 — Desktop plugin lift and materialization

**STILL-WORKS-IF** · `home-layout.md:259–266,337; P1149` · 0.21.2+ · Desktop / original client. Needs: original enumeration, client files.

Keep unresolved directories, no invented destination or provenance. Root discovery skips existing names and from 0.23.4 launched roots. Installed unified halves require eligible release source; standalone copies win. A collision loser remains at source; no pass needs code execution.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:apps/desktop/electron/desktop-plugins-root.ts:166` · `v1.0.2:apps/desktop/electron/desktop-plugins-root.ts:627` · `v1.0.2:hermes_cli/desktop_plugin_halves.py:314`.

### D12 — Managed SSH recovery journal

**STILL-WORKS** · `home-layout.md:336` · Z; same-path witness 1.0.0 · Desktop / original client. Needs: original transaction.

Owner-only validated journal records on startup drive actual recovery, not invented SSH operations. Unsupported shapes rejected. No upgrade pass requires reconnection.

Evidence: `v1.0.2:apps/desktop/electron/managed-ssh-recovery-journal.ts:9` · `v1.0.2:apps/desktop/electron/main.ts:17124` · `v1.0.0:apps/desktop/electron/managed-ssh-recovery-journal.ts:9` · `v1.0.2:apps/desktop/electron/managed-ssh-recovery-journal.ts:12`.

### J01 — Scheduling and retry

**STILL-WORKS** · `cron.md:402` · F+; error rearm 0.20.3+ · ticker / scheduler use. Needs: clock and worker.

Tick takes real admissions, claims and heartbeat decisions, can rearm recurring error and fast-forward. Missing optional stamps tolerated. jobs-scan reads actual claims, not prospective dispatch.

Evidence: `v1.0.2:cron/jobs.py:3037` · `v1.0.2:cron/jobs.py:3272`.

### J02 — Catch-up and diagnostics

**STILL-WORKS** · `cron.md:403` · F+ · ticker / scheduler use. Needs: actual missed tick.

Missing catch_up, grace or zone uses schedule and global fallbacks; once differs from recurring. Coalescing and append-only counters are not slot-repair prerequisites.

Evidence: `v1.0.2:cron/missed_runs.py:78` · `v1.0.2:cron/jobs.py:1073` · `v1.0.2:cron/jobs_time.py:148`.

### J03 — Occurrence and worker recovery

**STILL-WORKS-IF** · `cron.md:404,250; R54,68` · F+; pending_slot 0.21.3+ · ticker / scheduler use. Needs: actual ledger and outcome.

Keep pending_slot, scheduled identity and claims. Tick checks completed occurrence, restores unclaimed slot before ordinary selection, handles dead workers and uncertain deliveries. NULL identity does not prove completion. jobs-offset-reanchor and jobs-expression-reanchor must honor these guards rather than consume simulated results.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:cron/jobs.py:3157` · `v1.0.2:cron/occurrences.py:92` · `v1.0.2:cron/executions.py:168` · `v1.0.2:cron/scheduler_tick.py:83` · `v1.0.2:cron/executions.py:503`.

### J04 — Retention, incidents, outputs and notes

**STILL-WORKS** · `cron.md:405; R68` · F+ by store · ticker / scheduler use. Needs: live result and time.

Terminal execution and delivery pruning, tombstones, incident lifecycle, output retention and notepad CRUD use repaired schemas. NULL alert time does not imply a send; widening needs no purge.

Evidence: `v1.0.2:cron/delivery_queue.py:165` · `v1.0.2:cron/incidents.py:63` · `v1.0.2:cron/notepad.py:45` · `v1.0.2:cron/jobs.py:3323` · `v1.0.2:cron/delivery_queue.py:284` · `v1.0.2:cron/delivery_queue.py:39`.

### J05 — Monitors, preflight, suggestions and edits

**STILL-WORKS** · `cron.md:406` · F+ · explicit action or maintenance. Needs: operator or actual probe.

Legacy skill projections, suggestions and nullable fields remain readable. Edit, pin, pause-on-restore and acceptance need real action. suggestions-list-envelope needs no acceptance.

Evidence: `v1.0.2:cron/jobs.py:444` · `v1.0.2:cron/jobs.py:2010` · `v1.0.2:cron/suggestions.py:79` · `v1.0.2:hermes_cli/backup_keep_host.py:750`.

### J06 — Drift guard alert

**LOST** · `cron.md:407` · 0.20.1–0.21.1 dedup · ticker / scheduler use. Needs: old scheduler.

0.21.2 retires guard behavior, not a bulk flag cleanup. A residual clear helper is not the former alert path. Retained drift_alerted is inert, independent of preflight_alerted and all job repairs.

**Notice:** “Historical routing drift alerts no longer run; review the schedule before enabling it.”

Evidence: `v2026.9.7:cron/jobs.py:2112` · `v2026.9.11:cron/jobs.py:3222` · `v1.0.2:cron/jobs.py:508` · `v2026.8.3:cron/scheduler.py:3390`.

### J07 — Creation route and resnapshot

**LOST** · `cron.md:408; P1151` · snapshot routing 0.21.2–0.21.3 · ticker / scheduler use. Needs: user routing choice.

0.21.4 removes snapshot routing and resnapshot. Unpinned jobs now follow live defaults even if old fields survive a save. No conversion requires a pin.

**Notice:** “An unpinned routine has a creation snapshot no longer used for routing. Review its model and provider before resuming.”

Evidence: `v2026.9.14:cron/jobs.py:2042` · `v2026.9.21:cron/scheduler.py:1561` · `v1.0.2:cron/jobs.py:2010` · `v1.0.2:cron/scheduler.py:1674` · `v2026.9.14:cron/scheduler.py:1356`.

### J08 — Queued mail and warning policy

**STILL-WORKS-IF** · `cron.md:174–181,409–411; P1091,1152; R54` · 0.21.4+; legacy from 0.22.1 · ticker / scheduler use. Needs: target profile, owner and receipt.

Leave uncertain policy and deliverable output queued with original ID and target, do not claim. Tick checks warning suppression or hands off; error or absent owner remains pending. Real terminal receipt settles execution/latest matching job; jobs-scan requires no fictitious outcome.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:cron/bot_chat_legacy.py:87` · `v1.0.2:cron/bot_chat_legacy.py:116` · `v1.0.2:cron/delivery_outcome.py:260` · `v1.0.2:cron/scheduler_tick.py:83` · `v1.0.2:cron/bot_chat_legacy.py:138` · `v1.0.2:cron/delivery_outcome.py:264`.

### J09 — Uncertain claimed delivery

**LOST** · `cron.md:180–181,410; P1152` · Z; same-path witness 0.22.1 · ticker / scheduler use. Needs: external receipt.

Claimed is not definitely unsent. Recovery cannot guarantee delivery or safely repeat. Execution status is not proof by itself; no migration may replay it.

**Notice:** “Check the original delivery receipt before any manual resend; uncertain output was not replayed.”

Evidence: `v1.0.2:cron/bot_chat_legacy.py:138` · `v1.0.2:cron/delivery_outcome.py:260` · `v1.0.2:cron/bot_chat_legacy.py:49` · `v0.22.1:cron/bot_chat_legacy.py:4`.

### J10 — Missing or shifted next slot

**STILL-WORKS-IF** · `cron.md:250–269,287,304,411; P1153` · F+ · ticker / scheduler use. Needs: actual clock, zone, cron evaluator.

Keep eligible recurring job, raw next/last, pause and occurrence evidence. Tick can recompute missing or mismatched slot under current rules, not reproduce elapsed slots. jobs-expression-reanchor must evaluate actual surviving input, not a guessed prior result. J11 covers narrowed gates.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:cron/jobs.py:2955` · `v1.0.2:cron/jobs.py:3012` · `v1.0.2:cron/jobs.py:3076` · `v1.0.2:cron/jobs.py:1198`.

### J11 — Historical reanchor window

**LOST** · `cron.md:250,285–287,304,411; P1153` · earlier than 0.22.6 · ticker / scheduler use. Needs: past clock and zone.

The future-wall comparison expires and 0.22.6 excludes valid pinned zones from offset repair. Pending or completed occurrences and manual runs can also win. Z can consume the old time but not recreate a passed opportunity. No later conversion assumes it fired.

**Notice:** “Review next fire time and timezone before starting the ticker; old slots were not replayed.”

Evidence: `v0.22.6:cron/jobs.py:3009` · `v1.0.2:cron/jobs.py:3012` · `v1.0.2:cron/jobs.py:3076` · `v0.22.5:cron/jobs.py:2996`.

### J12 — Remote legacy Bot routine pause

**STILL-WORKS-IF** · `cron.md:318–319,411; P1153` · 0.20.3+ · Desktop / original client. Needs: authoritative Desktop listing.

`jobs-desktop` is no-write. 1.0.2 still sends the owner-scoped pause from the mounted Routines pane, not from scheduler startup. From 1.0.0 normalized terminal rows are refused (except recoverable recurring errors); an enabled due row with padded `completed` may still fire because due/claim uses raw state. No notice for this damaged shape. See [cron §3](cron.md#jobs-pause-legacy-bot-routines).

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:apps/desktop/src/plugins/hermes-bots/cron.tsx:125` · `v1.0.2:cron/jobs.py:2148`.

### J21 — Retired local Bot Chat fallback

**NOTICE (a)** · [cron §3](cron.md#cron-mail-disposition). Still-queued old-format Bot Chat mail object with nonempty string id, home and content, a string profile (including empty), present sequence, and object job; no matching stored canonical admission or definitive refusal receipt under J21. An admission-backed terminal receipt is not waiting for first admission even if the envelope remains queued. From 0.22.1 through 1.0.2 the old local sender is gone; transfer requires live canonical admission, not merely a queued record. No failure claim or offline attempt.

### J13 — Retained error text

**STILL-WORKS-IF** · `cron.md:323–332,411; P1153` · 0.23.2+ · ticker / scheduler use. Needs: actual redactor and outcome save.

Keep stamps until scrub. Only run-outcome save scrubs both details across idle siblings, not startup/list. Prior redactor variants changed at 0.23.6 and 1.0.0. No later conversion requires raw detail; do not expose it. This is the residual external-policy case. The known-value retained-stamp scrub is already migration work.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:cron/jobs.py:2559` · `v1.0.2:cron/jobs_error_text.py:32`.

### J14 — Malformed jobs document

**BLOCKS** · `cron.md:252,411; P1153` · F+ · ticker / scheduler use. Needs: readable jobs and identity.

Retrying a parse cannot restore broken bytes. jobs-honor-pause, slot and Desktop saves cannot serialize a replacement list from a failed read; malformed isolated expressions are skipped, not a reason to drop siblings. See the J14 hold in §4.

Evidence: `v1.0.2:cron/jobs.py:508` · `v1.0.2:cron/jobs.py:2915` · `v1.0.2:cron/jobs.py:2955` · `v1.0.2:cron/jobs.py:1386`.

### J15 — Local suppression write-back

**PULL-IN** · `cron.md:177–181,375,410; P499–505,663; R54` · 1.0.0+ · offline transition. Needs: terminal queue evidence only.

On this transition only, settle_quietly updates both the ledger and latest matching jobs.json. Once suppressed, _queued cannot retry it. PASSES mentions the execution write but omits the jobs write. Pull the deterministic branch into mail-drain before jobs-load, not all historical outcomes.

Evidence: `v1.0.2:cron/bot_chat_legacy.py:49` · `v1.0.2:cron/bot_chat_legacy.py:159` · `v1.0.2:cron/delivery_outcome.py:29` · `v1.0.2:cron/delivery_outcome.py:264` · `v1.0.2:cron/delivery_queue.py:206` · `v1.0.2:cron/executions.py:466` · `v1.0.2:cron/executions.py:674` · `v1.0.2:cron/jobs.py:1644`.

### J16 — Missed write-back with unavailable evidence

**LOST** · `cron.md:177–181,410; R54` · 1.0.0+ · ticker / scheduler use. Needs: missing terminal evidence or policy.

If disposition already landed, next drain ignores nonqueued records. _terminal may find no usable receipt or the correct redaction may be unavailable. A later real writer might settle but no boot sweep is guaranteed. jobs-scan accepts stale status. An independently proven later result can still be recorded by its owner. No unconditional backfill exists.

**Notice:** “Compare the run and delivery histories; a completed handoff may still show as queued. Do not resend from status alone.”

Evidence: `v1.0.2:cron/bot_chat_legacy.py:49` · `v1.0.2:cron/delivery_outcome.py:60` · `v1.0.2:cron/delivery_outcome.py:278`.

### J17 — Unorderable mail

**BLOCKS** · `cron.md:179–181; P1152` · 0.21.4+ · ticker / scheduler use. Needs: valid sequence and record.

Sorting mixed sequence types fails before per-item isolation. An unreadable object is skipped, not terminal proof. cron-mail-disposition and J15 cannot safely reconstruct queue order or parked identity. See the J17 hold in §4.

Evidence: `v1.0.2:cron/bot_chat_legacy.py:37` · `v1.0.2:cron/bot_chat_legacy.py:54` · `v1.0.2:cron/bot_chat_legacy.py:147`.

### G01 — Legacy container intent

**STILL-WORKS-IF** · `gateway.md:64,551; P1154` · F+ · gateway / first applicable home or store open. Needs: real argv and supervision.

Keep root gateway_state absent until actual legacy invocation. Any existing file wins. Container boot can still seed running intent; later gateway-persist-run-intent only edits existing eligible mappings, never replaces this missing evidence.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:hermes_cli/container_boot.py:175` · `v1.0.2:hermes_cli/container_boot.py:263`.

### G02 — s6 desired state

**STILL-WORKS-IF** · `gateway.md:72–73,551; P1093` · 0.23.6+ · gateway / first applicable home or store open. Needs: actual slot and topology.

Keep missing/null desired_state and old running/degraded/draining value. Slot planning folds multiplexed children and skips foreground slots. Explicit stops honored. No later migration needs live process state.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:hermes_cli/container_boot.py:105` · `v1.0.2:hermes_cli/container_boot.py:314`.

### G03 — Multiplex default

**STILL-WORKS-IF** · `gateway.md:35–42,83,551; P1092` · 0.21.5+ · gateway / first applicable home or store open. Needs: service and host facts.

Keep alias/nested flag until resolve_multiplex_mode actually clears blockers. Persistence writes true and retired-false notice only when applicable. multiplex-consume-notice consumes an existing notice at update, not at ordinary start. Gateway intent must use proved topology only.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:hermes_cli/gateway_multiplex_mode.py:147` · `v1.0.2:hermes_cli/gateway_multiplex_mode.py:195` · `v1.0.2:hermes_cli/gateway_multiplex_mode.py:233`.

### G04 — Opaque routing scope and cold path

**BLOCKS** · `gateway.md:110–119,149,551; P1094,1097,1455` · F+ · gateway / first applicable home or store open. Needs: original sessions path and lock path.

DB and JSON mirror can overlap; retirement fences and locked/unlocked strip timing differ. At Z a scope replacement can delete omitted keys. Wrong scope changes routing-restore-origin, routing-restore-captured-owner and routing-heal-ended-peer; a moved folder does not establish historical namespace. See the G04 hold in §4.

Evidence: `v1.0.2:gateway/session_persistence.py:392` · `v1.0.2:gateway/session_persistence.py:649` · `v1.0.2:gateway/session_persistence.py:752` · `v1.0.2:gateway/session_persistence.py:1038`.

### G05 — Unavailable platform and origin

**STILL-WORKS-IF** · `gateway.md:116–118,149,551; P1097` · held from 0.23.5 · gateway / first applicable home or store open. Needs: actual registry.

Retain DB and mirror raw entries including held rows, even on earlier full replacements; do not mark retired on parse failure. Z promotes recognizable held entries and restores only a regenerated exact key. Peer healing must skip unknown origin. Old writers before 0.23.5 lack the hold safety net.

**Gate in current entries:** GAP before 0.23.5: preserving unknowns according to each target alone does not protect an early full replacement. Quarantine that scope or prove the raw entry survives in a nonretired authoritative source before replacing it (G04).

Evidence: `v1.0.2:gateway/session_persistence.py:77` · `v1.0.2:gateway/session_persistence.py:711` · `v1.0.2:gateway/session_persistence.py:796` · `v1.0.2:gateway/session_persistence.py:821` · `v0.23.5:gateway/session_persistence.py:405` · `v0.23.6:persistence/sqlite/gateway/routing.py:133`.

### G06 — Named main namespace

**STILL-WORKS-IF** · `gateway.md:550,556; P1154` · 0.21.3+; twin 0.23.6+ · gateway / first applicable home or store open. Needs: actual profile.

Keep old agent:main: key and receipt. Named main uses main~; only matching local twin can bridge in memory. Explicit sessions repair-profiles handles durable keys and voice preferences. Do not run captured-owner repair across ambiguous namespaces.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:persistence/sqlite/admin/profile_repair.py:69` · `v1.0.2:hermes_cli/sessions_repair_profiles.py:40` · `v1.0.2:gateway/session_local_recovery.py:109`.

### G07 — Captured owner and ended peer

**STILL-WORKS-IF** · `gateway.md:164–166,551; P1094` · Z; same-path witness 0.23.6 · gateway / first applicable home or store open. Needs: real routed owner.

Retain candidate route, parent markers and competing rows. Recovery rejects competing/newer owner; only validated child capture permits reopen and CAS. routing-heal-ended-peer must not bypass an undecided captured owner.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:gateway/session_recovery.py:38` · `v1.0.2:gateway/session_recovery.py:195` · `v1.0.2:gateway/session_recovery.py:298` · `v0.23.6:gateway/session_recovery.py:37`.

### G08 — Slack peer claim

**STILL-WORKS-IF** · `gateway.md:204–207,551; P1097` · F+ · CLI, TUI or first feature use. Needs: first workspace request.

`slack-adoption` is no-write. At 1.0.2 the old DM can still be claimed by the first eligible scoped lookup, including a boot watcher processing a pending handoff (possible from 0.21.4). A channel needs matching workspace proof. Keep the old key: a live transport/thread chooses the claimant. See [gateway §3](gateway.md#routing-adopt-slack-peer).

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:gateway/session_recovery.py:160` · `v1.0.2:gateway/session_recovery.py:423`.

### G22 — Telegram topic migration

**STILL-WORKS-IF** · live feature request/read; no offline write.

`telegram-open` is no-write in this round’s plan; see [EAGER](EAGER.md) for existing topic families. In 1.0.2 a real enable/bind/preparation or missing-`profile_name` feature read still rebuilds stock v1/v2 tables; an already profiled table with a non-canonical or missing FK is not rebuilt. Missing tables read empty. No notice. See [gateway §3](gateway.md#telegram-topics-v2).

### G09 — Unresolved handoff lane

**BLOCKS** · `gateway.md:424–430,445–449,551; R306–309,323–327` · 0.22.6+ · gateway / first applicable home or store open. Needs: actual platform registration.

Boot release precedes Bot title displacement. Yuanbao loses builtin status 0.23.1; exact lane set from 0.23.3; DingTalk, Feishu, QQBot, WeCom variants and Weixin require registration from 0.23.6. A missed gateway-release-handed-off-receipts leaves stale lineage and possibly the wrong title holder for gateway-displace-superseded-bot-title and local adoption. See the G09 hold in §4.

Evidence: `v1.0.2:gateway/session_authority.py:1887` · `v1.0.2:gateway/session_local_recovery.py:521` · `v1.0.2:persistence/sqlite/gateway/_local_lineage.py:45` · `v1.0.2:gateway/session_bot.py:276`.

### G10 — Superseded Bot title alone

**STILL-WORKS-IF** · `gateway.md:447–449,551` · 0.22.6+ · gateway / first applicable home or store open. Needs: actual owner route.

Keep exact canonical title, root and tip when route unproved. Boot can displace an eligible messaging root only for a different current root. No guessed rename. No migration needs creation of a replacement Bot Chat.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:gateway/session_bot.py:254` · `v1.0.2:gateway/session_bot.py:276` · `v1.0.2:gateway/session_bot.py:330`.

### G11 — Failed room import

**BLOCKS** · `gateway.md:270–272; P1124` · 0.21.4+ · gateway / first applicable home or store open. Needs: readable legacy store.

Standalone opener checks source receipt, including explicit zero. Savepoint failure must not look like missing source. rooms-handoff-standalone and rooms-policy-replay can otherwise omit entire missing rooms or fence incomplete copies. See the G11 hold in §4.

Evidence: `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_legacy_import.py:41` · `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_legacy_import.py:119` · `v1.0.2:gateway/hosted_rooms_gateway_import.py:89`.

### G12 — Standalone handoff

**STILL-WORKS-IF** · `gateway.md:283–286,551; P1098,1124` · 0.22.6+ · gateway / first applicable home or store open. Needs: original install and host owner.

Keep exact install identity, both stores and unreceipted source or fence. Startup and after-ready pass reselect matching local or fenced IDs, copy only absent nonretired rooms, receipt after destination. Never run policy replay against an assumed copy; genuine import makes it eligible there. Missing installation identity is G13, not the matching-fence case.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:gateway/hosted_rooms_gateway_import.py:89` · `v1.0.2:gateway/hosted_rooms_gateway_import.py:127` · `v1.0.2:gateway/session_hosted_service.py:326`.

### G13 — Lost installation identity

**LOST** · `gateway.md:286,551; P1098` · 0.22.6+ · gateway / first applicable home or store open. Needs: old authority ID.

Newly minted install ID need not match old local authority or handoff fence. Startup cannot infer ownership; standalone history may stay outside canonical gateway. Replay of actual stores does not transfer it.

**Notice:** “Recover the original installation identity and review standalone rooms before using the gateway; ownership was not reassigned.”

Evidence: `v1.0.2:hermes_cli/install_identity.py:55` · `v1.0.2:gateway/hosted_rooms_gateway_import.py:108`.

### G14 — Room policy capacity

**STILL-WORKS-IF** · `gateway.md:319,344,551` · 0.22.6+ · gateway / first applicable home or store open. Needs: backend budget.

Retain existing capacity and no guessed increase. Preparation re-upserts MAX independent of v5 cursor. rooms-policy-replay uses event log, not runtime snapshot bounds; snapshot can refuse overflow pending correct capacity.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:97` · `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:219` · `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:415`.

### G15 — Room replay gap

**BLOCKS** · `gateway.md:344` · 0.21.0+ · gateway / first applicable home or store open. Needs: complete event stream.

Z resumes v5 with lagging cursor, but nonadvancing pages or cursor beyond tip cannot prove full history. Later rooms-policy-replay may skip events on a false cursor. No new durable events offline. See the G15 hold in §4.

Evidence: `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:431` · `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:472`.

### G16 — Legacy room authority

**STILL-WORKS-IF** · `gateway.md:393,551` · 0.21.0+ · CLI, TUI or first feature use. Needs: matching creation request.

Keep legacy gateway and roster, no synthetic event. Real create on matching existing name and members can adopt atomically, conflict or tombstone vetoes. No offline pass needs a future authority event.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:persistence/sqlite/gateway/hosted_rooms.py:264` · `v1.0.2:persistence/sqlite/gateway/hosted_rooms.py:640`.

### G17 — Native legacy session

**STILL-WORKS-IF** · `gateway.md:407–414,551; P1096` · 0.22.1+ · CLI, TUI or first feature use. Needs: authenticated owner and endpoint.

Preserve unrouted eligible history without invented receipt. Authorized resume rechecks capabilities, cwd, transport, model and ownership. Bare custom routing narrowed 0.23.2, client guards 1.0.0, Nous GUI exception 1.0.1. No local-adopt-untracked-compression work before binding exists. A rejected owner must use an authorized client, not a bypass. Only still-authorized inputs qualify. A former endpoint choice is not preserved merely because adoption succeeds.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:gateway/session_local_migration.py:265` · `v1.0.2:gateway/session_local_migration.py:286` · `v1.0.2:session_rules/legacy_local.py:161` · `v1.0.2:persistence/sqlite/authority/_local_migration.py:13` · `v1.0.0:gateway/session_local_migration.py:265` · `v1.0.1:session_rules/legacy_local.py:161`.

### G18 — Untracked compression receipt

**STILL-WORKS-IF** · `gateway.md:467–472; P1095; R376` · 0.22.3+ · gateway / first applicable home or store open. Needs: verified namespace and principal.

Keep policy and blank-scope route at same tip, revision unchanged. Startup scans open, compression-ended, pending and close records; ended idle can retry on restore. Matching children advance once, mismatches refused. TUI reclaim needs actual session graph, not fabricated receipts.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:gateway/session_local_startup.py:126` · `v1.0.2:gateway/session_local_adoption.py:52` · `v1.0.2:persistence/sqlite/authority/_local.py:210` · `v1.0.2:persistence/sqlite/authority/_local.py:322`.

### G19 — Transcript rescue and exports

**STILL-WORKS** · `gateway.md:544` · Z; same-path witness 0.21.1 · CLI, TUI or first feature use. Needs: actual append or export.

Canonical replay reads state.db and repairs alternation in memory. Replaced DB can divert pending writes to JSONL; export reads canonical rows. A JSONL file is not a routing mirror or proof of an automatic import. No step consumes it.

Evidence: `v1.0.2:gateway/session_transcript.py:228` · `v1.0.2:gateway/session_transcript.py:660` · `v1.0.2:session_rescue.py:10` · `v1.0.2:hermes_cli/sessions_cmd.py:518` · `v2026.9.7:gateway/session_transcript.py:148` · `v1.0.2:persistence/sqlite/conversation/_store/messages.py:1658`.

### G20 — Runtime epochs, leases and admissions

**STILL-WORKS** · `gateway.md:545; state-schema:303; R38` · Z; same-path witness 0.23.3 · gateway / first applicable home or store open. Needs: live authority.

Actual boot fences old workers, interrupts steering and settles unattended unknowns; interactive unknowns remain for user. Heartbeats, hygiene, generation, mailbox and PID changes are runtime. Schema accepts empty or old rows; no DDL needs a new epoch.

Evidence: `v1.0.2:gateway/session_authority.py:1882` · `v1.0.2:gateway/session_unattended_unknown.py:42` · `v1.0.2:persistence/sqlite/workers/_runtime_workers.py:88` · `v1.0.2:persistence/sqlite/_schema_ddl.py:316` · `v1.0.2:persistence/sqlite/workers/_runtime_workers.py:68` · `v0.23.3:gateway/session_authority.py:1533`.

### G21 — Delivery ledger recovery and prune

**STILL-WORKS** · `gateway.md:546` · F+ · gateway / first applicable home or store open. Needs: adapter and retention clock.

The reached ledger opener accepts NULL adapter_profile. Scope schema setup to the launch home; no independent startup inferred from mux membership, and no offline claim, send or terminal outcome.

Evidence: `v1.0.2:persistence/sqlite/gateway/_delivery_ledger.py:56` · `v1.0.2:persistence/sqlite/gateway/_delivery_ledger.py:99` · `v1.0.2:persistence/sqlite/gateway/_delivery_ledger.py:188`.

### G22 — Inbox read and continuation

**STILL-WORKS** · `gateway.md:547` · Z; same-path witness 0.23.6 · CLI, TUI or first feature use. Needs: operator.

Finished run remains visible; actual continuation can change policy. Partial index does not need a mark-read operation.

Evidence: `v1.0.2:gateway/session_inbox.py:60` · `v0.23.6:gateway/session_inbox.py:39` · `v1.0.2:gateway/session_inbox.py:104`.

### G23 — Room attachment, replica, lease and revoke lifecycle

**STILL-WORKS** · `gateway.md:548` · Z; same-path witness 0.23.3 · gateway / first applicable home or store open. Needs: live room service.

Old references and owed revokes remain after schema preparation. Actual events, grants and expiration drive transitions. Handoff excludes driver leases; no replay requires fabricated bodies.

Evidence: `v1.0.2:persistence/sqlite/gateway/hosted_room_attachments.py:303` · `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_schema.py:111` · `v0.23.3:persistence/sqlite/gateway/hosted_room_attachments.py:1` · `v1.0.2:persistence/sqlite/gateway/hosted_room_attachments.py:237`.

### G24 — Router claims

**STILL-WORKS** · `gateway.md:549` · 0.23.0+ · CLI, TUI or first feature use. Needs: router call.

First use creates claims by room and discussion. Both copy paths omit claims, no existing-layout conversion or need to renew.

Evidence: `v0.23.0:tui_gateway/hosted_room_router_call.py:85` · `v1.0.2:persistence/sqlite/gateway/hosted_rooms.py:863`.

### G25 — Routing preferences

**STILL-WORKS** · `gateway.md:556` · F+ · gateway / first applicable home or store open. Needs: platform selection.

Alias, voice and remembered thread readers use original artifacts. Explicit repair for named profiles only. No routing import requires a preference write.

Evidence: `v1.0.2:gateway/channel_directory.py:45` · `v1.0.2:hermes_cli/sessions_repair_profiles.py:14` · `v1.0.2:gateway/platforms/helpers.py:418` · `v1.0.2:gateway/channel_directory.py:65`.

### G26 — Dead targets, pending flush and restart history

**STILL-WORKS** · `gateway.md:557` · Z; same-path witness 0.20.0 · gateway / first applicable home or store open. Needs: actual restart.

Boot/flush readers retain interrupted work and restart evidence; actual mark/clear changes negative cache. No step should synthesize a restart or delivery.

Evidence: `v1.0.2:gateway/dead_targets.py:51` · `v1.0.2:gateway/shutdown_flush.py:415` · `v1.0.2:gateway/restart_loop_guard.py:129` · `v1.0.2:gateway/lifecycle_ledger.py:42` · `v2026.8.3:gateway/dead_targets.py:56`.

### K01 — Board damage

**BLOCKS** · `kanban.md:234,135` · F+ · gateway / first applicable home or store open. Needs: intact board.

Connect can check header, recover WAL or offer salvage. No general conversion of a corrupt sibling. Tag-declared rebuild drops undeclared columns, indexes, constraints and triggers silently; their presence alone is not K01 damage. K11/K12 govern staged REINDEX failure and backup provenance. See the K01 hold in §4.

Evidence: `v1.0.2:hermes_cli/kanban_db_connect.py:121` · `v1.0.2:hermes_cli/kanban_db_connect.py:510` · `v1.0.2:hermes_cli/kanban_db_connect.py:1094`.

### K02 — Dispatch, reaping and worker cleanup

**STILL-WORKS** · `kanban.md:235` · F+ · gateway / first applicable home or store open. Needs: PID, host and actual admission.

Legacy NULL fingerprint stays representable; terminal sweep skips unverifiable identity. Grace and lease control reclaim. kanban-synthesize-running-run copies observed claims, not a reaper result.

Evidence: `v1.0.2:hermes_cli/kanban_db_dispatch.py:469` · `v1.0.2:hermes_cli/kanban_db_dispatch.py:1139`.

### K03 — Notification delivery and cursors

**STILL-WORKS** · `kanban.md:239` · F+ · CLI, TUI or first feature use. Needs: consumer.

Poll after reclaim uses integer cursors, routing metadata and retention. Archive unsubscribe and claim move only on real actions. Board rebuild does not require notification.

Evidence: `v1.0.2:tui_gateway/session_notifications.py:522` · `v1.0.2:hermes_cli/kanban_db_notify.py:295` · `v1.0.2:hermes_cli/kanban_db_notify.py:416`.

### K04 — Board management and workspace retention

**STILL-WORKS** · `kanban.md:240` · F+ · explicit action or maintenance. Needs: operator.

Active and archived trees remain distinct. Create, move, import/export, attachments and log cleanup are user operations. No conversion requires a synthesized board.

Evidence: `v1.0.2:hermes_cli/kanban_db_boards.py:69` · `v1.0.2:hermes_cli/kanban_transfer.py:103` · `v1.0.2:plugins/kanban/dashboard/plugin_api.py:1444`.

### K05 — Due scheduled wake

**STILL-WORKS** · `kanban.md:241` · 1.0.0+ · gateway / first applicable home or store open. Needs: actual tick.

Tick rechecks parent gates and wakes scheduled_until at or before now; NULL is manual. Depends on deadline conversion, not the reverse.

Evidence: `v1.0.2:hermes_cli/kanban_db_schedule.py:129` · `v1.0.2:hermes_cli/kanban_db_schedule.py:132`.

### K06 — Naive parked deadline

**LOST** · `kanban.md:88–90,243; P1156` · 1.0.0+ · gateway / first applicable home or store open. Needs: original local zone.

Only the successful ADD calls backfill; existing column and NULL are indistinguishable from manual park. After tool ADD Z never examines reason again. kanban-rebuild-drifted-ids regenerates event IDs, not deadlines. Wake is runtime, not a later migration. A loss of automatic arming, not permission to reinterpret every manual NULL. Keep the specific latest reason for review.

**Notice:** “Review scheduled parks and set deadlines explicitly in the intended timezone; some tasks will not wake automatically.”

Evidence: `v1.0.2:hermes_cli/kanban_db_connect.py:1156` · `v1.0.2:hermes_cli/kanban_db_schedule.py:107` · `v1.0.2:hermes_cli/kanban_db_schedule.py:129` · `v1.0.2:hermes_cli/kanban_db_connect.py:1165`.

### K07 — Subscriber identity

**STILL-WORKS-IF** · `kanban.md:161–169,243; P1156` · F+ · CLI, TUI or first feature use. Needs: actual duplicate subscribe.

Keep blank IDs and original composite key until authoritative subscribe. Z fills missing user, alternate and notifier only, chat type is last-write. Rebuild preserves shared columns. TUI reclaim collisions intentionally prefer destination, not identity merge.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:hermes_cli/kanban_db_notify.py:67` · `v1.0.2:hermes_cli/kanban_db_notify.py:130`.

### K15 — Unresolved Kanban board selection

**OWED** · [kanban §1](kanban.md#1-datum-and-scope). A deciding binding is unknown: nothing written for Kanban in that home. One report: “Kanban board selection could not be determined; boards were left for Hermes.” Completed with data left behind; no §4 notice or synthetic default.

### K08 — TUI stray owner

**STILL-WORKS-IF** · `kanban.md:178–183,243; P1103,1156` · 0.23.1+ · CLI, TUI or first feature use. Needs: actual resumed session.

`tui-reclaim` is no-write. At 1.0.2 the actual session’s poll still rekeys eligible marked lineages, with destination winning. From 0.23.6 a subscription relying solely on an excluded unmarked worker-created compression child of an ordinary chat stays at its original key; exact-ID poll or retention can still act. K13 reports positively proved lost reachability; the pass never rekeys offline. See [kanban §3](kanban.md#kanban-tui-subscription-reclaim).

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:tui_gateway/session_notifications.py:475` · `v1.0.2:tui_gateway/session_notifications.py:506` · `v1.0.2:hermes_cli/kanban_db_notify.py:275`.

### K09 — Projects and selection

**STILL-WORKS** · `kanban.md:242` · F+ · CLI, TUI or first feature use. Needs: real checkout or user.

Project scan, junk filtering, cache invalidation, usage and selection tolerate empty registry. sessions-project-root uses cwd evidence rather than cached labels.

Evidence: `v1.0.2:tui_gateway/methods_projects.py:276` · `v1.0.2:hermes_cli/projects_db.py:71` · `v1.0.2:tui_gateway/methods_projects.py:303`.

### S01 — Ambiguous Kanban worker source

**BLOCKS** · [state-backfills §3](state-backfills.md#sessions-kanban-worker-source) · through 0.22.2 in DATA order · live default worker-spawn preparation. Needs: reached default callback, original prefix and dispatcher store.

`worker-retag` is no-write. After 0.22.2 in DATA order the helper has no production caller, through 1.0.2. Untouched `cli` rows can still appear among chats; use S01 for unresolved recognizable candidates, including extinct named boards under the tagged prefix match. See [state-backfills §3](state-backfills.md#sessions-kanban-worker-source).

Evidence: `v0.22.2:hermes_cli/kanban_db_dispatch.py:2923` · `v0.22.1:hermes_cli/kanban_db_dispatch.py:2720` · `v1.0.2:hermes_cli/kanban_db_dispatch.py:2445` · `v1.0.2:persistence/sqlite/conversation/_store/legacy_refusal.py:39` · `v1.0.2:persistence/sqlite/conversation/_store/legacy_refusal.py:54` · `v1.0.2:persistence/sqlite/conversation/_store/compression.py:126`.

### S02 — Serving profile stamp

**STILL-WORKS-IF** · `state-backfills.md:91–100,298; P1094,1155` · 0.20.6+; gateway 0.22.1+ · gateway / first applicable home or store open. Needs: actual exclusive owner.

Keep profile_name NULL or SQLite-blank. Owner boot derives canonical root or direct valid profile and fills only blanks; no schema gate. Foreign stamps remain. routing-restore-captured-owner must defer unknown ownership, not assume default.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:gateway/session_authority.py:1824` · `v1.0.2:gateway/session_authority.py:1885` · `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:884`.

### S03 — Stranded history

**STILL-WORKS-IF** · `state-backfills.md:150–165,298; P1106,1155` · 0.20.6+ · CLI, TUI or first feature use. Needs: actual requested recipient.

Keep donor, destination miss and no false retirement. Exact authorized resume can import eligible segments with inactive rows and count checks. 0.22.3 refuses retired IDs, 1.0.0 checks project, 1.0.1 rejects controls. Owner, UID and display work must run on actual imports, not inferred rows.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:tui_gateway/methods_session.py:631` · `v1.0.2:lineage_adoption.py:18` · `v1.0.2:persistence/sqlite/housekeeping/_portability.py:310`.

### S04 — Now-rejected stranded IDs

**LOST** · `state-backfills.md:158–165,298` · before 0.22.3 or 1.0.1 · CLI, TUI or first feature use. Needs: manual review.

New importer refuses retired IDs or control characters even on request. Older acceptance is not permission to bypass validation. No later pass requires prohibited IDs in a new home.

**Notice:** “History was preserved at its source; review rejected conversations there. Automatic import is unavailable.”

Evidence: `v0.22.3:hermes_state_portability.py:681` · `v1.0.1:persistence/sqlite/housekeeping/_portability.py:310` · `v1.0.2:persistence/sqlite/housekeeping/_portability.py:310`.

### S05 — Git project root

**STILL-WORKS-IF** · `state-backfills.md:185–193,298; kanban:242–243; P1107,1155` · F+ · CLI, TUI or first feature use. Needs: original checkout.

`project-roots` is no-write. At 1.0.2 an owning writable Projects refresh with usable live Git may fill NULL/empty roots on exact-cwd rows (including archived siblings, with a nonarchived seed); an archived-only cwd or a foreign read-only browse cannot do so. No peer inference, no notice. See [state-backfills §3](state-backfills.md#sessions-project-root).

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:tui_gateway/methods_projects.py:303` · `v1.0.2:persistence/sqlite/conversation/_store/portability.py:122` · `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:612`.

### S22 — Nonpositive display slots

**LOST** · From 0.21.4 the writable display scan starts at zero and omits active/compacted rows with nonpositive IDs. Earlier full reads could fill the slots; 1.0.2 does not. These IDs are damaged input (S10); neither pass nor warning renumbers or fills them.

### S23 — Excluded reset children

**LOST** · The final reopen still marks eligible children but excludes older same-key children with explicit branch/delegate provenance, tool source or an earlier start. Capture the old reset boundary before any selected reopen clears it. No standalone writer.

### G28 — Multiplex-stranded ledger

**LOST** · A proved multiplex-served named profile can retain pending, attempting or failed replies in its own ledger. From 0.21.5 the gateway reads its process-home ledger. A real separate launch can still read the profile’s ledger; never move rows or spend attempts offline.

### G29 — Retired multiplex opt-out

**NOTICE (a), save-result** · The update summary prints the retired opt-out lines once, after it unlinked the root marker. Nothing is left to do for the data. Report only a committed removal; no preimage-only or rollback notice. See gateway §3 (multiplex-consume-notice) and PASSES §4.

### K13 — Narrowed TUI reclaim

**LOST** · The final live session poll still reclaims reachable marked descendants. A stored subscription reached only by the older preferred walk stays under its exact original ID. Only the ordinary explicit-slug poll’s available, local SQLite family supplies a witness; no owner election or cursor change.

### K14 — Hardlinked board entries

**INPUT-ERROR** · Distinct named board entries on one device/inode are held as a group before preflight. Stock mutates that shared file in place, but staged replacement would split it. This is scoped damage, not a §4 notice.

### S06 — Former compression edge

**LOST** · `state-backfills.md:110–115,159; gateway:472; kanban:178` · through 0.23.5 · CLI, TUI or first feature use. Needs: verified adoption.

0.23.6 excludes unadopted worker-created child under nonworker chat. Old unresolved receipt, stray notification or stranded segment may no longer follow that path. Current import, reclaim and local adoption must honor the new boundary; do not forge _chat_adopted.

**Notice:** “Review the separate worker history and subscription; the newer client will not automatically join this continuation.”

Evidence: `v0.23.5:persistence/sqlite/conversation/_store/compression.py:28` · `v0.23.6:persistence/sqlite/conversation/_store/compression.py:28` · `v1.0.2:persistence/sqlite/conversation/_store/compression.py:28`.

### S07 — Invalid UID cursor

**BLOCKS** · `state-backfills.md:46–55,223–224; P1111–1112` · 0.21.6+ · gateway / first applicable home or store open. Needs: valid range checkpoint.

Text MAX problem ends at 0.22.3 via rowid, but malformed int cursor still raises before state-rung-30 and state-version-advance. Done row of any value suppresses scan. messages-display-slots can miss UID-based folds if progress is falsely invented. See the S07 hold in §4.

Evidence: `v0.22.3:hermes_state_schema.py:1139` · `v1.0.2:persistence/sqlite/_schema.py:1316` · `v1.0.2:persistence/sqlite/_schema.py:1364` · `v1.0.2:persistence/sqlite/conversation/_store/messages.py:1226`.

### S08 — Retryable refusal queue

**STILL-WORKS-IF** · `state-backfills.md:83–86,293; P1113` · 0.23.1+ · gateway / first applicable home or store open. Needs: valid queue or repaired input.

Leave done absent and last actually committed pending, cursor and scanned state on failure. Writable open retries after commit; invalid JSON or noninteger plan ID can fail indefinitely until corrected. Display uses actual active rows, not hoped-for rewind. Unsafe IDs are S09. This is a failed attempt, not permission to stop at a time budget. S01 and S09 take precedence over normal retry.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:persistence/sqlite/conversation/_store/legacy_refusal.py:202` · `v1.0.2:persistence/sqlite/conversation/_store/legacy_refusal.py:233` · `v1.0.2:persistence/sqlite/_schema.py:1162`.

### S09 — Nonunique message IDs

**BLOCKS** · `state-backfills.md:86,223–224,312` · 0.21.2+ · CLI, TUI or first feature use. Needs: unambiguous row identity.

Display UPDATE by id can hit another session. Refusal integer conversion can also bind wrong rows. Read-only legacy projection does not prove a safe writer. Do not let either repair cross session boundaries. See the S09 hold in §4.

Evidence: `v1.0.2:persistence/sqlite/conversation/_store/messages.py:1258` · `v1.0.2:persistence/sqlite/conversation/_store/legacy_refusal.py:160` · `v1.0.2:persistence/sqlite/conversation/_store/legacy_display.py:12`.

### S10 — Unpageable display holes

**LOST** · `state-backfills.md:223–224` · 0.21.2+ · CLI, TUI or first feature use. Needs: data repair.

Reconciliation starts at zero and walks increasing IDs. Nonpositive rows can never be reached despite missing predicate. Legacy read projection can still display history; no other conversion requires a synthetic slot.

**Notice:** “Some legacy messages could not receive display ordering; review the original transcript.”

Evidence: `v1.0.2:persistence/sqlite/conversation/_store/messages.py:1213` · `v1.0.2:persistence/sqlite/conversation/_store/legacy_display.py:12`.

### S11 — Unwritable lineage JSON

**BLOCKS** · `state-backfills.md:128–129; state-schema:132,145,156; P1094,1103` · 0.20.1+; numbered 0.23.1+ · gateway / first applicable home or store open. Needs: valid object and proof.

Malformed or nonobject model_config cannot reliably acquire reset, delegate or adopted markers. Run the exact guarded reads and targeted writes; skipped rows keep their metadata, the normal numbered stamp may advance. A failed tagged reopen remains a failure. Report only store and row ID. The next ordinary stamp-capable open closes those numbered repairs even if the damaged input remains. Report S11 for reopen only inside a proved real reopen, never for a speculative scan of ended parents. See the S11 hold in §4.

Evidence: `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:506` · `v1.0.2:persistence/sqlite/_schema.py:1264` · `v1.0.2:persistence/sqlite/_schema.py:1312` · `v1.0.2:persistence/sqlite/conversation/_store/compression.py:28` · `v1.0.2:persistence/sqlite/_schema.py:1220`.

### S12 — New UID mint

**STILL-WORKS** · `state-backfills.md:291` · 0.21.6+ · CLI, TUI or first feature use. Needs: new insert.

Writer and NULL insert trigger supply missing UID for new rows. Historical work uses separate range markers, not future writes.

Evidence: `v1.0.2:persistence/sqlite/conversation/_store/rules.py:41` · `v1.0.2:persistence/sqlite/_schema_ddl.py:625`.

### S13 — Display fallback

**STILL-WORKS** · `state-backfills.md:292` · Z; same-path witness 1.0.0 · CLI, TUI or first feature use. Needs: actual read.

Legacy paging and dedup can project without slots. No conversion consumes a rendered result. The separate deterministic writable repair is eligible under [EAGER](EAGER.md); no fallback read is replayed.

Evidence: `v1.0.2:persistence/sqlite/conversation/_store/legacy_display.py:12` · `v1.0.2:persistence/sqlite/conversation/_store/messages.py:1669` · `v1.0.0:persistence/sqlite/conversation/_store/legacy_display.py:11`.

### S14 — In-flight compression and turn recovery

**STILL-WORKS** · `state-backfills.md:294` · Z; same-path witness 0.23.3 · gateway / first applicable home or store open. Needs: real owner.

Orphaned turns, locks and undrained accepts are reconciled on actual reopen. Keep intrinsic reset side effects; no general sweep needed for schema.

Evidence: `v1.0.2:persistence/sqlite/conversation/_store/compression.py:254` · `v1.0.2:persistence/sqlite/conversation/_store/compression.py:673` · `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:470` · `v0.23.3:persistence/sqlite/conversation/_store/compression.py:233`.

### S15 — Resumable subagents

**STILL-WORKS** · `state-backfills.md:295` · 0.23.2+ · gateway / first applicable home or store open. Needs: owner recovery.

Running or claimed units are recovery input; empty ledger valid. No declarations require synthetic child completion.

Evidence: `v1.0.2:persistence/sqlite/authority/subagents.py:59` · `v1.0.2:persistence/sqlite/authority/subagents.py:175`.

### S16 — Parent metadata inheritance

**STILL-WORKS** · `state-backfills.md:296` · Z; same-path witness 0.23.3 · CLI, TUI or first feature use. Needs: real upsert.

Writes inherit available cwd, Git, profile and routing at actual edge creation. NULL historical fields accepted, project refresh uses real cwd only.

Evidence: `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:385` · `v0.23.3:persistence/sqlite/conversation/_store/sessions.py:343`.

### S17 — Prompt hash, tools and cache clock

**STILL-WORKS** · `state-backfills.md:297` · F+; tool index 0.21.5, cache clock 0.23.2 · CLI, TUI or first feature use. Needs: new write or usage read.

Inline prompts remain possible at floor, interning gate below 25 is not reopened. Nullable tool names indexed as stored, clock fallback uses active assistant with cache counters. No materialized fallback needed.

Evidence: `v1.0.2:persistence/sqlite/_schema.py:1261` · `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:680` · `v1.0.2:persistence/sqlite/conversation/_store/usage.py:179`.

### S18 — Delegation replay and expiry

**STILL-WORKS** · `state-backfills.md:299; R46,363` · Z; same-path witness 0.23.6 · gateway / first applicable home or store open. Needs: dead owner proof.

Recovery uses recorded child evidence, preserves unknown partial outcomes, replays eligible undelivered results or applies age cutoff. No later step consumes real notification.

Evidence: `v1.0.2:agent/subagents/background.py:219` · `v1.0.2:persistence/sqlite/authority/coordination.py:541` · `v0.23.6:agent/subagents/background.py:219`.

### S19 — API startup or terminal settlement not established

**STILL-WORKS-IF** · `state-backfills.md:143–144; R341–343` · 0.22.1+ · gateway / first applicable home or store open. Needs: actual settlement.

Keep admission payload, digest, media and status if the current primary API enable/authority gate is unproved; prior publication is not that gate. An enabled startup can compact a terminal row, and a real terminal-settlement hook uses its selected ID. S21 is separate damage, not a notice. Response settlement compares authority status, not an invented compact body.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:gateway/session_api_media.py:70` · `v1.0.2:session_rules/api_payloads.py:46` · `v1.0.2:gateway/platforms/api_server_response_store.py:157`.

### S20 — Reset children before a real reopen

**STILL-WORKS-IF** · [state-backfills §3](state-backfills.md#sessions-reset-child-marker) · 0.20.1–1.0.2. The standalone slot writes nothing because eager stamping changes upsert, receipt validation, routing and project inheritance. Ordinary reopen still reads the parent's original reset boundary, stamps eligible children and then clears it. A tagged gateway startup reopen can do this inside `route-load`; a local receipt repoint is not a reopen. No notice. See `v2026.8.13:hermes_state.py:4102–4119,5156–5181`, `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:506–529`.

### S21 — Unsafe partial API media correspondence

On reached API startup run one tagged sweep, preserve only parts that the tagged iterator does not replace, and report the store path alone. The reference iterator is fresh in each reached sweep: retained parts consume none, so one reference and several identical inline parts convert one additional part per run. No hold or §4 notice. `v1.0.2:session_rules/api_payloads.py:29–61`.

### Q01 — Damaged main store and historical snapshot

**BLOCKS** · `state-schema.md:300,304; R30,36,48,55,357` · through 0.23.5 broader restore · gateway / first applicable home or store open. Needs: verified recovery image.

Writable holder can attempt guarded repair, not guaranteed. At 0.23.6 update restore narrows from historical fallback to same-run proof; no update tail runs here. state-declared-schema, state-version-advance and all row repairs need an intact store. See the Q01 hold in §4.

Evidence: `v0.23.5:hermes_cli/update_cmd_maint.py:420` · `v0.23.6:hermes_cli/update_cmd_maint.py:620` · `v1.0.2:hermes_cli/update_cmd_maint.py:620` · `v1.0.2:persistence/sqlite/_holder.py:450`.

The tagged Q01 pre-open gate covers nonempty all-NUL from 0.20.1, empty from 0.21.0, and other non-SQLite prefixes from 0.21.2 through 1.0.2; successful set-aside is reported by actual backup name, not a notice. Malformed SQLite catalogue remains separate. See state-schema §3.

### Q02 — Locks, pools and checkpoint

**STILL-WORKS** · `state-schema.md:301` · F+ · gateway / first applicable home or store open. Needs: live connection.

Holder accepts rollback and WAL, manages contention and checkpoint on use. Engine checkpoint is independent; no later migration needs live readers.

Evidence: `v1.0.2:persistence/sqlite/_holder.py:559` · `v1.0.2:persistence/sqlite/_holder.py:610`.

### Q03 — Reference schema cache

**STILL-WORKS** · `state-schema.md:302` · Z; same-path witness 0.23.3 · gateway / first applicable home or store open. Needs: runtime probe.

Missing, stale or corrupt cache is derived again from canonical DDL. It cannot certify or prevent real declaration work.

Evidence: `v1.0.2:persistence/sqlite/_schema.py:220` · `v1.0.2:persistence/sqlite/_schema.py:796` · `v0.23.3:persistence/sqlite/_schema.py:110`.

### Q04 — Journal policy

**STILL-WORKS-IF** · `state-schema.md:36–42,316; P1116` · F+ · gateway / first applicable home or store open. Needs: actual SQLite build and filesystem.

Preserve an unverified on-disk mode on the tagged optional-WAL path, not because config is absent/invalid or mount information is unavailable. At 0.23.0 those inputs still lead to the normal WAL default when the header verifies and no detected veto applies; 0.21.3 cross-VM and 0.23.2 network policy can retain rollback. State DDL works in either mode, but a tool-induced WAL switch may not reverse.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:sqlite_support.py:345` · `v1.0.2:hermes_cli/sqlite_runtime.py:23`.

### F01 — Opt-in externalization

**STILL-WORKS** · `state-fts.md:212` · F+ · explicit action or maintenance. Needs: explicit optimizer and disk.

Inline and v1 trigram still recognized; explicit optimizer demotes, installs external layout and seeds cursors. No conversion requires opt-in demotion.

Evidence: `v1.0.2:persistence/sqlite/admin/_maintenance.py:331` · `v1.0.2:persistence/sqlite/admin/_maintenance.py:547` · `v1.0.2:persistence/sqlite/_schema.py:1328`.

### F02 — Trash, optimize and VACUUM

**STILL-WORKS-IF** · `state-fts.md:213,138` · F+ · explicit action or maintenance. Needs: explicit maintenance.

Keep trash and do not manufacture settlement. Optimizer drains historic and retired C shadows. fts-stamp-layout correctly withholds stamp while trash remains; ordinary search is independent.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:persistence/sqlite/admin/_maintenance.py:42` · `v1.0.2:persistence/sqlite/admin/_maintenance.py:247` · `v1.0.2:persistence/sqlite/_schema.py:1754`.

### F03 — Merge and query fallback

**STILL-WORKS** · `state-fts.md:214` · Z; same-path witness 0.23.3 · CLI, TUI or first feature use. Needs: real query.

Incremental merge and LIKE/gap fallback operate on actual layout/frontier. No conversion needs a query to compact segments.

Evidence: `v1.0.2:persistence/sqlite/_schema.py:1832` · `v1.0.2:persistence/sqlite/conversation/_store/search.py:901` · `v0.23.3:persistence/sqlite/_schema.py:1778`.

### F04 — Damaged index or orphan shadows

**BLOCKS** · `state-fts.md:215,223; R31,37,51,56,63` · F+ · gateway / first applicable home or store open. Needs: safe rebuild and healthy source.

Z knows inline and modern detach, stale rebuild and doctor paths. Real structural damage or orphan names can block fts-reconcile-search-schema, state-rung-30 and safe stamping. Missing optional native tokenizer alone is not corruption. See the F04 hold in §4.

Evidence: `v1.0.2:persistence/sqlite/_schema.py:573` · `v1.0.2:persistence/sqlite/_schema.py:1692` · `v1.0.2:persistence/sqlite/_schema_ddl.py:1147` · `v1.0.2:persistence/sqlite/_state/repair.py:1160`.

### F05 — Native bigram rebuild

**LOST** · `state-fts.md:105–107,162,216; P1157` · F–0.23.0 · gateway / first applicable home or store open. Needs: compatible release binary.

0.23.1 retires C entirely. fts-retire-cjk accepts unbuilt shadows and keys without loading native code; W/T independent. Historical unavailable branch cannot finish at Z; not an outstanding Z rebuild.

**Notice:** “Historical native CJK indexing was unavailable and is now retired; use word, trigram or fallback search.”

Evidence: `v0.23.0:hermes_state_fts.py:102` · `v0.23.1:hermes_state_fts.py:165` · `v1.0.2:persistence/sqlite/_schema.py:1779`.

### F06 — Unfinishable search cursor or trash collision

**BLOCKS** · `state-fts.md:45–46,157,223; P1456` · F+ · gateway / first applicable home or store open. Needs: repairable frontier or free destination.

Explicit optimizer can recognize interrupted work, but malformed progress or collision cannot be assumed recoverable. Validate only a cursor the reached consumer reads; full tagged alignment can supersede an obsolete claim without parsing it; fts-retire-cjk cannot rename over unrelated trash safely. See the F06 hold in §4.

Evidence: `v1.0.2:persistence/sqlite/admin/_maintenance.py:180` · `v1.0.2:persistence/sqlite/_schema.py:1779` · `v1.0.2:persistence/sqlite/_schema.py:392`.

### O01 — Response body eviction

**STILL-WORKS** · `other-stores.md:239` · F+ · gateway / first applicable home or store open. Needs: real retention pressure.

From 0.22.1, the whole response constructor data unit runs on every recognized existing store, including dormant request-profile stores; D2 still gates creation and chmod to a modeled START. `put`/`get` mutations remain live.

Evidence: `v1.0.2:gateway/platforms/api_server_response_store.py:127` · `v1.0.2:gateway/platforms/api_server_response_store.py:201` · `v1.0.2:gateway/platforms/api_server_response_store.py:128` · `v1.0.2:gateway/platforms/api_server_response_store.py:215`.

Existing Projects and Discord declarations do not imply an absent-store seed: live cwd/Projects/inventory or transport readiness remains with Hermes. API idempotency first creation requires the proved pre-bind constructor with known true target `aiohttp`; live group RPC is separate. A reached metrics consent probe can declare the store without processing a receipt; live claim/emission/latch remain separate. See other-stores §3.

### O02 — Unsettled response identity

**STILL-WORKS-IF** · `other-stores.md:92,240; P1105` · Z; same-path witness 0.22.1 · gateway / first applicable home or store open. Needs: actual terminal proof.

Retain queued identity, admission and tombstone evidence. Reopen can settle once terminal; no proof means remain unsettled. DDL and deterministic replay settlement require no fake result.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:gateway/platforms/api_server_response_store.py:92` · `v1.0.2:gateway/platforms/api_server_response_store.py:157` · `v1.0.2:persistence/sqlite/authority/_admission_owner.py:341` · `v0.22.1:gateway/platforms/api_server_response_store.py:28`.

### O03 — Run idempotency

**STILL-WORKS** · `other-stores.md:241` · 0.21.0+ · gateway / first applicable home or store open. Needs: actual owner, ACK and clock.

After ADD defaults legacy owners remain readable. Replay, expiry and pruning need no synthesized API result for runs-idempotency-schema.

Evidence: `v1.0.2:gateway/platforms/api_server_run_idempotency.py:139` · `v1.0.2:gateway/platforms/api_server_run_idempotency.py:200`.

### O04 — Verification ledger

**STILL-WORKS-IF** · `other-stores.md:112–116,242; P1104` · F+ · CLI, TUI or first feature use. Needs: enabled and permitted host.

Do not seed an absent store or synthesize evidence. The [EAGER](EAGER.md) audit separates recognizable partial-store declarations from the current no-write slot. Off since 0.21.2 or denied hosted artifacts since 0.23.2 can skip even open. Real permitted use initializes schema and reads prior events; no migration needs fresh evidence.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:agent/verification_evidence.py:57` · `v1.0.2:agent/verification_evidence.py:127` · `v1.0.2:agent/verification_evidence.py:149`.

### O05 — Discord recovery

**STILL-WORKS** · `other-stores.md:243` · Z; same-path witness 0.20.0 · gateway / first applicable home or store open. Needs: adapter and clock.

Old scan cursors and messages are inputs to real recovery, not an instruction to fetch. Schema does not need new replies.

Evidence: `v1.0.2:plugins/platforms/discord/recovery.py:55` · `v1.0.2:plugins/platforms/discord/adapter.py:2944` · `v2026.8.3:plugins/platforms/discord/recovery.py:27`.

### O06 — Shared metrics lifecycle

**STILL-WORKS** · `other-stores.md:244–245` · F+ · gateway / first applicable home or store open. Needs: consent, lease and delivery.

Packaging, expiry, retry and sender use normalized rows. metrics-exported-body-compaction uses only existing terminal proof. No install ID or transmission needed to upgrade.

Evidence: `v1.0.2:hermes_cli/observability/shared_metrics.py:489` · `v1.0.2:hermes_cli/observability/shared_metrics.py:763` · `v1.0.2:hermes_cli/observability/shared_metrics.py:498`.

### O07 — Matrix path

**STILL-WORKS** · `other-stores.md:246` · F+ · gateway / first applicable home or store open. Needs: adapter selection.

Resolver selects populated old directory even alongside new. No merge; core schema work does not need crypto access.

Evidence: `v1.0.2:plugins/platforms/matrix/adapter.py:639` · `v1.0.2:hermes_constants.py:711`.

### O08 — Matrix SQLite crypto and repickle

**STILL-WORKS-IF** · `other-stores.md:247; P1158` · F+ · gateway / first applicable home or store open. Needs: mautrix and device key.

Keep original DB, account and device. Crypto open tries current then legacy account keys, writes sessions before account. Unknown key may retry; NULL, unreadable or already-readable sessions can be skipped. No core migration uses these records.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v1.0.2:plugins/platforms/matrix/adapter.py:831` · `v1.0.2:plugins/platforms/matrix/adapter.py:1032`.

### O09 — Pre-SQLite Matrix pickle

**LOST** · `other-stores.md:247; P1158` · Z; same-path witness 0.20.0 · gateway / first applicable home or store open. Needs: original client recovery.

crypto_store.pickle is unlinked, not imported into SQLite. A valid new database is not proof of recovered old keys. No core pass consumes the pickle.

**Notice:** “Back up the original Matrix crypto store before opening E2EE; legacy pickle contents are not imported.”

Evidence: `v1.0.2:plugins/platforms/matrix/adapter.py:1032` · `v2026.8.3:plugins/platforms/matrix/adapter.py:1779` · `v1.0.2:plugins/platforms/matrix/adapter.py:1040`.

### O10 — Holographic shards and vectors

**LOST** · `other-stores.md:133–140,248; P1159` · F–0.21.6 · CLI, TUI or first feature use. Needs: external provider and actual shard.

Known local DDL already belongs to holographic-schema. Bundled opener disappears 0.21.7. Unknown paths or plugin shard formats cannot be repaired by core; vector generation not implied. No later core consumer.

**Notice:** “Enable the matching Holographic provider and verify its original shards; external compatibility is unknown.”

Evidence: `v0.21.6:plugins/memory/holographic/store.py:126` · `v1.0.2:plugin-catalog/holographic.yaml:1`.

### O11 — RetainDB replay

**LOST** · `other-stores.md:143–149,249; P1160` · F–0.23.5 · CLI, TUI or first feature use. Needs: provider and online owner.

Old opener selects oldest 200 by ID for enqueue. Removed 0.23.6. Queue schema needs no replay; Z installer is not a consumer or acknowledgement.

**Notice:** “RetainDB has pending messages. Restore the provider and verify online replay; no messages were acknowledged.”

Evidence: `v0.23.5:plugins/memory/retaindb/__init__.py:197` · `v1.0.2:hermes_cli/memory_provider_migration.py:46`.

### O12 — Honcho pin and clone

**LOST** · `other-stores.md:250; P1161` · F–0.21.5 · explicit action or maintenance. Needs: selected host and wizard save.

Interactive alias pinPeerName yielded to pinUserPeer and clone inherited default. No unconditional file write. 0.21.6 removes wizard; no later core reader. Do not rewrite an unselected block.

**Notice:** “Review legacy Honcho pins in the installed provider before saving setup or cloning.”

Evidence: `v2026.9.24:plugins/memory/honcho/cli.py:293` · `v2026.9.24:plugins/memory/honcho/cli.py:819` · `v1.0.2:plugin-catalog/honcho.yaml:1`.

### O13 — Honcho prior history

**LOST** · `other-stores.md:251; P1162` · F–0.21.0 · CLI, TUI or first feature use. Needs: authorized remote tenant.

migrate_local_history disappears at 0.21.1. prior_history.txt is not migrated by memory installer or consumed by any later core pass.

**Notice:** “Review prior Honcho history with the authorized tenant; no history was uploaded.”

Evidence: `v2026.8.31:plugins/memory/honcho/session.py:1051` · `v1.0.2:plugin-catalog/honcho.yaml:1`.

### O14 — Honcho memory files

**LOST** · `other-stores.md:251; P1162` · F–0.21.5 · CLI, TUI or first feature use. Needs: matching declared peer.

0.20.1 restricts transfer to known owner; MEMORY and USER go to user, SOUL to AI. Bundled upload disappears at 0.21.6. Files survive; config-rung-41 can edit SOUL independently, not evidence of upload.

**Notice:** “Review memory-file transfer with the authorized Honcho owner; no files were uploaded.”

Evidence: `v2026.8.13:plugins/memory/honcho/session.py:1124` · `v2026.9.24:plugins/memory/honcho/session_migration.py:13` · `v1.0.2:plugin-catalog/honcho.yaml:1`.

### O15 — Hindsight config fallback

**LOST** · `other-stores.md:252; P1163` · F–0.21.4 · CLI, TUI or first feature use. Needs: external mode, user-global source.

Earlier profile then global then environment fallback narrows to nonempty mapping and disappears in core at 0.21.5. No implicit copy and no downstream home dependency.

**Notice:** “Verify the Hindsight configuration source and mode with the installed provider.”

Evidence: `v2026.9.21:plugins/memory/hindsight/__init__.py:258` · `v1.0.2:plugin-catalog/hindsight.yaml:1`.

### O16 — Opaque plugin and SDK databases

**LOST** · `other-stores.md:253; P1164` · Z boundary · CLI, TUI or first feature use. Needs: owning implementation.

Core offers path access, not caller DDL or a reader guarantee. Oldest shape UNKNOWN. No core step uses their contents; no automatic conversion can be credited.

**Notice:** “Check preserved private stores with the owning plugin; core did not upgrade their schema.”

Evidence: `v1.0.2:plugins/plugin_storage.py:27`.

### O18 — Duplicate run id prevents unique index

**INPUT-ERROR** · [other-stores §3](other-stores.md#runs-idempotency-schema). Keep both rows and publish the reached constructor's committed ADD prefix. Report the exact store and index; no winner selection or later chmod. No §4 notice.

### O17 — Browser snapshots

**STILL-WORKS** · `other-stores.md:254; credentials:483` · Z; same-path witness 0.20.6 · explicit action or maintenance. Needs: real browser operator.

Connect refreshes or removes copied images on request. No Hermes row migration or cookie merge, external browser compatibility UNKNOWN. No pass needs refresh.

Evidence: `v1.0.2:hermes_cli/browser_connect.py:413` · `v1.0.2:hermes_cli/browser_connect.py:460` · `v1.0.2:browser/session_real_profile.py:101` · `v1.0.2:hermes_cli/browser_connect.py:773` · `v1.0.2:hermes_cli/browser_connect.py:830` · `v2026.8.27:hermes_cli/browser_connect.py:673`.

### J18 — Interrupted delivery queue owner

**STILL-WORKS-IF** · `cron.md:404–405,410; R54` · 0.21.1+ · ticker / scheduler use. Needs: real drain and incident policy.

Keep delivering rows, job JSON, execution identity and tombstones. Drain, not queue DDL, fences an abandoned holder as unknown without resend. Starting 0.22.1 it attempts write-back for newly fenced rows; 1.0.0 adds incident handling. No schema pass needs an actual drain. This is not a claimed legacy file (J09) or a suppression (J15).

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v2026.9.7:cron/delivery_queue.py:250` · `v0.22.2:cron/delivery_queue.py:282` · `v0.22.1:cron/delivery_queue.py:321` · `v0.23.6:cron/delivery_queue.py:282` · `v1.0.0:cron/delivery_queue.py:324` · `v1.0.2:cron/delivery_queue.py:284` · `v1.0.2:cron/delivery_queue.py:337` · `v1.0.2:cron/delivery_queue.py:324`.

### H30 — Interrupted welcome reservation

**STILL-WORKS-IF** · `home-layout.md:325,338; credentials:134–135; P1150` · 0.22.0+ · Desktop / original client. Needs: original OS user reservation.

Retain actual guest flag and reservation. Desktop bootstrap can still settle an interrupted real claim only with true welcome_claim on a current or shared guest plus trial_reserved(); neither an old missing flag nor a machine without reservation is proof of interruption. No later grant pass needs a machine write. No tool write to the OS record. This is separate from the removed grandfathering decision.

**Gate in current entries:** Covered for this branch. The preservation condition above is required; external availability is not certified.

Evidence: `v0.22.4:hermes_cli/welcome_trial.py:115` · `v0.22.5:hermes_cli/welcome_trial.py:111` · `v1.0.2:hermes_cli/free_tier_bootstrap.py:234` · `v1.0.2:hermes_cli/welcome_trial.py:142` · `v0.22.0:hermes_cli/welcome_trial.py:115` · `v1.0.2:hermes_cli/welcome_trial.py:152`.

## 3. PULL-IN — J15

### cron-mail-settle-suppression

- **Owner / position:** `cron.md` §3. Extract the underspecified final clause of `cron-mail-disposition` (177–181); do not run it twice. In `PASSES.md` `mail-drain` (499–505, 1091, 1125, 1458) put this **inside** the ordered per-file loop immediately after each successful suppression save, before the next record, not in a second sweep. Ordinary `jobs-load` follows the drain. The previous description names only the execution write. This is a specification change, not a second API call or implementation here.
- **Datum / scope:** each-home. Primary input `cron/bot_chat_pending/*.json`, same queue owner's `cron/deliveries.db` (including tombstones), `cron/executions.db`, `cron/jobs.json`. The destination of a notification supplies warning policy, **not** the ledger namespace. Check levels independently before writes; stage the affected set together.
- **Trigger:** start of ticker, offline pre-dispatch housekeeping. Introduced 1.0.0 for this transition, carried through 1.0.2. Do not confuse the older settlement helper or real queue drain with this new caller.
- **Needed:** on the preimage, `cron-mail-disposition` would change exactly `queued` to `suppressed` (valid record, reachable known target with state, truthy failure flag, proved disabled TUI warnings), job mapping has truthy `id` and `execution_id`, and the post-transition lookup below has a terminal result. With that event, run the guarded projection below; a field write is needed only for a matching queued ledger row or a different guarded job pair, plus any intrinsic load repair. Compute on a read-only projection of the ordered prefix. No queued source event means false, including old suppressed/ambiguous/transferred or claimed files. No persistent work queue of our own.
- **Completion:** durable disposition consumes the event. Applicable execution and job fields reflect the terminal result. No extra marker; suppression alone proves neither receipt nor update. If settlement is impossible record J16, not success. A pre-existing suppressed file is never a request to sweep.

| First | Last | Delta | First witness |
|---|---|---|---|
|1.0.0|1.0.2|After actual durable handoff or suppression, attempt terminal write-back. Only suppression is available offline.|`v1.0.0:cron/bot_chat_legacy.py:138-162`, `v1.0.0:cron/delivery_outcome.py:22-73,264-284`, `v1.0.0:cron/delivery_queue.py:206-224`, `v1.0.0:cron/executions.py:466-479,654-692`, `v1.0.0:cron/jobs.py:1644-1654`|

**Algorithm**

1. Apply the existing ordered disposition algorithm and preserve unrelated fields, BOM input handling and private atomic replacement. Never initiate a transfer. For the just-suppressed record use `job = record.get('job') or {}`. Reject malformed job in the parent routine. If either ID is falsey return. Convert both to strings as in `settle_queued_delivery`. Use the queue schema opener, not a direct uninitialized SQL file. Do not infer success from the new local status.
2. Select `deliveries` by exact `execution_id` first; only on no row use `delivery_tombstones.terminal_status` for the same ID (no error there). Missing or status outside `delivered,suppressed,failed,unknown` returns without a result. For `delivered` only, re-evaluate `parked_execution` against the **current** queued set including later siblings. Another parked row for that execution prevents settlement. A read failure is not absence. `v1.0.2:cron/delivery_queue.py:206-224`, `v1.0.2:cron/bot_chat_legacy.py:37-59`.
3. Ledger outcome is respectively `delivered,suppressed,failed,failed`. Job error is NULL for the first two, else `str(row.get('error') or f"delivery {row['status']}")`. On the staged execution store `UPDATE executions SET delivery_outcome=? WHERE id=? AND delivery_outcome='queued' AND status IN ('completed','failed','unknown')`. Never change attempt status. **Zero rows does not cancel step 4**. `v1.0.2:cron/executions.py:466-479`.
4. Sanitize job error using the target routine: falsey unchanged, otherwise forced text and URL-credential redaction, first 2,000 characters, literal `[REDACTED - redaction failed]` on actual redactor exception. Missing external policy is not proof of such an exception. Select the job's latest execution using `job_id=? ORDER BY julianday(claimed_at) DESC, claimed_at DESC, id DESC LIMIT 1`, including missed rows. Stop unless its ID equals the string execution ID. `v1.0.2:cron/jobs_error_text.py:9-29`, `v1.0.2:cron/executions.py:654-692`.
5. At this point `_with_job` invokes `load_jobs`: apply the existing `jobs-container` and `jobs-repeat-completed` load semantics here, not a due scan. First strict matching `job.get('id') == job_id` only. Require `completions = job.get('canonical_completions') or []` nonempty and `completions[-1] == execution_id`. Do not coerce stored values. Missing job or mismatch stops. Unreadable list is J14. Only `last_status == 'delivery_queued'` changes, to `delivery_failed` on truthy sanitized error, else `ok`. Other statuses, including missing/NULL, carry through via `.get`. If the resulting `(status,error)` equals the old `.get` pair, no write. Otherwise assign **both** `last_status` and `last_delivery_error`, even NULL, and save via cron writer W (`cron.md:36`, jobs envelope, real `updated_at`, UTF-8, indent 2, no extra LF). Do not invoke a run-outcome save. `v1.0.2:cron/jobs.py:1386-1410,1644-1654`, `v1.0.2:cron/delivery_outcome.py:29-73,264-284`.
6. Hermes isolates bookkeeping exceptions after the disposition. Preserve already proved stages and report unresolved portions without raw errors; never repeat a send. A staging integrity failure is not a Hermes warning: fail the whole pair if safe commit cannot be proved. No logging, live locks, network, config access or plugin execution in the port. Supply resolved policy as data.

- **Order:** prepare execution outcome columns and delivery queue/tombstone schema first; target warning config and state existence first. Then above, ordinary jobs load/scan, Desktop and retained-stamp work. Keep nested load effects even if a later job guard fails. Do not hoist all suppressions above the parked check.
- **Stopped means stale:** no live mutex or owner query. Stale does not prove a terminal send. This path does not call `recover_abandoned`.
- **Never guess:** unknown target or warning decision leaves queued, J08. Missing terminal evidence never authorizes a write. If external policy prevents only the job projection, keep proved ledger work and report J16. Do not rewrite an independently newer participant.
- **Non-determinism / markers:** compare parsed job envelope with only genuine writer time normalized, assert original times on no-op. No release lower bound from suppression or a terminal ledger value alone.
- **Absorbs:** `0.22.2__0.22.1.files.md:L87,L127,L153` (parent/older context), `0.22.3__0.22.4.md:L194`, `0.22.5__0.22.6.stores.md:L102–107` (shared write-back logic, not the live sweep), `0.23.6__1.0.0.stores.md:L195` (in-flight boundary). The new local caller is established by the tagged source, not attributed to an earlier spec.
- **Verified:** compare `git diff v0.23.6 v1.0.0 -- cron/bot_chat_legacy.py cron/delivery_outcome.py`; no changes in `git diff v1.0.0 v1.0.2 -- cron/bot_chat_legacy.py cron/delivery_outcome.py cron/executions.py cron/jobs.py cron/jobs_error_text.py cron/delivery_queue.py`.
- **Fixtures:** queue DDL `cron.md:148–152`; valid failure at suppressed known target, execution E of J completed/queued, last completion E, latest attempt E, job delivery_queued with stale error. Suppressed tombstone → ledger suppressed, job ok/NULL. Unknown tombstone → ledger failed, job delivery_failed/`delivery unknown`. Delivered with second still-parked E → unchanged until the last parked record clears. Newer attempt or mismatched completion → only ledger changes. Already terminal ledger with matching job still permits job update. Nonqueued source or second invocation → no writes. Test repeated job IDs, missing receipt, unreadable job file, already equal fields and oversized error separately.

**Membership cells** (blank = absent, value = variant start; `mail-drain` retains its existing earlier operation).

|Routine|0.20.1|0.20.2|0.20.3|0.20.4|0.20.5|0.20.6|0.21.0|0.21.1|0.21.2|0.21.3|0.21.4|0.21.5|0.21.6|0.21.7|0.22.0|0.22.2|0.22.1|0.22.3|0.22.4|0.22.5|0.22.6|0.22.7|0.23.0|0.23.1|0.23.2|0.23.3|0.23.4|0.23.5|0.23.6|1.0.0|1.0.1|1.0.2|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|cron-mail-settle-suppression||||||||||||||||||||||||||||||1.0.0|1.0.0|1.0.0|

## 4. Handling blocked data

Before a destructive or gate-closing step, compute dependency holds across files and homes. A hold is not a new on-disk Hermes marker. Report it with the ID and scope through `ctx.owe`, not raw identifiers, errors or payloads. Complete independent deterministic work. If the release itself retries malformed input, preserve its real progress. Where a shared write cannot preserve the row or later steps would corrupt it, refuse that pair before commit. No successful cumulative result includes an unresolved fatal hold. Preserve the original and journal according to the existing transaction contract.

| ID | Required handling | Owed text |
|---|---|---|
| C01 | Isolate the whole unreadable mapping. Run only passes shown independent of it. Do not advance its stamp or seed a replacement. | Repair YAML before dependent passes; do not promote a backup implicitly. |
| C12 | Translate literal known entries; freeze only the unresolved owner, including its legacy key, suppressions and candidates. Stop before a whole-map save that would erase it. | Withhold ambiguous pool adoption and report provider mapping unresolved; review legacy provider names and addresses. |
| C55 | Evaluate use before stamp or external effects. Carry proved use only. Where stamping destroys the only evidence, withhold that stamp and dependent scope/receipt writes; if inseparable stop the pair. Never mark Labs by absence. | Verify original split-feature use, install and set scope manually if proof was unavailable. |
| A01 | Retired by owner ruling F5=B (2026-12-16): no hold. The target's own sweep decides eligibility and content (credentials.md `dotenv-seed-profile`); no era is established first. | None: no `credentials-profile-settings` notice. |
| A02 | Keep the raw file. Run safe encoding repairs first. Exclude dependent keys from both writers and removals, including TOML activation. Stop if a joint rewrite cannot preserve them. | Recover the original profile environment before dependent edits. |
| A03 | Do not treat corruption as empty. Exclude all participating stores from join, winner selection and pruning until repaired. Preserve bytes independently of any diagnostic sidecar. | Repair the unreadable credential store before grant or pool work; preserve its original copy. |
| A09 | Freeze only the affected provider across root, profile and singleton files. Do not prune or generate a clean signature. Revisit owner seeds after resolution. | Verify provider ownership before consolidating or removing borrowed credentials. |
| J14 | Stop saves on the malformed container, including nested settlement. For a readable list leave just the offending record unchanged if the writer preserves it. Keep independent ledger facts. | Repair the affected schedule or jobs document; conversion and automatic execution were not certified. |
| J17 | Hold this directory before any ordered drain. Keep claims and statuses. Do not conclude that another row is the last parked copy. Other homes can proceed. | Repair the pending mail records before draining; no delivery order was inferred. |
| G04 | Compare both cold paths on separate staging copies if necessary. Commit only identical results; otherwise freeze the affected scope, mirror, retirements and downstream owner decisions. | Recover original sessions scope before replacing routing data; ambiguous keys were retained. |
| G09 | Use target builtin vocabulary where conclusive, even if later removed. For unresolved registrations retain receipt, title, source and tip as one set. No fallback displacement or adoption. | Load the owning messaging integration and review the retained handoff, route and title together. |
| G11 | Roll back import savepoint and do not write even a zero receipt. Hold fences and affected destination replay until source access and collision decisions are proved. | Repair access to the original room store before handoff; no import receipt was inferred. |
| G15 | Retain real committed prefix and upper bound. Do not advance over a hole, emit v5 success or fabricate a log event. Other complete rooms can progress. | Repair the room event gap; policy replay remains incomplete. |
| K01 | Skip unsafe rebuild and version assertions for that board. Preserve original image and sidecars. Do not let absence of this board prove uniqueness elsewhere. | Stop this upgrade before destructive board work; preserve files for repair. |
| S01 | No offline sweep. Keep source and receipt untouched; exclude scoped unresolved worker candidates from chat repair, retain pending evidence and withhold affected done work. Do not block unrelated chats. See `state-backfills-worker-prefix`. |
| S07 | Keep any real committed chunks. Stop before advancing dependent schema or layout; do not coerce a corrupt cursor to zero or manufacture identity. | Repair UID progress first; no artificial done key or cursor reset. |
| S09 | Block writes by the ambiguous ID across all matching sessions. Do not advance the refusal queue past unrepresented work. Retain active rows and counts together. | Repair ambiguous message identifiers before display or refusal updates; history was not renumbered. |
| S11 | Preserve skipped raw JSON; run tagged guarded proof/application, publish eligible numbered stamp, never reopen a closed rung. | Repair eligible damaged rows before the next ordinary stamp-capable Hermes open; stock can advance despite them. |
| Q01 | Quarantine logically, not by moving live files. Refuse state-dependent changes, including imports and absence-based decisions in sibling stores. Require operator-validated image and epoch. | This state database is damaged. No verified snapshot from this update was established; preserve the database and review its backups before upgrading. |
| F04 | Distinguish ordinary tagged fail-open from structural corruption. Keep authoritative messages and old shadows; no destructive DDL, fake coverage or dependent rung if reconstruction cannot be verified. | Repair the affected search store before migration; no rebuild or coverage stamp was assumed. |
| F06 | Keep original names and last genuine progress, stop the stalled loop, do not overwrite trash. Hold layout settlement and any gated schema step until conflict resolution. | Inspect the search cursor or conflicting retired table before proceeding; original coverage evidence was preserved. |

## 5. Two cumulative walks

A release number alone cannot determine which files, users, queues or products exist. These are ordered **conditional** lists, not an invented home. Keep a row only when its §2 predicate is evidenced. Process every home; no default-profile fallback. Within a phase independent surfaces can race or never launch. The order below is a safe observation order, not a claim that independent services are serialized. For each ID the action given in §2 is the first applicable Z behavior. **Retry** requires the preserved gate and stated external input. **Use** means an ordinary reader, runtime or explicit operation, not a forced startup rewrite. **Manual** means no equivalent completion. **Hold** means apply §4 before allowing the dependent operation; a fatal hold ends the walk at its pair. J15 is consumed inside the tool and is not pending; J16 is its unresolved case. No update tail runs again.

### 5.1. 0.22.0 → 1.0.2

First target **0.22.2**: keep the no-write worker slot and evaluate residuals. The next target 0.22.1 removes the live caller. Check an existing setup latch but do not regenerate one. Finish eligible welcome evidence no later than 0.22.4; 0.22.5 removes grandfathering. Resolve old profile inheritance before header-only 0.22.6 and its first-stamp browser gate. At 0.23.1 do not let an uncertain worker enter chat refusal repair; retire C shadows independently. Preserve pending origins before any replacement, including before 0.23.5. At 0.23.6 check split registrations, Labs proof and the new worker boundary. At 1.0.0 capture naive-time uncertainties before the one-time board ADD, finish pending room schema and execute J15 on new suppressions. At 1.0.1–2 preserve registration evidence before any wipe and honor tighter import checks. Earlier-only windows marked **inherited** below are relevant solely if old evidence survived the source installation; never run those historic steps after their removal.

#### 1. Gateway, boot and associated store opens

Observe container intent and bootstrap eligibility first. Open authoritative state before dependent repairs. Authority initialization fences the old epoch and handles admissions; release precedes title displacement. Adapters and auxiliary stores open only if selected. Back up any old Matrix pickle before enabling E2EE.

| ID | Pending case | Z disposition |
|---|---|---|
| G01 | Legacy container intent | Retry: real argv and supervision. Keep root gateway_state absent until actual legacy invocation. |
| G03 | Multiplex default | Retry: service and host facts. Keep alias/nested flag until resolve_multiplex_mode actually clears blockers. |
| G02 | s6 desired state | Retry: actual slot and topology. Keep missing/null desired_state and old running/degraded/draining value. |
| H21 | Host rendezvous | Use: Legacy record parses with missing epoch empty; next publisher owns fresh state in lock directory. |
| H22 | Installation identity and hash salt | Use: Valid existing ID retained; actual demand can mint, as for log salt. |
| H26 | Host runtime trees | Use: Layout excludes recovery and lost+found. |
| C01 | Unreadable live YAML | Hold: operator repair. See §4. |
| C02 | Config backup rings | Use: A qualifying load/save rotates by reason, skipping empty, equal or same-second collisions. |
| C12 | Custom providers #12 | Hold: unresolved managed mapping only. See §4. |
| C21 | Plugin enablement #21 | Inherited only. Manual: Review and explicitly enable trusted previously active plugins; legacy activation was not established. |
| C34 | Personality reset #34 | Manual: Review the agent prompt for an unrecognized old preset. The visible display selection can be reset independently. |
| C45 | Connections #45 | Manual: Review connections access on affected platform toolsets; no plugin membership was assumed. |
| C49 | Vercel #49 | Manual: Check the legacy Vercel runtime override for fresh sandboxes; remove it if the managed image should win. |
| C52 | Browser #52 and first save | Manual: Set browser paths, arguments, engine and headed mode explicitly; verify the original profile directory and any disabled backend. |
| C53 | Still missing browser config | Retry: real launch. Keep file absent and unmanaged, with original dotenv, until stamp_missing_config runs. |
| C55 | Split-use proof #52/#55 | Hold: effective pre-split use. See §4. |
| C56 | Real failed config rung | Retry: fixed input. Retain unstamped status or stop at the last successful prefix, not 57. |
| A01 | Undated missing profile dotenv | Use: the target's own sweep decides (owner ruling F5=B); no hold, no notice. |
| A02 | Unreadable or managed dotenv | Hold: original backend or valid encoding. See §4. |
| A03 | Corrupt auth envelope | Hold: repair and authority. See §4. |
| A06 | Nous mirror | Retry: shareable identity and actual shared path. Keep distinct source and mirror, no broadcast of guest or invented current login. |
| A07 | OAuth clean cache | Retry: authoritative file signatures. Leave stale or absent; do not emit a staged fingerprint. |
| A08 | Undatable broad fork collapse | Inherited only. Manual: Review potentially independent sign-ins with their owners; no ambiguous grant was discarded. |
| H02 | Default plugin policy | Retry: catalog, OS and consent. Do not mark unresolved entries settled. |
| H03 | Split install and scope retry | Retry: policy, feature evidence and network. Keep settings, proven _left_core_used for threshold rows, placement and disable evidence; no installed mark until scope kept. |
| H05 | Current bundled and optional skills | Retry: stock and hashes. Preserve manifest, edits, archives and hub lock. |
| H06 | Historical discontinued skill cleanup | Inherited only. Manual: Review old bundled-skill ownership against release stock; local skills and archives were preserved. |
| Q01 | Damaged main store and historical snapshot | Hold: verified recovery image. See §4. |
| Q02 | Locks, pools and checkpoint | Use: Holder accepts rollback and WAL, manages contention and checkpoint on use. |
| Q03 | Reference schema cache | Use: Missing, stale or corrupt cache is derived again from canonical DDL. |
| Q04 | Journal policy | Retry: actual SQLite build and filesystem. Defer only the journal transition, not the open; preserve mode and re-evaluate on ordinary open, no notice. |
| S07 | Invalid UID cursor | Hold: valid range checkpoint. See §4. |
| S11 | Unwritable lineage JSON | Tagged skip or operation failure; no extra hold. See §4. |
| F04 | Damaged index or orphan shadows | Hold: safe rebuild and healthy source. See §4. |
| F05 | Native bigram rebuild | Manual on a carried target: run `hermes sessions optimize-storage` with the native tokenizer if staying on 0.23.0 or earlier; no action after clean retirement. |
| F06 | Unfinishable search cursor or trash collision | Hold: repairable frontier or free destination. See §4. |
| S01 | Ambiguous Kanban worker source | No offline retag; preserve unresolved candidates and guard dependent refusal scanning. See §4. |
| S08 | Retryable refusal queue | Retry: valid queue or repaired input. Leave done absent and last actually committed pending, cursor and scanned state on failure. |
| G20 | Runtime epochs, leases and admissions | Use: Actual boot fences old workers, interrupts steering and settles unattended unknowns; interactive unknowns remain for user. |
| S02 | Serving profile stamp | Retry: actual exclusive owner. Keep profile_name NULL or SQLite-blank. |
| G09 | Unresolved handoff lane | Hold: actual platform registration. See §4. |
| G10 | Superseded Bot title alone | Retry: actual owner route. Keep exact canonical title, root and tip when route unproved. |
| G18 | Untracked compression receipt | Retry: verified namespace and principal. Keep policy and blank-scope route at same tip, revision unchanged. |
| G04 | Opaque routing scope and cold path | Hold: original sessions path and lock path. See §4. |
| G05 | Unavailable platform and origin | Retry: actual registry. Retain DB and mirror raw entries including held rows, even on earlier full replacements; do not mark retired on parse failure. |
| G06 | Named main namespace | Retry: actual profile. Keep old agent:main: key and receipt. |
| G07 | Captured owner and ended peer | Retry: real routed owner. Retain candidate route, parent markers and competing rows. |
| S14 | In-flight compression and turn recovery | Use: Orphaned turns, locks and undrained accepts are reconciled on actual reopen. |
| S15 | Resumable subagents | Use: Running or claimed units are recovery input; empty ledger valid. |
| S18 | Delegation replay and expiry | Use: Recovery uses recorded child evidence, preserves unknown partial outcomes, replays eligible undelivered results or applies age cutoff. |
| S19 | API startup or terminal settlement not established | Retry: proved enabled API startup or actual terminal hook. Keep payload, digest, media and status while eligibility is unknown. |
| G11 | Failed room import | Hold: readable legacy store. See §4. |
| G13 | Lost installation identity | Manual: Recover the original installation identity and review standalone rooms before using the gateway; ownership was not reassigned. |
| G12 | Standalone handoff | Retry: original install and host owner. Keep exact install identity, both stores and unreceipted source or fence. |
| G14 | Room policy capacity | Retry: backend budget. Retain existing capacity and no guessed increase. |
| G15 | Room replay gap | Hold: complete event stream. See §4. |
| G23 | Room attachment, replica, lease and revoke lifecycle | Use: Old references and owed revokes remain after schema preparation. |
| G21 | Delivery ledger recovery and prune | Use: The reached ledger opener accepts NULL adapter_profile. Scope schema setup to the launch home; no independent startup inferred from mux membership, and no offline claim, send or terminal outcome. |
| G25 | Routing preferences | Use: Alias, voice and remembered thread readers use original artifacts. |
| G26 | Dead targets, pending flush and restart history | Use: Boot/flush readers retain interrupted work and restart evidence; actual mark/clear changes negative cache. |
| A13 | Pairing directory override | Retry: actual valid profile. Keep both directories and active values. |
| A14 | Pairing lifecycle | Use: Real approval, expiry, attempt and revocation logic reads hashed pending and approved maps. |
| A22 | Slack and Workspace tokens | Use: Adapter combines local and configured Slack token lists. |
| A23 | Google Chat user identity | Retry: identified account. Preserve unowned token at legacy path. |
| A25 | Webhook subscriptions | Use: Core webhook loads persisted subscriptions on real use. |
| A26 | Extracted adapter grants | Manual: Verify preserved subscription and account files in the original integration; reauthorize if required. |
| O01 | Response body eviction | Use: From 0.22.1, the whole response constructor data unit runs on every recognized existing store, including dormant request-profile stores; D2 still gates creation and chmod to a modeled START. `put`/`get` mutations remain live. |
| O02 | Unsettled response identity | Retry: actual terminal proof. Retain queued identity, admission and tombstone evidence. |
| O03 | Run idempotency | Use: After ADD defaults legacy owners remain readable. |
| O05 | Discord recovery | Use: Old scan cursors and messages are inputs to real recovery, not an instruction to fetch. |
| O06 | Shared metrics lifecycle | Use: Packaging, expiry, retry and sender use normalized rows. |
| O07 | Matrix path | Use: Resolver selects populated old directory even alongside new. |
| O09 | Pre-SQLite Matrix pickle | Manual: Back up the original Matrix crypto store before opening E2EE; legacy pickle contents are not imported. |
| O08 | Matrix SQLite crypto and repickle | Retry: mautrix and device key. Keep original DB, account and device. |
| K01 | Board damage | Hold: intact board. See §4. |
| K06 | Naive parked deadline | Manual: Review scheduled parks and set deadlines explicitly in the intended timezone; some tasks will not wake automatically. |
| K05 | Due scheduled wake | Use: Tick rechecks parent gates and wakes scheduled_until at or before now; NULL is manual. |
| K02 | Dispatch, reaping and worker cleanup | Use: Legacy NULL fingerprint stays representable; terminal sweep skips unverifiable identity. |

#### 2. Ticker, schedule scan and live results

Inspect route changes and tagged Desktop jobs before allowing dispatch: Desktop listing is not a pre-tick safety barrier. A live queue drain can settle new transitions, not every old status.

| ID | Pending case | Z disposition |
|---|---|---|
| J14 | Malformed jobs document | Hold: readable jobs and identity. See §4. |
| J17 | Unorderable mail | Hold: valid sequence and record. See §4. |
| J03 | Occurrence and worker recovery | Retry: actual ledger and outcome. Keep pending_slot, scheduled identity and claims. |
| J08 | Queued mail and warning policy | Retry: target profile, owner and receipt. Leave uncertain policy and deliverable output queued with original ID and target, do not claim. |
| J09 | Uncertain claimed delivery | Manual: Check the original delivery receipt before any manual resend; uncertain output was not replayed. |
| J16 | Missed write-back with unavailable evidence | Manual: Compare the run and delivery histories; a completed handoff may still show as queued. Do not resend from status alone. |
| J18 | Interrupted delivery queue owner | Retry: real drain and incident policy. Keep delivering rows, job JSON, execution identity and tombstones. |
| J06 | Drift guard alert | Inherited only. Manual: Historical routing drift alerts no longer run; review the schedule before enabling it. |
| J07 | Creation route and resnapshot | Inherited only. Manual: An unpinned routine has a creation snapshot no longer used for routing. Review its model and provider before resuming. |
| J10 | Missing or shifted next slot | Retry: actual clock, zone, cron evaluator. Keep eligible recurring job, raw next/last, pause and occurrence evidence. |
| J11 | Historical reanchor window | Manual: Review next fire time and timezone before starting the ticker; old slots were not replayed. |
| J01 | Scheduling and retry | Use: Tick takes real admissions, claims and heartbeat decisions, can rearm recurring error and fast-forward. |
| J02 | Catch-up and diagnostics | Use: Missing catch_up, grace or zone uses schedule and global fallbacks; once differs from recurring. |
| J13 | Retained error text | Retry: actual redactor and outcome save. Keep stamps until scrub. |
| J04 | Retention, incidents, outputs and notes | Use: Terminal execution and delivery pruning, tombstones, incident lifecycle, output retention and notepad CRUD use repaired schemas. |

#### 3. CLI/TUI and feature-specific requests

No blanket scan of every identity, endpoint or plugin. The actual owner, request or local store operation in §2 must occur. TUI reclaim precedes claiming notifications.

| ID | Pending case | Z disposition |
|---|---|---|
| A05 | Renewal fences and cooldown | Use: Use reads status and spent-generation evidence, tolerates absent sidecar and fences refresh. |
| A09 | Plugin grant consolidation | Hold: provider declaration and ownership. See §4. |
| A10 | External pool seeds and suppression | Retry: CLI, command, keychain, plugin, frozen scope. Keep source refs, suppression state, unknown-backed rows and fingerprints, not borrowed plaintext. |
| A11 | Custom pool owner and endpoint | Retry: real selected entry. Keep old list and blanks; only applicable auth add migrates the old key, not generic boot. |
| A12 | Slash-only custom address | Manual: Correct the custom endpoint address and recheck withheld credentials. |
| A17 | MCP relative lifetime | Retry: original token mtime and clock. Keep relative-only file mtime on untouched/no-op paths, including staging and rollback; never refresh TTL just by copying. |
| A18 | MCP discovery, registration and transport | Retry: SDK and actual issuer. Keep old client, token, metadata, CIMD refusal and evidence; capture before wipe, never fabricate a binding. |
| A19 | Unrecoverable old MCP evidence | Manual: Review the affected MCP registration and sign in again if required; prior binding could not be verified. |
| A20 | Vault key adoption and permissions | Retry: original OS user and keychain. Preserve file key, ciphertext and reference. |
| A21 | Proxy state and modes | Use: Writable directory lookup attempts 0700, read-only lookup does not; provisioning reads mappings and owns CA and token changes. |
| A27 | Web sign-in records | Use: Digest and expiry gate native sign-in; an expired login is rejected, not a migration failure. |
| A28 | WhatsApp client session | Manual: Open WhatsApp with its original session owner and relink if necessary; no client credentials were transferred. |
| A29 | Copilot JWT cache | Manual: Reconnect Copilot through its provider; the previous exchange cache was not imported. |
| H01 | Catalog sidecar and successor | Retry: authoritative catalog. Keep installer record and sidecar, no fabricated catalog dict, even empty. |
| H04 | Memory provider reinstall | Retry: selected provider and network. Keep memory.provider and choice metadata, not a generic installed marker. |
| H10 | GGUF relocation | Retry: serving policy and filesystem. Keep old files and identity, never overwrite a shared namesake. |
| H11 | llama.cpp presets | Use: Fresh launch generates for staged models; incumbent can reuse non-stale sections. |
| H16 | Checkpoint archive collision | Retry: writable destination. Keep store absent and original children pending. |
| H17 | Achievements decode failure | Retry: readable original. Retain each failed source and keep its corresponding destination absent. |
| H18 | Skill usage | Use: get_record enriches old map in memory. |
| H20 | User memory and artifacts | Use: Builtin section text remains readable. |
| H29 | Meet active pointer | Manual: Start a new meeting through the installed integration; no old process was resumed. |
| G08 | Slack peer claim | Retry: eligible scoped lookup or live pending handoff. Keep old DM key and matching session, do not manufacture a scoped competitor. |
| G16 | Legacy room authority | Retry: matching creation request. Keep legacy gateway and roster, no synthetic event. |
| G17 | Native legacy session | Retry: authenticated owner and endpoint. Preserve unrouted eligible history without invented receipt. |
| G19 | Transcript rescue and exports | Use: Canonical replay reads state.db and repairs alternation in memory. |
| G22 | Inbox read and continuation | Use: Finished run remains visible; actual continuation can change policy. |
| G24 | Router claims | Use: First use creates claims by room and discussion. |
| K03 | Notification delivery and cursors | Use: Poll after reclaim uses integer cursors, routing metadata and retention. |
| K07 | Subscriber identity | Retry: actual duplicate subscribe. Keep blank IDs and original composite key until authoritative subscribe. |
| K08 | TUI stray owner | Retry: actual resumed session. Keep stray subscription and all candidate histories; no fabricated active owner. |
| K09 | Projects and selection | Use: Project scan, junk filtering, cache invalidation, usage and selection tolerate empty registry. |
| S03 | Stranded history | Retry: actual requested recipient. Keep donor, destination miss and no false retirement. |
| S04 | Now-rejected stranded IDs | Manual: History was preserved at its source; review rejected conversations there. Automatic import is unavailable. |
| S05 | Git project root | Retry: original checkout. Keep cwd, blank root and eligible nonarchived seed. |
| S06 | Former compression edge | Manual: Review the separate worker history and subscription; the newer client will not automatically join this continuation. |
| S09 | Nonunique message IDs | Hold: unambiguous row identity. See §4. |
| S10 | Unpageable display holes | Manual: Some legacy messages could not receive display ordering; review the original transcript. |
| S12 | New UID mint | Use: Writer and NULL insert trigger supply missing UID for new rows. |
| S13 | Display fallback | Use: Legacy paging and dedup project without slots. |
| S16 | Parent metadata inheritance | Use: Writes inherit available cwd, Git, profile and routing at actual edge creation. |
| S17 | Prompt hash, tools and cache clock | Use: Inline prompts remain possible at floor, interning gate below 25 is not reopened. |
| F03 | Merge and query fallback | Use: Incremental merge and LIKE/gap fallback operate on actual layout/frontier. |
| O04 | Verification ledger | Retry: enabled and permitted host. Keep gated store or absence. |
| O10 | Holographic shards and vectors | Inherited only. Manual: Enable the matching Holographic provider and verify its original shards; external compatibility is unknown. |
| O11 | RetainDB replay | Manual: RetainDB has pending messages. Restore the provider and verify online replay; no messages were acknowledged. |
| O13 | Honcho prior history | Inherited only. Manual: Review prior Honcho history with the authorized tenant; no history was uploaded. |
| O14 | Honcho memory files | Inherited only. Manual: Review memory-file transfer with the authorized Honcho owner; no files were uploaded. |
| O15 | Hindsight config fallback | Inherited only. Manual: Verify the Hindsight configuration source and mode with the installed provider. |
| O16 | Opaque plugin and SDK databases | Manual: Check preserved private stores with the owning plugin; core did not upgrade their schema. |

#### 4. Desktop, client startup and subsequent listings

Use original userData, renderer profile and OS account. Secure a copy before one-shot journal or encryption attempts. Client-only work cannot be diagnosed from a missing home flag.

| ID | Pending case | Z disposition |
|---|---|---|
| D02 | Desktop secret policy | Retry: unlocked original keychain. Leave policy, profile override, headers and encrypted blobs unchanged. |
| D03 | Locked one-shot secret rewrite | Manual: Unlock the original keychain before first Desktop start. If already skipped, review encryption settings and sign in again. |
| D12 | Managed SSH recovery journal | Use: Owner-only validated journal records on startup drive actual recovery, not invented SSH operations. |
| D04 | Active profile | Retry: original client roster. Keep root active_profile and external choice. |
| D01 | Desktop registry and native token import | Retry: original userData and decryptor. Leave v1, envelopes, current registry, tokens and importedFrom untouched. |
| A24 | Local gateway token projection | Use: Read bound set by ID then normalized unbound URL; no write on lookup. |
| D11 | Desktop plugin lift and materialization | Retry: original enumeration, client files. Keep unresolved directories, no invented destination or provenance. |
| D07 | Collapsed workspace set | Retry: renderer. Keep old array without manufacturing a modern key. |
| D08 | Keep-awake | Use: Store initialization accepts old boolean; actual changes use current representation. |
| D09 | Desktop metrics split | Retry: renderer. Keep today/pending and existing day keys. |
| D10 | Synced preferences | Retry: first contact per generation. Keep missing keys absent; seed cannot replace an existing value. |
| D05 | In-flight journal | Retry: original renderer storage. Leave aggregate and migration key untouched. |
| D06 | Rejected journal aggregate | Manual: Back up original client storage before launch; invalid or excess in-flight drafts may not be recovered. |
| H12 | Welcome machine grandfather | Manual: Historical device trial state was not updated; verify eligibility with the original account. |
| H13 | Ambiguous local guest claim | Manual: The previous guest claim could not be established; check the original Desktop account. |
| H30 | Interrupted welcome reservation | Retry: original OS user reservation. Retain actual guest flag and reservation. |
| H14 | Malformed setup profile | Inherited only. Manual: Inspect the old setup profile manually; no setup role was inferred. |
| H15 | Returning user latch | Inherited only. Manual: Legacy setup-intro state could not be assigned; review current onboarding separately. |
| J12 | Remote legacy Bot routine pause | Retry: authoritative Desktop listing. Keep original tag, delegated prompt prefix and enabled bit. |

#### 5. Still dormant after all four surfaces unless explicitly requested

None of these is implied by first boot. The compatible operations require explicit invocation; a lost action requires review instead.

| ID | Pending case | Z disposition |
|---|---|---|
| C03 | Quick snapshots and failure restore | Use: Explicit restore and failed boot migration use actual images; no generic newest-image rollback. |
| C04 | xAI retirement | Use: Doctor reports listed retired IDs; only an authorized fix rewrites matching selections. |
| C05 | Template provisioning | Retry: release example and setup. Setup seeds only an absent config; defaults serve absent files. |
| A04 | Clone/restore grant hygiene | Use: Clone/restore checks singleton, flat pool and blocks when creating a copy. |
| A15 | Ghost env and deliberate cleanup | Use: Doctor fix compares max-turns keys; equal or absent ignored. |
| A16 | Endpoint inline key | Use: Plaintext remains readable. |
| H07 | Remote manifest opt-ins | Inherited only. Manual: Review remote skill preferences in a compatible client; remote opt-ins were not imported. |
| H08 | Relay exporter conversion | Retry: compatible Relay validator. Keep active legacy assignments and absent selector and do not write partial TOML. |
| H09 | Blank Relay selector | Manual: Verify the Relay selector points at the generated file; a blank selector may leave exports inactive. |
| H19 | Profile rename, checkpoint rebinding and tombstones | Use: Explicit old/new identity changes drive rebind and deletion guards. |
| H23 | Update receipts and fleet recovery | Use: Reader checks root then historical profile paths and legacy kind. |
| H24 | Backend transition | Use: Manifest and sensitive images belong to gateway migrate --backends; ordinary boot is not an apply. |
| H25 | Archive and backup GC | Use: Checkpoint and skill archives, receipt rotation use actual retention triggers. |
| H27 | Optional prefill file | Use: Optional script owns its JSON and reference. |
| H28 | Telephony state | Use: Object loader defaults missing version in RAM. |
| J05 | Monitors, preflight, suggestions and edits | Use: Legacy skill projections, suggestions and nullable fields remain readable. |
| K04 | Board management and workspace retention | Use: Active and archived trees remain distinct. |
| F01 | Opt-in externalization | Use: Inline and v1 trigram still recognized; explicit optimizer demotes, installs external layout and seeds cursors. |
| F02 | Trash, optimize and VACUUM | Retry: explicit maintenance. Keep trash and do not manufacture settlement. |
| O12 | Honcho pin and clone | Inherited only. Manual: Review legacy Honcho pins in the installed provider before saving setup or cloning. |
| O17 | Browser snapshots | Use: Connect refreshes or removes copied images on request. |

### 5.2. 0.20.0 → 1.0.2

First target **0.20.1**: begin the old configuration ladder, preserve real plugin inventory, personality evidence and old skill manifests. Complete the old worker prefix even on zero hits; an existing receipt can survive widening. Do not copy later data backwards. At 0.21.1 distinguish genuinely old fork healing from undated grants; 0.21.2 drops broad healing and drift guard, 0.21.4 drops resnapshot. At 0.21.5 process eligible setup-name adoption; at 0.21.6–7 process its returning-user successor, the final local skill-sync conversion already having run by 0.21.5. External memory and skill transfers do not occur. At 0.22.0 the old guide branch ends and the guest window opens. Then apply the same barriers as §5.1. Even if the source had no Desktop state, controller or agent, later migrations cannot invent one. Unlike §5.1 this walk crosses the early windows itself.

#### 1. Gateway, boot and associated store opens

Observe container intent and bootstrap eligibility first. Open authoritative state before dependent repairs. Authority initialization fences the old epoch and handles admissions; release precedes title displacement. Adapters and auxiliary stores open only if selected. Back up any old Matrix pickle before enabling E2EE.

| ID | Pending case | Z disposition |
|---|---|---|
| G01 | Legacy container intent | Retry: real argv and supervision. Keep root gateway_state absent until actual legacy invocation. |
| G03 | Multiplex default | Retry: service and host facts. Keep alias/nested flag until resolve_multiplex_mode actually clears blockers. |
| G02 | s6 desired state | Retry: actual slot and topology. Keep missing/null desired_state and old running/degraded/draining value. |
| H21 | Host rendezvous | Use: Legacy record parses with missing epoch empty; next publisher owns fresh state in lock directory. |
| H22 | Installation identity and hash salt | Use: Valid existing ID retained; actual demand can mint, as for log salt. |
| H26 | Host runtime trees | Use: Layout excludes recovery and lost+found. |
| C01 | Unreadable live YAML | Hold: operator repair. See §4. |
| C02 | Config backup rings | Use: A qualifying load/save rotates by reason, skipping empty, equal or same-second collisions. |
| C12 | Custom providers #12 | Hold: unresolved managed mapping only. See §4. |
| C21 | Plugin enablement #21 | Manual: Review and explicitly enable trusted previously active plugins; legacy activation was not established. |
| C34 | Personality reset #34 | Manual: Review the agent prompt for an unrecognized old preset. The visible display selection can be reset independently. |
| C45 | Connections #45 | Manual: Review connections access on affected platform toolsets; no plugin membership was assumed. |
| C49 | Vercel #49 | Manual: Check the legacy Vercel runtime override for fresh sandboxes; remove it if the managed image should win. |
| C52 | Browser #52 and first save | Manual: Set browser paths, arguments, engine and headed mode explicitly; verify the original profile directory and any disabled backend. |
| C53 | Still missing browser config | Retry: real launch. Keep file absent and unmanaged, with original dotenv, until stamp_missing_config runs. |
| C55 | Split-use proof #52/#55 | Hold: effective pre-split use. See §4. |
| C56 | Real failed config rung | Retry: fixed input. Retain unstamped status or stop at the last successful prefix, not 57. |
| A01 | Undated missing profile dotenv | Use: the target's own sweep decides (owner ruling F5=B); no hold, no notice. |
| A02 | Unreadable or managed dotenv | Hold: original backend or valid encoding. See §4. |
| A03 | Corrupt auth envelope | Hold: repair and authority. See §4. |
| A06 | Nous mirror | Retry: shareable identity and actual shared path. Keep distinct source and mirror, no broadcast of guest or invented current login. |
| A07 | OAuth clean cache | Retry: authoritative file signatures. Leave stale or absent; do not emit a staged fingerprint. |
| A08 | Undatable broad fork collapse | Manual: Review potentially independent sign-ins with their owners; no ambiguous grant was discarded. |
| H02 | Default plugin policy | Retry: catalog, OS and consent. Do not mark unresolved entries settled. |
| H03 | Split install and scope retry | Retry: policy, feature evidence and network. Keep settings, proven _left_core_used for threshold rows, placement and disable evidence; no installed mark until scope kept. |
| H05 | Current bundled and optional skills | Retry: stock and hashes. Preserve manifest, edits, archives and hub lock. |
| H06 | Historical discontinued skill cleanup | Manual: Review old bundled-skill ownership against release stock; local skills and archives were preserved. |
| Q01 | Damaged main store and historical snapshot | Hold: verified recovery image. See §4. |
| Q02 | Locks, pools and checkpoint | Use: Holder accepts rollback and WAL, manages contention and checkpoint on use. |
| Q03 | Reference schema cache | Use: Missing, stale or corrupt cache is derived again from canonical DDL. |
| Q04 | Journal policy | Retry: actual SQLite build and filesystem. Defer only the journal transition, not the open; preserve mode and re-evaluate on ordinary open, no notice. |
| S07 | Invalid UID cursor | Hold: valid range checkpoint. See §4. |
| S11 | Unwritable lineage JSON | Tagged skip or operation failure; no extra hold. See §4. |
| F04 | Damaged index or orphan shadows | Hold: safe rebuild and healthy source. See §4. |
| F05 | Native bigram rebuild | Manual on a carried target: run `hermes sessions optimize-storage` with the native tokenizer if staying on 0.23.0 or earlier; no action after clean retirement. |
| F06 | Unfinishable search cursor or trash collision | Hold: repairable frontier or free destination. See §4. |
| S01 | Ambiguous Kanban worker source | No offline retag; preserve unresolved candidates and guard dependent refusal scanning. See §4. |
| S08 | Retryable refusal queue | Retry: valid queue or repaired input. Leave done absent and last actually committed pending, cursor and scanned state on failure. |
| G20 | Runtime epochs, leases and admissions | Use: Actual boot fences old workers, interrupts steering and settles unattended unknowns; interactive unknowns remain for user. |
| S02 | Serving profile stamp | Retry: actual exclusive owner. Keep profile_name NULL or SQLite-blank. |
| G09 | Unresolved handoff lane | Hold: actual platform registration. See §4. |
| G10 | Superseded Bot title alone | Retry: actual owner route. Keep exact canonical title, root and tip when route unproved. |
| G18 | Untracked compression receipt | Retry: verified namespace and principal. Keep policy and blank-scope route at same tip, revision unchanged. |
| G04 | Opaque routing scope and cold path | Hold: original sessions path and lock path. See §4. |
| G05 | Unavailable platform and origin | Retry: actual registry. Retain DB and mirror raw entries including held rows, even on earlier full replacements; do not mark retired on parse failure. |
| G06 | Named main namespace | Retry: actual profile. Keep old agent:main: key and receipt. |
| G07 | Captured owner and ended peer | Retry: real routed owner. Retain candidate route, parent markers and competing rows. |
| S14 | In-flight compression and turn recovery | Use: Orphaned turns, locks and undrained accepts are reconciled on actual reopen. |
| S15 | Resumable subagents | Use: Running or claimed units are recovery input; empty ledger valid. |
| S18 | Delegation replay and expiry | Use: Recovery uses recorded child evidence, preserves unknown partial outcomes, replays eligible undelivered results or applies age cutoff. |
| S19 | API startup or terminal settlement not established | Retry: proved enabled API startup or actual terminal hook. Keep payload, digest, media and status while eligibility is unknown. |
| G11 | Failed room import | Hold: readable legacy store. See §4. |
| G13 | Lost installation identity | Manual: Recover the original installation identity and review standalone rooms before using the gateway; ownership was not reassigned. |
| G12 | Standalone handoff | Retry: original install and host owner. Keep exact install identity, both stores and unreceipted source or fence. |
| G14 | Room policy capacity | Retry: backend budget. Retain existing capacity and no guessed increase. |
| G15 | Room replay gap | Hold: complete event stream. See §4. |
| G23 | Room attachment, replica, lease and revoke lifecycle | Use: Old references and owed revokes remain after schema preparation. |
| G21 | Delivery ledger recovery and prune | Use: The reached ledger opener accepts NULL adapter_profile. Scope schema setup to the launch home; no independent startup inferred from mux membership, and no offline claim, send or terminal outcome. |
| G25 | Routing preferences | Use: Alias, voice and remembered thread readers use original artifacts. |
| G26 | Dead targets, pending flush and restart history | Use: Boot/flush readers retain interrupted work and restart evidence; actual mark/clear changes negative cache. |
| A13 | Pairing directory override | Retry: actual valid profile. Keep both directories and active values. |
| A14 | Pairing lifecycle | Use: Real approval, expiry, attempt and revocation logic reads hashed pending and approved maps. |
| A22 | Slack and Workspace tokens | Use: Adapter combines local and configured Slack token lists. |
| A23 | Google Chat user identity | Retry: identified account. Preserve unowned token at legacy path. |
| A25 | Webhook subscriptions | Use: Core webhook loads persisted subscriptions on real use. |
| A26 | Extracted adapter grants | Manual: Verify preserved subscription and account files in the original integration; reauthorize if required. |
| O01 | Response body eviction | Use: From 0.22.1, the whole response constructor data unit runs on every recognized existing store, including dormant request-profile stores; D2 still gates creation and chmod to a modeled START. `put`/`get` mutations remain live. |
| O02 | Unsettled response identity | Retry: actual terminal proof. Retain queued identity, admission and tombstone evidence. |
| O03 | Run idempotency | Use: After ADD defaults legacy owners remain readable. |
| O05 | Discord recovery | Use: Old scan cursors and messages are inputs to real recovery, not an instruction to fetch. |
| O06 | Shared metrics lifecycle | Use: Packaging, expiry, retry and sender use normalized rows. |
| O07 | Matrix path | Use: Resolver selects populated old directory even alongside new. |
| O09 | Pre-SQLite Matrix pickle | Manual: Back up the original Matrix crypto store before opening E2EE; legacy pickle contents are not imported. |
| O08 | Matrix SQLite crypto and repickle | Retry: mautrix and device key. Keep original DB, account and device. |
| K01 | Board damage | Hold: intact board. See §4. |
| K06 | Naive parked deadline | Manual: Review scheduled parks and set deadlines explicitly in the intended timezone; some tasks will not wake automatically. |
| K05 | Due scheduled wake | Use: Tick rechecks parent gates and wakes scheduled_until at or before now; NULL is manual. |
| K02 | Dispatch, reaping and worker cleanup | Use: Legacy NULL fingerprint stays representable; terminal sweep skips unverifiable identity. |

#### 2. Ticker, schedule scan and live results

Inspect route changes and tagged Desktop jobs before allowing dispatch: Desktop listing is not a pre-tick safety barrier. A live queue drain can settle new transitions, not every old status.

| ID | Pending case | Z disposition |
|---|---|---|
| J14 | Malformed jobs document | Hold: readable jobs and identity. See §4. |
| J17 | Unorderable mail | Hold: valid sequence and record. See §4. |
| J03 | Occurrence and worker recovery | Retry: actual ledger and outcome. Keep pending_slot, scheduled identity and claims. |
| J08 | Queued mail and warning policy | Retry: target profile, owner and receipt. Leave uncertain policy and deliverable output queued with original ID and target, do not claim. |
| J09 | Uncertain claimed delivery | Manual: Check the original delivery receipt before any manual resend; uncertain output was not replayed. |
| J16 | Missed write-back with unavailable evidence | Manual: Compare the run and delivery histories; a completed handoff may still show as queued. Do not resend from status alone. |
| J18 | Interrupted delivery queue owner | Retry: real drain and incident policy. Keep delivering rows, job JSON, execution identity and tombstones. |
| J06 | Drift guard alert | Manual: Historical routing drift alerts no longer run; review the schedule before enabling it. |
| J07 | Creation route and resnapshot | Manual: An unpinned routine has a creation snapshot no longer used for routing. Review its model and provider before resuming. |
| J10 | Missing or shifted next slot | Retry: actual clock, zone, cron evaluator. Keep eligible recurring job, raw next/last, pause and occurrence evidence. |
| J11 | Historical reanchor window | Manual: Review next fire time and timezone before starting the ticker; old slots were not replayed. |
| J01 | Scheduling and retry | Use: Tick takes real admissions, claims and heartbeat decisions, can rearm recurring error and fast-forward. |
| J02 | Catch-up and diagnostics | Use: Missing catch_up, grace or zone uses schedule and global fallbacks; once differs from recurring. |
| J13 | Retained error text | Retry: actual redactor and outcome save. Keep stamps until scrub. |
| J04 | Retention, incidents, outputs and notes | Use: Terminal execution and delivery pruning, tombstones, incident lifecycle, output retention and notepad CRUD use repaired schemas. |

#### 3. CLI/TUI and feature-specific requests

No blanket scan of every identity, endpoint or plugin. The actual owner, request or local store operation in §2 must occur. TUI reclaim precedes claiming notifications.

| ID | Pending case | Z disposition |
|---|---|---|
| A05 | Renewal fences and cooldown | Use: Use reads status and spent-generation evidence, tolerates absent sidecar and fences refresh. |
| A09 | Plugin grant consolidation | Hold: provider declaration and ownership. See §4. |
| A10 | External pool seeds and suppression | Retry: CLI, command, keychain, plugin, frozen scope. Keep source refs, suppression state, unknown-backed rows and fingerprints, not borrowed plaintext. |
| A11 | Custom pool owner and endpoint | Retry: real selected entry. Keep old list and blanks; only applicable auth add migrates the old key, not generic boot. |
| A12 | Slash-only custom address | Manual: Correct the custom endpoint address and recheck withheld credentials. |
| A17 | MCP relative lifetime | Retry: original token mtime and clock. Keep relative-only file mtime on untouched/no-op paths, including staging and rollback; never refresh TTL just by copying. |
| A18 | MCP discovery, registration and transport | Retry: SDK and actual issuer. Keep old client, token, metadata, CIMD refusal and evidence; capture before wipe, never fabricate a binding. |
| A19 | Unrecoverable old MCP evidence | Manual: Review the affected MCP registration and sign in again if required; prior binding could not be verified. |
| A20 | Vault key adoption and permissions | Retry: original OS user and keychain. Preserve file key, ciphertext and reference. |
| A21 | Proxy state and modes | Use: Writable directory lookup attempts 0700, read-only lookup does not; provisioning reads mappings and owns CA and token changes. |
| A27 | Web sign-in records | Use: Digest and expiry gate native sign-in; an expired login is rejected, not a migration failure. |
| A28 | WhatsApp client session | Manual: Open WhatsApp with its original session owner and relink if necessary; no client credentials were transferred. |
| A29 | Copilot JWT cache | Manual: Reconnect Copilot through its provider; the previous exchange cache was not imported. |
| H01 | Catalog sidecar and successor | Retry: authoritative catalog. Keep installer record and sidecar, no fabricated catalog dict, even empty. |
| H04 | Memory provider reinstall | Retry: selected provider and network. Keep memory.provider and choice metadata, not a generic installed marker. |
| H10 | GGUF relocation | Retry: serving policy and filesystem. Keep old files and identity, never overwrite a shared namesake. |
| H11 | llama.cpp presets | Use: Fresh launch generates for staged models; incumbent can reuse non-stale sections. |
| H16 | Checkpoint archive collision | Retry: writable destination. Keep store absent and original children pending. |
| H17 | Achievements decode failure | Retry: readable original. Retain each failed source and keep its corresponding destination absent. |
| H18 | Skill usage | Use: get_record enriches old map in memory. |
| H20 | User memory and artifacts | Use: Builtin section text remains readable. |
| H29 | Meet active pointer | Manual: Start a new meeting through the installed integration; no old process was resumed. |
| G08 | Slack peer claim | Retry: eligible scoped lookup or live pending handoff. Keep old DM key and matching session, do not manufacture a scoped competitor. |
| G16 | Legacy room authority | Retry: matching creation request. Keep legacy gateway and roster, no synthetic event. |
| G17 | Native legacy session | Retry: authenticated owner and endpoint. Preserve unrouted eligible history without invented receipt. |
| G19 | Transcript rescue and exports | Use: Canonical replay reads state.db and repairs alternation in memory. |
| G22 | Inbox read and continuation | Use: Finished run remains visible; actual continuation can change policy. |
| G24 | Router claims | Use: First use creates claims by room and discussion. |
| K03 | Notification delivery and cursors | Use: Poll after reclaim uses integer cursors, routing metadata and retention. |
| K07 | Subscriber identity | Retry: actual duplicate subscribe. Keep blank IDs and original composite key until authoritative subscribe. |
| K08 | TUI stray owner | Retry: actual resumed session. Keep stray subscription and all candidate histories; no fabricated active owner. |
| K09 | Projects and selection | Use: Project scan, junk filtering, cache invalidation, usage and selection tolerate empty registry. |
| S03 | Stranded history | Retry: actual requested recipient. Keep donor, destination miss and no false retirement. |
| S04 | Now-rejected stranded IDs | Manual: History was preserved at its source; review rejected conversations there. Automatic import is unavailable. |
| S05 | Git project root | Retry: original checkout. Keep cwd, blank root and eligible nonarchived seed. |
| S06 | Former compression edge | Manual: Review the separate worker history and subscription; the newer client will not automatically join this continuation. |
| S09 | Nonunique message IDs | Hold: unambiguous row identity. See §4. |
| S10 | Unpageable display holes | Manual: Some legacy messages could not receive display ordering; review the original transcript. |
| S12 | New UID mint | Use: Writer and NULL insert trigger supply missing UID for new rows. |
| S13 | Display fallback | Use: Legacy paging and dedup project without slots. |
| S16 | Parent metadata inheritance | Use: Writes inherit available cwd, Git, profile and routing at actual edge creation. |
| S17 | Prompt hash, tools and cache clock | Use: Inline prompts remain possible at floor, interning gate below 25 is not reopened. |
| F03 | Merge and query fallback | Use: Incremental merge and LIKE/gap fallback operate on actual layout/frontier. |
| O04 | Verification ledger | Retry: enabled and permitted host. Keep gated store or absence. |
| O10 | Holographic shards and vectors | Manual: Enable the matching Holographic provider and verify its original shards; external compatibility is unknown. |
| O11 | RetainDB replay | Manual: RetainDB has pending messages. Restore the provider and verify online replay; no messages were acknowledged. |
| O13 | Honcho prior history | Manual: Review prior Honcho history with the authorized tenant; no history was uploaded. |
| O14 | Honcho memory files | Manual: Review memory-file transfer with the authorized Honcho owner; no files were uploaded. |
| O15 | Hindsight config fallback | Manual: Verify the Hindsight configuration source and mode with the installed provider. |
| O16 | Opaque plugin and SDK databases | Manual: Check preserved private stores with the owning plugin; core did not upgrade their schema. |

#### 4. Desktop, client startup and subsequent listings

Use original userData, renderer profile and OS account. Secure a copy before one-shot journal or encryption attempts. Client-only work cannot be diagnosed from a missing home flag.

| ID | Pending case | Z disposition |
|---|---|---|
| D02 | Desktop secret policy | Retry: unlocked original keychain. Leave policy, profile override, headers and encrypted blobs unchanged. |
| D03 | Locked one-shot secret rewrite | Manual: Unlock the original keychain before first Desktop start. If already skipped, review encryption settings and sign in again. |
| D12 | Managed SSH recovery journal | Use: Owner-only validated journal records on startup drive actual recovery, not invented SSH operations. |
| D04 | Active profile | Retry: original client roster. Keep root active_profile and external choice. |
| D01 | Desktop registry and native token import | Retry: original userData and decryptor. Leave v1, envelopes, current registry, tokens and importedFrom untouched. |
| A24 | Local gateway token projection | Use: Read bound set by ID then normalized unbound URL; no write on lookup. |
| D11 | Desktop plugin lift and materialization | Retry: original enumeration, client files. Keep unresolved directories, no invented destination or provenance. |
| D07 | Collapsed workspace set | Retry: renderer. Keep old array without manufacturing a modern key. |
| D08 | Keep-awake | Use: Store initialization accepts old boolean; actual changes use current representation. |
| D09 | Desktop metrics split | Retry: renderer. Keep today/pending and existing day keys. |
| D10 | Synced preferences | Retry: first contact per generation. Keep missing keys absent; seed cannot replace an existing value. |
| D05 | In-flight journal | Retry: original renderer storage. Leave aggregate and migration key untouched. |
| D06 | Rejected journal aggregate | Manual: Back up original client storage before launch; invalid or excess in-flight drafts may not be recovered. |
| H12 | Welcome machine grandfather | Manual: Historical device trial state was not updated; verify eligibility with the original account. |
| H13 | Ambiguous local guest claim | Manual: The previous guest claim could not be established; check the original Desktop account. |
| H30 | Interrupted welcome reservation | Retry: original OS user reservation. Retain actual guest flag and reservation. |
| H14 | Malformed setup profile | Manual: Inspect the old setup profile manually; no setup role was inferred. |
| H15 | Returning user latch | Manual: Legacy setup-intro state could not be assigned; review current onboarding separately. |
| J12 | Remote legacy Bot routine pause | Retry: authoritative Desktop listing. Keep original tag, delegated prompt prefix and enabled bit. |

#### 5. Still dormant after all four surfaces unless explicitly requested

None of these is implied by first boot. The compatible operations require explicit invocation; a lost action requires review instead.

| ID | Pending case | Z disposition |
|---|---|---|
| C03 | Quick snapshots and failure restore | Use: Explicit restore and failed boot migration use actual images; no generic newest-image rollback. |
| C04 | xAI retirement | Use: Doctor reports listed retired IDs; only an authorized fix rewrites matching selections. |
| C05 | Template provisioning | Retry: release example and setup. Setup seeds only an absent config; defaults serve absent files. |
| A04 | Clone/restore grant hygiene | Use: Clone/restore checks singleton, flat pool and blocks when creating a copy. |
| A15 | Ghost env and deliberate cleanup | Use: Doctor fix compares max-turns keys; equal or absent ignored. |
| A16 | Endpoint inline key | Use: Plaintext remains readable. |
| H07 | Remote manifest opt-ins | Manual: Review remote skill preferences in a compatible client; remote opt-ins were not imported. |
| H08 | Relay exporter conversion | Retry: compatible Relay validator. Keep active legacy assignments and absent selector and do not write partial TOML. |
| H09 | Blank Relay selector | Manual: Verify the Relay selector points at the generated file; a blank selector may leave exports inactive. |
| H19 | Profile rename, checkpoint rebinding and tombstones | Use: Explicit old/new identity changes drive rebind and deletion guards. |
| H23 | Update receipts and fleet recovery | Use: Reader checks root then historical profile paths and legacy kind. |
| H24 | Backend transition | Use: Manifest and sensitive images belong to gateway migrate --backends; ordinary boot is not an apply. |
| H25 | Archive and backup GC | Use: Checkpoint and skill archives, receipt rotation use actual retention triggers. |
| H27 | Optional prefill file | Use: Optional script owns its JSON and reference. |
| H28 | Telephony state | Use: Object loader defaults missing version in RAM. |
| J05 | Monitors, preflight, suggestions and edits | Use: Legacy skill projections, suggestions and nullable fields remain readable. |
| K04 | Board management and workspace retention | Use: Active and archived trees remain distinct. |
| F01 | Opt-in externalization | Use: Inline and v1 trigram still recognized; explicit optimizer demotes, installs external layout and seeds cursors. |
| F02 | Trash, optimize and VACUUM | Retry: explicit maintenance. Keep trash and do not manufacture settlement. |
| O12 | Honcho pin and clone | Manual: Review legacy Honcho pins in the installed provider before saving setup or cloning. |
| O17 | Browser snapshots | Use: Connect refreshes or removes copied images on request. |

## 6. Proposed offline confirmation, not executed

Use the already prepared **run** isolation described in `golden/builder/README.md` and `ROUND2.md`, no environment preparation or networking. These are extensions to the research driver, **not** imports for the shipping tree. For each row construct three copies using synthetic data: floor or earliest recognized shape, 0.22.0 where applicable, and the last pre-change carrier. Keep an untreated control. Apply the full applicable catalogue sequence to each experimental copy, not a bulk version edit. Snapshot after the tool, run the indicated tagged Z entry on a separate copy, repeat, compare logical SQLite rows, JSON, original file presence and receipts including negative controls. Check the exact consequence in §2 and the named downstream consumer, not just absence of exceptions. For each IF row also invert its gate; if a marker already suppresses the call, absence of writes is the expected negative control. Do not mask mtime for A17, queue order for J15 or event order for K06.

Use the modules and lines in §2 for the entry names below. Exercise only isolated local branches. No external credentials, provider code installation, keychain, real claims, live connections, dispatch, command execution or model calls. Force the harness to fail on attempted external I/O. Use disposable paths and synthetic identifiers, fixed zones and clocks where appropriate. Native client rows need a separate isolated tagged JS test harness with scratch storage, not Python pretending to run Electron. When only a selector or parser is exercisable, a pass proves **only that gate**, not eventual service success. SDK-dependent tests require an already isolated dependency; otherwise record not run. The golden driver's fixed point alone is not evidence that these triggers were reached.

| ID | Z entry / local seam | Seed and check |
|---|---|---|
| C02 | `backup_config / _prune_backups` | Six good copies including one oversized, then change source; check the large survivor. |
| C03 | `create_quick_snapshot / restore_quick_snapshot / step_migrate_config` | Two distinct snapshots; choose one explicitly on disposable data and check selected bytes. |
| C04 | `apply_migration / _check_xai_retirement` | One table match and one custom ID; compare report and explicit apply. |
| C05 | `seed_config_file / stamp_missing_config` | Missing config with no browser env vs explicit mapping; invoke template helper, compare retained mapping. |
| C53 | `step_migrate_config / stamp_missing_config` | No config and a launch-only supported engine; call step_migrate_config and check exactly one stamped creation. |
| C56 | `migrate_config / _disable_suspicious_mcp_servers / _retry_owed_migration` | Repair the failing leaf in a prefix-stamped copy; rerun migrate_config and verify suffix and stamp. |
| A04 | `merge_snapshot_auth_preserving_live_single_use_grants / strip_cloned_single_use_oauth_grants` | Clone synthetic singleton plus pool; compare original with stripped copy. |
| A05 | `entry_rotation_is_spent` | Compare synthetic unspent and spent generation eligibility; stop before renewal. |
| A06 | `_nous_effective_provider_state` | Use synthetic shareable profile and empty mirror versus anonymous profile; check publication eligibility only. |
| A07 | `heal_forked_single_use_oauth_grants` | Seed short signature and same-lineage fork; check rescan against no cache. |
| A10 | `_seed_anthropic_singletons / _seed_from_singletons / _seed_from_env` | Synthetic numbered env source and suppression case; compare pool view and reference-only storage without exchange. |
| A11 | `_migrate_legacy_custom_pool_key / auth_add_command / bind_unrecorded_rows` | Owned manual blank and borrowed row; call entry-scoped pool with one valid synthetic URL, check only the former binds. |
| A13 | `_migrate_split_pairing_dirs / __init__` | Conflicting nested key plus alternate-only key in split directories; reopen twice and check shallow merge. |
| A14 | `_read_pending_strict / _is_hashed_entry` | Expired hashed pending and approved entry; read with actual pairing store and check isolation. |
| A15 | `_drift_max_iterations_ghost / _dotenv_shadows / remove_provider_env_credential` | Different then equal dummy max-turns values; compare report-only to fix. |
| A16 | `_apply_endpoint_key` | Two endpoints sharing an env name and a literal test value; edit one and check isolation. |
| A17 | `_rebase_expires_in via get_tokens` | Age relative-only token beyond duration; compare get_tokens before and after no-op staging, real issuer rewrite and absolute-expiry control. |
| A18 | `record_configured_client_evidence / _coerce_secret_auth_method` | Old client and token with matching cached issuer, no binding; inspect evidence and get_client_info before network. Repeat with existing binding. |
| A20 | `_key / _adopt / migrate_key` | Synthetic local file key with lax mode; exercise file branch on POSIX. Keychain relocation is external. |
| A21 | `_proxy_state_dir_ro / _proxy_state_dir / load_mappings` | Old mapping and permissive directory; compare read and writable resolver without running proxy. |
| A22 | `_load_slack_bot_tokens` | Dummy local token list and different configured entry; inspect resolution only, never connect. |
| A23 | `_token_rel / load_user_credentials` | Legacy file alone; compare anonymous path, named lookup and enumerator. |
| A24 | `read_tokens / write_tokens` | Unbound synthetic URL plus bound ID, query matching and changed address; compare bytes. |
| A25 | `_reload_dynamic_routes` | Local subscription mapping; inspect loader, no dispatch. |
| A27 | `_loaded / check` | Expired and current synthetic digest records; compare local validation. |
| H01 | `_adopt_legacy_sidecar / read_catalog_sidecar` | Pinned matching and wrong-repo records against bundled catalog; check only proven provenance nests. |
| H02 | `_filter_defaults / _recorded` | Cached default, existing plugin and unmarked config; compare recorded set with explicit uninstall case, no fetch. |
| H03 | `_pending` | Marked use, missing tree vs removed marked install. Inspect _pending with offline bundled catalog, no installer. |
| H04 | `_pending_provider` | Missing selected Honcho versus unlisted provider and recent failure; inspect _pending_provider and eligibility without install. |
| H05 | `sync_skills / _backfill_optional_provenance` | Old names, modified copy and exact optional copy; sync against tagged source twice, compare manifest and lock. |
| H08 | `migrate_profile_relay_env` | Enabled dummy file sink without selector; invoke explicit migration with matching offline validator, verify selector resolves and second pass skips. |
| H10 | `adopt_legacy_models / ensure_local_runtime` | Named identity with model, asset and colliding basename; call adopt_legacy_models without starting engine. |
| H11 | `_presets_stale / _generate_presets / ensure_local_runtime` | Staged model absent from old INI; check _presets_stale. Real hardware needed for final budget. |
| H16 | `_migrate_legacy_store / _init_store` | Stray child and legacy archive vs existing empty store; call _migrate_legacy_store and compare. |
| H17 | `_data_file` | Invalid bytes then UTF-8 BOM text at old path for each scan/state file; retry before any destination save. |
| H18 | `get_record` | Sparse record; compare read result to unchanged file then explicit usage. |
| H19 | `migrate_profile_checkpoint_projects / _migrate_checkpoint_identity / profile_tombstone_path` | Named profile with checkpoint and separate tombstone; inspect rename plan and roster exclusion. |
| H20 | `load_on_disk_store` | Two sections in MEMORY.md, no optional directories; inspect loaded sections and no reseed. |
| H21 | `HostRecord.from_json` | Parse synthetic role record without bootEpoch; assert empty epoch without publishing. |
| H22 | `read_or_create_install_id` | Use valid stored ID and salt, compare repeated lookup to absent disposable control. |
| H23 | `read_latest_receipt` | Legacy receipt only in profile, then root; compare selection, no restart. |
| H24 | `backend_migration_marker (marker inspection only)` | Pending marker and archived image; inspect marker without applying. |
| H25 | `clear_legacy / _write_manifest / _prune_old_receipts` | Old archive and current store; explicit clear-legacy on copy, verify only archive removed. |
| H26 | `home_data_layout exclusions and provider_plugin_snapshot_dir` | Sentinel files in excluded families; exercise layout selection and compare untouched trees. |
| H27 | `static _write_prefill reference only` | Static path/reference check only; do not execute external workflow. |
| H28 | `_load_state` | Versionless object; invoke local state loader only and compare bytes. |
| D01 | `readFresh` | Original client test: old v1 plus unbound token and existing different connection; readFresh twice, compare merge, token revision and receipt. |
| D02 | `migrateLegacyEncryptedSecretsOnce / systemCa / writeSecretStoragePolicy` | External only: unlocked original OS user; compare classification and persisted policy after first and second launch. |
| D04 | `migrateActiveProfileIfMissing` | Renderer harness: two profiles, explicit legacy choice vs existing explicit and heuristic pins. Check only eligible choices change. |
| D05 | `migrateLegacyStore` | Client harness: valid fresh aggregate and existing newer key; compare first and second per-session reads. |
| D07 | `migrateWorkspaceCollapsedIds` | Renderer storage old array alone and competing modern key; compare selected set. |
| D08 | `stored` | Load both legacy booleans independently, inspect state without power actions. |
| D09 | `migrateLegacy / ensureBuffer` | Seed legacy today/pending and overlapping modern day; verify readback and replay without sending. |
| D10 | `write_preferences` | write_preferences(seed=True) with one overlap and one missing key, repeat and compare revision. |
| D11 | `migrateProfileScopedDesktopPlugins / pluginsRoot / reconcile_desktop_halves_report` | Two old roots, collision and standalone copy; exercise lift then materializer. Verify only eligible free destinations. |
| D12 | `createManagedSshRecoveryJournal` | Client harness: valid owner-only journal and wrong-mode control; parse only. |
| J01 | `_get_due_jobs_locked / _rearm_stale_error_recurring` | Recurring stale error and empty claims; evaluate due scan, stop before dispatch. |
| J02 | `fast_forward_missed_recurring / _append_telemetry_record / prune_inherited_knobs` | Once and recurring jobs without flags, explicit zero grace; compare local missed-run decisions. |
| J03 | `_restore_unclaimed_slot / pending_slot_stamp / _process_start_time` | Unclaimed pending slot and matching completed vs NULL occurrence; compare scan with no worker. |
| J04 | `_prune_terminal_unlocked / notepad._connect` | Terminal and pending deliveries, unalerted incident and saved note; inspect retention candidates and read note. |
| J05 | `_normalize_skill_list / _normalize_job_updates / load_suggestions` | Singular skill and undecided suggestion; list, then edit a disposable copy. No script execution. |
| J08 | `_dispose (suppression branch only)` | Queue warning for muted profile and ordinary output with absent owner; run local drain, verify suppression vs retained ID. |
| J10 | `_recover_missing_next_run / _repair_timezone_shifted_cron / _reanchor_stale_cron` | Inherited recurring job missing next time and shifted future-wall control; use fixed zone, inspect scan before dispatch. |
| J12 | `cron.tsx listing / pause_job` | Tagged old prompt, v2 control and terminal row; test listing predicate and pause_job in local store only. |
| J13 | `scrub_retained_stamps and jobs.py:2559` | Idle sibling with 2001 harmless characters, save other job outcome locally, check 2000 bound. |
| G01 | `_maybe_migrate_legacy_gateway_run_state / _is_legacy_gateway_run_request` | Legacy run args without file versus explicit stopped file; call seed helper, no service. |
| G02 | `_read_desired_state` | Selected degraded slot and stopped control; inspect persisted intent without launching. |
| G03 | `implicit_multiplex_blocker / persist_resolved_default / consume_rewritten_notice` | Resolve retired false with blocker then eligible decision; check file and outstanding notice, not consumption. |
| G05 | `_fails_only_on_platform / _keep_unparsed_route / _heal_missing_origins` | Unregistered platform plus valid sibling; cold-load and save, verify held bytes survive. Use built-in positive origin control. |
| G06 | `_rekey_routing_rows / _promote_legacy_local_route` | Legacy and escaped twin with equal and unequal profile evidence; preview profile repair and compare assignments. |
| G07 | `_poisoned_route_owner / _create_entry_from_recovered_row / _recover_session_from_db` | Same-key delegate child and old owner vs live competitor; verify only first pair reopens. |
| G08 | `_legacy_slack_session_key / _adopt_legacy_slack_entry` | Unscoped DM and channel, scoped request; call adoption with local store, compare keys. |
| G10 | `release_superseded_bot_chat / release_superseded_bot_chat_at_boot / _displace_bot_chat` | GUI-created Telegram Bot Chat with different vs same routed root; check title CAS. |
| G12 | `import_standalone_rooms / import_after_ready / _ensure_hosted_service` | Original ID, one local source and one fenced unreceipted ID; run import twice and compare epochs and events. |
| G14 | `_initialize_schema / _discussion_events / _prepare` | Stored 100 and v5 at tip; prepare at 64 then 120 and check monotone maximum. |
| G16 | `_adopt_legacy_room / create_room` | Legacy room and matching then mismatched membership requests; verify one adoption event only. |
| G17 | `adopt_legacy_session` | Idle GUI synthetic row, native authorized vs unauthorized actor in isolated authority fixture; compare binding and IDs, no live login. |
| G18 | `_prepare_operation / adopt_before_restore / handoff_head` | Matching two-hop chain vs changed principal and ended idle; compare startup scan and restore, revision increments once. |
| G19 | `_divert_transcript_after_db_replaced / load_transcript / divert_session_transcript_jsonl` | Distinct DB and side-file messages; inspect replay and export, verify no automatic JSONL ingestion. |
| G20 | `retire_stale_children / settle_recovered_unattended` | Old generation and unknown attended/unattended admissions; inspect recovery selection before any dispatch. |
| G21 | `sweep_recoverable_obligations` | Legacy obligation with NULL adapter profile; query recovery candidates, no send. |
| G22 | `_item / mark_read` | Unread finished session; query, then mark read and compare. |
| G23 | `_read_committed_row` | Existing attachment reference and pending revoke; read through repository and verify no fake events. |
| G24 | `claim_router_call` | Room without claims; perform local repository claim, verify table and collision handling. |
| G25 | `_apply_channel_aliases` | Saved alias, voice and thread; inspect lookups before explicit repair. |
| G26 | `recover_pending_spool (read phase only)` | Old dead-target entry and pending flush; inspect selection and loop guard without sending. |
| K02 | `reap_terminal_workers / _reclaim_dead_workers` | Terminal NULL fingerprint and running unverified control; evaluate guards, never signal. |
| K03 | `_kb_poll_board / purge_stale_done_notify_subs / advance_notify_cursor` | Existing subscription with cursor and event; inspect eligible rows, compare explicit cursor advance. |
| K04 | `write_board_metadata / _scrub_local_state / create_board_endpoint` | Named active and archived boards, loose log; enumerate and export active only. |
| K05 | `wake_due_scheduled` | One past deadline and manual NULL; run wake_due_scheduled in disposable transaction. |
| K07 | `add_notify_sub` | Duplicate subscription with blank user and existing alternate, same vs other thread; check cursor and fill-only fields. |
| K08 | `_kb_board_key / _kb_reclaim_stray_subs / retarget_notify_subs` | Two candidate homes, then resume one known parent; check retarget and destination cursor conflict. |
| K09 | `_discover_repos_payload` | Empty cache and known local project, inspect filtered listing without inventing root. |
| S02 | `backfill_legacy_session_owners / initialize_session_authority / backfill_null_session_profiles` | Canonical named DB with NULL, space, tab and foreign owner; invoke backfill_legacy_session_owners and compare. |
| S03 | `_resume_adopt_stranded / _row_count / _validate_import_session` | Donor chain with compacted message and empty recipient; compare adopted IDs and donor retirement with donor-ahead control. |
| S05 | `_discover_repos_payload / distinct_session_cwds / backfill_repo_roots` | Local sandbox worktree, active and archived same cwd, archived-only control; refresh as owner then foreign reader. |
| S08 | `_discover / repair_legacy_refused_turns / _init_schema` | Malformed pending JSON and no done; preserve on failed open, correct queue then reopen and inspect one rewind. |
| S12 | `stamp_message_uid / create_state_meta_value_indexes` | Insert synthetic message without UID; verify new identity and no old-row mutation. |
| S13 | `legacy_display_page_with_cursor / get_resume_conversations` | Slotless legacy active and compacted copies; compare read projection and unchanged file. |
| S14 | `reopen_orphaned_compression_session / finalize_orphaned_compression_sessions / _end_and_bump` | Interrupted compression and queued accept; compare actual reopen with idle control. |
| S15 | `recover_subagents` | Claimed and terminal units; inspect recovery candidates. |
| S16 | `_inherit_parent_session_metadata` | Existing parent with cwd and blank old child, add new child; compare only actual write. |
| S17 | `update_session_meta / usage read` | Inline prompt and NULL clock with and without cached usage; compare read result and absence of retroactive rewrite. |
| S18 | `_recovered_results / recover_abandoned_delegations` | Abandoned batch with missing result and old undelivered completion; inspect decisions before replay. |
| S19 | `compact_settled_api_payloads / _mark_settled` | Matching retained media reference in pending then terminal admission; inspect compaction and unchanged digest. |
| Q02 | `_get_read_conn and holder close` | Open copies in both journal modes, close and inspect integrity and sidecars. |
| Q03 | `schema_read_probe_statements / _parse_schema_columns` | Bad reference cache and missing-column store; exercise schema probe against clean-cache control. |
| Q04 | `apply_wal_with_fallback / is_sqlite_wal_reset_vulnerable` | Rollback DB with explicit DELETE vs existing WAL; run tagged connection policy, compare original headers. |
| F01 | `_optimize_settle` | Old inline and v1 copies; run explicit optimizer, verify MATCH and cursor convergence. |
| F02 | `_optimize_fts / _fts_teardown_trash_step / _enter_fts_fail_open` | Retired shadow trash and healthy W; check stamp withheld then explicit drain and reopen. |
| F03 | `_try_incremental_merge_fts / _search_unindexed_gap` | Known indexed and frontier-only hits; query both without asserting external table counts. |
| O01 | `get / _evict_and_commit` | Old body and malformed control; read through local response store, inspect eviction. |
| O02 | `response store __init__ / _mark_settled` | Same-home pending then terminal admission; reopen and compare identity state. |
| O03 | `reserve / _prune_stale_terminal_locked` | Legacy owner, pending and expired records; inspect replay and expiry locally. |
| O04 | `_ledger_enabled / _ensure_schema` | Existing event without index, compare disabled and enabled opener; inspect index and event count. |
| O05 | `_initialize / _record_recovery_scan_start` | Saved scan and age cutoff; inspect stored cursor without API calls. |
| O06 | `drain_deferred / _prune_expired_history / _export_and_prune` | Pending lease and exported body; inspect local eligibility and no outbound activity. |
| O07 | `_resolve_store_dir / get_hermes_dir` | Populate both paths then empty old stub; compare selected directories only. |
| O08 | `_migrate_legacy_crypto_pickle` | Only with isolated SDK: legacy-key account and sessions, call local store initializer, check readable sessions and account last, never connect. |
| O17 | `_secure_snapshot / cleanup_real_profile_snapshots` | Disposable snapshot containing inert DB file; exercise path/copy selection only, not browser launch. |
| J18 | `recover_abandoned / drain` | Single delivering row with dead owner and safe test payload, completed queued execution and matching job. Call recover_abandoned only; assert unknown, failed ledger, no resend. Disable external reporting. |
| H30 | `_settle_install / settle_interrupted_claim` | Isolated OS state only: guest with matching test reservation vs absent flag. Exercise settle_interrupted_claim, never request a trial. |

## 7. Unknowns and release criteria

- **UNKNOWN — deployment inputs.** Obtain the actual source-era profile roster, original path spellings, service topology, config/managed leaves, historical zone and time, and selected provider/plugin metadata from the operator. New paths, current host environment, copied timestamps, a running user name and a newly minted installation ID cannot establish them. The needs column names the missing input for each branch. If unavailable, keep the corresponding hold or manual notice.
- **UNKNOWN — external compatibility.** For A26, A28, H04, H29 and O08–O16, verify the installed version, entry point and oldest file accepted by the owning provider or SDK with a disposable copy. Obtain the actual authority or device separately. A catalog name, preserved account file or an empty new DB proves no remote transfer. No evidence that a replacement is incapable of a manual import is implied by LOST.
- **UNKNOWN — original client state and service results.** Only the original OS account/client can inspect the machine reservation, keychain, userData import receipts, localStorage claims, actual registration and delivery history. For J09/J16 require an authoritative terminal receipt and current execution/completion evidence, not a guessed resend. No optional notice without local evidence. Emit and retain window-specific findings at the affected target, not merely by re-evaluating the final home.
- **UNKNOWN — implementation conformance.** A17 requires a no-op and rollback mtime test. G05 requires an early full-scope save with an unavailable platform and a changing sibling. Test true and false eligibility for each §4 hold before accepting an implementation. The deterministic J15 path must be present in the pass inventory as well as the writer. This audit changed none of those sources.
- **UNKNOWN — unobserved historical variants.** A same-path witness is not an introduction date. Where the application delegated storage to an unversioned external component, its earlier reader history requires that component's pinned sources and a supported fixture. Where only a current runtime reader is relevant, no unsupported earlier conversion has been inferred. No real release, client, golden replay or user home was run or examined as live data here.
