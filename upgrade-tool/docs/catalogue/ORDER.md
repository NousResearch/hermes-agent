# Migration routine order

## 1. Summary

**No unconditional once-per-ID execution order reproduces every target.** The FTS layout stamp changed sides of the schema-version write; this is visible even on the same existing-store branch (§3). Moreover some catalogue IDs name different phases of one routine, or the same write twice (§7). Section 5 is a **reference order**, not a claim that skipping absent IDs suffices. Apply §6 overrides, resolve shared writes inside their owner, and use target membership, not version-number sorting. The alternative is to split those IDs into phases. No live run or network evidence is used.

The input is the first membership table in §5 of each lowercase catalogue (`check_catalogue.py:21–57`); `python3 -B upgrade-tool/docs/catalogue/check_catalogue.py --plan 1.0.2` reports 201 distinct IDs, 182 entries at 1.0.2, one duplicate (`pairing-merge-directories`), zero table problems and exits 1 for the duplicate. That is 181 distinct final-target IDs, not 182 effects. Steps are a tuple; one home may be ahead on one datum and behind on another (engine/api.py:180–192,210–218; DESIGN.md:25–48,316–331). The graph below orders logical work; it neither changes the marker rule nor authorizes starting applications to produce missing inputs.

**Mechanical check.** Save the following block under `$TMPDIR` and from that directory run `python3 -B hermes_order_check.py /absolute/path/to/upgrade-tool/docs/catalogue/ORDER.md`. It uses the actual membership tables, not a second hand-written ID list. The qualified graph is checked for each target; §7 explains why that is weaker than a proof that each ID is an independently executable step.

```python
from pathlib import Path
import runpy,sys,collections,itertools
p=Path(sys.argv[1]).resolve(); d=runpy.run_path(str(p.with_name('check_catalogue.py'))); problems=[]
tabs=[d['membership'](f,problems) for f in d['CATALOGUES']]; assert not problems
ids=set().union(*tabs); s=d['section'](p.read_text(),5).split('```')[1].strip().splitlines(); assert len(s)==len(ids)==201 and set(s)==ids
e=[tuple(c.strip() for c in r.strip('|').split('|')[:3]) for r in d['section'](p.read_text(),4).splitlines() if r.startswith('| ')][1:]
assert all(a in ids and b in ids for a,b,k in e); counts=collections.Counter(k for a,b,k in e); print('ids=201 unique=201 targets=32; constraints:',dict(sorted(counts.items())))
def violations(plan,pairs):return sum(plan.index(a)>=plan.index(b) for a,b in pairs if a in plan and b in plan)
n=violations(s,[(a,b) for a,b,k in e]);print('base edges violated:',n);assert not n
for j,t in enumerate(d['TARGETS']):
 plan=[x for x in s if any(table.get(x,['']*32)[j] for table in tabs)]; pairs={(a,b) for a,b,k in e if a in plan and b in plan}
 def move(x,y,after,flipped):
  if x not in plan:return
  plan.remove(x);plan.insert(plan.index(y)+after,x)
  for z in flipped.split():
   if z not in plan:continue
   pairs.discard((z,x));pairs.add((x,z))
 if j<=d['TARGETS'].index('0.22.1'):move('fts-stamp-layout','state-version-advance',0,'state-version-advance sessions-duplicate-titles state-title-unique fts-bound-tool-output fts-align-word-source fts-reconcile-search-schema fts-reconcile-cjk fts-narrow-update-triggers')
 if t not in ('1.0.1','1.0.2'):move('soul-remove-bot-protocol','config-rung-41',1,' '.join('config-rung-'+str(i) for i in range(42,58))+' left-core-record-split-use config-mcp-disable-suspicious')
 if 'routing-strip-retired-mirror' in plan and t not in ('1.0.1','1.0.2'):
  verdict='routing-restore-captured-owner' if 'routing-restore-captured-owner' in plan else 'routing-heal-ended-peer'
  move('routing-strip-retired-mirror',verdict,0,'routing-restore-captured-owner sessions-captured-route routing-heal-ended-peer')
 n+=violations(plan,pairs)
print('projected violations after documented exceptions:',n);assert not n
```

Observed output:

```text
ids=201 unique=201 targets=32; constraints: {'area-order': 192, 'data-dependency': 29, 'hermes-sequence': 27, 'same-datum': 13}
base edges violated: 0
projected violations after documented exceptions: 0
```

## 2. Hermes's real sequence at 1.0.2

1. **Updated checkout:** parent → bootstrap child → prepared completion → product build → maintenance (`v1.0.2:hermes_cli/update_cmd.py:765–781`; `v1.0.2:hermes_cli/update_completion.py:79–86,383–397,412–447`; `v1.0.2:hermes_cli/source_completion.py:127–158`). Left-core capture shares a preimage. Maintenance runs plugin reporting, active skills, sibling skills/env seeding, config pass/snapshot protection, default plugin recording, multiplex notice, Relay exporter migration, in that order (`v1.0.2:hermes_cli/update_cmd_maint.py:1082–1099,1194–1204,1290–1319`). Numbered rungs transform working copies; MCP check, queued effects, then at most one final commit, not a save after each rung (`v1.0.2:hermes_cli/config.py:1206–1214`; `v1.0.2:hermes_cli/config_migrations.py:84–109,1134–1185`).
2. **Boot is another entry, not a continuation that unconditionally reruns the tail.** `v1.0.2:hermes_cli/boot_bootstrap.py:271–303,334–358` gates/retries ordered `BOOT_HOME_STEPS`; checkout adoption, migrate config, state guard, catalog invalidation, expose CLI, default plugins; *not* full skills sync (`v1.0.2:hermes_cli/post_update.py:338–367`). Directory setup calls the stock SOUL helper after directory setup (`v1.0.2:hermes_cli/config_home.py:58–82`). Access through load/save can encounter this earlier. Do not write a second backup/stock file merely because both entry paths exist.
3. **Writable state.db:** permissions → journal → permissions again → init schema → generation (`v1.0.2:persistence/sqlite/_holder.py:450–471,545–582`). Base CREATE → retire CJK → reconcile columns → routing PK → usage PK → contradictory delegate marker → deferred indexes and revision triggers → NULL active rows → FTS capability check/detach (`v1.0.2:persistence/sqlite/_schema.py:1084–1145`). Fresh store seeds markers; otherwise 33 → 34 → 35 → UID → filtered trigram rung 30 → version publication. Unique title attempt/repair/retry → FTS alignment/ensure/narrowing → settled-layout stamp → commit → refusal repair (`v1.0.2:persistence/sqlite/_schema.py:1147–1168,1264–1348,1417–1520`). **Not** “all FTS before all row repairs.” Follow the branch predicates, including the no-FTS branch; background rebuild completion may enable a later settlement probe.
4. **Other opens and surfaces:** no call in the above constructor starts all the other stores. Execution-store widening precedes replacement indexes/optional columns; delivery and notepad have separate constructors (`v1.0.2:cron/executions.py:66–140`; `v1.0.2:cron/delivery_queue.py:89–136`; `v1.0.2:cron/notepad.py:45–61`). Kanban adds optional columns inside the initializer, with first-add-only fills; a later TUI poll reads state lineage before reclaiming board subscriptions (`v1.0.2:hermes_cli/kanban_db_connect.py:801,947ff`; `v1.0.2:tui_gateway/session_notifications.py:506–529,591–593`). API response-store open ensures schema, settles replay keys, then consults terminal admissions (`v1.0.2:gateway/platforms/api_server_response_store.py:51–95,165ff`). Telemetry tests the old counter version between initial metadata CREATE and final declarations/stamp (`v1.0.2:hermes_cli/observability/shared_metrics.py:547–582`).
5. **Gateway / cron / interactive starts:** load DB routes, merge mirror, restore missing origins, conditionally rewrite mirror, then prune stale sessions on the locked compatibility path (`v1.0.2:gateway/session_persistence.py:772–794`). The unlocked cold-load path evaluates stale entries before mirror cleanup (`v1.0.2:gateway/session_persistence.py:452–495`). Cron housekeeping precedes the due scan; do not force ineligible branches (`v1.0.2:cron/scheduler_tick.py:83–97`; `v1.0.2:cron/jobs.py:3180–3236,3273–3310`). The concordance below distinguishes per-surface opens and progressive work; its row order across independent triggers is a serialization, not a measured boot timeline. CLI/TUI, dashboard access and desktop returning-user/guest probes do not imply a matching user request (DESIGN.md:301–305; catalogue §3 predicates).

6. **CLI, TUI, desktop and background.** The TUI projects refresh derives the cwd mapping before the repo-root update described by both catalogues (`v1.0.2:tui_gateway/methods_projects.py:301–339`); kanban notifications look up stray children before polling boards (`v1.0.2:tui_gateway/session_notifications.py:591–593`). Dashboard achievements relocate on first file access, not at plugin discovery (`v1.0.2:plugins/hermes-achievements/dashboard/plugin_api.py:150–174`). The standalone desktop root excludes launched profiles before lifting plugin directories (`v1.0.2:apps/desktop/electron/desktop-plugins-root.ts:147–174`). For credentials, authenticate/load raw rows, test borrowed-payload changes, decode, probe priorities, seed custom **or** ordinary providers, prune, then normalize priorities on the *final* set and persist conditionally (`v1.0.2:agent/credential_pool.py:2778–2842`). The priority probe is not a second disk-rank conversion.

**Call-site concordance.** Each link is the owner's variant/evidence and trigger, not a new independent call if two IDs share one write. `old only` means absent at 1.0.2. Tagged abbreviations in the right column use the linked catalogue's §1/§3 legend; a variant may cite an earlier unchanged body. Where a table groups multiple rungs the owning subsection gives the registry and release-specific variant.

| Routine | Target | Tagged implementation / variant evidence |
|---|---|---|
| [left-core-preserve-scope](home-layout.md#left-core-preserve-scope) | 1.0.2 | `v1.0.2:hermes_cli/source_build.py:297–310`; `v0.23.6:hermes_cli/left_core_migration/{rows.py:237–330,migrate.py:77–92,185–233}` |
| [left-core-record-existing-install](home-layout.md#left-core-record-existing-install) | 1.0.2 | `v1.0.2:hermes_cli/source_build.py:297–310`; `v1.0.0:hermes_cli/left_core_migration/{provider_use.py:15–188,homes.py:176–214,migrate.py:211–326}` |
| [plugins-nest-catalog-record](home-layout.md#plugins-nest-catalog-record) | 1.0.2 | `v1.0.2:hermes_cli/update_cmd_maint.py:1290–1292`; `v1.0.2:hermes_cli/plugins_cmd_git.py:38–91` |
| [skills-clean-bundled-provenance](home-layout.md#skills-clean-bundled-provenance) | 1.0.2 | `v1.0.2:hermes_cli/update_cmd_maint.py:1294–1298`; `v0.21.6:tools/skills_sync.py:113–134,434–450` |
| [config-backups-relocate](config.md#config-backups-relocate) | 1.0.2 | `v0.23.2:hermes_cli/config_backups.py:44–85,111–121` |
| [config-backups-permissions](config.md#config-backups-permissions) | 1.0.2 | `v1.0.2:hermes_cli/config_backups.py:46–86` |
| [dotenv-seed-profile](credentials.md#dotenv-seed-profile) | 1.0.2 | `v1.0.2:hermes_cli/update_cmd_maint.py:1096,1298`; `v1.0.2:hermes_cli/profiles.py:108–115,1489–1505` |
| [config-first-stamp](config.md#config-first-stamp) | 1.0.2 | `v1.0.2:hermes_cli/config.py:1167`; `v1.0.2:pm/client.py:343–373; hermes_cli/onboarding_run.py:83–121; hermes_cli/left_core_migration/migrate.py:268` |
| [dotenv-normalize-lines](credentials.md#dotenv-normalize-lines) | 1.0.2 | `v1.0.2:hermes_cli/config.py:1168–1175`; `v1.0.2:hermes_cli/config.py:1160–1177` |
| [config-rung-12](config.md#config-rung-12) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:934` (registry dispatch); `v1.0.2:hermes_cli/config_providers.py:129–157,293–312` |
| [config-rung-13](config.md#config-rung-13) | old only | `v1.0.2:hermes_cli/config_migrations.py:249–265` |
| [config-rung-14](config.md#config-rung-14) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:936` (registry dispatch); `v2026.9.21:hermes_cli/config_migrations.py:193–224` |
| [config-rung-15](config.md#config-rung-15) | old only | `v2026.8.3:hermes_cli/config_migrations.py:221–237` |
| [config-rung-16](config.md#config-rung-16) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:937` (registry dispatch); `v1.0.2:hermes_cli/config_migrations.py:308–326` |
| [config-rung-17](config.md#config-rung-17) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:938` (registry dispatch); `v1.0.2:hermes_cli/config_migrations.py:329–357` |
| [config-rung-21](config.md#config-rung-21) | old only | `v1.0.2:hermes_cli/config_migrations.py:360–405` |
| [config-rung-23](config.md#config-rung-23) | old only | `v1.0.2:hermes_cli/config_migrations.py:408–452` |
| [config-rung-25](config.md#config-rung-25) | old only | `v1.0.2:hermes_cli/config_migrations.py:941–945` |
| [config-rung-29](config.md#config-rung-29) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:946` (registry dispatch); `v1.0.2:hermes_cli/config_migrations.py:455–473` |
| [config-rung-31](config.md#config-rung-31) | old only | `v1.0.2:hermes_cli/config_migrations.py:947–958` |
| [config-rung-32](config.md#config-rung-32) | old only | `v1.0.2:hermes_cli/config_migrations.py:959–970` |
| [config-rung-33](config.md#config-rung-33) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:970` (registry dispatch); `v1.0.2:hermes_cli/config_migrations.py:480–505` |
| [config-rung-34](config.md#config-rung-34) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:971` (registry dispatch); `v1.0.2:hermes_cli/personality.py:47–100` |
| [config-rung-35](config.md#config-rung-35) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:974` (registry dispatch); `v2026.8.16:hermes_cli/config_migrations.py:721–754` |
| [config-rung-36](config.md#config-rung-36) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:985` (registry dispatch); `v2026.8.16:hermes_cli/config_migrations.py:757–784` |
| [config-rung-37](config.md#config-rung-37) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:994` (registry dispatch); `v2026.8.16:hermes_cli/config_migrations.py:787–815` |
| [config-rung-38](config.md#config-rung-38) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1002` (registry dispatch); `v1.0.2:hermes_cli/relay_plugin_cutover.py:10–33` |
| [relay-remove-legacy-enable](home-layout.md#relay-remove-legacy-enable) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:560–575`; `v2026.8.19:hermes_cli/config_migrations.py:818–846` |
| [config-rung-39](config.md#config-rung-39) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1003` (registry dispatch); `v2026.8.27:hermes_cli/config_migrations.py:830–863` |
| [config-rung-40](config.md#config-rung-40) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1006` (registry dispatch); `v2026.9.7:hermes_cli/config_migrations.py:621–629` |
| [config-rung-41](config.md#config-rung-41) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1011` (registry dispatch); `v1.0.2:hermes_cli/config_migrations.py:607–634; bots/roster_probe.py:23–35,66–68,88ff` |
| [config-rung-42](config.md#config-rung-42) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1014` (registry dispatch); `v2026.9.11:hermes_cli/config_migrations.py:632–639` |
| [config-rung-43](config.md#config-rung-43) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1024` (registry dispatch); `v2026.9.14:hermes_cli/config_migrations.py:642–649` |
| [config-rung-44](config.md#config-rung-44) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1033` (registry dispatch); `v1.0.2:hermes_cli/config_migrations.py:755–765` |
| [config-rung-45](config.md#config-rung-45) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1035` (registry dispatch); `v1.0.2:hermes_cli/config_migrations.py:637–679` |
| [config-rung-46](config.md#config-rung-46) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1037` (registry dispatch); `v1.0.2:tools/mcp/models.py:230–242; hermes_cli/config_migrations.py:1116–1129` |
| [config-rung-47](config.md#config-rung-47) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1042` (registry dispatch); `v0.21.6:hermes_cli/config_migrations.py:821–831` |
| [config-rung-48](config.md#config-rung-48) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1050` (registry dispatch); `v1.0.2:hermes_cli/config_defaults.py:14–16` |
| [config-rung-49](config.md#config-rung-49) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1052` (registry dispatch); `v1.0.2:hermes_cli/config_migrations.py:731–752; hermes_cli/config.py:2466ff` |
| [config-rung-50](config.md#config-rung-50) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1054` (registry dispatch); `v1.0.2:hermes_cli/config_migrations.py:767–782` |
| [config-rung-51](config.md#config-rung-51) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1058` (registry dispatch); `v1.0.2:hermes_cli/config_migrations.py:1052–1068` |
| [config-rung-52](config.md#config-rung-52) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1069` (registry dispatch); `v1.0.2:hermes_cli/left_core_migration/rows.py:198; hermes_cli/left_core_migration/migrate.py:127–143` |
| [config-rung-53](config.md#config-rung-53) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1072` (registry dispatch); `v0.23.1:hermes_cli/config_migrations.py:876–881` |
| [config-rung-54](config.md#config-rung-54) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1077` (registry dispatch); `v0.23.3:hermes_cli/config_migrations.py:754–813` |
| [config-rung-55](config.md#config-rung-55) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1079` (registry dispatch); `v0.23.6:hermes_cli/config_migrations.py:816–829; hermes_cli/left_core_migration/rows.py:237–267; hermes_cli/left_core_migration/platform_use.py:44–79,152–182` |
| [left-core-record-split-use](home-layout.md#left-core-record-split-use) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:851–854`; `v0.23.6:hermes_cli/config_migrations.py:816–829,1044–1060` |
| [config-rung-56](config.md#config-rung-56) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1081` (registry dispatch); `v0.23.6:hermes_cli/config_migrations.py:836–867; hermes_cli/moa_config.py:161–171; hermes_cli/model_retirement.py:40–61` |
| [config-rung-57](config.md#config-rung-57) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:1084` (registry dispatch); `v1.0.0:hermes_cli/config_migrations.py:1049–1067` |
| [config-mcp-disable-suspicious](config.md#config-mcp-disable-suspicious) | 1.0.2 | `v1.0.2:hermes_cli/config.py:1208–1212`; `v1.0.2:hermes_cli/config.py:1208–1215; hermes_cli/config_migrations.py:895–930` |
| [soul-remove-bot-protocol](home-layout.md#soul-remove-bot-protocol) | 1.0.2 | `v1.0.2:hermes_cli/config_migrations.py:607–627`; `v0.21.6:hermes_cli/config_migrations.py:537–553` |
| [config-stamp-advance](config.md#config-stamp-advance) | 1.0.2 | `v1.0.2:hermes_cli/config.py:1212–1214`; `v1.0.2:hermes_cli/config.py:1160–1244` |
| [config-turns-canonicalize](config.md#config-turns-canonicalize) | 1.0.2 | `v1.0.2:hermes_cli/config.py:1487–1501,1538–1555` |
| [config-model-canonicalize](config.md#config-model-canonicalize) | 1.0.2 | `v1.0.2:hermes_cli/config_model_section.py:12–103` |
| [config-model-snapshot-restore](config.md#config-model-snapshot-restore) | 1.0.2 | `v1.0.2:hermes_cli/backup.py:1681–1787; hermes_cli/update_cmd_config.py:83–145` |
| [plugins-record-settled-defaults](home-layout.md#plugins-record-settled-defaults) | 1.0.2 | `v1.0.2:hermes_cli/update_cmd_maint.py:1303–1307`; `v0.23.6:hermes_cli/default_plugins.py:78–99,125–132,195–220` |
| [multiplex-consume-notice](gateway.md#multiplex-consume-notice) | 1.0.2 | `v1.0.2:hermes_cli/update_cmd_maint.py:1313–1315`; `v2026.9.24:hermes_cli/gateway_multiplex_mode.py:207-218` |
| [relay-convert-exporters](home-layout.md#relay-convert-exporters) | 1.0.2 | `v1.0.2:hermes_cli/update_cmd_maint.py:1194–1204,1318–1319`; `v0.21.7:hermes_cli/relay_plugin_migrate.py:49–81,128–143` |
| [soul-replace-stock](home-layout.md#soul-replace-stock) | 1.0.2 | `v1.0.2:hermes_cli/config_home.py:58–72`; `v2026.8.31:hermes_cli/default_soul.py:10–90` |
| [dotenv-repair-encoding](credentials.md#dotenv-repair-encoding) | 1.0.2 | `v1.0.2:hermes_cli/env_loader.py:800–867` |
| [auth-normalize-envelope](credentials.md#auth-normalize-envelope) | 1.0.2 | `v1.0.2:hermes_cli/auth.py:720–763` |
| [auth-normalize-nous-url](credentials.md#auth-normalize-nous-url) | 1.0.2 | `v1.0.2:hermes_cli/auth_nous.py:80,167–175` |
| [auth-normalize-suppression](credentials.md#auth-normalize-suppression) | 1.0.2 | `v1.0.2:hermes_cli/auth.py:1116–1177` |
| [pool-merge-custom-key](credentials.md#pool-merge-custom-key) | 1.0.2 | `v1.0.2:hermes_cli/auth_commands.py:60–85,144–169,482–494` |
| [oauth-consolidate-forks](credentials.md#oauth-consolidate-forks) | 1.0.2 | `v1.0.2:agent/credential_pool.py:2780–2784`; `v1.0.2:hermes_cli/auth_oauth_grants.py:402–440,821–859` |
| [pool-normalize-auth-type](credentials.md#pool-normalize-auth-type) | 1.0.2 | `v1.0.2:agent/credential_pool.py:2792–2807`; `v1.0.2:agent/credential_pool.py:204–210,2793–2807` |
| [pool-strip-borrowed-secrets](credentials.md#pool-strip-borrowed-secrets) | 1.0.2 | `v1.0.2:agent/credential_pool.py:2788–2792,2841–2842`; `v1.0.2:agent/credential_persistence.py:16–116` |
| [pool-reconcile-seeds](credentials.md#pool-reconcile-seeds) | 1.0.2 | `v1.0.2:agent/credential_pool.py:2814–2815`; `v1.0.2:agent/credential_pool.py:253–298,2229–2284,2327–2350` |
| [pool-seed-custom](credentials.md#pool-seed-custom) | 1.0.2 | `v1.0.2:agent/credential_pool.py:2809–2812`; `v1.0.2:agent/credential_pool.py:2730–2775` |
| [pool-prune-borrowed-grants](credentials.md#pool-prune-borrowed-grants) | 1.0.2 | `v1.0.2:agent/credential_pool.py:2822–2835`; `v1.0.2:agent/credential_pool.py:2703–2727,2812–2835` |
| [pool-normalize-priorities](credentials.md#pool-normalize-priorities) | 1.0.2 | `v1.0.2:agent/credential_pool.py:2793,2836–2842`; `v1.0.1:agent/credential_pool_selection.py:367–380` |
| [pool-bind-custom-address](credentials.md#pool-bind-custom-address) | 1.0.2 | `v1.0.2:agent/custom_entry_pool.py:62,148–166` |
| [state-file-mode](state-schema.md#state-file-mode) | 1.0.2 | `v1.0.2:persistence/sqlite/_holder.py:137–202,559–582` |
| [state-journal-mode](state-schema.md#state-journal-mode) | 1.0.2 | `v1.0.2:sqlite_support.py:165–175,345–437` |
| [state-declared-schema](state-schema.md#state-declared-schema) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1084,1095,1105–1123`; `v1.0.2:persistence/sqlite/_schema.py:360–406,1094–1123` |
| [state-gateway-declarations](gateway.md#state-gateway-declarations) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1084,1095,1120–1123`; `v1.0.2:gateway/session_inbox.py:1-17,60-75` |
| [fts-retire-cjk](state-fts.md#fts-retire-cjk) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1087`; `v0.23.1:hermes_state_schema.py:914-925` |
| [routing-heal-primary-key](gateway.md#routing-heal-primary-key) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1096`; `v1.0.2:persistence/sqlite/_schema.py:923-952` |
| [state-usage-primary-key](state-schema.md#state-usage-primary-key) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1100`; `v1.0.2:persistence/sqlite/_schema.py:877–922,955–1010` |
| [sessions-reset-delegate-heal](state-backfills.md#sessions-reset-delegate-heal) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1101`; `v1.0.2:persistence/sqlite/_schema.py:1038–1059` |
| [messages-null-active](state-backfills.md#messages-null-active) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1133–1134`; `v2026.8.3:hermes_state_schema.py:624–639` |
| [state-fresh-version](state-schema.md#state-fresh-version) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1147–1158`; `v1.0.0:persistence/sqlite/_schema.py:1147–1160` |
| [state-rung-33](state-schema.md#state-rung-33) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1264–1281`; `v0.23.6:persistence/sqlite/_schema.py:1193–1204,1260–1277` |
| [state-rung-34](state-schema.md#state-rung-34) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1282–1307`; `v0.23.6:persistence/sqlite/_schema_ddl.py:34–42` |
| [state-rung-35](state-schema.md#state-rung-35) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1308–1315`; `v1.0.0:persistence/sqlite/_schema.py:1308–1316,1347–1348` |
| [messages-uid-backfill](state-backfills.md#messages-uid-backfill) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1316,1351ff`; `v1.0.2:persistence/sqlite/conversation/_store/rules.py:41–52` |
| [state-rung-30](state-schema.md#state-rung-30) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1318–1322`; `v1.0.2:persistence/sqlite/_schema.py:494–523,1318–1323` |
| [fts-filter-trigram-sessions](state-fts.md#fts-filter-trigram-sessions) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1318–1322`; `v1.0.2:persistence/sqlite/_schema.py:494-520,1318-1322` |
| [state-version-advance](state-schema.md#state-version-advance) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1347–1348`; `v1.0.2:persistence/sqlite/_schema.py:1147–1165,1316–1348` |
| [sessions-duplicate-titles](state-backfills.md#sessions-duplicate-titles) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1417–1461`; `v1.0.2:persistence/sqlite/_schema.py:75–89,1417–1460,1913–1918` |
| [state-title-unique](state-schema.md#state-title-unique) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1162,1417–1461`; `v1.0.2:persistence/sqlite/_schema.py:75–89,1417–1461,1913–1918` |
| [fts-bound-tool-output](state-fts.md#fts-bound-tool-output) | old only | `v2026.9.7:hermes_state_common.py:216-236,553-623,758-815` |
| [fts-align-word-source](state-fts.md#fts-align-word-source) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1475–1476`; `v1.0.2:persistence/sqlite/_schema.py:407-485` |
| [fts-reconcile-search-schema](state-fts.md#fts-reconcile-search-schema) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1478–1504`; `v1.0.2:persistence/sqlite/_schema_ddl.py:775-853,897-959,980-1036` |
| [fts-reconcile-cjk](state-fts.md#fts-reconcile-cjk) | old only | `v2026.9.14:hermes_state_fts.py:99-126,242-317` |
| [fts-narrow-update-triggers](state-fts.md#fts-narrow-update-triggers) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1520`; `v1.0.2:persistence/sqlite/_schema.py:310-338` |
| [fts-stamp-layout](state-fts.md#fts-stamp-layout) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1165`; `v1.0.2:persistence/sqlite/_schema_ddl.py:1128-1144` |
| [messages-refusal-tail](state-backfills.md#messages-refusal-tail) | 1.0.2 | `v1.0.2:persistence/sqlite/_schema.py:1168`; `v1.0.2:persistence/sqlite/conversation/_store/messages.py:1785–1789` |
| [state-file-generation](state-schema.md#state-file-generation) | 1.0.2 | `v1.0.2:persistence/sqlite/_holder.py:1113–1154` |
| [fts-finish-rebuild](state-fts.md#fts-finish-rebuild) | 1.0.2 | `v1.0.2:persistence/sqlite/admin/_maintenance.py:180-245,331-388` |
| [fts-finish-cjk-rebuild](state-fts.md#fts-finish-cjk-rebuild) | old only | `v0.22.6:hermes_state_search.py:381-409,425-479` |
| [executions-widen-status](cron.md#executions-widen-status) | 1.0.2 | `v1.0.2:cron/executions.py:115-140` |
| [executions-declared-schema](cron.md#executions-declared-schema) | 1.0.2 | `v1.0.2:cron/executions.py:69-112; v1.0.2:cron/incidents.py:74-105` |
| [executions-handoff-columns](cron.md#executions-handoff-columns) | 1.0.2 | `v1.0.2:cron/executions.py:91–97`; `v2026.9.7:cron/executions.py:60-68` |
| [executions-delivery-outcome](cron.md#executions-delivery-outcome) | 1.0.2 | `v1.0.2:cron/executions.py:106`; `v2026.9.11:cron/executions.py:77` |
| [executions-occurrence-column](cron.md#executions-occurrence-column) | 1.0.2 | `v1.0.2:cron/executions.py:107,109–112`; `v2026.9.7:cron/executions.py:77-81` |
| [executions-progress-column](cron.md#executions-progress-column) | 1.0.2 | `v1.0.2:cron/executions.py:108`; `v0.21.6:cron/executions.py:92-98,178-185` |
| [deliveries-widen-status](cron.md#deliveries-widen-status) | 1.0.2 | `v1.0.2:cron/delivery_queue.py:89-107` |
| [delivery-tombstones-widen-status](cron.md#delivery-tombstones-widen-status) | 1.0.2 | `v2026.9.21:cron/delivery_queue.py:87-106` |
| [deliveries-declared-schema](cron.md#deliveries-declared-schema) | 1.0.2 | `v1.0.2:cron/delivery_queue.py:109-136` |
| [notepad-declared-schema](cron.md#notepad-declared-schema) | 1.0.2 | `v2026.8.13:cron/notepad.py:46-61` |
| [kanban-declared-schema](kanban.md#kanban-declared-schema) | 1.0.2 | `v1.0.2:hermes_cli/kanban_db_connect.py:947–1029` |
| [kanban-copy-failure-count](kanban.md#kanban-copy-failure-count) | 1.0.2 | `v1.0.2:hermes_cli/kanban_db_connect.py:963–967`; `v2026.8.3:hermes_cli/kanban_db.py:2347–2378` |
| [kanban-copy-failure-error](kanban.md#kanban-copy-failure-error) | 1.0.2 | `v1.0.2:hermes_cli/kanban_db_connect.py:963–967`; `v2026.8.3:hermes_cli/kanban_db.py:2375–2393` |
| [kanban-scheduled-deadlines](kanban.md#kanban-scheduled-deadlines) | 1.0.2 | `v1.0.2:hermes_cli/kanban_db_connect.py:968–973`; `v1.0.0:hermes_cli/kanban_db_schedule.py:22–84,107–130` |
| [kanban-notify-delivery-mode](kanban.md#kanban-notify-delivery-mode) | 1.0.2 | `v1.0.2:hermes_cli/kanban_db_connect.py:993–1008`; `v2026.8.13:hermes_cli/kanban_db.py:2674–2728` |
| [kanban-synthesize-running-run](kanban.md#kanban-synthesize-running-run) | 1.0.2 | `v1.0.2:hermes_cli/kanban_db_connect.py:1015`; `v1.0.2:hermes_cli/kanban_db_connect.py:1032–1080` |
| [kanban-event-kind-rename](kanban.md#kanban-event-kind-rename) | 1.0.2 | `v1.0.2:hermes_cli/kanban_db_connect.py:1017–1024`; `v2026.8.3:hermes_cli/kanban_db.py:2581–2596` |
| [kanban-rebuild-drifted-ids](kanban.md#kanban-rebuild-drifted-ids) | 1.0.2 | `v1.0.2:hermes_cli/kanban_db_connect.py:1026`; `v1.0.2:hermes_cli/kanban_db_connect.py:1094–1153,1175–1219` |
| [kanban-non-heartbeat-index](kanban.md#kanban-non-heartbeat-index) | 1.0.2 | `v1.0.2:hermes_cli/kanban_db_connect.py:1026–1029`; `v1.0.0:hermes_cli/kanban_db_connect.py:1026–1029` |
| [projects-declared-schema](kanban.md#projects-declared-schema) | 1.0.2 | `v1.0.2:hermes_cli/projects_db.py:123–133`; `v2026.9.14:hermes_cli/projects_db.py:114–133` |
| [response-schema](other-stores.md#response-schema) | 1.0.2 | `v1.0.2:gateway/platforms/api_server_response_store.py:51–92`; `v0.22.1:gateway/platforms/api_server_response_store.py:39–77` |
| [response-replay-settlement](other-stores.md#response-replay-settlement) | 1.0.2 | `v1.0.2:gateway/platforms/api_server_response_store.py:93`; `v1.0.2:gateway/platforms/api_server_response_store.py:157–163` |
| [response-admission-settlement](other-stores.md#response-admission-settlement) | 1.0.2 | `v1.0.2:gateway/platforms/api_server_response_store.py:94`; `v1.0.2:persistence/sqlite/authority/_admission_owner.py:341–354` |
| [runs-idempotency-schema](other-stores.md#runs-idempotency-schema) | 1.0.2 | `v1.0.2:gateway/platforms/api_server_run_idempotency.py:35–40,89–115` |
| [verification-schema](other-stores.md#verification-schema) | 1.0.2 | `v1.0.2:agent/verification_evidence.py:57–94,149–156` |
| [discord-recovery-schema](other-stores.md#discord-recovery-schema) | 1.0.2 | `v1.0.2:plugins/platforms/discord/recovery.py:55–74` |
| [holographic-schema](other-stores.md#holographic-schema) | old only | `v0.21.6:plugins/memory/holographic/store.py:126–134` |
| [retaindb-queue-schema](other-stores.md#retaindb-queue-schema) | old only | `v0.23.5:plugins/memory/retaindb/__init__.py:184–199` |
| [metrics-counter-resource-key](other-stores.md#metrics-counter-resource-key) | 1.0.2 | `v1.0.2:hermes_cli/observability/shared_metrics.py:550–558`; `v1.0.2:hermes_cli/observability/shared_metrics.py:58–74` |
| [metrics-schema](other-stores.md#metrics-schema) | 1.0.2 | `v1.0.2:hermes_cli/observability/shared_metrics.py:547–582`; `v1.0.2:hermes_cli/observability/shared_metrics.py:52–103,138–155,547–582` |
| [gateway-seed-container-intent](gateway.md#gateway-seed-container-intent) | 1.0.2 | `v1.0.2:hermes_cli/container_boot.py:175-199,263-287` |
| [gateway-persist-run-intent](gateway.md#gateway-persist-run-intent) | 1.0.2 | `v1.0.2:hermes_cli/container_boot.py:105-157,314-348`; `v0.23.6:hermes_cli/container_boot.py:105-157,314-348` |
| [multiplex-persist-default](gateway.md#multiplex-persist-default) | 1.0.2 | `v1.0.2:hermes_cli/gateway_multiplex_mode.py:147-243,253-283,315-328` |
| [pairing-merge-directories](credentials.md#pairing-merge-directories) | 1.0.2 | `v1.0.2:gateway/pairing.py:307–313`; `v2026.8.3:hermes_constants.py:247–282` |
| [routing-import-mirror](gateway.md#routing-import-mirror) | 1.0.2 | `v1.0.2:gateway/session_persistence.py:435–437`; `v1.0.1:gateway/session_persistence.py:393-495,753-866,1038-1098` |
| [routing-normalize-entry](gateway.md#routing-normalize-entry) | 1.0.2 | `v1.0.2:gateway/session_persistence.py:743–747,821–852`; `v0.22.1:gateway/session.py:484-630` |
| [sessions-owner-profile](state-backfills.md#sessions-owner-profile) | 1.0.2 | `v1.0.2:gateway/session_authority.py:1885`; `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:884–901` |
| [sessions-compression-source](state-backfills.md#sessions-compression-source) | 1.0.2 | `v1.0.2:gateway/session_authority.py:1886`; `v1.0.2:persistence/sqlite/conversation/_store/compression.py:104–158,209–222` |
| [sessions-compression-receipt](state-backfills.md#sessions-compression-receipt) | 1.0.2 | `v1.0.2:gateway/session_local_adoption.py:55–76`; `v1.0.2:persistence/sqlite/conversation/_store/local_lineage.py:16–53` |
| [local-adopt-untracked-compression](gateway.md#local-adopt-untracked-compression) | 1.0.2 | `v1.0.2:gateway/session_local_adoption.py:55–76`; `v1.0.2:persistence/sqlite/authority/_local.py:304-352` |
| [gateway-forget-finished-closes](gateway.md#gateway-forget-finished-closes) | 1.0.2 | `v1.0.2:gateway/session_local_startup.py:125–131`; `v1.0.2:persistence/sqlite/authority/_runtime_ends.py:102–126` |
| [routing-restore-origin](gateway.md#routing-restore-origin) | 1.0.2 | `v1.0.2:gateway/session_persistence.py:438,796–801`; `v0.22.6:gateway/session_route_recovery.py:32-68` |
| [sessions-reset-child-marker](state-backfills.md#sessions-reset-child-marker) | 1.0.2 | `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:506–526` |
| [routing-restore-captured-owner](gateway.md#routing-restore-captured-owner) | 1.0.2 | `v1.0.2:gateway/session_persistence.py:452,887–893,931ff`; `v0.23.6:gateway/session.py:1012-1039,1082-1100,1142-1160` |
| [sessions-captured-route](state-backfills.md#sessions-captured-route) | 1.0.2 | `v1.0.2:gateway/session.py:1184–1201` |
| [routing-heal-ended-peer](gateway.md#routing-heal-ended-peer) | 1.0.2 | `v1.0.2:gateway/session_persistence.py:452,887–893,931ff`; `v0.22.3:gateway/session_persistence.py:187-225,416-505` |
| [routing-strip-retired-mirror](gateway.md#routing-strip-retired-mirror) | 1.0.2 | `v1.0.2:gateway/session_persistence.py:493–495`; `v1.0.2:persistence/sqlite/gateway/_routes.py:76-138` |
| [routing-adopt-slack-peer](gateway.md#routing-adopt-slack-peer) | 1.0.2 | `v1.0.2:gateway/session_recovery.py:423-451` |
| [telegram-topics-v2](gateway.md#telegram-topics-v2) | old only | `v2026.8.3:hermes_state.py:8468-8567` |
| [telegram-topics-v3](gateway.md#telegram-topics-v3) | 1.0.2 | `v1.0.2:persistence/sqlite/gateway/_routes.py:364-402` |
| [delivery-add-adapter-profile](gateway.md#delivery-add-adapter-profile) | 1.0.2 | `v1.0.2:persistence/sqlite/gateway/_delivery_ledger.py:33-53` |
| [rooms-reconcile-authority](gateway.md#rooms-reconcile-authority) | 1.0.2 | `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_schema.py:29-126,147-248` |
| [rooms-import-pre-isolation](gateway.md#rooms-import-pre-isolation) | 1.0.2 | `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_legacy_import.py:35-147` |
| [rooms-handoff-standalone](gateway.md#rooms-handoff-standalone) | 1.0.2 | `v1.0.2:gateway/hosted_rooms_gateway_import.py:66-149` |
| [rooms-driver-schema](gateway.md#rooms-driver-schema) | 1.0.2 | `v1.0.2:persistence/sqlite/gateway/hosted_room_driver.py:154-224` |
| [rooms-replica-schema](gateway.md#rooms-replica-schema) | 1.0.2 | `v2026.8.31:gateway/hosted_room_replicas.py:62-102` |
| [rooms-policy-schema](gateway.md#rooms-policy-schema) | 1.0.2 | `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:39-109,415-430` |
| [rooms-policy-replay](gateway.md#rooms-policy-replay) | 1.0.2 | `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:126-193,247-388,431-472` |
| [rooms-attachment-schema](gateway.md#rooms-attachment-schema) | 1.0.2 | `v1.0.2:persistence/sqlite/gateway/hosted_room_attachments.py:62-126` |
| [rooms-work-source-schema](gateway.md#rooms-work-source-schema) | 1.0.2 | `v1.0.2:persistence/sqlite/gateway/_hosted_work.py:34-164,203-210`; `v1.0.1:persistence/sqlite/gateway/_hosted_work.py:34-164,203-210` |
| [rooms-work-pending-schema](gateway.md#rooms-work-pending-schema) | old only | `v1.0.0:persistence/sqlite/gateway/_hosted_work.py:58-184` |
| [rooms-work-authority-v3](gateway.md#rooms-work-authority-v3) | 1.0.2 | `v1.0.2:persistence/sqlite/gateway/_hosted_work.py:159-164`; `v1.0.1:persistence/sqlite/gateway/_hosted_work.py:159-164` |
| [rooms-adopt-legacy-authority](gateway.md#rooms-adopt-legacy-authority) | 1.0.2 | `v1.0.2:persistence/sqlite/gateway/hosted_rooms.py:264-301,640` |
| [local-adopt-legacy-session](gateway.md#local-adopt-legacy-session) | 1.0.2 | `v1.0.2:persistence/sqlite/authority/_local_migration.py:13-50`; `v1.0.1:persistence/sqlite/authority/_local_migration.py:13-50` |
| [mcp-capture-client-evidence](credentials.md#mcp-capture-client-evidence) | 1.0.2 | `v1.0.2:tools/mcp/auth/flows.py:880–906,1062–1074`; `v1.0.1:tools/mcp/auth/flows.py:880–906,1062–1074` |
| [mcp-normalize-client-method](credentials.md#mcp-normalize-client-method) | 1.0.2 | `v1.0.2:tools/mcp/auth/storage.py:398–434`; `v1.0.1:tools/mcp/auth/storage.py:398–434` |
| [mcp-bind-refresh-issuer](credentials.md#mcp-bind-refresh-issuer) | 1.0.2 | `v1.0.2:tools/mcp/auth/coordinator.py:127–139,346–414`; `v1.0.1:tools/mcp/auth/coordinator.py:127–139,346–414` |
| [cron-mail-disposition](cron.md#cron-mail-disposition) | 1.0.2 | `v1.0.2:cron/scheduler_tick.py:91–96,133–140`; `v1.0.2:gateway/warning_notifications.py:95ff` |
| [jobs-container](cron.md#jobs-container) | 1.0.2 | `v1.0.2:cron/jobs.py:1406–1442`; `v0.21.6:cron/jobs.py:1356-1450` |
| [jobs-repeat-completed](cron.md#jobs-repeat-completed) | 1.0.2 | `v1.0.2:cron/jobs.py:1443–1455`; `v0.21.6:cron/jobs.py:1412-1448` |
| [jobs-legacy-id](cron.md#jobs-legacy-id) | 1.0.2 | `v1.0.2:cron/jobs.py:2915-2932` |
| [jobs-schedule-object](cron.md#jobs-schedule-object) | 1.0.2 | `v1.0.2:cron/jobs.py:2924-2926` |
| [jobs-invalid-run-times](cron.md#jobs-invalid-run-times) | 1.0.2 | `v1.0.2:cron/jobs.py:2915–2932`; `v2026.9.7:cron/jobs.py:807-824,2650-2667` |
| [jobs-honor-pause](cron.md#jobs-honor-pause) | 1.0.2 | `v1.0.2:cron/jobs.py:3273–3310`; `v1.0.2:hermes_time.py:91-127,150-174` |
| [jobs-missing-next-slot](cron.md#jobs-missing-next-slot) | 1.0.2 | `v1.0.2:cron/jobs.py:3195`; `v0.22.6:cron/jobs_time.py:163-178` |
| [jobs-offset-reanchor](cron.md#jobs-offset-reanchor) | 1.0.2 | `v1.0.2:cron/jobs.py:3217–3221`; `v0.22.6:cron/jobs.py:3009-3032,3198-3224` |
| [jobs-expression-reanchor](cron.md#jobs-expression-reanchor) | 1.0.2 | `v1.0.2:cron/jobs.py:3229–3230`; `v1.0.2:cron/jobs.py:1108-1164,3076-3112` |
| [jobs-pause-legacy-bot-routines](cron.md#jobs-pause-legacy-bot-routines) | 1.0.2 | `v1.0.2:apps/desktop/src/plugins/hermes-bots/cron.tsx:75-148` |
| [jobs-scrub-retained-errors](cron.md#jobs-scrub-retained-errors) | 1.0.2 | `v1.0.2:agent/redact.py:1483`; `v1.0.0:agent/redact.py:1483ff` |
| [suggestions-list-envelope](cron.md#suggestions-list-envelope) | 1.0.2 | `v1.0.2:cron/suggestions.py:55-82,128,156,201` |
| [skills-import-sync-state](home-layout.md#skills-import-sync-state) | old only | `v2026.9.24:tools/skills_sync_client.py:259–290` |
| [checkpoints-archive-legacy](home-layout.md#checkpoints-archive-legacy) | 1.0.2 | `v2026.9.14:tools/checkpoint_manager.py:33–43,387–401` |
| [checkpoints-refresh-excludes](home-layout.md#checkpoints-refresh-excludes) | 1.0.2 | `v0.23.0:tools/checkpoint_manager.py:662–673` |
| [achievements-relocate-snapshot](home-layout.md#achievements-relocate-snapshot) | 1.0.2 | `v1.0.2:plugins/hermes-achievements/dashboard/plugin_api.py:150–174`; `v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164–181,214–224` |
| [achievements-relocate-checkpoint](home-layout.md#achievements-relocate-checkpoint) | 1.0.2 | `v1.0.2:plugins/hermes-achievements/dashboard/plugin_api.py:150–174`; `v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164–185,233–247` |
| [achievements-relocate-state](home-layout.md#achievements-relocate-state) | 1.0.2 | `v1.0.2:plugins/hermes-achievements/dashboard/plugin_api.py:150–174`; `v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164–174` |
| [desktop-lift-profile-plugins](home-layout.md#desktop-lift-profile-plugins) | 1.0.2 | `v1.0.2:apps/desktop/electron/desktop-plugins-root.ts:161–216`; `v0.23.4:apps/desktop/electron/desktop-plugins-root.ts:161–216` |
| [setup-adopt-named-profile](home-layout.md#setup-adopt-named-profile) | old only | `v2026.9.24:hermes_cli/setup_profile.py:52–78` |
| [setup-latch-returning-user](home-layout.md#setup-latch-returning-user) | old only | `v0.21.7:hermes_cli/setup_profile.py:146–188` |
| [nous-grandfather-welcome-guest](home-layout.md#nous-grandfather-welcome-guest) | old only | `v0.22.0:hermes_cli/welcome_trial.py:132–168` |
| [models-adopt-profile-ggufs](home-layout.md#models-adopt-profile-ggufs) | 1.0.2 | `v0.21.6:hermes_cli/local_runtime/bootstrap.py:92–133,402–419` |
| [sessions-stranded-lineage](state-backfills.md#sessions-stranded-lineage) | 1.0.2 | `v1.0.2:tui_gateway/methods_session.py:631–658,709` |
| [sessions-acp-cwd](state-backfills.md#sessions-acp-cwd) | 1.0.2 | `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:904–922` |
| [sessions-project-root](state-backfills.md#sessions-project-root) | 1.0.2 | `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:612–620` |
| [projects-session-repo-root](kanban.md#projects-session-repo-root) | 1.0.2 | `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:612–619` |
| [kanban-worker-source-retag](kanban.md#kanban-worker-source-retag) | old only | `v0.21.6:hermes_cli/kanban_db_dispatch.py:2718–2740,2926` |
| [sessions-kanban-worker-source](state-backfills.md#sessions-kanban-worker-source) | old only | `v1.0.2:persistence/sqlite/conversation/_store/core.py:199–219` |
| [messages-display-slots](state-backfills.md#messages-display-slots) | 1.0.2 | `v1.0.2:persistence/sqlite/conversation/_store/messages.py:1104–1140,1213–1278` |
| [kanban-notify-identity-fill](kanban.md#kanban-notify-identity-fill) | 1.0.2 | `v1.0.2:hermes_cli/kanban_db_notify.py:130–145` |
| [kanban-tui-subscription-reclaim](kanban.md#kanban-tui-subscription-reclaim) | 1.0.2 | `v1.0.2:tui_gateway/session_notifications.py:506–529,591–593`; `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:209–235,1535–1578` |
| [metrics-exported-body-compaction](other-stores.md#metrics-exported-body-compaction) | 1.0.2 | `v1.0.2:hermes_cli/observability/shared_metrics.py:786–793` |
| [metrics-daily-latch-keys](other-stores.md#metrics-daily-latch-keys) | 1.0.2 | `v1.0.2:hermes_cli/observability/shared_metrics.py:369–377` |

**No routine ID (keep separate from catalogue conversions).** Windows launcher/PATH migration copies and verifies binaries before altering the user PATH (`v1.0.2:hermes_cli/_install_repair.py:242–269`). The retired memory-provider installation requires catalog/release assets and leaves home config/data unchanged (`v1.0.2:hermes_cli/source_build.py:296–310`). One-time adoption of an unstamped blessed checkout writes installation metadata, not home data (`v1.0.2:hermes_cli/post_update.py:207–246`). Elevated Windows ACL restoration is a host repair (`v1.0.2:hermes_cli/update_cmd_maint.py:1232–1233`; `v1.0.2:hermes_cli/update_windows_acl.py:9–33`). Cron job/prompt snapshot restoration is a loss-recovery safety net, distinct from protected model restoration (`v1.0.2:hermes_cli/update_cmd_config.py:83–125,279`). Pre-floor v16/v18/v20/v22/v23/v25 ladder bodies are not six extra tool steps (`v1.0.2:persistence/sqlite/_schema.py:1222–1263`; DESIGN.md:287–292). FTS opt-in storage optimization is explicitly *not* an automatic layout conversion (`v1.0.2:persistence/sqlite/_schema.py:1324–1346`).

## 3. Differences at earlier releases

| Anchor | Evidence and consequence |
|---|---|
| `v2026.8.3` (floor, not a migration target) | Inline FTS layout write **before** main version and unique-title conflict repair (`v2026.8.3:hermes_state_schema.py:908–962`); profile env backfill already runs in update (`v2026.8.3:hermes_cli/update_cmd.py:4423`). Do not project later UID/routing/retag steps backwards. |
| `v2026.9.7` | Filtered trigram then layout stamp then main version (`v2026.9.7:hermes_state_schema.py:919–961`); title and FTS initialization follow the ladder (857–861); bounded-tool triggers then ensure base/trigram, optional CJK, narrow broad updates (1020–1056). Update sync then config (`v2026.9.7:hermes_cli/update_cmd_maint.py:905,1017–1021`). |
| `v0.22.0` | UID before schema publication, pre-init FTS layout still inside ladder (`v0.22.0:hermes_state_schema.py:1000–1007,1062–1111,1172–1217`). Rung 41 writes SOUL inline (`v0.22.0:hermes_cli/config_migrations.py:537–550`); skills, config, multiplex summary (`v0.22.0:hermes_cli/update_cmd_maint.py:1061–1075`). |
| `v0.23.2` | Already the *modern* post-init FTS layout, before the storage-package move. CJK drop, reconcile, routing/usage PK, reset/delegate repair, deferred DDL; UID before version; title then FTS init/stamp (`v0.23.2:hermes_state_schema.py:962–997,1034–1044,1141–1173`). Maintenance skills, config, default plugins, multiplex (`v0.23.2:hermes_cli/update_cmd_maint.py:1062–1081`). A moved module is not a reversed edge. Cron pre-dispatch housekeeping precedes the due scan (v0.23.2:cron/scheduler_tick.py:125–132); gateway adoption precedes local restoration (v0.23.2:gateway/session_authority.py:1488–1511). |

**All-tag boundary check.** For every tag in data order, inspected `git show TAG:hermes_state_schema.py` (from 0.23.3: `persistence/sqlite/_schema.py`), `git show TAG:hermes_cli/config_migrations.py`, and `git show TAG:gateway/session_persistence.py` where present. The first call to `_stamp_settled_fts_layout` after init is at 0.22.3; `_defer(lambda: _clean_legacy_souls` and `_cold_load_unlocked` first appear at 1.0.1. The floor is evidence of execution, not a 33rd target. Older cron due-scan entry points: `v2026.8.3:cron/scheduler.py:4159`, `v2026.9.7:cron/scheduler.py:3787`, `v0.22.0:cron/scheduler_tick.py:115`, `v0.23.2:cron/scheduler_tick.py:132`. No relative order follows from an entry point simply moving files.

**Offline no-write order edges.** `reset-reopen` does not run before `route-load`; a tagged START that selects a reopen stamps that parent's children **inside** its reopen, before clearing the reason (`v2026.8.13:gateway/session.py:1425–1461,2054`, `v1.0.2:gateway/session_persistence.py:902–950`). `acp-cwd < project-roots` remains in the reference order but has no observable offline effect: only a live writable refresh uses Git (`v1.0.2:tui_gateway/methods_projects.py:312–337`). The `worker-retag` position likewise authorizes no offline sweep. No pass order/membership change.

**Other store opens at the same anchors.** Absence of a rung is not a reversal, and the constructors do not imply an execution order across processes.

| Open | Floor → 0.21.1 → 0.22.0 → 0.23.2 → 1.0.2 |
|---|---|
| Kanban board | Optional-column work, running-run synthesis, event rename, ID rebuild already have that order at `v2026.8.3:hermes_cli/kanban_db.py:2253,2526–2596`. The helper calls bracket the rename at `v2026.9.7:hermes_cli/kanban_db_connect.py:904–915`, `v0.22.0:hermes_cli/kanban_db_connect.py:986–997`, `v0.23.2:hermes_cli/kanban_db_connect.py:985–996`, `v1.0.2:hermes_cli/kanban_db_connect.py:1015–1029`. Later first-add fills belong inside the declaration loop. |
| Credential pool | Floor reads raw rows, detects borrowed payload and auth shape, then branches on custom versus ordinary seeds (`v2026.8.3:agent/credential_pool.py:2960–3004`). Fork consolidation precedes the read at `v2026.9.7:agent/credential_pool.py:2712–2747`, `v0.22.0:agent/credential_pool.py:3064–3101`, `v0.23.2:agent/credential_pool.py:2892–2929`, `v1.0.2:agent/credential_pool.py:2778–2816`. Probing whether rows need stripping isn't a destructive projection of the raw input. |
| Cron / API | Execution initializers: `v2026.8.3:cron/executions.py:27–32`, `v2026.9.7:cron/executions.py:36–40`, `v0.22.0:cron/executions.py:44–56`, `v0.23.2:cron/executions.py:62–83`, `v1.0.2:cron/executions.py:69–112`. Newer widen isn't a predecessor for targets that never carried it. API replay then admission settlement already matches the latest constructor at `v0.23.2:gateway/platforms/api_server_response_store.py:93–94`; see other-stores §5 for introduction. |
| Shared metrics | At floor `telemetry_state` CREATE, check version, declare counter/outbox, finally stamp; no v1→v2 migration (`v2026.8.3:hermes_cli/observability/shared_metrics.py:197–256`). Compare the v1 migration between bootstrap table and final schema at `v2026.9.7:hermes_cli/observability/shared_metrics.py:323ff`, `v0.22.0:hermes_cli/observability/shared_metrics.py:503ff`, `v0.23.2:hermes_cli/observability/shared_metrics.py:529ff`, `v1.0.2:hermes_cli/observability/shared_metrics.py:547–582`. |

## 4. Constraints

Edges are between **logical slots**, with the release/branch qualifications in §§6–7. `area-order` includes chosen ties from the area's §4, not a cross-process barrier. The table uses adjacent edges per area (transitive closure supplies the rest); data and same-datum rows retain the reason even when an area edge implies them. Order between unrelated IDs in §5 is not a further hard edge. Do not interpret A→B for coincident operations as permission to execute the write twice.

| before | after | kind | evidence |
|---|---|---|---|
| config-backups-relocate | config-backups-permissions | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-backups-permissions | config-first-stamp | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-first-stamp | config-rung-12 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-12 | config-rung-13 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-13 | config-rung-14 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-14 | config-rung-15 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-15 | config-rung-16 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-16 | config-rung-17 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-17 | config-rung-21 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-21 | config-rung-23 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-23 | config-rung-25 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-25 | config-rung-29 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-29 | config-rung-31 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-31 | config-rung-32 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-32 | config-rung-33 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-33 | config-rung-34 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-34 | config-rung-35 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-35 | config-rung-36 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-36 | config-rung-37 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-37 | config-rung-38 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-38 | config-rung-39 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-39 | config-rung-40 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-40 | config-rung-41 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-41 | config-rung-42 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-42 | config-rung-43 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-43 | config-rung-44 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-44 | config-rung-45 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-45 | config-rung-46 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-46 | config-rung-47 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-47 | config-rung-48 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-48 | config-rung-49 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-49 | config-rung-50 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-50 | config-rung-51 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-51 | config-rung-52 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-52 | config-rung-53 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-53 | config-rung-54 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-54 | config-rung-55 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-55 | config-rung-56 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-56 | config-rung-57 | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-rung-57 | config-mcp-disable-suspicious | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-mcp-disable-suspicious | config-stamp-advance | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-stamp-advance | config-turns-canonicalize | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-turns-canonicalize | config-model-canonicalize | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| config-model-canonicalize | config-model-snapshot-restore | area-order | [config §4](config.md#4-order-within-the-area); applicable variant in §3 |
| dotenv-seed-profile | dotenv-normalize-lines | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| dotenv-normalize-lines | dotenv-repair-encoding | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| dotenv-repair-encoding | auth-normalize-envelope | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| auth-normalize-envelope | auth-normalize-nous-url | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| auth-normalize-nous-url | auth-normalize-suppression | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| auth-normalize-suppression | pool-merge-custom-key | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| pool-merge-custom-key | oauth-consolidate-forks | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| oauth-consolidate-forks | pool-normalize-auth-type | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| pool-normalize-auth-type | pool-strip-borrowed-secrets | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| pool-strip-borrowed-secrets | pool-reconcile-seeds | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| pool-reconcile-seeds | pool-seed-custom | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| pool-seed-custom | pool-prune-borrowed-grants | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| pool-prune-borrowed-grants | pool-normalize-priorities | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| pool-normalize-priorities | pool-bind-custom-address | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| pool-bind-custom-address | pairing-merge-directories | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| pairing-merge-directories | mcp-capture-client-evidence | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| mcp-capture-client-evidence | mcp-normalize-client-method | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| mcp-normalize-client-method | mcp-bind-refresh-issuer | area-order | [credentials §4](credentials.md#4-order-within-the-area); applicable variant in §3 |
| executions-widen-status | executions-declared-schema | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| executions-declared-schema | executions-handoff-columns | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| executions-handoff-columns | executions-delivery-outcome | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| executions-delivery-outcome | executions-occurrence-column | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| executions-occurrence-column | executions-progress-column | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| executions-progress-column | deliveries-widen-status | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| deliveries-widen-status | delivery-tombstones-widen-status | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| delivery-tombstones-widen-status | deliveries-declared-schema | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| deliveries-declared-schema | notepad-declared-schema | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| notepad-declared-schema | cron-mail-disposition | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| cron-mail-disposition | jobs-container | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| jobs-container | jobs-repeat-completed | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| jobs-repeat-completed | jobs-legacy-id | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| jobs-legacy-id | jobs-schedule-object | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| jobs-schedule-object | jobs-invalid-run-times | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| jobs-invalid-run-times | jobs-honor-pause | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| jobs-honor-pause | jobs-missing-next-slot | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| jobs-missing-next-slot | jobs-offset-reanchor | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| jobs-offset-reanchor | jobs-expression-reanchor | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| jobs-expression-reanchor | jobs-pause-legacy-bot-routines | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| jobs-pause-legacy-bot-routines | jobs-scrub-retained-errors | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| jobs-scrub-retained-errors | suggestions-list-envelope | area-order | [cron §4](cron.md#4-order-within-the-area); applicable variant in §3 |
| multiplex-consume-notice | state-gateway-declarations | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| state-gateway-declarations | routing-heal-primary-key | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| routing-heal-primary-key | gateway-seed-container-intent | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| gateway-seed-container-intent | gateway-persist-run-intent | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| gateway-persist-run-intent | multiplex-persist-default | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| multiplex-persist-default | pairing-merge-directories | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| pairing-merge-directories | routing-import-mirror | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| routing-import-mirror | routing-normalize-entry | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| routing-normalize-entry | local-adopt-untracked-compression | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| local-adopt-untracked-compression | routing-restore-origin | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| routing-restore-origin | routing-restore-captured-owner | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| routing-restore-captured-owner | routing-heal-ended-peer | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| routing-heal-ended-peer | routing-strip-retired-mirror | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| routing-strip-retired-mirror | routing-adopt-slack-peer | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| routing-adopt-slack-peer | telegram-topics-v2 | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| telegram-topics-v2 | telegram-topics-v3 | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| telegram-topics-v3 | delivery-add-adapter-profile | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| delivery-add-adapter-profile | rooms-reconcile-authority | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| rooms-reconcile-authority | rooms-import-pre-isolation | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| rooms-import-pre-isolation | rooms-handoff-standalone | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| rooms-handoff-standalone | rooms-driver-schema | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| rooms-driver-schema | rooms-replica-schema | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| rooms-replica-schema | rooms-policy-schema | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| rooms-policy-schema | rooms-policy-replay | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| rooms-policy-replay | rooms-attachment-schema | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| rooms-attachment-schema | rooms-work-source-schema | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| rooms-work-source-schema | rooms-work-pending-schema | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| rooms-work-pending-schema | rooms-work-authority-v3 | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| rooms-work-authority-v3 | rooms-adopt-legacy-authority | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| rooms-adopt-legacy-authority | local-adopt-legacy-session | area-order | [gateway §4](gateway.md#4-order-within-the-area); applicable variant in §3 |
| left-core-preserve-scope | left-core-record-existing-install | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| left-core-record-existing-install | plugins-nest-catalog-record | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| plugins-nest-catalog-record | skills-clean-bundled-provenance | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| skills-clean-bundled-provenance | relay-remove-legacy-enable | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| relay-remove-legacy-enable | left-core-record-split-use | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| left-core-record-split-use | soul-remove-bot-protocol | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| soul-remove-bot-protocol | plugins-record-settled-defaults | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| plugins-record-settled-defaults | relay-convert-exporters | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| relay-convert-exporters | soul-replace-stock | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| soul-replace-stock | skills-import-sync-state | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| skills-import-sync-state | checkpoints-archive-legacy | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| checkpoints-archive-legacy | checkpoints-refresh-excludes | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| checkpoints-refresh-excludes | achievements-relocate-snapshot | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| achievements-relocate-snapshot | achievements-relocate-checkpoint | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| achievements-relocate-checkpoint | achievements-relocate-state | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| achievements-relocate-state | desktop-lift-profile-plugins | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| desktop-lift-profile-plugins | setup-adopt-named-profile | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| setup-adopt-named-profile | setup-latch-returning-user | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| setup-latch-returning-user | nous-grandfather-welcome-guest | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| nous-grandfather-welcome-guest | models-adopt-profile-ggufs | area-order | [home-layout §4](home-layout.md#4-order-within-the-area); applicable variant in §3 |
| kanban-declared-schema | kanban-copy-failure-count | area-order | [kanban §4](kanban.md#4-order-within-the-area); applicable variant in §3 |
| kanban-copy-failure-count | kanban-copy-failure-error | area-order | [kanban §4](kanban.md#4-order-within-the-area); applicable variant in §3 |
| kanban-copy-failure-error | kanban-scheduled-deadlines | area-order | [kanban §4](kanban.md#4-order-within-the-area); applicable variant in §3 |
| kanban-scheduled-deadlines | kanban-notify-delivery-mode | area-order | [kanban §4](kanban.md#4-order-within-the-area); applicable variant in §3 |
| kanban-notify-delivery-mode | kanban-synthesize-running-run | area-order | [kanban §4](kanban.md#4-order-within-the-area); applicable variant in §3 |
| kanban-synthesize-running-run | kanban-event-kind-rename | area-order | [kanban §4](kanban.md#4-order-within-the-area); applicable variant in §3 |
| kanban-event-kind-rename | kanban-rebuild-drifted-ids | area-order | [kanban §4](kanban.md#4-order-within-the-area); applicable variant in §3 |
| kanban-rebuild-drifted-ids | kanban-non-heartbeat-index | area-order | [kanban §4](kanban.md#4-order-within-the-area); applicable variant in §3 |
| kanban-non-heartbeat-index | projects-declared-schema | area-order | [kanban §4](kanban.md#4-order-within-the-area); applicable variant in §3 |
| projects-declared-schema | projects-session-repo-root | area-order | [kanban §4](kanban.md#4-order-within-the-area); applicable variant in §3 |
| projects-session-repo-root | kanban-worker-source-retag | area-order | [kanban §4](kanban.md#4-order-within-the-area); applicable variant in §3 |
| kanban-worker-source-retag | kanban-notify-identity-fill | area-order | [kanban §4](kanban.md#4-order-within-the-area); applicable variant in §3 |
| kanban-notify-identity-fill | kanban-tui-subscription-reclaim | area-order | [kanban §4](kanban.md#4-order-within-the-area); applicable variant in §3 |
| response-schema | response-replay-settlement | area-order | [other-stores §4](other-stores.md#4-order-within-the-area); applicable variant in §3 |
| response-replay-settlement | response-admission-settlement | area-order | [other-stores §4](other-stores.md#4-order-within-the-area); applicable variant in §3 |
| response-admission-settlement | runs-idempotency-schema | area-order | [other-stores §4](other-stores.md#4-order-within-the-area); applicable variant in §3 |
| runs-idempotency-schema | verification-schema | area-order | [other-stores §4](other-stores.md#4-order-within-the-area); applicable variant in §3 |
| verification-schema | discord-recovery-schema | area-order | [other-stores §4](other-stores.md#4-order-within-the-area); applicable variant in §3 |
| discord-recovery-schema | holographic-schema | area-order | [other-stores §4](other-stores.md#4-order-within-the-area); applicable variant in §3 |
| holographic-schema | retaindb-queue-schema | area-order | [other-stores §4](other-stores.md#4-order-within-the-area); applicable variant in §3 |
| retaindb-queue-schema | metrics-counter-resource-key | area-order | [other-stores §4](other-stores.md#4-order-within-the-area); applicable variant in §3 |
| metrics-counter-resource-key | metrics-schema | area-order | [other-stores §4](other-stores.md#4-order-within-the-area); applicable variant in §3 |
| metrics-schema | metrics-exported-body-compaction | area-order | [other-stores §4](other-stores.md#4-order-within-the-area); applicable variant in §3 |
| metrics-exported-body-compaction | metrics-daily-latch-keys | area-order | [other-stores §4](other-stores.md#4-order-within-the-area); applicable variant in §3 |
| sessions-reset-delegate-heal | messages-null-active | area-order | [state-backfills §4](state-backfills.md#4-order-within-the-area); applicable variant in §3 |
| messages-null-active | messages-uid-backfill | area-order | [state-backfills §4](state-backfills.md#4-order-within-the-area); applicable variant in §3 |
| messages-uid-backfill | sessions-duplicate-titles | area-order | [state-backfills §4](state-backfills.md#4-order-within-the-area); applicable variant in §3 |
| sessions-duplicate-titles | messages-refusal-tail | area-order | [state-backfills §4](state-backfills.md#4-order-within-the-area); applicable variant in §3 |
| messages-refusal-tail | sessions-owner-profile | area-order | [state-backfills §4](state-backfills.md#4-order-within-the-area); applicable variant in §3 |
| sessions-owner-profile | sessions-compression-source | area-order | [state-backfills §4](state-backfills.md#4-order-within-the-area); applicable variant in §3 |
| sessions-compression-source | sessions-compression-receipt | area-order | [state-backfills §4](state-backfills.md#4-order-within-the-area); applicable variant in §3 |
| sessions-compression-receipt | sessions-reset-child-marker | area-order | [state-backfills §4](state-backfills.md#4-order-within-the-area); applicable variant in §3 |
| sessions-reset-child-marker | sessions-captured-route | area-order | [state-backfills §4](state-backfills.md#4-order-within-the-area); applicable variant in §3 |
| sessions-captured-route | sessions-stranded-lineage | area-order | [state-backfills §4](state-backfills.md#4-order-within-the-area); applicable variant in §3 |
| sessions-stranded-lineage | sessions-acp-cwd | area-order | [state-backfills §4](state-backfills.md#4-order-within-the-area); applicable variant in §3 |
| sessions-acp-cwd | sessions-project-root | area-order | Retained ordering, no offline write/effect from `project-roots`; writable refresh may read ACP-promoted cwd later. |
| sessions-project-root | sessions-kanban-worker-source | area-order | [state-backfills §4](state-backfills.md#4-order-within-the-area); applicable variant in §3 |
| sessions-kanban-worker-source | messages-display-slots | area-order | [state-backfills §4](state-backfills.md#4-order-within-the-area); applicable variant in §3 |
| fts-retire-cjk | fts-filter-trigram-sessions | area-order | [state-fts §4](state-fts.md#4-order-within-the-area); applicable variant in §3 |
| fts-filter-trigram-sessions | fts-bound-tool-output | area-order | [state-fts §4](state-fts.md#4-order-within-the-area); applicable variant in §3 |
| fts-bound-tool-output | fts-align-word-source | area-order | [state-fts §4](state-fts.md#4-order-within-the-area); applicable variant in §3 |
| fts-align-word-source | fts-reconcile-search-schema | area-order | [state-fts §4](state-fts.md#4-order-within-the-area); applicable variant in §3 |
| fts-reconcile-search-schema | fts-reconcile-cjk | area-order | [state-fts §4](state-fts.md#4-order-within-the-area); applicable variant in §3 |
| fts-reconcile-cjk | fts-narrow-update-triggers | area-order | [state-fts §4](state-fts.md#4-order-within-the-area); applicable variant in §3 |
| fts-narrow-update-triggers | fts-stamp-layout | area-order | [state-fts §4](state-fts.md#4-order-within-the-area); applicable variant in §3 |
| fts-stamp-layout | fts-finish-rebuild | area-order | [state-fts §4](state-fts.md#4-order-within-the-area); applicable variant in §3 |
| fts-finish-rebuild | fts-finish-cjk-rebuild | area-order | [state-fts §4](state-fts.md#4-order-within-the-area); applicable variant in §3 |
| state-file-mode | state-journal-mode | area-order | [state-schema §4](state-schema.md#4-order-within-the-area); applicable variant in §3 |
| state-journal-mode | state-declared-schema | area-order | [state-schema §4](state-schema.md#4-order-within-the-area); applicable variant in §3 |
| state-declared-schema | state-usage-primary-key | area-order | [state-schema §4](state-schema.md#4-order-within-the-area); applicable variant in §3 |
| state-usage-primary-key | state-fresh-version | area-order | [state-schema §4](state-schema.md#4-order-within-the-area); applicable variant in §3 |
| state-fresh-version | state-rung-33 | area-order | [state-schema §4](state-schema.md#4-order-within-the-area); applicable variant in §3 |
| state-rung-33 | state-rung-34 | area-order | [state-schema §4](state-schema.md#4-order-within-the-area); applicable variant in §3 |
| state-rung-34 | state-rung-35 | area-order | [state-schema §4](state-schema.md#4-order-within-the-area); applicable variant in §3 |
| state-rung-35 | state-rung-30 | area-order | [state-schema §4](state-schema.md#4-order-within-the-area); applicable variant in §3 |
| state-rung-30 | state-version-advance | area-order | [state-schema §4](state-schema.md#4-order-within-the-area); applicable variant in §3 |
| state-version-advance | state-title-unique | area-order | [state-schema §4](state-schema.md#4-order-within-the-area); applicable variant in §3 |
| state-title-unique | state-file-generation | area-order | [state-schema §4](state-schema.md#4-order-within-the-area); applicable variant in §3 |
| plugins-nest-catalog-record | skills-clean-bundled-provenance | hermes-sequence | v1.0.2:hermes_cli/update_cmd_maint.py:1082–1099,1290–1302 |
| skills-clean-bundled-provenance | dotenv-seed-profile | hermes-sequence | v1.0.2:hermes_cli/update_cmd_maint.py:1082–1099,1290–1302 |
| dotenv-seed-profile | config-rung-57 | hermes-sequence | v1.0.2:hermes_cli/update_cmd_maint.py:1082–1099,1290–1302 |
| config-model-snapshot-restore | plugins-record-settled-defaults | hermes-sequence | v1.0.2:hermes_cli/update_cmd_maint.py:1196–1204,1300–1319; v1.0.2:hermes_cli/update_cmd_config.py:279 |
| plugins-record-settled-defaults | multiplex-consume-notice | hermes-sequence | v1.0.2:hermes_cli/update_cmd_maint.py:1196–1204,1300–1319; v1.0.2:hermes_cli/update_cmd_config.py:279 |
| multiplex-consume-notice | relay-convert-exporters | hermes-sequence | v1.0.2:hermes_cli/update_cmd_maint.py:1196–1204,1300–1319; v1.0.2:hermes_cli/update_cmd_config.py:279 |
| config-mcp-disable-suspicious | soul-remove-bot-protocol | hermes-sequence | v1.0.2:hermes_cli/config.py:1206–1214; v1.0.2:hermes_cli/config_migrations.py:607–627 |
| soul-remove-bot-protocol | config-stamp-advance | hermes-sequence | v1.0.2:hermes_cli/config.py:1206–1214; v1.0.2:hermes_cli/config_migrations.py:607–627 |
| state-gateway-declarations | fts-retire-cjk | hermes-sequence | v1.0.2:persistence/sqlite/_schema.py:1084–1134 (declaration ID denotes base only here) |
| fts-retire-cjk | routing-heal-primary-key | hermes-sequence | v1.0.2:persistence/sqlite/_schema.py:1084–1134 (declaration ID denotes base only here) |
| routing-heal-primary-key | state-usage-primary-key | hermes-sequence | v1.0.2:persistence/sqlite/_schema.py:1084–1134 (declaration ID denotes base only here) |
| state-usage-primary-key | sessions-reset-delegate-heal | hermes-sequence | v1.0.2:persistence/sqlite/_schema.py:1084–1134 (declaration ID denotes base only here) |
| sessions-reset-delegate-heal | messages-null-active | hermes-sequence | v1.0.2:persistence/sqlite/_schema.py:1084–1134 (declaration ID denotes base only here) |
| messages-null-active | state-fresh-version | hermes-sequence | v1.0.2:persistence/sqlite/_schema.py:1133–1160 (fresh branch) |
| messages-null-active | state-rung-33 | hermes-sequence | v1.0.2:persistence/sqlite/_schema.py:1133–1160,1264–1322 (existing branch) |
| state-rung-33 | state-rung-34 | hermes-sequence | v1.0.2:persistence/sqlite/_schema.py:1133–1160,1264–1322 (existing branch) |
| state-rung-34 | state-rung-35 | hermes-sequence | v1.0.2:persistence/sqlite/_schema.py:1133–1160,1264–1322 (existing branch) |
| state-rung-35 | messages-uid-backfill | hermes-sequence | v1.0.2:persistence/sqlite/_schema.py:1133–1160,1264–1322 (existing branch) |
| messages-uid-backfill | state-rung-30 | hermes-sequence | v1.0.2:persistence/sqlite/_schema.py:1133–1160,1264–1322 (existing branch) |
| fts-filter-trigram-sessions | state-version-advance | hermes-sequence | v1.0.2:persistence/sqlite/_schema.py:1160–1165,1318–1348,1417–1480 |
| state-version-advance | sessions-duplicate-titles | hermes-sequence | v1.0.2:persistence/sqlite/_schema.py:1160–1165,1318–1348,1417–1480 |
| sessions-duplicate-titles | state-title-unique | hermes-sequence | v1.0.2:persistence/sqlite/_schema.py:1160–1165,1318–1348,1417–1480 |
| state-title-unique | fts-align-word-source | hermes-sequence | v1.0.2:persistence/sqlite/_schema.py:1160–1165,1318–1348,1417–1480 |
| fts-stamp-layout | messages-refusal-tail | hermes-sequence | v1.0.2:persistence/sqlite/_schema.py:1162–1168; v1.0.2:persistence/sqlite/_holder.py:450–471,577–579 |
| messages-refusal-tail | state-file-generation | hermes-sequence | v1.0.2:persistence/sqlite/_schema.py:1162–1168; v1.0.2:persistence/sqlite/_holder.py:450–471,577–579 |
| dotenv-seed-profile | dotenv-normalize-lines | data-dependency | credentials.md §4; config.md §1 (.env assignment rewrite); v1.0.2:hermes_cli/config.py:1182–1207 |
| dotenv-normalize-lines | config-rung-13 | data-dependency | credentials.md §4; config.md §1 (.env assignment rewrite); v1.0.2:hermes_cli/config.py:1182–1207 |
| left-core-preserve-scope | left-core-record-existing-install | same-datum | v1.0.2:hermes_cli/left_core_migration/migrate.py:273–326,515–549; same raw preimage |
| config-rung-38 | relay-remove-legacy-enable | same-datum | v1.0.2:hermes_cli/config_migrations.py:560–602; one mutation, two IDs |
| relay-remove-legacy-enable | config-rung-39 | same-datum | v1.0.2:hermes_cli/config_migrations.py:560–602; one mutation, two IDs |
| config-rung-55 | left-core-record-split-use | same-datum | v1.0.2:hermes_cli/config_migrations.py:851–854; also runs within #52, see §7 |
| left-core-record-split-use | config-rung-56 | same-datum | v1.0.2:hermes_cli/config_migrations.py:851–854; also runs within #52, see §7 |
| config-model-snapshot-restore | gateway-seed-container-intent | data-dependency | gateway.md §3 gateway-seed-container-intent (reads home configuration); v1.0.2:hermes_cli/update_cmd_maint.py:1300–1319 |
| config-stamp-advance | pool-reconcile-seeds | data-dependency | credentials.md §3 pool-reconcile-seeds: target configured provider/endpoint and persisted owner env |
| routing-import-mirror | routing-normalize-entry | data-dependency | v1.0.2:gateway/session_persistence.py:773–785,821–866 (normalize each materialized entry) |
| state-declared-schema | messages-uid-backfill | data-dependency | v1.0.2:persistence/sqlite/_schema.py:1095–1168,1264–1348; state-backfills.md §4 column concordance |
| state-declared-schema | messages-null-active | data-dependency | v1.0.2:persistence/sqlite/_schema.py:1095–1168,1264–1348; state-backfills.md §4 column concordance |
| state-declared-schema | messages-refusal-tail | data-dependency | v1.0.2:persistence/sqlite/_schema.py:1095–1168,1264–1348; state-backfills.md §4 column concordance |
| state-declared-schema | sessions-owner-profile | data-dependency | v1.0.2:persistence/sqlite/_schema.py:1095–1168,1264–1348; state-backfills.md §4 column concordance |
| state-declared-schema | sessions-project-root | data-dependency | v1.0.2:persistence/sqlite/_schema.py:1095–1168,1264–1348; state-backfills.md §4 column concordance |
| state-declared-schema | messages-display-slots | data-dependency | v1.0.2:persistence/sqlite/_schema.py:1095–1168,1264–1348; state-backfills.md §4 column concordance |
| state-declared-schema | state-rung-34 | data-dependency | v1.0.2:persistence/sqlite/_schema.py:1095–1168,1264–1348; state-backfills.md §4 column concordance |
| state-declared-schema | sessions-reset-delegate-heal | data-dependency | v1.0.2:persistence/sqlite/_schema.py:1095–1168,1264–1348; state-backfills.md §4 column concordance |
| state-rung-33 | kanban-tui-subscription-reclaim | data-dependency | v1.0.2:persistence/sqlite/_schema.py:1096–1101,1264–1315; v1.0.2:tui_gateway/session_notifications.py:506–529,591–593 (all candidate homes) |
| state-rung-35 | kanban-tui-subscription-reclaim | data-dependency | v1.0.2:persistence/sqlite/_schema.py:1096–1101,1264–1315; v1.0.2:tui_gateway/session_notifications.py:506–529,591–593 (all candidate homes) |
| sessions-reset-delegate-heal | kanban-tui-subscription-reclaim | data-dependency | v1.0.2:persistence/sqlite/_schema.py:1096–1101,1264–1315; v1.0.2:tui_gateway/session_notifications.py:506–529,591–593 (all candidate homes) |
| state-rung-34 | routing-restore-captured-owner | data-dependency | v1.0.2:persistence/sqlite/_schema.py:1282–1307; v1.0.2:gateway/session_recovery.py:38–94 |
| state-declared-schema | response-admission-settlement | data-dependency | v1.0.2:gateway/platforms/api_server_response_store.py:90–95,165ff; same-home state receipts |
| state-declared-schema | projects-session-repo-root | data-dependency | v1.0.2:tui_gateway/methods_projects.py:301–339; v1.0.2:persistence/sqlite/conversation/_store/sessions.py:612–620 (state.db cwd/git_repo_root columns, **not** a registry join) |
| sessions-project-root | projects-session-repo-root | same-datum | v1.0.2:tui_gateway/methods_projects.py:301–339; v1.0.2:persistence/sqlite/conversation/_store/sessions.py:612–620; same UPDATE, consume one mapping |
| executions-widen-status | executions-declared-schema | same-datum | v1.0.2:cron/executions.py:69–140; old indexes disappear with the renamed table |
| deliveries-widen-status | deliveries-declared-schema | same-datum | v1.0.2:cron/delivery_queue.py:89–136; rebuild before final indexes |
| sessions-duplicate-titles | state-title-unique | same-datum | v1.0.2:persistence/sqlite/_schema.py:1417–1462: successful retry after conflict; initial attempt is earlier |
| state-rung-30 | fts-filter-trigram-sessions | same-datum | v1.0.2:persistence/sqlite/_schema.py:1318–1322: same call, not two rebuilds |
| routing-restore-captured-owner | sessions-captured-route | same-datum | v1.0.2:gateway/session_recovery.py:38–94; one transaction, not two recoveries |
| kanban-worker-source-retag | sessions-kanban-worker-source | same-datum | kanban.md and state-backfills.md §3: same historical state.db retag, no second write |
| sessions-owner-profile | sessions-compression-source | data-dependency | v1.0.2:gateway/session_authority.py:1885–1892; gateway/session_local_adoption.py:73–80 |
| sessions-compression-source | local-adopt-untracked-compression | data-dependency | v1.0.2:gateway/session_authority.py:1885–1892; gateway/session_local_adoption.py:73–80 |
| local-adopt-untracked-compression | gateway-forget-finished-closes | data-dependency | v1.0.2:gateway/session_local_startup.py:125–131 |
| local-adopt-untracked-compression | routing-restore-captured-owner | data-dependency | gateway.md §4: restore binding against the settled tip; v1.0.2:gateway/session_local_adoption.py:73–80 |
| config-rung-52 | plugins-record-settled-defaults | data-dependency | [home-layout §3](home-layout.md#plugins-record-settled-defaults); [config §3](config.md#config-rung-52) |
| dotenv-normalize-lines | relay-convert-exporters | data-dependency | [home-layout §3](home-layout.md#relay-convert-exporters); [credentials §3](credentials.md#dotenv-normalize-lines) |
| kanban-declared-schema | kanban-tui-subscription-reclaim | data-dependency | [kanban §3](kanban.md#kanban-tui-subscription-reclaim); [kanban §3](kanban.md#kanban-declared-schema) |
| routing-heal-primary-key | routing-import-mirror | data-dependency | [gateway §3](gateway.md#routing-import-mirror); [gateway §3](gateway.md#routing-heal-primary-key) |
| sessions-compression-receipt | local-adopt-untracked-compression | same-datum | v1.0.2:gateway/session_local_adoption.py:26–76; shared verified receipt transaction |
| executions-delivery-outcome | cron-mail-disposition | data-dependency | v1.0.2:cron/executions.py:106; v1.0.0:cron/bot_chat_legacy.py:138–162 (suppressed mail with execution ID) |
| config-model-snapshot-restore | cron-mail-disposition | data-dependency | v2026.9.21:cron/bot_chat_delivery.py:38–57,96–124 (target warning policy) |
| routing-normalize-entry | routing-restore-origin | hermes-sequence | v1.0.2:gateway/session_persistence.py:435–438 (decoded entries in loaded snapshot) |
| state-rung-33 | state-rung-34 | data-dependency | v1.0.2:persistence/sqlite/_schema.py:1272–1281,1296–1306 (delegate marker excludes handoff adoption) |
| state-journal-mode | state-gateway-declarations | hermes-sequence | v1.0.2:persistence/sqlite/_holder.py:550–579; v1.0.2:persistence/sqlite/_schema.py:1084 |

## 5. Total order

```
left-core-preserve-scope
left-core-record-existing-install
plugins-nest-catalog-record
skills-clean-bundled-provenance
config-backups-relocate
config-backups-permissions
dotenv-seed-profile
config-first-stamp
dotenv-normalize-lines
config-rung-12
config-rung-13
config-rung-14
config-rung-15
config-rung-16
config-rung-17
config-rung-21
config-rung-23
config-rung-25
config-rung-29
config-rung-31
config-rung-32
config-rung-33
config-rung-34
config-rung-35
config-rung-36
config-rung-37
config-rung-38
relay-remove-legacy-enable
config-rung-39
config-rung-40
config-rung-41
config-rung-42
config-rung-43
config-rung-44
config-rung-45
config-rung-46
config-rung-47
config-rung-48
config-rung-49
config-rung-50
config-rung-51
config-rung-52
config-rung-53
config-rung-54
config-rung-55
left-core-record-split-use
config-rung-56
config-rung-57
config-mcp-disable-suspicious
soul-remove-bot-protocol
config-stamp-advance
config-turns-canonicalize
config-model-canonicalize
config-model-snapshot-restore
plugins-record-settled-defaults
multiplex-consume-notice
relay-convert-exporters
soul-replace-stock
dotenv-repair-encoding
auth-normalize-envelope
auth-normalize-nous-url
auth-normalize-suppression
pool-merge-custom-key
oauth-consolidate-forks
pool-normalize-auth-type
pool-strip-borrowed-secrets
pool-reconcile-seeds
pool-seed-custom
pool-prune-borrowed-grants
pool-normalize-priorities
pool-bind-custom-address
state-file-mode
state-journal-mode
state-declared-schema
state-gateway-declarations
fts-retire-cjk
routing-heal-primary-key
state-usage-primary-key
sessions-reset-delegate-heal
messages-null-active
state-fresh-version
state-rung-33
state-rung-34
state-rung-35
messages-uid-backfill
state-rung-30
fts-filter-trigram-sessions
state-version-advance
sessions-duplicate-titles
state-title-unique
fts-bound-tool-output
fts-align-word-source
fts-reconcile-search-schema
fts-reconcile-cjk
fts-narrow-update-triggers
fts-stamp-layout
messages-refusal-tail
state-file-generation
fts-finish-rebuild
fts-finish-cjk-rebuild
executions-widen-status
executions-declared-schema
executions-handoff-columns
executions-delivery-outcome
executions-occurrence-column
executions-progress-column
deliveries-widen-status
delivery-tombstones-widen-status
deliveries-declared-schema
notepad-declared-schema
kanban-declared-schema
kanban-copy-failure-count
kanban-copy-failure-error
kanban-scheduled-deadlines
kanban-notify-delivery-mode
kanban-synthesize-running-run
kanban-event-kind-rename
kanban-rebuild-drifted-ids
kanban-non-heartbeat-index
projects-declared-schema
response-schema
response-replay-settlement
response-admission-settlement
runs-idempotency-schema
verification-schema
discord-recovery-schema
holographic-schema
retaindb-queue-schema
metrics-counter-resource-key
metrics-schema
gateway-seed-container-intent
gateway-persist-run-intent
multiplex-persist-default
pairing-merge-directories
routing-import-mirror
routing-normalize-entry
sessions-owner-profile
sessions-compression-source
sessions-compression-receipt
local-adopt-untracked-compression
gateway-forget-finished-closes
routing-restore-origin
sessions-reset-child-marker
routing-restore-captured-owner
sessions-captured-route
routing-heal-ended-peer
routing-strip-retired-mirror
routing-adopt-slack-peer
telegram-topics-v2
telegram-topics-v3
delivery-add-adapter-profile
rooms-reconcile-authority
rooms-import-pre-isolation
rooms-handoff-standalone
rooms-driver-schema
rooms-replica-schema
rooms-policy-schema
rooms-policy-replay
rooms-attachment-schema
rooms-work-source-schema
rooms-work-pending-schema
rooms-work-authority-v3
rooms-adopt-legacy-authority
local-adopt-legacy-session
mcp-capture-client-evidence
mcp-normalize-client-method
mcp-bind-refresh-issuer
cron-mail-disposition
jobs-container
jobs-repeat-completed
jobs-legacy-id
jobs-schedule-object
jobs-invalid-run-times
jobs-honor-pause
jobs-missing-next-slot
jobs-offset-reanchor
jobs-expression-reanchor
jobs-pause-legacy-bot-routines
jobs-scrub-retained-errors
suggestions-list-envelope
skills-import-sync-state
checkpoints-archive-legacy
checkpoints-refresh-excludes
achievements-relocate-snapshot
achievements-relocate-checkpoint
achievements-relocate-state
desktop-lift-profile-plugins
setup-adopt-named-profile
setup-latch-returning-user
nous-grandfather-welcome-guest
models-adopt-profile-ggufs
sessions-stranded-lineage
sessions-acp-cwd
sessions-project-root
projects-session-repo-root
kanban-worker-source-retag
sessions-kanban-worker-source
messages-display-slots
kanban-notify-identity-fill
kanban-tui-subscription-reclaim
metrics-exported-body-compaction
metrics-daily-latch-keys
```

## 6. Per-release exceptions

* **0.20.1 through 0.22.1 inclusive in DATA order** (includes 0.22.2): move `fts-stamp-layout` immediately before `state-version-advance`, after the filtered-trigram rung when present. This reverses its position versus the version advance, duplicate-title repair, unique index, bounded-tool/alignment, normal FTS reconciliation, optional CJK ensure and trigger narrowing, restricted to routines present at the target. From 0.22.3 use post-init settlement. Evidence: §3 plus `git diff v0.22.1 v0.22.3 -- hermes_state_schema.py` (call to `_stamp_settled_fts_layout` after `_init_fts`). This is not a change to when `fts-finish-rebuild` runs.
* **While rung 41 is carried through 1.0.0**, `soul-remove-bot-protocol` is its inline effect: place it with `config-rung-41`, before all later eligible rungs, split-use capture and MCP post-check. In 1.0.1/1.0.2 those rungs and the MCP post-check precede the **physical** SOUL effect; queue registration is still at 41. Compare `v1.0.0:hermes_cli/config_migrations.py:578–593` with `v1.0.2:hermes_cli/config_migrations.py:607–627`; `v1.0.2:hermes_cli/config.py:1206–1214`. This overrides home-layout §4's position of the physical write relative to split-use capture. Other deferred effects or writes that run more than once cannot be fixed by moving one ID; see §7.

* **0.22.3 through 1.0.0**, when the imported mirror contains retired rows and the DB load succeeds, strip before the stale-entry pass (`routing-strip-retired-mirror` before `routing-heal-ended-peer` and, when carried, captured-route/owner restoration inside the verdict). From 1.0.1 the normal unlocked cold-load path reverses that order; its locked compatibility path retains it. Inspect `git grep -nE '_cold_load_unlocked\(|strip_retired_mirror_routes\(|_prune_stale_sessions_locked\(' TAG -- gateway/session_persistence.py`; see `v0.22.3:gateway/session_persistence.py:370–374`, `v0.23.2:gateway/session_persistence.py:373–377`, `v1.0.0:gateway/session_persistence.py:492–504,580–600,622ff`, `v1.0.2:gateway/session_persistence.py:407–413,435–495,775–794,869–888`. This is a path-conditioned exception, not a reason to run both paths in succession.

## 7. Cycles and contradictions

* **Two-node cycle across releases:** FTS layout → version at floor and 0.22.0; version → title → FTS → layout at 0.23.2 and 1.0.2 (§3). Both IDs are present on both sides. A checker that only tests membership or the latest graph misses this. The scoped edge override is necessary.
* **Declared state schema straddles its consumers.** Base → retired CJK/PK/reset repair → deferred declarations; the joined ID is both before and after repair. `state-gateway-declarations` likewise owns base and deferred objects, not a second schema initializer (`v1.0.2:persistence/sqlite/_schema.py:1084–1123`). Existing legacy CJK triggers can even prevent table renames. §5 names base ownership; insert the deferred tail in the real slot. `state-file-mode` also brackets journal setup (`v1.0.2:persistence/sqlite/_holder.py:545–582`). No permutation reproduces both phases literally.
* **Conditional and repeated constructors:** absent FTS5 needs early trigger removal, capable runtime late FTS ensure (`v1.0.2:persistence/sqlite/_schema.py:1136–1145,1162–1165`); completion may need re-probe, not blind duplicate stamping. Metrics metadata CREATE → counter rung → final metrics DDL/stamp (`v1.0.2:hermes_cli/observability/shared_metrics.py:547–582`). In Kanban, reserve first-add slots or adding the column erases the predicate for its fill (`v1.0.2:hermes_cli/kanban_db_connect.py:947ff`; kanban.md §7). Executions similarly cannot create the occurrence index before adding its column (`v1.0.2:cron/executions.py:69–112`).
* **Aliases:** `state-rung-30`/`fts-filter-trigram-sessions` name one branch; duplicate titles are the repair branch of unique-index creation; captured-route/restore-captured-owner and the two worker retag IDs describe shared writes (state-backfills.md §4, shared implementation slots). Likewise `sessions-compression-receipt` and `local-adopt-untracked-compression` advance the same proven local binding to a persisted child, via `v1.0.2:gateway/session_local_adoption.py:55–76`; their catalogue variant boundaries differ. Rung 38/Relay removal and rung 41/SOUL cleanup are not independent transformations. `left-core-record-split-use` is shared by rungs 52 and 55 (and first stamp), so a single late slot cannot take the correct per-rung preimage (`v1.0.2:hermes_cli/config_migrations_browser.py:167–198`; `v1.0.2:hermes_cli/config_migrations.py:851–854`). `pairing-merge-directories` has not just two owners but two latest-target variant labels (credentials: 1.0.0, gateway: 0.21.6; run `check_catalogue.py --plan 1.0.2`). These are ownership issues, not extra IDs.
* **Config-save cycles:** before 1.0.1 normalization can run on multiple persisting rungs, thus before *and* after intervening rungs; the new pass uses one working document and one commit (`git diff v1.0.0 v1.0.1 -- hermes_cli/config.py hermes_cli/config_migrations.py`). The final slots are not an instruction to defer every historical canonicalization. Boot/update switch who syncs skills (`v1.0.2:hermes_cli/post_update.py:338–352` vs `v1.0.2:hermes_cli/update_cmd_maint.py:1294–1302`).
* **Routing conflict is also path-dependent at one tag.** Gateway §4 places retired mirror cleanup after ended-peer heal. Cold load can strip before stale evaluation (`v1.0.0:gateway/session_persistence.py:485–504`; **also** `v1.0.2:gateway/session_persistence.py:775–794`); unlocked cold-load path prunes before stripping (`v1.0.2:gateway/session_persistence.py:452–495`). A release-only reversal is not sufficient. Rooms handoff may need another pass after destination readiness (gateway.md §4); do not manufacture a remote transfer or claim. The single-step API cannot express repeated callbacks via sorting alone (engine/api.py:180–192,210–218).

## 8. Unknowns

* UNKNOWN: universal ordering of independent process starts, first feature requests, background admission/settlement, or inputs determined only by a live client. The cited constructors order operations locally, not across processes. Unbound rows remain owed under DESIGN.md:301–305.
* UNKNOWN: whether further cross-area pair reversals exist beyond the documented anchored paths. The index is not proof of equivalence of every optional surface, error/fallback branch and repeated open at all 33 tags.
* UNKNOWN: a single-writer implementation preserving preimages and the engine's per-datum skip semantics for every overlapping variant, especially split config effects, multi-phase declarations, shared pairing and routing. A passing topological check cannot prove byte- or row-equivalence for these cases. No order satisfying the literal unqualified constraints exists.
