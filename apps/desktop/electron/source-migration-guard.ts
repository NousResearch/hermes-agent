/**
 * Managed source install -> Stable bundled Desktop migration guard (HACORE-860).
 *
 * Runs during Stable bundled Desktop startup AFTER platform relocation / upgrade-in-place
 * and BEFORE ensureLocalGateway(). Strictly scoped to Stable bundled artifacts — never
 * Canary, commit builds, channel builds, Light, Nix/Docker/APT stewards, dev, or CI.
 *
 * Wire contract matches `hermes_cli/bundle_migration/models.py` (`SourceInstallInspection.to_dict()`
 * and `MigrationResult.to_dict()`).
 *
 * User data (~/.hermes/, %LOCALAPPDATA%\hermes\data, Electron userData) is NEVER deleted.
 */
import fs from 'node:fs'
import path from 'node:path'

import type { Dialog, MessageBoxOptions } from 'electron'

import type { InstallStamp } from './install-stamp'
import { bundleStampVersion, isStableBundledDesktop } from './stable-bundle-guard'

export const SOURCE_MIGRATION_GUARD_FILENAME = 'source-migration-guard.json'

export interface SourceMigrationPreference {
  dismissed: true
  sourceRoot?: string | null
  outcome?: 'declined' | 'switched-over' | 'migrated-deleted' | 'cleaned-dangling'
  /**
   * Last failed launcher repair for an accepted migration, keyed by the exact launcher paths so the
   * failure alert is shown once per finding while the repair itself stays retryable.
   */
  repair?: SourceMigrationRepairState
}

export interface SourceMigrationRepairState {
  evidence: string[]
  state: 'failed'
  attempts: number
}

export interface SourceGitState {
  is_git_repo: boolean
  is_worktree: boolean
  is_clean: boolean
  has_unpushed_commits: boolean
  origin_url: string | null
  is_official_origin: boolean
  branch: string | null
  commit: string | null
  commit_date: number | null
  version: string | null
  is_default_managed_path: boolean
  safe_to_delete: boolean
  keep_reasons: string[]
}

export interface SourceDowngradeRisk {
  newer_than_bundle: boolean
  schema_newer: boolean
  source_version: string | null
  bundle_version: string | null
  source_schema_version: number | null
  bundle_schema_version: number | null
  reasons: string[]
  warning: string | null
}

export interface SourceServiceRef {
  kind:
    | 'systemd_user'
    | 'systemd_system'
    | 'launchd_gateway'
    | 'launchd_dashboard'
    | 'windows_task'
    | 'windows_startup'
    | 'pending_reregister'
  profile: string
  identifier: string
  path: string | null
  enabled: boolean
}

export interface SourceInspectionReport {
  found: boolean
  source_root: string | null
  detected_via: string[]
  hermes_home: string
  git: SourceGitState | null
  downgrade_risk: SourceDowngradeRisk
  running_gateway_pids: number[]
  live_work_units: string[]
  services: SourceServiceRef[]
  cli_shims: string[]
  dangling_shims: string[]
  /** Dangling home-owned launchers of a missing managed checkout that Python can safely replace (newer reports only). */
  repairable_shims?: string[]
  gui_leftovers: string[]
  stale_install_keys: string[]
  can_delete_checkout: boolean
  warnings: string[]
}

export interface SourceMigrationExecutionResult {
  ok: boolean
  status:
    | 'migrated'
    | 'switched_only'
    | 'cleaned_dangling_shims'
    | 'live_work_blocked'
    | 'refused'
    | 'failed'
    | 'nothing_to_migrate'
  source_root: string | null
  deleted_checkout: boolean
  stopped_pids: number[]
  removed_services: string[]
  reregistered_services: string[]
  removed_shims: string[]
  removed_gui_leftovers: string[]
  removed_runtime_trees: string[]
  pruned_config_keys: string[]
  cleaned_path_entries: string[]
  live_work_units: string[]
  warnings: string[]
  error: string | null
}

export type SourceMigrationGuardResult = {
  action: 'continue'
  reason:
    | 'cleaned-dangling'
    | 'dismissed'
    | 'ephemeral-bundle-location'
    | 'error'
    | 'live-work-cancelled'
    | 'migrated-deleted'
    | 'migrated-partial'
    | 'migrated-switched-over'
    | 'migration-failed'
    | 'no-payload'
    | 'no-source-install'
    | 'not-stable-bundle'
    | 'repair-failed'
    | 'repaired-launchers'
    | 'user-declined'
  remembered?: boolean
  error?: string
  /** Set only when THIS launch completed an accepted migration of this source checkout. */
  sourceRoot?: string
}

export interface SourceMigrationGuardDeps {
  dialog: Pick<Dialog, 'showMessageBox'>
  appName: string
  isPackaged: boolean
  installStamp: Readonly<InstallStamp> | null
  userDataDir: string
  hermesHome: string
  payloadRoot: string | null
  platform?: NodeJS.Platform
  env?: NodeJS.ProcessEnv
  argv?: readonly string[]
  bundleVersion?: string | null
  bundleCommit?: string | null
  bundleCommitDate?: number | null
  runningAppPath?: string | null
  /** On macOS, false while running from a DMG / App Translocation so we defer migration until moved. */
  canProvisionCliLinks?: () => boolean
  /**
   * False when this launch must not change CLI launchers (e.g. a Linux downgrade where the user chose
   * to keep links unchanged): the accepted-migration launcher repair then never runs.
   */
  canRepairLaunchers?: () => boolean
  /** True when a repaired launcher path now starts a working (executable) command. */
  launcherWorks?: (launcher: string) => boolean
  /** Inspect whether a managed source checkout or source shims/services exist (read-only). */
  inspectSource: (opts: {
    hermesHome: string
    runningAppPath: string | null
    bundleVersion: string | null
    bundleCommit: string | null
    bundleCommitDate: number | null
  }) => Promise<SourceInspectionReport | null>
  /** Execute the migration via the bundled payload's hermes_cli.bundle_migration module. */
  migrateSource: (opts: {
    sourceRoot: string | null
    hermesHome: string
    runningAppPath: string | null
    bundleVersion: string | null
    bundleCommit: string | null
    bundleCommitDate: number | null
    keepCheckout: boolean
    forceStop: boolean
    /** Limited follow-up: only re-inspect and replace confirmed stale/dangling source launchers. */
    repairDanglingShims?: boolean
  }) => Promise<SourceMigrationExecutionResult>
  /** Invoked right after migration succeeds to re-link ~/.local/bin/hermes to the bundle. */
  afterMigrate?: () => Promise<void> | void
  log: (message: string) => void
}

export function sourceMigrationPreferencePath(userDataDir: string): string {
  return path.join(userDataDir, SOURCE_MIGRATION_GUARD_FILENAME)
}

export function readSourceMigrationPreference(userDataDir: string): SourceMigrationPreference | null {
  if (!userDataDir) {
    return null
  }

  try {
    const parsed = JSON.parse(fs.readFileSync(sourceMigrationPreferencePath(userDataDir), 'utf8')) as {
      dismissed?: unknown
      sourceRoot?: unknown
      outcome?: unknown
      repair?: unknown
    } | null

    if (parsed?.dismissed !== true) {
      return null
    }

    const outcome =
      parsed.outcome === 'declined' ||
      parsed.outcome === 'switched-over' ||
      parsed.outcome === 'migrated-deleted' ||
      parsed.outcome === 'cleaned-dangling'
        ? parsed.outcome
        : undefined

    const repair = parseRepairState(parsed.repair)

    return {
      dismissed: true,
      ...(typeof parsed.sourceRoot === 'string' || parsed.sourceRoot === null ? { sourceRoot: parsed.sourceRoot } : {}),
      ...(outcome ? { outcome } : {}),
      ...(outcome && outcome !== 'declined' && repair ? { repair } : {})
    }
  } catch {
    return null
  }
}

function parseRepairState(value: unknown): SourceMigrationRepairState | null {
  if (!value || typeof value !== 'object') {
    return null
  }

  const raw = value as { evidence?: unknown; state?: unknown; attempts?: unknown }

  if (
    !Array.isArray(raw.evidence) ||
    !raw.evidence.every(item => typeof item === 'string') ||
    raw.state !== 'failed' ||
    typeof raw.attempts !== 'number' ||
    !Number.isFinite(raw.attempts)
  ) {
    return null
  }

  return { evidence: [...(raw.evidence as string[])].sort(), state: raw.state, attempts: raw.attempts }
}

export function writeSourceMigrationPreference(userDataDir: string, preference: SourceMigrationPreference): void {
  const target = sourceMigrationPreferencePath(userDataDir)
  const tmp = `${target}.tmp-${process.pid}-${Date.now()}`

  fs.mkdirSync(userDataDir, { recursive: true })
  fs.writeFileSync(tmp, `${JSON.stringify(preference, null, 2)}\n`, 'utf8')

  try {
    fs.renameSync(tmp, target)
  } catch (error) {
    try {
      fs.unlinkSync(tmp)
    } catch {
      void 0
    }

    throw error
  }
}

const KEEP_CODE_LABELS: Readonly<Record<string, string>> = {
  custom_path: 'it is located at a custom checkout path',
  custom_checkout_path: 'it is located at a custom checkout path',
  non_official_origin: 'its git remote points to a fork or custom repository',
  non_official_remote: 'its git remote points to a fork or custom repository',
  dirty_worktree: 'it has uncommitted local changes',
  uncommitted_changes: 'it has uncommitted local changes',
  stashed_changes: 'it has stashed git changes',
  ignored_local_files: 'it contains gitignored local files',
  foreign_home_service: 'another Hermes home still has a service pointing at this checkout',
  unpushed_commits: 'it has unpushed local commits',
  unverified_remote_refs: 'its remote tracking refs could not be verified',
  git_inspection_failed: 'its git state could not be verified safely',
  git_unavailable: 'git could not be run to verify cleanliness',
  not_a_git_repo: 'it is not a verified git checkout',
  git_worktree: 'it is a linked git worktree',
  worktree_checkout: 'it is a linked git worktree',
  has_linked_worktrees: 'other linked git worktrees depend on its git metadata',
  symlinked_checkout: 'it is a symlink pointing to an external checkout',
  source_root_missing: 'the checkout directory is already absent'
}

function formatKeepReasons(reasons: readonly string[]): string {
  return reasons.map(code => KEEP_CODE_LABELS[code] ?? code.replace(/_/g, ' ')).join('; ')
}

function buildHandoffParts(report: SourceInspectionReport): string[] {
  const parts: string[] = []

  if (report.running_gateway_pids.length > 0) {
    parts.push('stop the running source gateway')
  }

  if (report.services.length > 0) {
    parts.push(`replace ${report.services.length} background gateway service(s)`)
  }

  const totalShims = report.cli_shims.length + report.dangling_shims.length

  if (totalShims > 0) {
    parts.push(`replace ${totalShims} source CLI shim(s)`)
  }

  if (report.gui_leftovers.length > 0) {
    parts.push(`clean up ${report.gui_leftovers.length} old source GUI shortcut(s)`)
  }

  return parts
}

function buildMigrationDetailLines(
  appName: string,
  report: SourceInspectionReport,
  hasDowngradeRisk: boolean,
  platform: NodeJS.Platform
): string[] {
  const lines: string[] = []

  if (hasDowngradeRisk && report.downgrade_risk.warning) {
    lines.push(`Warning: ${report.downgrade_risk.warning}`, '')
  }

  if (report.source_root) {
    const versionNote = report.git?.version ? ` (version ${report.git.version})` : ''
    lines.push(`Detected source install: ${report.source_root}${versionNote}`)
  } else {
    lines.push('Detected leftover CLI shims or gateway services from a previous source install.')
  }

  const handoffParts = buildHandoffParts(report)

  if (handoffParts.length > 0) {
    lines.push(`Migrating will ${handoffParts.join(', ')} so bundled ${appName} takes over cleanly.`)
  }

  if (report.can_delete_checkout) {
    lines.push(
      'The source checkout is a clean NousResearch/hermes-agent clone with no local edits or unpushed commits, ' +
        'so it can be safely removed.'
    )
  } else if (report.source_root) {
    const reasonText = formatKeepReasons(report.git?.keep_reasons ?? [])
    lines.push(
      `Your source checkout will NOT be deleted because ${reasonText || 'it may contain local work'}. ` +
        (platform === 'win32'
          ? `Switching over hands off CLI links, the gateway and the installer's Hermes shortcuts to bundled ${appName}.`
          : `Switching over only hands off CLI links and the gateway to bundled ${appName}.`)
    )
  }

  if (platform === 'win32' && report.source_root) {
    lines.push(
      `${report.can_delete_checkout ? 'Migrating or switching over' : 'Switching over'} also removes the Start Menu Hermes shortcut the installer created for this checkout ` +
        `(bundled ${appName} has its own Start Menu entry) and points its Desktop Hermes shortcut at bundled ${appName}; ` +
        `other shortcuts are left unchanged.`
    )
  }

  lines.push(
    `Your user data (${report.hermes_home}, configs, API keys, skills, memories, and sessions) will not be touched.`
  )

  return lines
}

function buildMigrationPromptOptions(
  appName: string,
  report: SourceInspectionReport,
  platform: NodeJS.Platform
): {
  options: MessageBoxOptions
  deleteIndex: number | null
  switchIndex: number
  cancelIndex: number
} {
  const hasDowngradeRisk = report.downgrade_risk.newer_than_bundle || report.downgrade_risk.schema_newer
  const detail = buildMigrationDetailLines(appName, report, hasDowngradeRisk, platform).join('\n')

  if (report.can_delete_checkout) {
    return {
      options: {
        type: hasDowngradeRisk ? 'warning' : 'question',
        title: `Migrate to bundled ${appName}`,
        message: `Migrate from your source install to bundled ${appName}?`,
        detail,
        buttons: ['Migrate & remove old install', 'Switch over (keep files)', 'Not now'],
        defaultId: hasDowngradeRisk ? 2 : 0,
        cancelId: 2,
        checkboxLabel: "Don't ask again",
        checkboxChecked: false,
        noLink: true
      },
      deleteIndex: 0,
      switchIndex: 1,
      cancelIndex: 2
    }
  }

  const primaryLabel = report.source_root ? 'Switch over (keep checkout)' : 'Clean up old shims & switch over'

  return {
    options: {
      type: hasDowngradeRisk ? 'warning' : 'question',
      title: `Switch to bundled ${appName}`,
      message: `Switch CLI and gateway to bundled ${appName}?`,
      detail,
      buttons: [primaryLabel, 'Not now'],
      defaultId: hasDowngradeRisk ? 1 : 0,
      cancelId: 1,
      checkboxLabel: "Don't ask again",
      checkboxChecked: false,
      noLink: true
    },
    deleteIndex: null,
    switchIndex: 0,
    cancelIndex: 1
  }
}

function savePreferenceBestEffort(
  userDataDir: string,
  preference: SourceMigrationPreference,
  log: (message: string) => void
): boolean {
  try {
    writeSourceMigrationPreference(userDataDir, preference)

    return true
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)

    log(`[migration] could not save source-migration preference: ${message}`)

    return false
  }
}

interface MigrationRunContext {
  sourceRoot: string | null
  runningAppPath: string | null
  bundleVersion: string | null
  bundleCommit: string | null
  bundleCommitDate: number | null
  keepCheckout: boolean
}

function hasActionableSourceFindings(report: SourceInspectionReport | null): report is SourceInspectionReport {
  return Boolean(
    report &&
    (report.found ||
      report.dangling_shims.length > 0 ||
      report.services.length > 0 ||
      report.running_gateway_pids.length > 0)
  )
}

function isSourceMigrationDismissed(saved: SourceMigrationPreference | null, report: SourceInspectionReport): boolean {
  return Boolean(
    saved?.dismissed && (!saved.sourceRoot || !report.source_root || saved.sourceRoot === report.source_root)
  )
}

/**
 * Source launchers an already accepted migration (same scope) left behind that Python proved
 * repairable. Only the explicit `repairable_shims` evidence counts: a working CLI of a kept
 * checkout is never a reason to act, and an older report without the field authorizes nothing.
 * Explicit declines, legacy dismissals, downgrade risk and live work are never overridden.
 */
function acceptedMigrationRepairableLaunchers(
  deps: SourceMigrationGuardDeps,
  saved: SourceMigrationPreference | null,
  report: SourceInspectionReport
): string[] {
  const outcome = saved?.outcome
  const accepted = outcome === 'switched-over' || outcome === 'migrated-deleted' || outcome === 'cleaned-dangling'
  const sameScope = (report.source_root ?? null) === null || report.source_root === (saved?.sourceRoot ?? null)

  if (
    !accepted ||
    !sameScope ||
    deps.canRepairLaunchers?.() === false ||
    !Array.isArray(report.repairable_shims) ||
    report.downgrade_risk.newer_than_bundle ||
    report.downgrade_risk.schema_newer ||
    report.live_work_units.length > 0
  ) {
    return []
  }

  return [...new Set(report.repairable_shims)].sort()
}

function saveAcceptedPreference(
  deps: SourceMigrationGuardDeps,
  saved: SourceMigrationPreference,
  repair: SourceMigrationRepairState | null
): void {
  const { repair: _previous, ...base } = saved
  void _previous
  savePreferenceBestEffort(deps.userDataDir, repair ? { ...base, repair } : base, deps.log)
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

async function repairStaleSourceLaunchers(
  deps: SourceMigrationGuardDeps,
  saved: SourceMigrationPreference,
  launchers: string[],
  ctx: Omit<MigrationRunContext, 'sourceRoot' | 'keepCheckout'>
): Promise<SourceMigrationGuardResult> {
  deps.log(`[migration] accepted migration left source launcher(s) behind; repairing: ${launchers.join(', ')}`)

  let failure: string | null = null

  try {
    const result = await deps.migrateSource({
      // Never pass an explicit source root or force-stop in repair mode; the checkout is always kept.
      sourceRoot: null,
      hermesHome: deps.hermesHome,
      runningAppPath: ctx.runningAppPath,
      bundleVersion: ctx.bundleVersion,
      bundleCommit: ctx.bundleCommit,
      bundleCommitDate: ctx.bundleCommitDate,
      keepCheckout: true,
      forceStop: false,
      repairDanglingShims: true
    })

    if (!result.ok || (result.status !== 'cleaned_dangling_shims' && result.status !== 'nothing_to_migrate')) {
      failure = result.error || result.warnings.join('\n') || `status: ${result.status}`
    } else {
      await deps.afterMigrate?.()

      // A success status or a warning is not proof: confirm the selected launchers are no longer dangling.
      const verify = await deps.inspectSource({
        hermesHome: deps.hermesHome,
        runningAppPath: ctx.runningAppPath,
        bundleVersion: ctx.bundleVersion,
        bundleCommit: ctx.bundleCommit,
        bundleCommitDate: ctx.bundleCommitDate
      })
      const remaining = verify ? launchers.filter(item => verify.dangling_shims.includes(item)) : launchers

      if (!verify) {
        failure = 'could not re-inspect source launchers after repair'
      } else if (remaining.length > 0) {
        failure = `source launcher(s) still present after repair: ${remaining.join(', ')}`
      } else if (deps.launcherWorks) {
        // Stale evidence being gone is not enough: the command itself must still work.
        const broken = launchers.filter(item => !deps.launcherWorks?.(item))

        if (broken.length > 0) {
          failure = `repaired launcher(s) are not a working command: ${broken.join(', ')}`
        }
      }
    }
  } catch (error) {
    failure = errorText(error)
  }

  if (!failure) {
    saveAcceptedPreference(deps, saved, null)
    deps.log('[migration] stale source launcher repair verified')

    return { action: 'continue', reason: 'repaired-launchers' }
  }

  // Repair stays retryable on every launch (a lock can clear later); only the alert is limited to
  // the first failure for this exact evidence so a persistent failure does not nag.
  const previous = saved.repair && sameEvidence(saved.repair.evidence, launchers) ? saved.repair : null
  const attempts = (previous?.attempts ?? 0) + 1

  saveAcceptedPreference(deps, saved, { evidence: launchers, state: 'failed', attempts })
  deps.log(`[migration] stale source launcher repair did not complete (attempt ${attempts}): ${failure}`)

  if (!previous) {
    await deps.dialog.showMessageBox({
      type: 'warning',
      title: 'Could not finish switching over',
      message: 'Some old source-install command launchers are still in place',
      detail:
        `Bundled ${deps.appName} will continue starting and will try again next launch. ` +
        `Your user data and source checkout were not changed.\n\nDetails: ${failure}`,
      buttons: ['Continue'],
      defaultId: 0,
      cancelId: 0,
      noLink: true
    })
  }

  return { action: 'continue', reason: 'repair-failed', error: failure }
}

function sameEvidence(a: readonly string[], b: readonly string[]): boolean {
  return a.length === b.length && a.every((item, index) => item === b[index])
}

async function runMigrationWithLiveWorkPrompt(
  deps: SourceMigrationGuardDeps,
  ctx: MigrationRunContext
): Promise<{ cancelled: true } | { cancelled: false; result: SourceMigrationExecutionResult }> {
  const execResult = await deps.migrateSource({
    sourceRoot: ctx.sourceRoot,
    hermesHome: deps.hermesHome,
    runningAppPath: ctx.runningAppPath,
    bundleVersion: ctx.bundleVersion,
    bundleCommit: ctx.bundleCommit,
    bundleCommitDate: ctx.bundleCommitDate,
    keepCheckout: ctx.keepCheckout,
    forceStop: false
  })

  if (execResult.status !== 'live_work_blocked') {
    return { cancelled: false, result: execResult }
  }

  const unitsNote =
    execResult.live_work_units.length > 0 ? `\n\nActive work: ${execResult.live_work_units.join(', ')}` : ''
  const { response: forceChoice } = await deps.dialog.showMessageBox({
    type: 'warning',
    title: `Active work in ${deps.appName} gateway`,
    message: 'The existing source gateway currently has active work running',
    detail:
      'Stopping it now will interrupt any in-flight conversation turns or background jobs. ' +
      `You can cancel and migrate once the current work finishes, or stop the gateway now.${unitsNote}`,
    buttons: ['Stop anyway and migrate', 'Cancel'],
    defaultId: 1,
    cancelId: 1,
    noLink: true
  })

  if (forceChoice !== 0) {
    deps.log('[migration] source migration cancelled because source gateway has active work')

    return { cancelled: true }
  }

  const forced = await deps.migrateSource({
    sourceRoot: ctx.sourceRoot,
    hermesHome: deps.hermesHome,
    runningAppPath: ctx.runningAppPath,
    bundleVersion: ctx.bundleVersion,
    bundleCommit: ctx.bundleCommit,
    bundleCommitDate: ctx.bundleCommitDate,
    keepCheckout: ctx.keepCheckout,
    forceStop: true
  })

  return { cancelled: false, result: forced }
}

const SUCCEEDED_STATUSES = new Set<SourceMigrationExecutionResult['status']>([
  'migrated',
  'switched_only',
  'cleaned_dangling_shims'
])

async function finalizeMigrationOutcome(
  deps: SourceMigrationGuardDeps,
  report: SourceInspectionReport,
  execResult: SourceMigrationExecutionResult
): Promise<SourceMigrationGuardResult> {
  if (!execResult.ok || !SUCCEEDED_STATUSES.has(execResult.status)) {
    const detail = execResult.error || execResult.warnings.join('\n') || `status: ${execResult.status}`

    deps.log(`[migration] source migration did not complete (${execResult.status}): ${detail}`)
    await deps.dialog.showMessageBox({
      type: 'warning',
      title: 'Could not complete migration',
      message: 'Could not migrate off your source install automatically',
      detail:
        `Bundled ${deps.appName} will continue starting, and your user data was not changed.\n\n` +
        `Details: ${detail}`,
      buttons: ['Continue'],
      defaultId: 0,
      cancelId: 0,
      noLink: true
    })

    return { action: 'continue', reason: 'migration-failed', error: detail }
  }

  try {
    await deps.afterMigrate?.()
  } catch (error) {
    deps.log(
      `[migration] post-migration CLI provisioning failed: ${error instanceof Error ? error.message : String(error)}`
    )
  }

  const outcome =
    execResult.status === 'cleaned_dangling_shims'
      ? 'cleaned-dangling'
      : execResult.deleted_checkout
        ? 'migrated-deleted'
        : 'switched-over'

  savePreferenceBestEffort(deps.userDataDir, { dismissed: true, outcome, sourceRoot: report.source_root }, deps.log)

  if (execResult.warnings.length > 0) {
    const problems = execResult.warnings.join('\n')

    deps.log(`[migration] migration completed with warnings: ${problems}`)
    await deps.dialog.showMessageBox({
      type: 'info',
      title: `Migrated to bundled ${appNameOrFallback(deps.appName)} with notes`,
      message: `Switched to bundled ${deps.appName} with some items left behind`,
      detail:
        `Bundled ${deps.appName} is ready and your user data is intact, but some old source-install items could ` +
        `not be removed automatically:\n\n${problems}`,
      buttons: ['Continue'],
      defaultId: 0,
      cancelId: 0,
      noLink: true
    })

    return { action: 'continue', reason: 'migrated-partial', ...migratedRoot(report, execResult) }
  }

  deps.log(
    execResult.deleted_checkout
      ? `[migration] migrated off source install and removed ${report.source_root}`
      : `[migration] switched over from source install (${report.source_root ?? 'shims only'}); checkout preserved`
  )

  if (execResult.status === 'cleaned_dangling_shims') {
    return { action: 'continue', reason: 'cleaned-dangling' }
  }

  return {
    action: 'continue',
    reason: execResult.deleted_checkout ? 'migrated-deleted' : 'migrated-switched-over',
    ...migratedRoot(report, execResult)
  }
}

/** The checkout this launch's successful migration acted on (never a saved, possibly stale root). */
function migratedRoot(
  report: SourceInspectionReport,
  execResult: SourceMigrationExecutionResult
): { sourceRoot?: string } {
  return execResult.status !== 'cleaned_dangling_shims' && report.source_root ? { sourceRoot: report.source_root } : {}
}

function precheckSourceMigration(deps: SourceMigrationGuardDeps): SourceMigrationGuardResult | null {
  const env = deps.env ?? process.env
  const argv = deps.argv ?? process.argv

  if (!isStableBundledDesktop({ isPackaged: deps.isPackaged, stamp: deps.installStamp, env, argv })) {
    return { action: 'continue', reason: 'not-stable-bundle' }
  }

  if (!deps.payloadRoot) {
    return { action: 'continue', reason: 'no-payload' }
  }

  if (deps.canProvisionCliLinks && !deps.canProvisionCliLinks()) {
    return { action: 'continue', reason: 'ephemeral-bundle-location' }
  }

  return null
}

function recordDeclinedSourceMigration(
  deps: SourceMigrationGuardDeps,
  report: SourceInspectionReport,
  remember: boolean
): SourceMigrationGuardResult {
  const remembered = remember
    ? savePreferenceBestEffort(
        deps.userDataDir,
        { dismissed: true, outcome: 'declined', sourceRoot: report.source_root },
        deps.log
      )
    : false

  deps.log(`[migration] user declined source migration${remembered ? '; remembered dismissal' : ''}`)

  return { action: 'continue', reason: 'user-declined', remembered }
}

export async function guardSourceToBundleMigration(
  deps: SourceMigrationGuardDeps
): Promise<SourceMigrationGuardResult> {
  const blocked = precheckSourceMigration(deps)

  if (blocked) {
    return blocked
  }

  try {
    const bundleVersion = deps.bundleVersion ?? bundleStampVersion(deps.installStamp)
    const bundleCommit = deps.bundleCommit ?? deps.installStamp?.commit ?? null
    const bundleCommitDate = deps.bundleCommitDate ?? null
    const runningAppPath = deps.runningAppPath ?? null

    const report = await deps.inspectSource({
      hermesHome: deps.hermesHome,
      runningAppPath,
      bundleVersion,
      bundleCommit,
      bundleCommitDate
    })

    if (!hasActionableSourceFindings(report)) {
      return { action: 'continue', reason: 'no-source-install' }
    }

    const saved = readSourceMigrationPreference(deps.userDataDir)
    const repairable = acceptedMigrationRepairableLaunchers(deps, saved, report)

    if (saved && repairable.length > 0) {
      return await repairStaleSourceLaunchers(deps, saved, repairable, {
        runningAppPath,
        bundleVersion,
        bundleCommit,
        bundleCommitDate
      })
    }

    if (isSourceMigrationDismissed(saved, report)) {
      deps.log(`[migration] source migration prompt suppressed by saved preference (${saved?.outcome ?? 'dismissed'})`)

      return { action: 'continue', reason: 'dismissed' }
    }

    const prompt = buildMigrationPromptOptions(deps.appName, report, deps.platform ?? process.platform)
    const { response, checkboxChecked } = await deps.dialog.showMessageBox(prompt.options)

    if (response === prompt.cancelIndex || (response !== prompt.deleteIndex && response !== prompt.switchIndex)) {
      return recordDeclinedSourceMigration(deps, report, Boolean(checkboxChecked))
    }

    const outcome = await runMigrationWithLiveWorkPrompt(deps, {
      sourceRoot: report.source_root,
      runningAppPath,
      bundleVersion,
      bundleCommit,
      bundleCommitDate,
      keepCheckout: !(prompt.deleteIndex !== null && response === prompt.deleteIndex)
    })

    if (outcome.cancelled) {
      return { action: 'continue', reason: 'live-work-cancelled' }
    }

    return await finalizeMigrationOutcome(deps, report, outcome.result)
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)

    deps.log(`[migration] source migration guard failed: ${message}`)

    return { action: 'continue', reason: 'error', error: message }
  }
}

function appNameOrFallback(appName: string): string {
  return appName || 'Hermes Agent'
}
