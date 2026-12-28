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
 * Compatible installs switch automatically, keeping the checkout. A downgrade or interruption
 * of active work requires explicit confirmation. User data is never deleted.
 */
import fs from 'node:fs'
import path from 'node:path'

import type { Dialog, MessageBoxOptions } from 'electron'

import type { InstallStamp } from './install-stamp'
import { markPendingAppImageRollbackRequested } from './relaunch-target'
import { bundleStampVersion, isStableBundledDesktop } from './stable-bundle-guard'
import {
  formatStateCompatBlockDetail,
  isStateCompatStopClass,
  type StateCompatBlocked,
  stateCompatBlocked,
  type StateCompatCheckResult,
  type StateCompatStopClass,
  unverifiedStateCompat
} from './state-compat-guard'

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
  safe_to_switch?: boolean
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
  /** Live `hermes dashboard` / `hermes update` processes started from the checkout (newer reports only). */
  running_dashboard_pids?: number[]
  running_update_pids?: number[]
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
    | 'deferred'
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
  stop_class?: string | null
}

export type SourceMigrationGuardResult =
  | {
      action: 'exit'
      reason: 'state-compat-blocked'
      stopClass: StateCompatStopClass
      error?: string
    }
  | {
      action: 'continue'
      reason:
        | 'cleaned-dangling'
        | 'cli-provision-suppressed'
        | 'dismissed'
        | 'ephemeral-bundle-location'
        | 'error'
        | 'live-work-cancelled'
        | 'migrated-deleted'
        | 'migrated-partial'
        | 'migrated-switched-over'
        | 'migration-deferred'
        | 'migration-failed'
        | 'no-payload'
        | 'no-source-install'
        | 'not-stable-bundle'
        | 'repair-failed'
        | 'repaired-launchers'
        | 'source-update-running'
        | 'user-declined'
      remembered?: boolean
      error?: string
      /** Set only when THIS launch completed migration of this source checkout. */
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
  env?: NodeJS.ProcessEnv
  argv?: readonly string[]
  bundleVersion?: string | null
  bundleCommit?: string | null
  bundleCommitDate?: number | null
  runningAppPath?: string | null
  /** On macOS, false while running from a DMG / App Translocation so we defer migration until moved. */
  canProvisionCliLinks?: () => boolean
  /** Both migration and repair must defer when this launch must leave CLI links unchanged. */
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
    forceStop: boolean
    allowDowngrade?: boolean
    /** Limited follow-up: only re-inspect and replace confirmed stale/dangling source launchers. */
    repairDanglingShims?: boolean
  }) => Promise<SourceMigrationExecutionResult>
  /** Invoked right after migration succeeds to re-link ~/.local/bin/hermes to the bundle. */
  afterMigrate?: () => Promise<void> | void
  /** Fail-closed D7b saved-state compatibility check invoked before repair or migration. */
  checkStateCompat?: () => Promise<StateCompatCheckResult>
  log: (message: string) => void
}

export function sourceMigrationPreferencePath(userDataDir: string): string {
  return path.join(userDataDir, SOURCE_MIGRATION_GUARD_FILENAME)
}

export function readSourceMigrationPreference(
  userDataDir: string,
  sourceRoot?: string | null
): SourceMigrationPreference | null {
  const saved = readMigrationPreferences(userDataDir)

  if (sourceRoot === undefined) {
    return saved[0] ?? null
  }

  // Rootless refusals cover every checkout. Rootless cleanups only cover dangling launchers.
  const refused = (item: SourceMigrationPreference) => !item.outcome || item.outcome === 'declined'
  const matching = saved.filter(
    item => !sourceRoot || item.sourceRoot === sourceRoot || (!item.sourceRoot && refused(item))
  )

  return matching.find(refused) ?? matching[0] ?? null
}

function readMigrationPreferences(userDataDir: string): SourceMigrationPreference[] {
  if (!userDataDir) {
    return []
  }

  try {
    const latest = JSON.parse(fs.readFileSync(sourceMigrationPreferencePath(userDataDir), 'utf8'))
    const previous = Array.isArray(latest?.otherRoots) ? latest.otherRoots : []

    return [latest, ...previous].map(parsePreference).filter(item => item !== null)
  } catch {
    return []
  }
}

function parsePreference(value: unknown): SourceMigrationPreference | null {
  const parsed = value as Partial<SourceMigrationPreference> | null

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

  // Keep the latest preference at the top level for older Desktop releases.
  const otherRoots = readMigrationPreferences(userDataDir).filter(item => item.sourceRoot !== preference.sourceRoot)
  const saved = otherRoots.length ? { ...preference, otherRoots } : preference

  fs.mkdirSync(userDataDir, { recursive: true })
  fs.writeFileSync(tmp, `${JSON.stringify(saved, null, 2)}\n`, 'utf8')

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

function shouldDeferForCheckoutSafety(report: SourceInspectionReport): boolean {
  return Boolean(report.found && !(report.git?.safe_to_switch ?? report.git?.safe_to_delete))
}

function hasUnavailableStateDbSchema(report: SourceInspectionReport): boolean {
  return report.downgrade_risk.reasons.includes('state_db_schema_unavailable')
}

function hasDowngradeRisk(report: SourceInspectionReport): boolean {
  return report.downgrade_risk.newer_than_bundle || report.downgrade_risk.schema_newer
}

function downgradeWarning(appName: string, report: SourceInspectionReport): MessageBoxOptions {
  return {
    type: 'warning',
    title: appName,
    message: `This version of ${appName} may not be able to read your data`,
    detail: report.downgrade_risk.warning || 'Use the latest version to avoid losing access to your chats.',
    buttons: ['Switch anyway', 'Not now'],
    defaultId: 1,
    cancelId: 1,
    checkboxLabel: "Don't ask again",
    checkboxChecked: false,
    noLink: true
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

/**
 * Source launchers an already accepted migration (same scope) left behind that Python proved
 * repairable. Only the explicit `repairable_shims` evidence counts: a working CLI of a kept
 * checkout is never a reason to act, and an older report without the field authorizes nothing.
 * Explicit declines, legacy dismissals, downgrade risk and live work are never overridden.
 */
function acceptedMigrationRepairableLaunchers(
  saved: SourceMigrationPreference | null,
  report: SourceInspectionReport
): string[] {
  const outcome = saved?.outcome
  const accepted = outcome === 'switched-over' || outcome === 'migrated-deleted' || outcome === 'cleaned-dangling'
  const sameScope = (report.source_root ?? null) === null || report.source_root === (saved?.sourceRoot ?? null)

  if (
    !accepted ||
    !sameScope ||
    !Array.isArray(report.repairable_shims) ||
    hasDowngradeRisk(report) ||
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

async function reportSourceStateCompatBlocked(
  deps: Pick<SourceMigrationGuardDeps, 'appName' | 'dialog' | 'env' | 'log'>,
  blocked: StateCompatBlocked
): Promise<SourceMigrationGuardResult> {
  const app = appNameOrFallback(deps.appName)

  deps.log(`[migration] source migration blocked (${blocked.stopClass}): ${blocked.reason}`)
  markPendingAppImageRollbackRequested(process.execPath, deps.env ?? process.env)

  try {
    await deps.dialog.showMessageBox({
      type: 'warning',
      title: app,
      message: blocked.explanation.message,
      detail: formatStateCompatBlockDetail(
        blocked,
        `Automatic activation paused. Your existing ${app} source install, CLI launchers, and background service were left active.`
      ),
      buttons: ['Quit'],
      defaultId: 0,
      cancelId: 0,
      noLink: true
    })
  } catch (dialogError) {
    deps.log(`[migration] could not display state-compat refusal dialog: ${errorText(dialogError)}`)
  }

  return {
    action: 'exit',
    reason: 'state-compat-blocked',
    stopClass: blocked.stopClass,
    error: blocked.reason
  }
}

async function verifySourceMigrationStateCompat(
  deps: Pick<SourceMigrationGuardDeps, 'appName' | 'dialog' | 'checkStateCompat' | 'env' | 'log'>
): Promise<SourceMigrationGuardResult | null> {
  let result: StateCompatCheckResult

  try {
    result = deps.checkStateCompat
      ? await deps.checkStateCompat()
      : unverifiedStateCompat('saved-state compatibility check is not configured')
  } catch (error) {
    result = unverifiedStateCompat(`saved-state compatibility check failed: ${errorText(error)}`)
  }

  return result.ok ? null : reportSourceStateCompatBlocked(deps, result)
}

async function repairStaleSourceLaunchers(
  deps: SourceMigrationGuardDeps,
  saved: SourceMigrationPreference,
  launchers: string[],
  ctx: Omit<MigrationRunContext, 'sourceRoot'>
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
      forceStop: false,
      repairDanglingShims: true
    })

    if (result.status === 'refused' && isStateCompatStopClass(result.stop_class)) {
      return await reportSourceStateCompatBlocked(
        deps,
        stateCompatBlocked(result.stop_class, result.error || 'saved-state compatibility check refused repair')
      )
    }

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
  ctx: MigrationRunContext & { allowDowngrade: boolean }
): Promise<{ cancelled: true } | { cancelled: false; result: SourceMigrationExecutionResult }> {
  const request = { ...ctx, hermesHome: deps.hermesHome }
  const execResult = await deps.migrateSource({ ...request, forceStop: false })

  if (execResult.status !== 'live_work_blocked') {
    return { cancelled: false, result: execResult }
  }

  const unitsNote =
    execResult.live_work_units.length > 0 ? `\n\nActive work: ${execResult.live_work_units.join(', ')}` : ''
  const { response: forceChoice } = await deps.dialog.showMessageBox({
    type: 'warning',
    title: `Active work in ${deps.appName}`,
    message: `${deps.appName} is still working. Switch now?`,
    detail: `Switching now will interrupt active chats and background jobs. Cancel and try again when they finish.${unitsNote}`,
    buttons: ['Stop work and switch', 'Cancel'],
    defaultId: 1,
    cancelId: 1,
    noLink: true
  })

  if (forceChoice !== 0) {
    deps.log('[migration] source migration cancelled because source gateway has active work')

    return { cancelled: true }
  }

  const forced = await deps.migrateSource({ ...request, forceStop: true })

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
  if (execResult.status === 'deferred') {
    deps.log(`[migration] deferring source migration: ${execResult.error}`)

    return { action: 'continue', reason: 'migration-deferred' }
  }

  if (execResult.status === 'refused' && isStateCompatStopClass(execResult.stop_class)) {
    return await reportSourceStateCompatBlocked(
      deps,
      stateCompatBlocked(execResult.stop_class, execResult.error || 'saved-state compatibility check refused migration')
    )
  }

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

  // The CLI includes the compatibility warning already confirmed before switching.
  const confirmed = hasDowngradeRisk(report) ? report.downgrade_risk.warning : null
  const notes = execResult.warnings.filter(warning => warning !== confirmed).join('\n')

  if (notes) {
    deps.log(`[migration] migration completed with warnings: ${notes}`)
    await deps.dialog.showMessageBox({
      type: 'info',
      title: `Switch to ${appNameOrFallback(deps.appName)}`,
      message: `Switched to this app’s version of ${deps.appName}`,
      detail: notes,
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

  if (deps.canRepairLaunchers?.() === false) {
    return { action: 'continue', reason: 'cli-provision-suppressed' }
  }

  return null
}

/**
 * The previous source install is running `hermes update` (#125437 facet V): switching now would race
 * its checkout rewrite, and leaving silently kept the old install in charge with no explanation.
 * Say what is happening and what to do; nothing is changed and the next launch checks again.
 */
async function waitForSourceUpdate(
  deps: SourceMigrationGuardDeps,
  pids: readonly number[]
): Promise<SourceMigrationGuardResult> {
  const app = appNameOrFallback(deps.appName)
  const named = pids.filter(pid => pid > 0)
  const process = named.length > 0 ? ` (process ${named.join(', ')})` : ''

  deps.log(`[migration] source install is updating itself${process}; switch-over waits`)
  await deps.dialog.showMessageBox({
    type: 'info',
    title: `Switch to this ${app}`,
    message: `Your previous ${app} install is still updating`,
    detail:
      `It is running \`hermes update\`${process}. Let it finish or close its window, then ` +
      `reopen ${app}: this app switches over then and stops the old dashboard and gateway. Nothing was changed.`,
    buttons: ['Continue'],
    defaultId: 0,
    cancelId: 0,
    noLink: true
  })

  return { action: 'continue', reason: 'source-update-running' }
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

async function runActionableSourceMigration(
  deps: SourceMigrationGuardDeps,
  report: SourceInspectionReport,
  ctx: Omit<MigrationRunContext, 'sourceRoot'>
): Promise<SourceMigrationGuardResult> {
  const saved = readSourceMigrationPreference(deps.userDataDir, report.source_root)
  const repairable = acceptedMigrationRepairableLaunchers(saved, report)

  if (saved && repairable.length > 0) {
    const repairBlocked = await verifySourceMigrationStateCompat(deps)

    if (repairBlocked) {
      return repairBlocked
    }

    if (hasUnavailableStateDbSchema(report)) {
      return { action: 'continue', reason: 'migration-deferred' }
    }

    return await repairStaleSourceLaunchers(deps, saved, repairable, ctx)
  }

  if (saved) {
    deps.log(`[migration] skipping source migration by saved preference (${saved.outcome ?? 'dismissed'})`)

    return { action: 'continue', reason: 'dismissed' }
  }

  const compatBlocked = await verifySourceMigrationStateCompat(deps)

  if (compatBlocked) {
    return compatBlocked
  }

  if (hasUnavailableStateDbSchema(report)) {
    return { action: 'continue', reason: 'migration-deferred' }
  }

  const risk = hasDowngradeRisk(report)

  if (risk) {
    const { response, checkboxChecked } = await deps.dialog.showMessageBox(downgradeWarning(deps.appName, report))

    if (response !== 0) {
      return recordDeclinedSourceMigration(deps, report, Boolean(checkboxChecked))
    }
  }

  const outcome = await runMigrationWithLiveWorkPrompt(deps, {
    ...ctx,
    allowDowngrade: risk,
    sourceRoot: report.source_root
  })

  return outcome.cancelled
    ? { action: 'continue', reason: 'live-work-cancelled' }
    : await finalizeMigrationOutcome(deps, report, outcome.result)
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

    // Before the deferral: a running update's autostash makes its checkout read as modified.
    const updating = report.running_update_pids ?? []

    if (updating.length > 0) {
      return await waitForSourceUpdate(deps, updating)
    }

    // Don't repair or redirect custom installations, even after a previous switch.
    if (shouldDeferForCheckoutSafety(report)) {
      return { action: 'continue', reason: 'migration-deferred' }
    }

    return await runActionableSourceMigration(deps, report, {
      runningAppPath,
      bundleVersion,
      bundleCommit,
      bundleCommitDate
    })
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)

    deps.log(`[migration] source migration guard failed: ${message}`)

    return { action: 'continue', reason: 'error', error: message }
  }
}

function appNameOrFallback(appName: string): string {
  return appName || 'Hermes Agent'
}
