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

// Give one reason, prioritizing work the user could lose over Git details.
const KEEP_REASONS: Readonly<Record<string, string>> = {
  uncommitted_changes: 'it contains local changes',
  dirty_worktree: 'it contains local changes',
  unpushed_commits: 'it contains changes you haven’t pushed',
  stashed_changes: 'it contains changes you saved in Git',
  ignored_local_files: 'it contains local files that Git ignores',
  foreign_home_service: 'another Hermes installation still uses it',
  has_linked_worktrees: 'other copies of Hermes depend on it',
  git_worktree: 'it’s linked to another copy of Hermes',
  worktree_checkout: 'it’s linked to another copy of Hermes',
  symlinked_checkout: 'it links to another folder',
  non_official_origin: 'it uses a custom repository',
  non_official_remote: 'it uses a custom repository',
  custom_path: 'it’s in a custom location',
  custom_checkout_path: 'it’s in a custom location'
}

function keepReason(reasons: readonly string[]): string {
  const match = Object.keys(KEEP_REASONS).find(code => reasons.includes(code))

  return match ? KEEP_REASONS[match] : 'we couldn’t verify that it’s safe to delete'
}

function buildHandoffParts(report: SourceInspectionReport): string[] {
  const parts: string[] = []

  if (report.running_gateway_pids.length > 0) {
    parts.push('stops the current gateway')
  }

  if (report.services.length > 0) {
    parts.push('replaces Hermes background services')
  }

  if (report.cli_shims.length || report.dangling_shims.length) {
    parts.push('updates Hermes terminal commands')
  }

  if (report.gui_leftovers.length > 0) {
    parts.push('removes old desktop app files')
  }

  return parts
}

function buildMigrationDetailLines(
  report: SourceInspectionReport,
  hasDowngradeRisk: boolean,
  platform: NodeJS.Platform
): string[] {
  const lines: string[] = []

  if (hasDowngradeRisk) {
    const warning = report.downgrade_risk.warning || 'This app may be too old to read your existing Hermes data.'
    lines.push(`Warning: ${warning}`)
  } else {
    lines.push('You’ll keep your chats, settings, API keys, skills, and memories.')
  }

  if (!report.source_root) {
    lines.push('We found parts of a previous Hermes installation.')
  }

  const handoffParts = buildHandoffParts(report)

  if (handoffParts.length > 0) {
    lines.push(`Switching ${new Intl.ListFormat('en').format(handoffParts)}.`)
  }

  if (platform === 'win32' && report.source_root) {
    lines.push(
      'Switching removes the installer’s Start Menu shortcut and updates its Desktop shortcut to open this app. ' +
        'This app has its own Start Menu entry. Other shortcuts stay unchanged.'
    )
  }

  if (report.source_root) {
    const version = report.git?.version ? ` ${report.git.version}` : ''
    lines.push(
      `We found Hermes${version} in this source folder:\n${report.source_root}`,
      report.can_delete_checkout
        ? 'No local changes found. Deleting this folder also removes this installation’s support files.'
        : `We’ll keep this folder because ${keepReason(report.git?.keep_reasons ?? [])}.`
    )
  }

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
  const primaryLabel = report.source_root ? 'Switch now' : 'Clean up and switch'
  const buttons = report.can_delete_checkout
    ? ['Switch and delete folder', 'Switch and keep folder', 'Not now']
    : [primaryLabel, 'Not now']
  const switchIndex = report.can_delete_checkout ? 1 : 0
  const cancelIndex = buttons.length - 1

  return {
    options: {
      type: hasDowngradeRisk ? 'warning' : 'question',
      title: `Switch to ${appName}`,
      message: `Switch to this app’s version of ${appName}?`,
      detail: buildMigrationDetailLines(report, hasDowngradeRisk, platform).join('\n\n'),
      buttons,
      defaultId: hasDowngradeRisk ? cancelIndex : switchIndex,
      cancelId: cancelIndex,
      checkboxLabel: "Don't ask again",
      checkboxChecked: false,
      noLink: true
    },
    deleteIndex: report.can_delete_checkout ? 0 : null,
    switchIndex,
    cancelIndex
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
    deps.log(`[migration] post-migration CLI provisioning failed: ${error instanceof Error ? error.message : String(error)}`)
  }

  const outcome =
    execResult.status === 'cleaned_dangling_shims'
      ? 'cleaned-dangling'
      : execResult.deleted_checkout
        ? 'migrated-deleted'
        : 'switched-over'

  savePreferenceBestEffort(deps.userDataDir, { dismissed: true, outcome, sourceRoot: report.source_root }, deps.log)

  if (execResult.warnings.length > 0) {
    const notes = execResult.warnings.join('\n')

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
function migratedRoot(report: SourceInspectionReport, execResult: SourceMigrationExecutionResult): { sourceRoot?: string } {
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
