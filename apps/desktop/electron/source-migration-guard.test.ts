import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import type { InstallStamp } from './install-stamp'
import {
  guardSourceToBundleMigration,
  readSourceMigrationPreference,
  type SourceInspectionReport,
  type SourceMigrationExecutionResult,
  type SourceMigrationGuardDeps,
  type SourceMigrationPreference
} from './source-migration-guard'

const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-source-mig-'))
  tempDirs.push(dir)

  return dir
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

function makeStableStamp(overrides: Partial<InstallStamp> = {}): InstallStamp {
  return {
    schemaVersion: 1,
    distribution: 'desktop-app',
    payload: 'bundled',
    source: 'build',
    tag: 'v0.25.0',
    commit: 'abc1234567890',
    commitDate: 1700000000,
    branch: 'main',
    builtAt: '2026-12-09T00:00:00Z',
    dirty: false,
    baseVersion: '0.25.0',
    displayVersion: '0.25.0',
    distance: 0,
    updateMechanism: 'electron-updater',
    ...overrides
  }
}

function makeInspection(overrides: Partial<SourceInspectionReport> = {}): SourceInspectionReport {
  return {
    found: true,
    source_root: '/home/u/.hermes/hermes-agent',
    detected_via: ['default_root', 'cli_shim'],
    hermes_home: '/home/u/.hermes',
    git: {
      is_git_repo: true,
      is_worktree: false,
      is_clean: true,
      has_unpushed_commits: false,
      origin_url: 'https://github.com/NousResearch/hermes-agent.git',
      is_official_origin: true,
      branch: 'main',
      commit: '1111111111111',
      commit_date: 1700000000,
      version: '0.24.0',
      is_default_managed_path: true,
      safe_to_delete: true,
      keep_reasons: []
    },
    downgrade_risk: {
      newer_than_bundle: false,
      schema_newer: false,
      source_version: '0.24.0',
      bundle_version: '0.25.0',
      source_schema_version: 35,
      bundle_schema_version: 35,
      reasons: [],
      warning: null
    },
    running_gateway_pids: [12345],
    live_work_units: [],
    services: [
      {
        kind: 'systemd_user',
        profile: 'default',
        identifier: 'hermes-gateway.service',
        path: '/home/u/.config/systemd/user/hermes-gateway.service',
        enabled: true
      }
    ],
    cli_shims: ['/home/u/.local/bin/hermes'],
    dangling_shims: [],
    gui_leftovers: [],
    stale_install_keys: [],
    can_delete_checkout: true,
    warnings: [],
    ...overrides
  }
}

function makeMigrationResult(overrides: Partial<SourceMigrationExecutionResult> = {}): SourceMigrationExecutionResult {
  return {
    ok: true,
    status: 'switched_only',
    source_root: '/home/u/.hermes/hermes-agent',
    deleted_checkout: false,
    stopped_pids: [12345],
    removed_services: ['hermes-gateway.service'],
    reregistered_services: ['hermes-gateway.service'],
    removed_shims: ['/home/u/.local/bin/hermes'],
    removed_gui_leftovers: [],
    removed_runtime_trees: [],
    pruned_config_keys: [],
    cleaned_path_entries: [],
    live_work_units: [],
    warnings: [],
    error: null,
    ...overrides
  }
}

function makeDeps(overrides: Partial<SourceMigrationGuardDeps> = {}) {
  const userDataDir = makeTempDir()
  const logs: string[] = []
  const dialog = {
    showMessageBox: vi.fn(async () => ({ response: 0, checkboxChecked: false }))
  }
  const inspectSource = vi.fn(async () => makeInspection())
  const migrateSource = vi.fn(async () => makeMigrationResult())
  const afterMigrate = vi.fn()

  const deps: SourceMigrationGuardDeps = {
    dialog,
    appName: 'Hermes Agent',
    isPackaged: true,
    installStamp: makeStableStamp(),
    userDataDir,
    hermesHome: '/home/u/.hermes',
    payloadRoot: '/Applications/Hermes Agent.app/Contents/Resources/agent-payload',
    env: {},
    argv: ['Hermes Agent'],
    inspectSource,
    migrateSource,
    afterMigrate,
    checkStateCompat: vi.fn(async () => ({
      ok: true as const,
      status: 'compatible' as const,
      targetVersion: '0.25.0',
      profilesChecked: 1,
      reason: 'compatible'
    })),
    log: line => logs.push(line),
    ...overrides
  }

  return {
    deps,
    dialog: vi.mocked(deps.dialog),
    inspectSource: (overrides.inspectSource ?? inspectSource) as typeof inspectSource,
    migrateSource: (overrides.migrateSource ?? migrateSource) as typeof migrateSource,
    afterMigrate: (overrides.afterMigrate ?? afterMigrate) as typeof afterMigrate,
    userDataDir,
    logs
  }
}

describe('guardSourceToBundleMigration', () => {
  it('never inspects or prompts in Canary, commit, Light, dev, CI, or ephemeral macOS DMG launches', async () => {
    for (const overrides of [
      { installStamp: makeStableStamp({ tag: 'v0.25.0-canary.20261209T120000Z' }) },
      { installStamp: makeStableStamp({ source: 'commit-build', updateMechanism: 'external', tag: null }) },
      { installStamp: makeStableStamp({ payload: 'light' }) },
      { isPackaged: false },
      { env: { CI: '1' } }
    ] as const) {
      const { deps, inspectSource, dialog } = makeDeps(overrides)
      await expect(guardSourceToBundleMigration(deps)).resolves.toEqual({
        action: 'continue',
        reason: 'not-stable-bundle'
      })
      expect(inspectSource).not.toHaveBeenCalled()
      expect(dialog.showMessageBox).not.toHaveBeenCalled()
    }

    const ephemeral = makeDeps({ canProvisionCliLinks: () => false })
    await expect(guardSourceToBundleMigration(ephemeral.deps)).resolves.toEqual({
      action: 'continue',
      reason: 'ephemeral-bundle-location'
    })
    expect(ephemeral.inspectSource).not.toHaveBeenCalled()
  })

  it('explains and changes nothing while the old source install is running hermes update (#125437 V)', async () => {
    const { deps, dialog, migrateSource, userDataDir } = makeDeps({
      // The update's autostash makes the checkout read as modified, which alone would defer silently.
      inspectSource: vi.fn(async () => {
        const clean = makeInspection()

        return {
          ...clean,
          running_update_pids: [4242],
          git: clean.git && { ...clean.git, is_clean: false, safe_to_delete: false, safe_to_switch: false }
        }
      })
    })

    await expect(guardSourceToBundleMigration(deps)).resolves.toEqual({
      action: 'continue',
      reason: 'source-update-running'
    })

    expect(migrateSource).not.toHaveBeenCalled()
    expect(dialog.showMessageBox).toHaveBeenCalledTimes(1)
    expect(dialog.showMessageBox).toHaveBeenCalledWith(
      expect.objectContaining({ message: 'Your previous Hermes Agent install is still updating' })
    )
    expect(String(dialog.showMessageBox.mock.calls[0]?.[0]?.detail)).toContain('process 4242')
    expect(readSourceMigrationPreference(userDataDir)).toBeNull() // the next launch checks again
  })

  it('switches a clean checkout and re-provisions CLI links without a dialog', async () => {
    const { deps, dialog, migrateSource, afterMigrate, userDataDir } = makeDeps()

    await expect(guardSourceToBundleMigration(deps)).resolves.toEqual({
      action: 'continue',
      reason: 'migrated-switched-over',
      sourceRoot: '/home/u/.hermes/hermes-agent'
    })

    expect(dialog.showMessageBox).not.toHaveBeenCalled()
    expect(migrateSource).toHaveBeenCalledWith(
      expect.objectContaining({
        sourceRoot: '/home/u/.hermes/hermes-agent',
        allowDowngrade: false,
        forceStop: false
      })
    )
    expect(afterMigrate).toHaveBeenCalledTimes(1)
    expect(readSourceMigrationPreference(userDataDir)).toEqual({
      dismissed: true,
      outcome: 'switched-over',
      sourceRoot: '/home/u/.hermes/hermes-agent'
    })
  })

  it('leaves the source installation alone when the user chose to keep CLI links unchanged', async () => {
    const { deps, dialog, migrateSource, afterMigrate, userDataDir } = makeDeps({ canRepairLaunchers: () => false })
    await guardSourceToBundleMigration(deps)

    expect(dialog.showMessageBox).not.toHaveBeenCalled()
    expect(migrateSource).not.toHaveBeenCalled()
    expect(afterMigrate).not.toHaveBeenCalled()
    expect(readSourceMigrationPreference(userDataDir)).toBeNull()
  })

  it('allows a switch when only generated launchers block deletion', async () => {
    const { deps, inspectSource, dialog } = makeDeps()
    inspectSource.mockResolvedValueOnce(
      makeInspection({
        can_delete_checkout: false,
        git: {
          ...makeInspection().git!,
          is_clean: false,
          safe_to_delete: false,
          safe_to_switch: true,
          keep_reasons: ['ignored_local_files']
        }
      })
    )

    await expect(guardSourceToBundleMigration(deps)).resolves.toMatchObject({ reason: 'migrated-switched-over' })
    expect(dialog.showMessageBox).not.toHaveBeenCalled()
  })

  it.each(['uncommitted_changes', 'non_official_remote'])('leaves a custom checkout alone: %s', async reason => {
    const report = makeInspection({
      can_delete_checkout: false,
      git: {
        ...makeInspection().git!,
        is_clean: reason !== 'uncommitted_changes',
        is_official_origin: reason !== 'non_official_remote',
        safe_to_delete: false,
        keep_reasons: [reason]
      }
    })
    const { deps, dialog, migrateSource, afterMigrate, userDataDir } = makeDeps({
      inspectSource: vi.fn(async () => report)
    })

    await expect(guardSourceToBundleMigration(deps)).resolves.toEqual({
      action: 'continue',
      reason: 'migration-deferred'
    })
    expect(dialog.showMessageBox).not.toHaveBeenCalled()
    expect(migrateSource).not.toHaveBeenCalled()
    expect(afterMigrate).not.toHaveBeenCalled()
    expect(readSourceMigrationPreference(userDataDir)).toBeNull()
  })

  it('defers without a dialog when a profile database cannot be checked', async () => {
    const report = makeInspection()
    report.downgrade_risk.reasons = ['state_db_schema_unavailable']
    const { deps, dialog, migrateSource } = makeDeps({ inspectSource: vi.fn(async () => report) })

    await expect(guardSourceToBundleMigration(deps)).resolves.toMatchObject({ reason: 'migration-deferred' })
    expect(dialog.showMessageBox).not.toHaveBeenCalled()
    expect(migrateSource).not.toHaveBeenCalled()
  })

  it('runs D7b before state_db_schema_unavailable deferral on actionable managed migrations, keeping dirty checkout deferral', async () => {
    const report = makeInspection()
    report.downgrade_risk.reasons = ['state_db_schema_unavailable']
    const unverified = vi.fn(async () => ({
      ok: false as const,
      stopClass: 'state_compat_unverified' as const,
      status: 'unverified',
      reason: 'database is locked',
      explanation: { message: 'Hermes kept your install', detail: 'detail' },
      blockedProfiles: []
    }))
    const { deps, migrateSource } = makeDeps({
      inspectSource: vi.fn(async () => report),
      checkStateCompat: unverified
    })

    await expect(guardSourceToBundleMigration(deps)).resolves.toMatchObject({
      action: 'exit',
      reason: 'state-compat-blocked',
      stopClass: 'state_compat_unverified'
    })
    expect(unverified).toHaveBeenCalledTimes(1)
    expect(migrateSource).not.toHaveBeenCalled()

    // Dirty/custom checkout still defers without running D7b or prompting.
    const dirtyReport = makeInspection({
      git: {
        ...makeInspection().git!,
        safe_to_delete: false,
        safe_to_switch: false,
        keep_reasons: ['uncommitted_changes']
      }
    })
    dirtyReport.downgrade_risk.reasons = ['state_db_schema_unavailable']
    const dirtyCheck = vi.fn(() => unverified())
    const dirty = makeDeps({
      inspectSource: vi.fn(async () => dirtyReport),
      checkStateCompat: dirtyCheck
    })

    await expect(guardSourceToBundleMigration(dirty.deps)).resolves.toEqual({
      action: 'continue',
      reason: 'migration-deferred'
    })
    expect(dirtyCheck).not.toHaveBeenCalled()
    expect(dirty.dialog.showMessageBox).not.toHaveBeenCalled()
  })

  it('warns prominently and defaults to Not now when downgrade or newer DB schema risk is detected', async () => {
    const riskyReport = makeInspection({
      downgrade_risk: {
        newer_than_bundle: true,
        schema_newer: true,
        source_version: '0.26.0',
        bundle_version: '0.25.0',
        source_schema_version: 37,
        bundle_schema_version: 35,
        reasons: ['source_version_newer', 'db_schema_newer'],
        warning: 'Source install (0.26.0, schema v37) is newer than this bundle (0.25.0, schema v35).'
      }
    })
    const { deps, dialog, migrateSource } = makeDeps({
      inspectSource: vi.fn(async () => riskyReport)
    })
    dialog.showMessageBox.mockImplementationOnce(async options => ({
      response: options.defaultId ?? 0,
      checkboxChecked: false
    }))

    await expect(guardSourceToBundleMigration(deps)).resolves.toEqual({
      action: 'continue',
      reason: 'user-declined',
      remembered: false
    })

    expect(dialog.showMessageBox).toHaveBeenCalledWith(
      expect.objectContaining({
        type: 'warning',
        buttons: ['Switch anyway', 'Not now'],
        defaultId: 1,
        cancelId: 1,
        detail: expect.stringMatching(/schema v37/)
      })
    )
    expect(migrateSource).not.toHaveBeenCalled()
  })

  it('allows an older version only after confirmation and does not repeat the warning', async () => {
    const warning = 'Your source install is newer.'
    const { deps, dialog, inspectSource, migrateSource } = makeDeps()
    inspectSource.mockResolvedValueOnce(
      makeInspection({ downgrade_risk: { ...makeInspection().downgrade_risk, newer_than_bundle: true, warning } })
    )
    dialog.showMessageBox.mockResolvedValueOnce({ response: 0, checkboxChecked: false })
    migrateSource.mockResolvedValueOnce(makeMigrationResult({ warnings: [warning] }))

    await expect(guardSourceToBundleMigration(deps)).resolves.toMatchObject({ reason: 'migrated-switched-over' })
    expect(dialog.showMessageBox).toHaveBeenCalledTimes(1)
    expect(dialog.showMessageBox).toHaveBeenCalledWith(expect.objectContaining({ type: 'warning', detail: warning }))
    expect(migrateSource).toHaveBeenCalledWith(expect.objectContaining({ allowDowngrade: true, forceStop: false }))
  })

  it('does not stop active work or remember a switch on Cancel', async () => {
    const { deps, dialog, migrateSource, userDataDir } = makeDeps()
    migrateSource.mockResolvedValueOnce(makeMigrationResult({ ok: false, status: 'live_work_blocked' }))
    dialog.showMessageBox.mockImplementationOnce(async options => ({
      response: options.defaultId ?? 0,
      checkboxChecked: false
    }))

    await expect(guardSourceToBundleMigration(deps)).resolves.toMatchObject({ reason: 'live-work-cancelled' })
    expect(migrateSource).toHaveBeenCalledTimes(1)
    expect(migrateSource).toHaveBeenCalledWith(expect.objectContaining({ forceStop: false }))
    expect(readSourceMigrationPreference(userDataDir)).toBeNull()
  })

  it('asks only to stop active work before retrying with forceStop', async () => {
    const { deps, dialog, migrateSource } = makeDeps()
    migrateSource
      .mockResolvedValueOnce(
        makeMigrationResult({
          ok: false,
          status: 'live_work_blocked',
          deleted_checkout: false,
          live_work_units: ['session:abc']
        })
      )
      .mockResolvedValueOnce(makeMigrationResult())

    dialog.showMessageBox.mockResolvedValueOnce({ response: 0, checkboxChecked: false })

    await expect(guardSourceToBundleMigration(deps)).resolves.toEqual({
      action: 'continue',
      reason: 'migrated-switched-over',
      sourceRoot: '/home/u/.hermes/hermes-agent'
    })

    expect(dialog.showMessageBox).toHaveBeenCalledTimes(1)
    expect(dialog.showMessageBox).toHaveBeenCalledWith(
      expect.objectContaining({
        buttons: ['Stop work and switch', 'Cancel'],
        defaultId: 1,
        cancelId: 1,
        detail: expect.stringMatching(/interrupt.*chats.*background jobs[\s\S]*session:abc/)
      })
    )
    expect(migrateSource).toHaveBeenNthCalledWith(1, expect.objectContaining({ forceStop: false }))
    expect(migrateSource).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({ forceStop: true, allowDowngrade: false })
    )
  })

  it('respects a remembered decline even after the source install becomes compatible', async () => {
    const declined = makeDeps()
    declined.inspectSource.mockResolvedValueOnce(
      makeInspection({ downgrade_risk: { ...makeInspection().downgrade_risk, schema_newer: true } })
    )
    declined.dialog.showMessageBox.mockResolvedValueOnce({ response: 1, checkboxChecked: true })

    await expect(guardSourceToBundleMigration(declined.deps)).resolves.toEqual({
      action: 'continue',
      reason: 'user-declined',
      remembered: true
    })
    expect(readSourceMigrationPreference(declined.userDataDir)?.outcome).toBe('declined')
    await expect(guardSourceToBundleMigration(declined.deps)).resolves.toMatchObject({ reason: 'dismissed' })
    expect(declined.migrateSource).not.toHaveBeenCalled()
    expect(declined.dialog.showMessageBox).toHaveBeenCalledTimes(1)
  })

  it('keeps a remembered decline for A after switching B', async () => {
    const { deps, dialog, inspectSource, migrateSource } = makeDeps()
    const otherRoot = '/other/home/.hermes/hermes-agent'
    inspectSource
      .mockResolvedValueOnce(
        makeInspection({ downgrade_risk: { ...makeInspection().downgrade_risk, schema_newer: true } })
      )
      .mockResolvedValueOnce(makeInspection({ source_root: otherRoot }))
    dialog.showMessageBox.mockResolvedValueOnce({ response: 1, checkboxChecked: true })
    migrateSource.mockResolvedValueOnce(makeMigrationResult({ source_root: otherRoot }))

    await expect(guardSourceToBundleMigration(deps)).resolves.toMatchObject({
      reason: 'user-declined',
      remembered: true
    })
    await expect(guardSourceToBundleMigration(deps)).resolves.toMatchObject({ reason: 'migrated-switched-over' })
    await expect(guardSourceToBundleMigration(deps)).resolves.toMatchObject({ reason: 'dismissed' })
    expect(migrateSource).toHaveBeenCalledTimes(1)
    expect(dialog.showMessageBox).toHaveBeenCalledTimes(1)
  })

  it('replaces dangling source launchers without a setup dialog', async () => {
    const dangling = makeDeps({
      inspectSource: vi.fn(async () =>
        makeInspection({
          found: false,
          source_root: null,
          git: null,
          can_delete_checkout: false,
          running_gateway_pids: [],
          services: [],
          cli_shims: [],
          dangling_shims: ['/home/u/.local/bin/hermes']
        })
      ),
      migrateSource: vi.fn(async () =>
        makeMigrationResult({ status: 'cleaned_dangling_shims', source_root: null, deleted_checkout: false })
      )
    })

    await expect(guardSourceToBundleMigration(dangling.deps)).resolves.toEqual({
      action: 'continue',
      reason: 'cleaned-dangling'
    })
    expect(dangling.dialog.showMessageBox).not.toHaveBeenCalled()
    expect(dangling.afterMigrate).toHaveBeenCalledTimes(1)
  })

  describe('accepted migration that left source launchers behind', () => {
    const keptRoot = '/home/u/.hermes/hermes-agent'
    const staleLauncher = 'C:\\Users\\u\\.hermes\\bin\\hermes.cmd'
    const liveLauncher = '/home/u/.local/bin/hermes'

    function danglingReport(overrides: Partial<SourceInspectionReport> = {}): SourceInspectionReport {
      return makeInspection({
        found: false,
        source_root: null,
        git: null,
        can_delete_checkout: false,
        running_gateway_pids: [],
        services: [],
        cli_shims: [],
        dangling_shims: [staleLauncher],
        repairable_shims: [staleLauncher],
        ...overrides
      })
    }

    function clean(): SourceInspectionReport {
      return danglingReport({ dangling_shims: [], repairable_shims: [] })
    }

    function seed(userDataDir: string, preference: SourceMigrationPreference): void {
      fs.writeFileSync(path.join(userDataDir, 'source-migration-guard.json'), JSON.stringify(preference))
    }

    function repaired(): SourceMigrationExecutionResult {
      return makeMigrationResult({ status: 'cleaned_dangling_shims', source_root: null, deleted_checkout: false })
    }

    it('switches a new checkout after an earlier rootless cleanup', async () => {
      const { deps, userDataDir, migrateSource, dialog } = makeDeps()
      seed(userDataDir, { dismissed: true, outcome: 'cleaned-dangling', sourceRoot: null })

      await expect(guardSourceToBundleMigration(deps)).resolves.toMatchObject({ reason: 'migrated-switched-over' })
      expect(migrateSource).toHaveBeenCalledTimes(1)
      expect(dialog.showMessageBox).not.toHaveBeenCalled()
    })

    it('never repairs while launcher provisioning is suppressed (Linux downgrade kept links unchanged)', async () => {
      const inspectSource = vi.fn(async () => danglingReport())
      const { deps, dialog, migrateSource, afterMigrate, userDataDir } = makeDeps({
        inspectSource,
        canRepairLaunchers: () => false
      })
      seed(userDataDir, { dismissed: true, outcome: 'cleaned-dangling', sourceRoot: null })

      const result = await guardSourceToBundleMigration(deps)
      expect(result.reason).not.toBe('repaired-launchers')
      expect(migrateSource).not.toHaveBeenCalled()
      expect(afterMigrate).not.toHaveBeenCalled()
      expect(dialog.showMessageBox).not.toHaveBeenCalled()
      expect(readSourceMigrationPreference(userDataDir)).toEqual({
        dismissed: true,
        outcome: 'cleaned-dangling',
        sourceRoot: null
      })
    })

    it('stays retryable when the repaired launcher is not a working command afterwards', async () => {
      const inspectSource = vi
        .fn<() => Promise<SourceInspectionReport>>()
        .mockResolvedValueOnce(danglingReport())
        .mockResolvedValueOnce(clean())
      const migrateSource = vi.fn<SourceMigrationGuardDeps['migrateSource']>().mockResolvedValue(repaired())
      const launcherWorks = vi.fn(() => false)
      const { deps, userDataDir } = makeDeps({ inspectSource, migrateSource, launcherWorks })
      seed(userDataDir, { dismissed: true, outcome: 'cleaned-dangling', sourceRoot: null })

      const result = await guardSourceToBundleMigration(deps)
      expect(result.reason).toBe('repair-failed')
      expect(result.error).toContain('not a working command')
      expect(launcherWorks).toHaveBeenCalled()
      expect(readSourceMigrationPreference(userDataDir)?.repair?.state).toBe('failed')
    })

    it('first launch saves cleaned-dangling with a warning; second launch repairs and verifies the launcher', async () => {
      const inspectSource = vi
        .fn<() => Promise<SourceInspectionReport>>()
        .mockResolvedValueOnce(danglingReport())
        .mockResolvedValueOnce(danglingReport())
        .mockResolvedValueOnce(clean())
      const migrateSource = vi
        .fn<SourceMigrationGuardDeps['migrateSource']>()
        .mockResolvedValueOnce(
          makeMigrationResult({
            status: 'cleaned_dangling_shims',
            source_root: null,
            deleted_checkout: false,
            removed_shims: [],
            warnings: ['could not remove launcher: simulated sharing failure']
          })
        )
        .mockResolvedValueOnce(repaired())
      const { deps, dialog, userDataDir, afterMigrate } = makeDeps({ inspectSource, migrateSource })

      await expect(guardSourceToBundleMigration(deps)).resolves.toEqual({
        action: 'continue',
        reason: 'migrated-partial'
      })
      expect(readSourceMigrationPreference(userDataDir)?.outcome).toBe('cleaned-dangling')
      expect(dialog.showMessageBox.mock.calls[0]![0].detail).toContain('simulated sharing failure')

      dialog.showMessageBox.mockClear()
      await expect(guardSourceToBundleMigration(deps)).resolves.toEqual({
        action: 'continue',
        reason: 'repaired-launchers'
      })
      expect(dialog.showMessageBox).not.toHaveBeenCalled()
      expect(migrateSource).toHaveBeenLastCalledWith(
        expect.objectContaining({ sourceRoot: null, forceStop: false, repairDanglingShims: true })
      )
      expect(afterMigrate).toHaveBeenCalledTimes(2)
      expect(inspectSource).toHaveBeenCalledTimes(3)
      expect(readSourceMigrationPreference(userDataDir)).toEqual({
        dismissed: true,
        outcome: 'cleaned-dangling',
        sourceRoot: null
      })

      // Clean repeat: nothing left, nothing runs.
      inspectSource.mockResolvedValue(clean())
      await expect(guardSourceToBundleMigration(deps)).resolves.toEqual({
        action: 'continue',
        reason: 'no-source-install'
      })
      expect(migrateSource).toHaveBeenCalledTimes(2)
    })

    it('leaves the working CLI of a kept checkout alone: no repair call and no failure dialog', async () => {
      // The fake keeps reporting the live launcher on every inspection, as a real kept checkout would.
      const kept = makeInspection({
        can_delete_checkout: false,
        running_gateway_pids: [],
        services: [],
        cli_shims: [liveLauncher],
        dangling_shims: [],
        repairable_shims: []
      })
      const { deps, dialog, migrateSource, userDataDir } = makeDeps({ inspectSource: vi.fn(async () => kept) })
      seed(userDataDir, { dismissed: true, outcome: 'switched-over', sourceRoot: kept.source_root })

      for (let launch = 0; launch < 2; launch += 1) {
        await expect(guardSourceToBundleMigration(deps)).resolves.toEqual({ action: 'continue', reason: 'dismissed' })
      }

      expect(migrateSource).not.toHaveBeenCalled()
      expect(dialog.showMessageBox).not.toHaveBeenCalled()
      expect(readSourceMigrationPreference(userDataDir)?.repair).toBeUndefined()
    })

    it('repairs only the dangling launcher when a live one remains, and does not report failure', async () => {
      const mixed = makeInspection({
        source_root: keptRoot,
        can_delete_checkout: false,
        running_gateway_pids: [],
        services: [],
        cli_shims: [liveLauncher],
        dangling_shims: [staleLauncher],
        repairable_shims: [staleLauncher]
      })
      const after = { ...mixed, dangling_shims: [], repairable_shims: [] }
      const inspectSource = vi
        .fn<() => Promise<SourceInspectionReport>>()
        .mockResolvedValueOnce(mixed)
        .mockResolvedValue(after)
      const migrateSource = vi.fn(async () => repaired())
      const { deps, dialog, userDataDir } = makeDeps({ inspectSource, migrateSource })
      seed(userDataDir, { dismissed: true, outcome: 'switched-over', sourceRoot: keptRoot })

      await expect(guardSourceToBundleMigration(deps)).resolves.toEqual({
        action: 'continue',
        reason: 'repaired-launchers'
      })
      expect(migrateSource).toHaveBeenCalledTimes(1)
      expect(dialog.showMessageBox).not.toHaveBeenCalled()
    })

    it('verifies against all remaining dangling launchers, not just the repairable subset', async () => {
      const inspectSource = vi
        .fn<() => Promise<SourceInspectionReport>>()
        .mockResolvedValueOnce(danglingReport())
        // Still dangling but no longer classified repairable: the repair did not happen.
        .mockResolvedValueOnce(danglingReport({ repairable_shims: [] }))
      const { deps, userDataDir } = makeDeps({ inspectSource, migrateSource: vi.fn(async () => repaired()) })
      seed(userDataDir, { dismissed: true, outcome: 'cleaned-dangling', sourceRoot: null })

      const result = await guardSourceToBundleMigration(deps)
      expect(result).toMatchObject({ action: 'continue', reason: 'repair-failed' })
      expect(result.error).toContain(staleLauncher)
    })

    it('does nothing automatically for an older report without repairable_shims', async () => {
      const older = danglingReport()
      delete older.repairable_shims
      const { deps, dialog, migrateSource, userDataDir } = makeDeps({ inspectSource: vi.fn(async () => older) })
      seed(userDataDir, { dismissed: true, outcome: 'cleaned-dangling', sourceRoot: null })

      await expect(guardSourceToBundleMigration(deps)).resolves.toEqual({ action: 'continue', reason: 'dismissed' })
      expect(migrateSource).not.toHaveBeenCalled()
      expect(dialog.showMessageBox).not.toHaveBeenCalled()
    })

    it('alerts once for a persistent failure but recovers automatically on a later unlocked launch', async () => {
      let locked = true
      const inspectSource = vi.fn(async () => (locked ? danglingReport() : clean()))
      const migrateSource = vi.fn(async () => repaired())
      const { deps, dialog, userDataDir } = makeDeps({ inspectSource, migrateSource })
      seed(userDataDir, { dismissed: true, outcome: 'cleaned-dangling', sourceRoot: null })

      const first = await guardSourceToBundleMigration(deps)
      expect(first).toMatchObject({ action: 'continue', reason: 'repair-failed' })
      expect(first.error).toContain('still present')
      expect(dialog.showMessageBox).toHaveBeenCalledWith(expect.objectContaining({ buttons: ['Continue'] }))
      await expect(guardSourceToBundleMigration(deps)).resolves.toMatchObject({ reason: 'repair-failed' })
      await expect(guardSourceToBundleMigration(deps)).resolves.toMatchObject({ reason: 'repair-failed' })
      expect(dialog.showMessageBox).toHaveBeenCalledTimes(1)
      expect(readSourceMigrationPreference(userDataDir)?.repair).toEqual({
        evidence: [staleLauncher],
        state: 'failed',
        attempts: 3
      })

      // The lock clears: the next launch repairs, verifies and forgets the failure, without a dialog.
      inspectSource.mockImplementationOnce(async () => danglingReport())
      locked = false
      await expect(guardSourceToBundleMigration(deps)).resolves.toEqual({
        action: 'continue',
        reason: 'repaired-launchers'
      })
      expect(migrateSource).toHaveBeenCalledTimes(4)
      expect(dialog.showMessageBox).toHaveBeenCalledTimes(1)
      expect(readSourceMigrationPreference(userDataDir)).toEqual({
        dismissed: true,
        outcome: 'cleaned-dangling',
        sourceRoot: null
      })
    })

    it('keeps a not-ok repair result retryable instead of recording success', async () => {
      const migrateSource = vi.fn(async () =>
        makeMigrationResult({
          ok: false,
          status: 'failed',
          source_root: null,
          deleted_checkout: false,
          error: 'replacement unavailable'
        })
      )
      const { deps, userDataDir, afterMigrate } = makeDeps({
        inspectSource: vi.fn(async () => danglingReport()),
        migrateSource
      })
      seed(userDataDir, { dismissed: true, outcome: 'migrated-deleted', sourceRoot: keptRoot })

      await expect(guardSourceToBundleMigration(deps)).resolves.toEqual({
        action: 'continue',
        reason: 'repair-failed',
        error: 'replacement unavailable'
      })
      expect(afterMigrate).not.toHaveBeenCalled()
      expect(readSourceMigrationPreference(userDataDir)?.repair?.state).toBe('failed')
    })

    it('does not declare success when CLI provisioning or the re-inspection throws', async () => {
      const failingAfter = makeDeps({
        inspectSource: vi.fn(async () => clean()).mockResolvedValueOnce(danglingReport()),
        migrateSource: vi.fn(async () => repaired()),
        afterMigrate: vi.fn(async () => {
          throw new Error('link failed')
        })
      })
      seed(failingAfter.userDataDir, { dismissed: true, outcome: 'cleaned-dangling', sourceRoot: null })
      await expect(guardSourceToBundleMigration(failingAfter.deps)).resolves.toEqual({
        action: 'continue',
        reason: 'repair-failed',
        error: 'link failed'
      })

      const failingVerify = makeDeps({
        inspectSource: vi
          .fn<() => Promise<SourceInspectionReport>>()
          .mockResolvedValueOnce(danglingReport())
          .mockRejectedValueOnce(new Error('inspect crashed')),
        migrateSource: vi.fn(async () => repaired())
      })
      seed(failingVerify.userDataDir, { dismissed: true, outcome: 'cleaned-dangling', sourceRoot: null })
      await expect(guardSourceToBundleMigration(failingVerify.deps)).resolves.toEqual({
        action: 'continue',
        reason: 'repair-failed',
        error: 'inspect crashed'
      })
    })

    it('never uses launcher repair for declines, legacy dismissals, other checkouts, downgrade risk or live work', async () => {
      const cases: Array<[SourceMigrationPreference, SourceInspectionReport]> = [
        [{ dismissed: true, outcome: 'declined', sourceRoot: null }, danglingReport()],
        [{ dismissed: true }, danglingReport()],
        [
          { dismissed: true, outcome: 'switched-over', sourceRoot: keptRoot },
          danglingReport({
            downgrade_risk: { ...makeInspection().downgrade_risk, newer_than_bundle: true }
          })
        ],
        [
          { dismissed: true, outcome: 'switched-over', sourceRoot: keptRoot },
          danglingReport({ live_work_units: ['session:a'] })
        ],
        [
          { dismissed: true, outcome: 'switched-over', sourceRoot: keptRoot },
          danglingReport({ dangling_shims: [], repairable_shims: [], running_gateway_pids: [4242] })
        ]
      ]

      for (const [preference, report] of cases) {
        const { deps, dialog, migrateSource, userDataDir } = makeDeps({ inspectSource: vi.fn(async () => report) })
        seed(userDataDir, preference)

        await expect(guardSourceToBundleMigration(deps)).resolves.toEqual({ action: 'continue', reason: 'dismissed' })
        expect(migrateSource).not.toHaveBeenCalled()
        expect(dialog.showMessageBox).not.toHaveBeenCalled()
      }

      // A different checkout needs a fresh migration, not a repair of the previous launchers.
      const otherRoot = '/home/u/src/other-hermes'
      const other = makeDeps({
        inspectSource: vi.fn(async () => makeInspection({ source_root: otherRoot, repairable_shims: [staleLauncher] }))
      })
      seed(other.userDataDir, { dismissed: true, outcome: 'switched-over', sourceRoot: keptRoot })
      other.migrateSource.mockResolvedValueOnce(makeMigrationResult({ source_root: otherRoot }))
      await guardSourceToBundleMigration(other.deps)
      expect(other.migrateSource).toHaveBeenCalledWith(
        expect.objectContaining({ sourceRoot: otherRoot, forceStop: false })
      )
      expect(other.dialog.showMessageBox).not.toHaveBeenCalled()
    })

    it('defers leftover services after an accepted migration instead of prompting or saving Not now', async () => {
      const report = makeInspection({
        running_gateway_pids: [],
        services: [
          { kind: 'pending_reregister', profile: 'default', identifier: 'hermes-gateway', path: null, enabled: true }
        ],
        cli_shims: []
      })
      const { deps, dialog, migrateSource, userDataDir } = makeDeps({ inspectSource: vi.fn(async () => report) })
      seed(userDataDir, { dismissed: true, outcome: 'migrated-deleted', sourceRoot: report.source_root })

      await expect(guardSourceToBundleMigration(deps)).resolves.toEqual({ action: 'continue', reason: 'dismissed' })
      expect(migrateSource).not.toHaveBeenCalled()
      expect(dialog.showMessageBox).not.toHaveBeenCalled()
      expect(readSourceMigrationPreference(userDataDir)).toEqual({
        dismissed: true,
        outcome: 'migrated-deleted',
        sourceRoot: report.source_root
      })
    })
  })
})

describe('accepted migration source root', () => {
  it('names the migrated checkout on a successful switch with warnings (migrated-partial), never on failures', async () => {
    const warning = 'Could not remove an old launcher'
    const partial = makeDeps({
      migrateSource: vi.fn(async () => makeMigrationResult({ warnings: [warning] }))
    })

    await expect(guardSourceToBundleMigration(partial.deps)).resolves.toEqual({
      action: 'continue',
      reason: 'migrated-partial',
      sourceRoot: '/home/u/.hermes/hermes-agent'
    })

    const [notice] = partial.dialog.showMessageBox.mock.calls[0]!
    expect(notice.message).toMatch(/switched/i)
    expect(notice.detail).toContain(warning)

    const failed = makeDeps({ migrateSource: vi.fn(async () => makeMigrationResult({ ok: false, status: 'failed' })) })
    const result = await guardSourceToBundleMigration(failed.deps)

    expect(result.reason).toBe('migration-failed')
    expect(result.action === 'continue' ? result.sourceRoot : undefined).toBeUndefined()
  })

  it('blocks source migration and stale-launcher repair on D7b refusal (pre-check, omitted, or lock-held Python refusal)', async () => {
    const blocked = {
      ok: false as const,
      stopClass: 'incompatible_saved_state' as const,
      status: 'incompatible_downgrade',
      reason: 'default (incompatible_downgrade: future_src)',
      explanation: {
        message: 'Hermes kept your install: the target release cannot read saved state',
        detail: 'Remedy.'
      },
      blockedProfiles: []
    }

    // Blocks before downgrade warning or migration, and never writes dismissed preference.
    const pre = makeDeps({
      inspectSource: vi.fn(async () =>
        makeInspection({
          downgrade_risk: {
            newer_than_bundle: true,
            schema_newer: true,
            source_version: '0.26.0',
            bundle_version: '0.25.0',
            source_schema_version: 40,
            bundle_schema_version: 35,
            reasons: ['schema_newer'],
            warning: 'Source is newer'
          }
        })
      ),
      checkStateCompat: vi.fn(async () => blocked)
    })
    const preRes = await guardSourceToBundleMigration(pre.deps)
    expect(preRes).toMatchObject({
      action: 'exit',
      reason: 'state-compat-blocked',
      stopClass: 'incompatible_saved_state'
    })
    expect(pre.migrateSource).not.toHaveBeenCalled()
    expect(pre.afterMigrate).not.toHaveBeenCalled()
    expect(fs.existsSync(path.join(pre.userDataDir, 'source-migration-guard.json'))).toBe(false)

    // Omitted checkStateCompat fails closed.
    const omitted = makeDeps({ checkStateCompat: undefined })
    await expect(guardSourceToBundleMigration(omitted.deps)).resolves.toMatchObject({
      action: 'exit',
      reason: 'state-compat-blocked',
      stopClass: 'state_compat_unverified'
    })
    expect(omitted.migrateSource).not.toHaveBeenCalled()

    // Lock-held Python refusal with stop_class surfaces as state-compat-blocked without saving dismissed.
    const lockRefused = makeDeps({
      migrateSource: vi.fn(async () =>
        makeMigrationResult({
          ok: false,
          status: 'refused',
          error: 'blocked under lock',
          stop_class: 'incompatible_saved_state'
        })
      )
    })
    await expect(guardSourceToBundleMigration(lockRefused.deps)).resolves.toMatchObject({
      action: 'exit',
      reason: 'state-compat-blocked',
      stopClass: 'incompatible_saved_state'
    })
    expect(lockRefused.afterMigrate).not.toHaveBeenCalled()
    expect(fs.existsSync(path.join(lockRefused.userDataDir, 'source-migration-guard.json'))).toBe(false)

    // Repair path also blocks before calling migrateSource and does not record repair failure.
    const repair = makeDeps({
      inspectSource: vi.fn(async () =>
        makeInspection({
          found: false,
          source_root: null,
          cli_shims: [],
          dangling_shims: ['/home/u/.local/bin/hermes'],
          repairable_shims: ['/home/u/.local/bin/hermes']
        })
      ),
      checkStateCompat: vi.fn(async () => blocked)
    })
    fs.writeFileSync(
      path.join(repair.userDataDir, 'source-migration-guard.json'),
      JSON.stringify({ dismissed: true, outcome: 'switched-over' })
    )
    await expect(guardSourceToBundleMigration(repair.deps)).resolves.toMatchObject({
      action: 'exit',
      reason: 'state-compat-blocked',
      stopClass: 'incompatible_saved_state'
    })
    expect(repair.migrateSource).not.toHaveBeenCalled()

    // A rejected refusal dialog still exits with state-compat-blocked on both migrate and repair paths.
    const rejectedDialog = makeDeps({ checkStateCompat: vi.fn(async () => blocked) })
    rejectedDialog.dialog.showMessageBox.mockRejectedValueOnce(new Error('dialog unavailable'))
    await expect(guardSourceToBundleMigration(rejectedDialog.deps)).resolves.toMatchObject({
      action: 'exit',
      reason: 'state-compat-blocked',
      stopClass: 'incompatible_saved_state'
    })
    repair.dialog.showMessageBox.mockRejectedValueOnce(new Error('dialog unavailable'))
    await expect(guardSourceToBundleMigration(repair.deps)).resolves.toMatchObject({
      action: 'exit',
      reason: 'state-compat-blocked',
      stopClass: 'incompatible_saved_state'
    })
  })
})
