import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { acquirePrimaryOrSecondaryLock, runSecondaryBundleHandoff } from './bundle-launch-handoff'
import type { InstallStamp } from './install-stamp'
import { handleSecondInstance } from './main-window-lifecycle'

// The prompt itself: show the dialog through the real deps the handoff passes in.
vi.mock('./mac-applications-guard', async importOriginal => {
  const actual = await importOriginal<object>()

  return {
    ...actual,
    guardMacApplicationsLaunch: async (deps: { dialog: { showMessageBox: (o: object) => Promise<unknown> } }) => {
      await deps.dialog.showMessageBox({ message: 'Update installed Hermes from 1.0.2 to 1.0.3?' })

      return { action: 'continue' }
    }
  }
})

const DMG_EXEC = '/Volumes/Hermes Agent/Hermes Agent.app/Contents/MacOS/Hermes Agent'
const INSTALLED = '/Applications/Hermes Agent.app'
const USER_DATA = '/Users/u/Library/Application Support/Hermes'

const stamp: InstallStamp = {
  schemaVersion: 1,
  distribution: 'desktop-app',
  payload: 'bundled',
  source: 'build',
  tag: 'v1.0.3',
  commit: 'abc1234567890',
  commitDate: 1700000000,
  branch: 'main',
  builtAt: '2026-12-09T00:00:00Z',
  dirty: false,
  baseVersion: '1.0.3',
  displayVersion: '1.0.3',
  distance: 0,
  updateMechanism: 'electron-updater'
}

/**
 * One macOS session: the installed v1.0.2 primary holds the lock and runs its real
 * `second-instance` handler (main.ts -> handleSecondInstance), whose focus activates its
 * window over whatever is frontmost. LaunchServices makes the freshly opened DMG copy frontmost.
 */
function macSession() {
  const screen = { frontmost: 'primary' as 'primary' | 'handoff', activations: 0, promptShownOver: [] as string[] }
  let primaryHoldsLock = true

  const primaryWindow = {
    isDestroyed: () => false,
    isMinimized: () => false,
    isVisible: () => true,
    isFocused: () => screen.frontmost === 'primary',
    restore: () => undefined,
    show: () => undefined,
    focus: () => undefined
  }

  const deliverSecondInstance = (argv: string[]) =>
    handleSecondInstance(argv, {
      mainWindow: primaryWindow,
      launchGuard: { action: 'continue' } as never,
      deepLinkSchemes: ['hermes'],
      handleDeepLink: () => undefined,
      createWindow: () => undefined,
      focusWindow: () => {
        screen.activations += 1
        screen.frontmost = 'primary'
      },
      log: () => undefined
    })

  const handoffApp = {
    isPackaged: true,
    getPath: () => USER_DATA,
    getVersion: () => '1.0.3',
    isInApplicationsFolder: () => false,
    moveToApplicationsFolder: () => false,
    exit: vi.fn(),
    requestSingleInstanceLock: () => {
      if (!primaryHoldsLock) {
        primaryHoldsLock = true

        return true
      }

      deliverSecondInstance(['Hermes Agent'])

      return false
    }
  }

  const dialog = {
    showMessageBox: vi.fn(async () => {
      screen.promptShownOver.push(screen.frontmost)

      return { response: 1, checkboxChecked: false }
    })
  }

  return { screen, handoffApp, dialog, deliverSecondInstance }
}

const handoffCheck = {
  homeDir: '/Users/u',
  access: () => {
    throw Object.assign(new Error('read-only'), { code: 'EROFS' })
  },
  exists: (target: string) => target === INSTALLED,
  readBundleVersion: (target: string) => (target === INSTALLED ? '1.0.2' : '1.0.3')
}

describe('macOS DMG upgrade prompt stays in front of the running older app', () => {
  const realPlatform = process.platform

  beforeEach(() => {
    Object.defineProperty(process, 'platform', { value: 'darwin' })
  })

  afterEach(() => {
    Object.defineProperty(process, 'platform', { value: realPlatform })
  })

  it('the handoff never sends second-instance, so the running app never steals focus from the prompt', async () => {
    const { screen, handoffApp, dialog } = macSession()

    const lock = acquirePrimaryOrSecondaryLock({
      app: handoffApp as never,
      installStamp: stamp,
      platform: 'darwin',
      execPath: DMG_EXEC,
      env: {},
      argv: ['Hermes Agent'],
      handoffCheck,
      readMacLockOwnerBundle: () => INSTALLED
    })

    expect(lock).toMatchObject({ isPrimaryInstance: false, secondaryBundleHandoff: true })
    // `open` / `open -n` activates the newly launched DMG copy.
    screen.frontmost = 'handoff'

    await runSecondaryBundleHandoff({
      app: handoffApp as never,
      dialog: dialog as never,
      appName: 'Hermes Agent',
      isPackaged: true,
      installStamp: stamp,
      hermesHome: USER_DATA,
      resourcesPath: '/Volumes/Hermes Agent/Hermes Agent.app/Contents/Resources',
      log: () => undefined
    })

    expect(dialog.showMessageBox).toHaveBeenCalledTimes(1)
    expect(screen.activations).toBe(0)
    expect(screen.promptShownOver).toEqual(['handoff'])
    expect(handoffApp.exit).toHaveBeenCalledWith(0)
  })

  it('ordinary duplicate launches still notify the running app and focus it', () => {
    const { screen, deliverSecondInstance } = macSession()

    screen.frontmost = 'handoff'
    deliverSecondInstance(['Hermes Agent'])

    expect(screen.activations).toBe(1)
    expect(screen.frontmost).toBe('primary')
  })
})
