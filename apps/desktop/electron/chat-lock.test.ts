import { scryptSync } from 'node:crypto'
import { EventEmitter } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  CHAT_LOCK_FILE,
  type ChatLockIo,
  type ChatLockSnapshot,
  createChatLockStore,
  createFileChatLockIo,
  MAX_FAILED_ATTEMPTS,
  PASSCODE_COOLDOWN_MS
} from './chat-lock'
import {
  attachChatLockLifecycle,
  beginChatLockNativeDialog,
  type ChatLockAppLike,
  type ChatLockIpcMainLike,
  type ChatLockPowerMonitorLike,
  type ChatLockWindowLike,
  getChatLockDialogOpenCount,
  resetChatLockDialogOpenCountForTests,
  withChatLockNativeDialog
} from './chat-lock-ipc'

function memoryIo(initial: string | null = null): ChatLockIo & { getRaw: () => string | null } {
  let raw = initial

  return {
    getRaw: () => raw,
    readText: () => raw,
    writeText: text => {
      raw = text
    }
  }
}

function makeFakeWindow(focused = true): EventEmitter &
  ChatLockWindowLike & {
    destroyed: boolean
    focused: boolean
    sent: Array<{ channel: string; payload: unknown }>
  } {
  const win = Object.assign(new EventEmitter(), {
    destroyed: false,
    focused,
    sent: [] as Array<{ channel: string; payload: unknown }>,
    isDestroyed() {
      return this.destroyed
    },
    isFocused() {
      return this.focused
    },
    webContents: {
      isDestroyed: () => win.destroyed,
      send: (channel: string, payload: unknown) => {
        win.sent.push({ channel, payload })
      }
    }
  })

  return win
}

function makeFakeLifecycleHost(initialWindows: ReturnType<typeof makeFakeWindow>[] = []) {
  const appEmitter = new EventEmitter()
  const powerEmitter = new EventEmitter()
  let idleSeconds = 0
  const handlers = new Map<string, (event: unknown, ...args: unknown[]) => unknown>()
  const syncListeners = new Map<string, (event: { returnValue: unknown }, ...args: unknown[]) => void>()
  const windows = [...initialWindows]

  const ipcMain: ChatLockIpcMainLike = {
    handle: (channel, listener) => {
      handlers.set(channel, listener)
    },
    on: (channel, listener) => {
      syncListeners.set(channel, listener)
    }
  }

  const powerMonitor: ChatLockPowerMonitorLike = {
    getSystemIdleTime: () => idleSeconds,
    on: (event: 'lock-screen' | 'suspend', listener: () => void) => powerEmitter.on(event, listener),
    removeListener: (event: 'lock-screen' | 'suspend', listener: () => void) =>
      powerEmitter.removeListener(event, listener)
  }

  const appLike: ChatLockAppLike = {
    isReady: () => true,
    on: (event: 'before-quit' | 'browser-window-created', listener: (...args: any[]) => void) =>
      appEmitter.on(event, listener)
  }

  return {
    appEmitter,
    appLike,
    handlers,
    ipcMain,
    powerEmitter,
    powerMonitor,
    setIdleSeconds: (seconds: number) => {
      idleSeconds = seconds
    },
    syncListeners,
    windows
  }
}

describe('electron/chat-lock store', () => {
  const tempDirs: string[] = []

  afterEach(() => {
    vi.useRealTimers()

    for (const dir of tempDirs.splice(0)) {
      fs.rmSync(dir, { force: true, recursive: true })
    }
  })

  it('validates passcode bounds, stores a salted scrypt hash (never plaintext), and rejects duplicate setup', () => {
    const io = memoryIo()
    const store = createChatLockStore({ io })

    expect(store.status().hasPasscode).toBe(false)
    expect(store.setPasscode('12345').error).toBe('too_short')
    expect(store.setPasscode('a'.repeat(257)).error).toBe('too_long')

    const created = store.setPasscode('amber-otter-42')
    expect(created.ok).toBe(true)
    expect(created.snapshot.hasPasscode).toBe(true)

    const raw = io.getRaw() ?? ''
    expect(raw).not.toContain('amber-otter-42')
    const parsed = JSON.parse(raw) as { verifier: { hash: string; params: { N: number }; salt: string } }
    expect(parsed.verifier.salt).toMatch(/^[0-9a-f]{32}$/)
    expect(parsed.verifier.hash).toMatch(/^[0-9a-f]{64}$/)
    expect(parsed.verifier.params.N).toBeGreaterThanOrEqual(16_384)

    expect(store.setPasscode('another-secret').error).toBe('already_set')
  })

  it('rejects whitespace-only passcodes and measures minimum length in Unicode code points (#5)', () => {
    const store = createChatLockStore({ io: memoryIo() })

    expect(store.setPasscode('      ').error).toBe('too_short')
    expect(store.setPasscode('\t\n   \u00a0  ').error).toBe('too_short')
    // 3 astral emoji = 6 UTF-16 code units, but only 3 code points -> must be rejected.
    expect(store.setPasscode('🔒🔑🔓').error).toBe('too_short')

    // 6 astral emoji = 6 code points -> accepted and verifies cleanly.
    const sixEmoji = '🔒🔑🔓🏠🚀🌟'
    expect(store.setPasscode(sixEmoji).ok).toBe(true)
    expect(store.lockSession('sess-emoji').ok).toBe(true)
    expect(store.unlockSession('sess-emoji', sixEmoji).ok).toBe(true)
    expect(store.isSessionLocked('sess-emoji')).toBe(false)
  })

  it('fails closed on truncated JSON and non-ENOENT read errors while keeping ENOENT clean (#6)', () => {
    const writeSpy = vi.fn()
    const truncated = createChatLockStore({
      io: {
        readText: () => '{"version":1,"lockedSessionIds":["sess-secret"],"verifier":{"salt":"aa',
        writeText: writeSpy
      }
    })

    expect(truncated.status().stateError).toBe('unreadable')
    expect(truncated.status().lockedSessionIds).toContain('sess-secret')
    expect(truncated.isSessionLocked('sess-secret')).toBe(true)
    expect(truncated.isSessionLocked('any-other-session')).toBe(true)
    expect(truncated.setPasscode('new-pass-123').error).toBe('state_unreadable')
    expect(truncated.resetPasscode('some-recovery-passphrase').error).toBe('state_unreadable')
    expect(writeSpy).not.toHaveBeenCalled()

    // Non-ENOENT readFileSync error (e.g. EACCES) fails closed via createFileChatLockIo.
    const eaccesFs = {
      ...fs,
      readFileSync: () => {
        const err = new Error('Permission denied') as NodeJS.ErrnoException
        err.code = 'EACCES'
        throw err
      }
    } as unknown as typeof fs
    const unreadableFileStore = createChatLockStore({
      io: createFileChatLockIo('/tmp/unreadable-chat-lock.json', eaccesFs)
    })
    expect(unreadableFileStore.status().stateError).toBe('unreadable')
    expect(unreadableFileStore.isSessionLocked('sess-secret')).toBe(true)

    // ENOENT means no lock file yet -> clean start.
    const enoentFs = {
      ...fs,
      readFileSync: () => {
        const err = new Error('Not found') as NodeJS.ErrnoException
        err.code = 'ENOENT'
        throw err
      }
    } as unknown as typeof fs
    const cleanStore = createChatLockStore({
      io: createFileChatLockIo('/tmp/missing-chat-lock.json', enoentFs)
    })
    expect(cleanStore.status().stateError).toBeNull()
    expect(cleanStore.status().hasPasscode).toBe(false)
  })

  it('rejects invalid scrypt params (N=3 and N=1<<25) as unreadable without crashing (#7)', () => {
    const salt = '0123456789abcdef0123456789abcdef'
    const hash = 'a'.repeat(64)

    for (const badN of [3, 1 << 25]) {
      const store = createChatLockStore({
        io: memoryIo(
          JSON.stringify({
            cooldownUntil: 0,
            failedAttempts: 0,
            lockedSessionIds: ['sess-bad-n'],
            settings: { idleMinutes: 15, lockOnAllWindowsBlur: false, lockOnClose: true, lockOnOsLock: true },
            verifier: { hash, params: { N: badN, keylen: 32, p: 1, r: 8 }, salt },
            version: 1
          })
        )
      })

      expect(store.status().stateError).toBe('unreadable')
      expect(store.status().lockedSessionIds).toContain('sess-bad-n')
      expect(store.isSessionLocked('sess-bad-n')).toBe(true)
      expect(store.unlockSession('sess-bad-n', 'amber-otter').error).toBe('state_unreadable')
    }
  })

  it('writes scope="device-global" and N=131072 while still verifying legacy N=16384 hashes (#9, #10)', () => {
    const io = memoryIo()
    const store = createChatLockStore({ io })
    expect(store.setPasscode('amber-otter', 'correct-recovery-passphrase').ok).toBe(true)

    const parsed = JSON.parse(io.getRaw() ?? '{}') as {
      recoveryParams: { N: number }
      scope: string
      verifier: { params: { N: number } }
    }
    expect(parsed.scope).toBe('device-global')
    expect(parsed.verifier.params.N).toBe(131_072)
    expect(parsed.recoveryParams.N).toBe(131_072)

    // Legacy N=16384 hash still verifies via its stored params.
    const legacySalt = '00112233445566778899aabbccddeeff'
    const legacyHash = scryptSync('legacy-pass', Buffer.from(legacySalt, 'hex'), 32, {
      N: 16_384,
      p: 1,
      r: 8
    }).toString('hex')
    const legacyStore = createChatLockStore({
      io: memoryIo(
        JSON.stringify({
          cooldownUntil: 0,
          failedAttempts: 0,
          lockedSessionIds: ['sess-legacy-n'],
          settings: { idleMinutes: 15, lockOnAllWindowsBlur: false, lockOnClose: true, lockOnOsLock: true },
          verifier: { hash: legacyHash, params: { N: 16_384, keylen: 32, p: 1, r: 8 }, salt: legacySalt },
          version: 1
        })
      )
    })

    expect(legacyStore.status().stateError).toBeNull()
    expect(legacyStore.unlockSession('sess-legacy-n', 'legacy-pass').ok).toBe(true)
    expect(legacyStore.isSessionLocked('sess-legacy-n')).toBe(false)
  })

  it('leaves hasPasscode false when io.writeText throws during setPasscode (#13)', () => {
    const store = createChatLockStore({
      io: {
        readText: () => null,
        writeText: () => {
          throw new Error('ENOSPC: no space left on device')
        }
      }
    })

    expect(() => store.setPasscode('amber-otter', 'correct-recovery-passphrase')).toThrow('ENOSPC')
    expect(store.status().hasPasscode).toBe(false)
    expect(store.status().hasRecoveryPassphrase).toBe(false)
  })

  it('enforces a 5-failure 30s cooldown that survives reload and resets after successful unlock', () => {
    let now = 1_000_000
    const io = memoryIo()
    const store = createChatLockStore({ io, now: () => now })

    expect(store.setPasscode('correct-horse').ok).toBe(true)
    expect(store.lockSession('sess-1').ok).toBe(true)

    for (let attempt = 1; attempt < MAX_FAILED_ATTEMPTS; attempt += 1) {
      const res = store.unlockSession('sess-1', `wrong-${attempt}`)
      expect(res.ok).toBe(false)
      expect(res.error).toBe('wrong_passcode')
      expect(res.snapshot.failedAttempts).toBe(attempt)
      expect(res.snapshot.cooldownUntil).toBeNull()
    }

    const fifth = store.unlockSession('sess-1', 'wrong-5')
    expect(fifth.ok).toBe(false)
    expect(fifth.error).toBe('cooldown')
    expect(fifth.snapshot.cooldownUntil).toBe(now + PASSCODE_COOLDOWN_MS)

    // Even the right passcode is blocked during cooldown, and reloading cannot bypass it.
    const reloaded = createChatLockStore({ io, now: () => now + 5_000 })
    const blocked = reloaded.unlockSession('sess-1', 'correct-horse')
    expect(blocked.ok).toBe(false)
    expect(blocked.error).toBe('cooldown')
    expect(reloaded.isSessionLocked('sess-1')).toBe(true)

    // Once cooldown expires, valid passcode succeeds and clears failure counter.
    now += PASSCODE_COOLDOWN_MS + 1
    const unlocked = reloaded.unlockSession('sess-1', 'correct-horse')
    expect(unlocked.ok).toBe(true)
    expect(unlocked.snapshot.failedAttempts).toBe(0)
    expect(unlocked.snapshot.cooldownUntil).toBeNull()
    expect(unlocked.snapshot.unlockedSessionIds).toEqual(['sess-1'])
    expect(reloaded.isSessionLocked('sess-1')).toBe(false)
  })

  it('handles lock/unlock/re-lock/removeLock/lockAll/changePasscode/resetPasscode and disk persistence round-trip', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-chat-lock-'))
    tempDirs.push(dir)
    const filePath = path.join(dir, CHAT_LOCK_FILE)
    const io = createFileChatLockIo(filePath)
    const store = createChatLockStore({ io })

    expect(store.lockSession('sess-a').error).toBe('no_passcode')
    expect(store.setPasscode('first-passcode').ok).toBe(true)
    expect(store.lockSession('sess-a').ok).toBe(true)
    expect(store.lockSession('sess-b').ok).toBe(true)
    expect(store.isSessionLocked('sess-a')).toBe(true)

    // Unlock keeps unlockedSessionIds in memory only.
    expect(store.unlockSession('sess-a', 'first-passcode').ok).toBe(true)
    expect(store.isSessionLocked('sess-a')).toBe(false)
    expect(store.isSessionLocked('sess-b')).toBe(true)

    // Disk JSON must not persist unlockedSessionIds; fresh store treats sess-a as locked again.
    const onDisk = JSON.parse(fs.readFileSync(filePath, 'utf8')) as Record<string, unknown>
    expect(onDisk.unlockedSessionIds).toBeUndefined()
    const freshStore = createChatLockStore({ io })
    expect(freshStore.status().unlockedSessionIds).toEqual([])
    expect(freshStore.isSessionLocked('sess-a')).toBe(true)

    // Re-locking an unlocked session does not require passcode.
    expect(store.lockSession('sess-a').ok).toBe(true)
    expect(store.isSessionLocked('sess-a')).toBe(true)

    // lockAll clears all unlocked sessions.
    expect(store.unlockSession('sess-a', 'first-passcode').ok).toBe(true)
    expect(store.unlockSession('sess-b', 'first-passcode').ok).toBe(true)
    expect(store.lockAll().unlockedSessionIds).toEqual([])
    expect(store.isSessionLocked('sess-a')).toBe(true)
    expect(store.isSessionLocked('sess-b')).toBe(true)

    // changePasscode verifies current passcode and keeps locked sessions intact.
    expect(store.changePasscode('wrong-pass', 'second-passcode').error).toBe('wrong_passcode')
    expect(store.changePasscode('first-passcode', 'second-passcode').ok).toBe(true)
    expect(store.unlockSession('sess-a', 'first-passcode').error).toBe('wrong_passcode')
    expect(store.unlockSession('sess-a', 'second-passcode').ok).toBe(true)

    // removeLock requires valid passcode and permanently removes lock.
    expect(store.removeLock('sess-a', 'wrong-pass').error).toBe('wrong_passcode')
    expect(store.removeLock('sess-a', 'second-passcode').ok).toBe(true)
    expect(store.status().lockedSessionIds).toEqual(['sess-b'])
    expect(store.isSessionLocked('sess-a')).toBe(false)

    // Settings persist across reload.
    const updated = store.updateSettings({
      idleMinutes: 30,
      lockOnAllWindowsBlur: true,
      lockOnClose: false,
      lockOnOsLock: false
    })
    expect(updated.settings).toEqual({
      idleMinutes: 30,
      lockOnAllWindowsBlur: true,
      lockOnClose: false,
      lockOnOsLock: false
    })
    const reloaded = createChatLockStore({ io })
    expect(reloaded.status().settings).toEqual(updated.settings)
    expect(reloaded.status().lockedSessionIds).toEqual(['sess-b'])

    // resetPasscode requires a recovery passphrase when one is configured.
    const setRec = reloaded.regenerateRecoveryPassphrase('second-passcode', 'twelve-char-recovery-phrase')
    expect(setRec.ok).toBe(true)
    const reset = reloaded.resetPasscode('twelve-char-recovery-phrase')
    expect(reset.ok).toBe(true)
    expect(reset.snapshot.hasPasscode).toBe(false)
    expect(reset.snapshot.hasRecoveryPassphrase).toBe(false)
    expect(reset.snapshot.lockedSessionIds).toEqual([])
    expect(reset.snapshot.unlockedSessionIds).toEqual([])
  })

  it('gates resetPasscode behind a separate salted recovery verifier with cooldown and supports legacy no-recovery state', () => {
    let now = 2_000_000
    const io = memoryIo()
    const store = createChatLockStore({ io, now: () => now })

    // Recovery passphrase min 12 chars and must not equal passcode.
    expect(store.setPasscode('amber-otter', 'short-rec').error).toBe('recovery_too_short')
    expect(store.setPasscode('identical-12-chars', 'identical-12-chars').error).toBe('recovery_equals_passcode')

    const created = store.setPasscode('amber-otter', 'correct-recovery-passphrase')
    expect(created.ok).toBe(true)
    expect(created.snapshot.hasRecoveryPassphrase).toBe(true)

    const parsed = JSON.parse(io.getRaw() ?? '{}') as {
      recoveryHash: string
      recoveryParams: { N: number }
      recoverySalt: string
      verifier: { salt: string }
    }
    expect(parsed.recoverySalt).toMatch(/^[0-9a-f]{32}$/)
    expect(parsed.recoverySalt).not.toBe(parsed.verifier.salt)
    expect(parsed.recoveryHash).toMatch(/^[0-9a-f]{64}$/)
    expect(parsed.recoveryParams.N).toBeGreaterThanOrEqual(16_384)
    expect(io.getRaw()).not.toContain('correct-recovery-passphrase')

    expect(store.lockSession('sess-rec').ok).toBe(true)

    // changePasscode preserves recovery verifier and rejects matching it.
    expect(store.changePasscode('amber-otter', 'correct-recovery-passphrase').error).toBe('recovery_equals_passcode')
    expect(store.changePasscode('amber-otter', 'new-pass-42').ok).toBe(true)
    expect(store.status().hasRecoveryPassphrase).toBe(true)

    // Wrong recovery passphrase shares the 5-fail -> 30s cooldown path.
    for (let i = 1; i < MAX_FAILED_ATTEMPTS; i += 1) {
      const bad = store.resetPasscode(`wrong-recovery-${i}`)
      expect(bad.ok).toBe(false)
      expect(bad.error).toBe('wrong_recovery_passphrase')
    }

    const fifth = store.resetPasscode('wrong-recovery-5')
    expect(fifth.ok).toBe(false)
    expect(fifth.error).toBe('cooldown')
    expect(store.resetPasscode('correct-recovery-passphrase').error).toBe('cooldown')

    // After cooldown expires, valid recovery passphrase resets locks without wiping messages.
    now += PASSCODE_COOLDOWN_MS + 1
    const okReset = store.resetPasscode('correct-recovery-passphrase')
    expect(okReset.ok).toBe(true)
    expect(okReset.snapshot.hasPasscode).toBe(false)
    expect(okReset.snapshot.hasRecoveryPassphrase).toBe(false)
    expect(okReset.snapshot.lockedSessionIds).toEqual([])

    // Legacy store without recovery verifier refuses reset until passcode-authenticated recovery is set.
    const legacyIo = memoryIo()
    const legacy = createChatLockStore({ io: legacyIo })
    expect(legacy.setPasscode('legacy-pass').ok).toBe(true)
    expect(legacy.status().hasRecoveryPassphrase).toBe(false)
    expect(legacy.lockSession('sess-legacy').ok).toBe(true)
    expect(legacy.resetPasscode('anything-longer-than-12').error).toBe('no_recovery_passphrase')
    expect(legacy.isSessionLocked('sess-legacy')).toBe(true)

    // regenerateRecoveryPassphrase requires current passcode and rejects short or matching recovery.
    expect(legacy.regenerateRecoveryPassphrase('wrong-pass', 'my-new-recovery-phrase').error).toBe('wrong_passcode')
    expect(legacy.regenerateRecoveryPassphrase('legacy-pass', 'too-short').error).toBe('recovery_too_short')
    expect(legacy.regenerateRecoveryPassphrase('legacy-pass', 'my-new-recovery-phrase').ok).toBe(true)
    expect(legacy.status().hasRecoveryPassphrase).toBe(true)
    expect(legacy.resetPasscode('my-new-recovery-phrase').ok).toBe(true)
  })

  it('never touches Electron safeStorage / macOS Keychain', () => {
    const storeSource = fs.readFileSync(path.join(import.meta.dirname, 'chat-lock.ts'), 'utf8')
    const ipcSource = fs.readFileSync(path.join(import.meta.dirname, 'chat-lock-ipc.ts'), 'utf8')

    expect(storeSource).not.toMatch(/from ['"]electron['"]/)
    expect(storeSource).not.toMatch(/\bsafeStorage\b\s*\./)
    expect(ipcSource).not.toMatch(/\bsafeStorage\b/)
  })
})

describe('electron/chat-lock-ipc lifecycle', () => {
  afterEach(() => {
    vi.useRealTimers()
    resetChatLockDialogOpenCountForTests()
  })

  it('locks on OS lock-screen/suspend only when lockOnOsLock is enabled and broadcasts to windows', () => {
    const winA = makeFakeWindow(true)
    const winB = makeFakeWindow(false)
    const host = makeFakeLifecycleHost([winA, winB])
    const store = createChatLockStore({ io: memoryIo() })

    store.setPasscode('secret-pass')
    store.lockSession('sess-1')
    store.unlockSession('sess-1', 'secret-pass')

    const controller = attachChatLockLifecycle({
      app: host.appLike,
      getWindows: () => host.windows,
      ipcMain: host.ipcMain,
      powerMonitor: host.powerMonitor,
      store
    })

    host.powerEmitter.emit('lock-screen')
    expect(controller.isSessionLocked('sess-1')).toBe(true)
    expect(winA.sent.at(-1)?.channel).toBe('hermes:chat-lock:changed')
    expect(winB.sent.at(-1)?.channel).toBe('hermes:chat-lock:changed')

    // Disable lockOnOsLock and unlock again: suspend must not lock.
    store.updateSettings({ lockOnOsLock: false })
    store.unlockSession('sess-1', 'secret-pass')
    host.powerEmitter.emit('suspend')
    expect(controller.isSessionLocked('sess-1')).toBe(false)

    // Re-enable and emit suspend: must lock.
    store.updateSettings({ lockOnOsLock: true })
    host.powerEmitter.emit('suspend')
    expect(controller.isSessionLocked('sess-1')).toBe(true)

    controller.dispose()
  })

  it('does NOT lock when switching focus between two Hermes windows, and locks when all windows blur', () => {
    vi.useFakeTimers()
    const winA = makeFakeWindow(true)
    const winB = makeFakeWindow(false)
    const host = makeFakeLifecycleHost([winA, winB])
    const store = createChatLockStore({ io: memoryIo() })

    store.setPasscode('secret-pass')
    store.updateSettings({ lockOnAllWindowsBlur: true })
    store.lockSession('sess-1')
    store.unlockSession('sess-1', 'secret-pass')

    const controller = attachChatLockLifecycle({
      app: host.appLike,
      blurDebounceMs: 50,
      getWindows: () => host.windows,
      ipcMain: host.ipcMain,
      powerMonitor: host.powerMonitor,
      store
    })

    // Switching from winA to winB: winA blurs, winB focuses.
    winA.focused = false
    winA.emit('blur')
    winB.focused = true
    winB.emit('focus')
    vi.advanceTimersByTime(100)
    expect(controller.isSessionLocked('sess-1')).toBe(false)

    // Blurring all Hermes windows triggers auto-lock after debounce.
    winB.focused = false
    winB.emit('blur')
    vi.advanceTimersByTime(60)
    expect(controller.isSessionLocked('sess-1')).toBe(true)

    controller.dispose()
  })

  it('auto-locks after idle threshold and clears unlocked sessions on before-quit', () => {
    vi.useFakeTimers()
    const win = makeFakeWindow(true)
    const host = makeFakeLifecycleHost([win])
    const store = createChatLockStore({ io: memoryIo() })

    store.setPasscode('secret-pass')
    store.updateSettings({ idleMinutes: 5 })
    store.lockSession('sess-1')
    store.unlockSession('sess-1', 'secret-pass')

    const controller = attachChatLockLifecycle({
      app: host.appLike,
      getWindows: () => host.windows,
      idlePollMs: 1_000,
      ipcMain: host.ipcMain,
      powerMonitor: host.powerMonitor,
      store
    })

    host.setIdleSeconds(299)
    vi.advanceTimersByTime(1_000)
    expect(controller.isSessionLocked('sess-1')).toBe(false)

    host.setIdleSeconds(300)
    vi.advanceTimersByTime(1_000)
    expect(controller.isSessionLocked('sess-1')).toBe(true)

    // Unlock again, then quit: in-memory unlocked set is cleared.
    store.unlockSession('sess-1', 'secret-pass')
    expect(controller.isSessionLocked('sess-1')).toBe(false)
    host.appEmitter.emit('before-quit')
    expect(controller.isSessionLocked('sess-1')).toBe(true)
  })

  it('does not lock on blur while a native dialog is open, then locks on blur after dialog release (#8)', async () => {
    vi.useFakeTimers()
    const win = makeFakeWindow(true)
    const host = makeFakeLifecycleHost([win])
    const store = createChatLockStore({ io: memoryIo() })

    store.setPasscode('secret-pass')
    store.updateSettings({ lockOnAllWindowsBlur: true })
    store.lockSession('sess-1')
    store.unlockSession('sess-1', 'secret-pass')

    const controller = attachChatLockLifecycle({
      app: host.appLike,
      blurDebounceMs: 50,
      getWindows: () => host.windows,
      ipcMain: host.ipcMain,
      powerMonitor: host.powerMonitor,
      store
    })

    const release = beginChatLockNativeDialog()
    expect(getChatLockDialogOpenCount()).toBe(1)
    win.focused = false
    win.emit('blur')
    vi.advanceTimersByTime(100)
    expect(controller.isSessionLocked('sess-1')).toBe(false)

    release()
    expect(getChatLockDialogOpenCount()).toBe(0)
    win.emit('blur')
    vi.advanceTimersByTime(60)
    expect(controller.isSessionLocked('sess-1')).toBe(true)

    // withChatLockNativeDialog releases even when the dialog callback rejects.
    await expect(
      withChatLockNativeDialog(async () => {
        expect(getChatLockDialogOpenCount()).toBe(1)
        throw new Error('dialog failed')
      })
    ).rejects.toThrow('dialog failed')
    expect(getChatLockDialogOpenCount()).toBe(0)

    controller.dispose()
  })

  it('rejects IPC calls whose senderFrame.url is outside the app origin (#11)', () => {
    const win = makeFakeWindow(true)
    const host = makeFakeLifecycleHost([win])
    const store = createChatLockStore({ io: memoryIo() })

    const controller = attachChatLockLifecycle({
      app: host.appLike,
      appOrigin: 'http://localhost:5174',
      getWindows: () => host.windows,
      ipcMain: host.ipcMain,
      powerMonitor: host.powerMonitor,
      store
    } as Parameters<typeof attachChatLockLifecycle>[0])

    const setPasscodeHandler = host.handlers.get('hermes:chat-lock:set-passcode')!
    const foreignFrame = { url: 'https://evil.example/phish' }
    const foreignResult = setPasscodeHandler(
      { sender: { mainFrame: foreignFrame }, senderFrame: foreignFrame },
      { passcode: 'attacker-pass' }
    ) as { error?: string; ok: boolean }

    expect(foreignResult.ok).toBe(false)
    expect(foreignResult.error).toBe('untrusted_sender')
    expect(store.status().hasPasscode).toBe(false)

    // Subframe on the same host is also rejected.
    const mainFrame = { url: 'http://localhost:5174/#/chat' }
    const subframeResult = setPasscodeHandler(
      { sender: { mainFrame }, senderFrame: { url: 'http://localhost:5174/embed' } },
      { passcode: 'attacker-pass' }
    ) as { error?: string; ok: boolean }
    expect(subframeResult.ok).toBe(false)
    expect(subframeResult.error).toBe('untrusted_sender')

    // Trusted mainFrame URL succeeds.
    const trustedResult = setPasscodeHandler(
      { sender: { mainFrame }, senderFrame: mainFrame },
      { passcode: 'trusted-pass' }
    ) as { ok: boolean }
    expect(trustedResult.ok).toBe(true)
    expect(store.status().hasPasscode).toBe(true)

    controller.dispose()
  })

  it('returns an empty snapshot to untrusted senders on the sync snapshot channel and status IPC (#C)', () => {
    const win = makeFakeWindow(true)
    const host = makeFakeLifecycleHost([win])
    const store = createChatLockStore({ io: memoryIo(), lockFilePath: 'C:/app/userData/chat-lock.json' })

    store.setPasscode('secret-pass', 'correct-recovery-passphrase')
    store.lockSession('sess-secret')

    const revealLockFile = vi.fn()
    const controller = attachChatLockLifecycle({
      app: host.appLike,
      getWindows: () => host.windows,
      ipcMain: host.ipcMain,
      isTrustedSenderUrl: url => url.startsWith('file:///app/'),
      powerMonitor: host.powerMonitor,
      revealLockFile,
      store
    })

    const snapshotListener = host.syncListeners.get('hermes:chat-lock:snapshot')!
    const untrustedFrame = { url: 'https://evil.example/' }
    const untrustedEvent = { returnValue: null as unknown, sender: {}, senderFrame: untrustedFrame }

    snapshotListener(untrustedEvent)
    const untrustedSnapshot = untrustedEvent.returnValue as ChatLockSnapshot
    expect(untrustedSnapshot.lockedSessionIds).toEqual([])
    expect(untrustedSnapshot.hasPasscode).toBe(false)
    expect(untrustedSnapshot.lockFilePath).toBeUndefined()

    const trustedFrame = { url: 'file:///app/index.html' }
    const trustedEvent = { returnValue: null as unknown, sender: {}, senderFrame: trustedFrame }

    snapshotListener(trustedEvent)
    const trustedSnapshot = trustedEvent.returnValue as ChatLockSnapshot
    expect(trustedSnapshot.lockedSessionIds).toEqual(['sess-secret'])
    expect(trustedSnapshot.hasPasscode).toBe(true)
    expect(trustedSnapshot.lockFilePath).toBe('C:/app/userData/chat-lock.json')

    // status IPC mirrors the same redaction.
    const statusHandler = host.handlers.get('hermes:chat-lock:status')!
    const statusUntrusted = statusHandler(
      { sender: { mainFrame: untrustedFrame }, senderFrame: untrustedFrame },
      {}
    ) as ChatLockSnapshot
    expect(statusUntrusted.lockedSessionIds).toEqual([])
    expect(statusUntrusted.hasPasscode).toBe(false)

    // reveal-file is trust-gated too.
    const revealHandler = host.handlers.get('hermes:chat-lock:reveal-file')!
    expect(revealHandler({ sender: { mainFrame: untrustedFrame }, senderFrame: untrustedFrame })).toBe(false)
    expect(revealLockFile).not.toHaveBeenCalled()
    expect(revealHandler({ sender: { mainFrame: trustedFrame }, senderFrame: trustedFrame })).toBe(true)
    expect(revealLockFile).toHaveBeenCalledTimes(1)

    controller.dispose()
  })
})
