// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ChatLockSnapshot, DesktopChatLockBridge } from '@/global'
import { hostHas } from '@/lib/host-capabilities'
import {
  $chatLock,
  $configuredLockedSessionIds,
  $lockedHiddenSessionIds,
  DEFAULT_CHAT_LOCK_SETTINGS,
  ensureChatLockSync,
  isSessionLockConfigured,
  isSessionLockedHidden,
  lockAllChats,
  lockChatSession,
  removeChatSessionLock,
  resetChatLockForTests,
  setChatLockPasscode,
  unlockChatSession,
  updateChatLockSettings
} from '@/store/chat-lock'
import { $sessions } from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

function makeSnapshot(overrides: Partial<ChatLockSnapshot> = {}): ChatLockSnapshot {
  return {
    cooldownUntil: null,
    failedAttempts: 0,
    hasPasscode: false,
    hasRecoveryPassphrase: false,
    lockedSessionIds: [],
    settings: { ...DEFAULT_CHAT_LOCK_SETTINGS },
    stateError: null,
    unlockedSessionIds: [],
    ...overrides
  }
}

function createFakeBridge(initial: ChatLockSnapshot = makeSnapshot()) {
  let current = initial
  const listeners = new Set<(snapshot: ChatLockSnapshot) => void>()

  const emit = (next: ChatLockSnapshot) => {
    current = next
    bridge.snapshot = next
    listeners.forEach(listener => listener(next))
  }

  const bridge: DesktopChatLockBridge = {
    changePasscode: vi.fn(async () => ({ ok: true, snapshot: current })),
    revealLockFile: vi.fn(async () => false),
    lockAll: vi.fn(async () => {
      const next = { ...current, unlockedSessionIds: [] }
      emit(next)

      return next
    }),
    lockSession: vi.fn(async (sessionId: string) => {
      const locked = current.lockedSessionIds.includes(sessionId)
        ? current.lockedSessionIds
        : [...current.lockedSessionIds, sessionId]
      const next = {
        ...current,
        lockedSessionIds: locked,
        unlockedSessionIds: current.unlockedSessionIds.filter(id => id !== sessionId)
      }
      emit(next)

      return { ok: true, snapshot: next }
    }),
    onChanged: vi.fn((listener: (snapshot: ChatLockSnapshot) => void) => {
      listeners.add(listener)

      return () => {
        listeners.delete(listener)
      }
    }),
    regenerateRecoveryPassphrase: vi.fn(async () => {
      const next = { ...current, hasRecoveryPassphrase: true }
      emit(next)

      return { ok: true, snapshot: next }
    }),
    removeLock: vi.fn(async (sessionId: string) => {
      const next = {
        ...current,
        lockedSessionIds: current.lockedSessionIds.filter(id => id !== sessionId),
        unlockedSessionIds: current.unlockedSessionIds.filter(id => id !== sessionId)
      }
      emit(next)

      return { ok: true, snapshot: next }
    }),
    resetPasscode: vi.fn(async () => {
      const next = makeSnapshot({ settings: current.settings })
      emit(next)

      return { ok: true, snapshot: next }
    }),
    setPasscode: vi.fn(async () => {
      const next = { ...current, hasPasscode: true }
      emit(next)

      return { ok: true, snapshot: next }
    }),
    snapshot: current,
    status: vi.fn(async () => current),
    unlockSession: vi.fn(async (sessionId: string) => {
      const unlocked = current.unlockedSessionIds.includes(sessionId)
        ? current.unlockedSessionIds
        : [...current.unlockedSessionIds, sessionId]
      const next = { ...current, unlockedSessionIds: unlocked }
      emit(next)

      return { ok: true, snapshot: next }
    }),
    updateSettings: vi.fn(async patch => {
      const next = { ...current, settings: { ...current.settings, ...patch } }
      emit(next)

      return next
    })
  }

  return { bridge, emit }
}

describe('store/chat-lock', () => {
  let originalDesktop: typeof window.hermesDesktop | undefined

  beforeEach(() => {
    originalDesktop = window.hermesDesktop
    resetChatLockForTests()
    $sessions.set([])
  })

  afterEach(() => {
    resetChatLockForTests()
    $sessions.set([])
    delete window.document.documentElement.dataset.hermesDesktopHost

    if (originalDesktop === undefined) {
      delete (window as { hermesDesktop?: unknown }).hermesDesktop
    } else {
      window.hermesDesktop = originalDesktop
    }
  })

  it('hydrates from window.hermesDesktop.chatLock, reacts to broadcasts, and forwards actions', async () => {
    const { bridge, emit } = createFakeBridge(
      makeSnapshot({ hasPasscode: true, lockedSessionIds: ['root-1'] })
    )
    window.hermesDesktop = { ...window.hermesDesktop, chatLock: bridge } as unknown as typeof window.hermesDesktop

    expect(hostHas('chatLock')).toBe(true)
    ensureChatLockSync()

    expect($chatLock.get().hasPasscode).toBe(true)
    expect($configuredLockedSessionIds.get().has('root-1')).toBe(true)
    expect($lockedHiddenSessionIds.get().has('root-1')).toBe(true)
    expect(isSessionLockedHidden('root-1')).toBe(true)

    // Lineage-root resolution: a rotated tip session matches its durable lineage root.
    $sessions.set([
      {
        _lineage_root_id: 'root-1',
        id: 'tip-2',
        message_count: 5,
        started_at: 100
      } as SessionInfo
    ])
    expect(isSessionLockedHidden('tip-2')).toBe(true)
    expect(isSessionLockConfigured('tip-2')).toBe(true)

    // Unlocking via action updates store and hides lock mask.
    const unlockRes = await unlockChatSession('tip-2', 'secret-pass')
    expect(unlockRes.ok).toBe(true)
    expect(bridge.unlockSession).toHaveBeenCalledWith('root-1', 'secret-pass')
    expect(isSessionLockedHidden('tip-2')).toBe(false)
    expect(isSessionLockConfigured('tip-2')).toBe(true)

    // Broadcast from another window locks everything again.
    emit(makeSnapshot({ hasPasscode: true, lockedSessionIds: ['root-1', 'sess-2'] }))
    expect(isSessionLockedHidden('root-1')).toBe(true)
    expect(isSessionLockedHidden('sess-2')).toBe(true)

    // Lock, remove lock, lockAll, updateSettings forward to bridge.
    await lockChatSession('sess-3')
    expect(bridge.lockSession).toHaveBeenCalledWith('sess-3')

    await removeChatSessionLock('sess-3', 'secret-pass')
    expect(bridge.removeLock).toHaveBeenCalledWith('sess-3', 'secret-pass')

    await lockAllChats()
    expect(bridge.lockAll).toHaveBeenCalled()

    const updated = await updateChatLockSettings({ idleMinutes: 30, lockOnAllWindowsBlur: true })
    expect(updated.settings.idleMinutes).toBe(30)
    expect(updated.settings.lockOnAllWindowsBlur).toBe(true)
  })

  it('disables chatLock cleanly in browser-hosted Webapp mode', async () => {
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    expect(hostHas('chatLock')).toBe(false)

    $chatLock.set(makeSnapshot({ hasPasscode: true, lockedSessionIds: ['sess-1'] }))
    expect(isSessionLockedHidden('sess-1')).toBe(false)
    expect(isSessionLockConfigured('sess-1')).toBe(false)

    const res = await setChatLockPasscode('secret-pass')
    expect(res.ok).toBe(false)
    expect(res.error).toBe('unsupported')
  })
})
