import { atom, computed } from 'nanostores'

import type {
  ChatLockActionResult,
  ChatLockSettings,
  ChatLockSnapshot,
  DesktopChatLockBridge
} from '@/global'
import { enChatLock } from '@/i18n/en_chat_lock'
import { runtimeTranslations } from '@/i18n/runtime'
import { sessionTitle } from '@/lib/chat-runtime'
import { hostHas } from '@/lib/host-capabilities'
import { useStoresSelector } from '@/lib/use-session-slice'
import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  $unlistedSessionOwnerRows,
  ownerLookupSessionRows,
  sessionMatchesStoredId,
  sessionPinId
} from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

export const DEFAULT_CHAT_LOCK_SETTINGS: ChatLockSettings = {
  idleMinutes: 15,
  lockOnAllWindowsBlur: false,
  lockOnClose: true,
  lockOnOsLock: true
}

export function createEmptyChatLockSnapshot(): ChatLockSnapshot {
  return {
    cooldownUntil: null,
    failedAttempts: 0,
    hasPasscode: false,
    hasRecoveryPassphrase: false,
    lockFilePath: '',
    lockedSessionIds: [],
    settings: { ...DEFAULT_CHAT_LOCK_SETTINGS },
    stateError: null,
    unlockedSessionIds: []
  }
}

function readBridge(): DesktopChatLockBridge | undefined {
  return typeof window !== 'undefined' ? window.hermesDesktop?.chatLock : undefined
}

function sanitizeSnapshot(raw: unknown): ChatLockSnapshot {
  if (!raw || typeof raw !== 'object') {
    return createEmptyChatLockSnapshot()
  }

  const obj = raw as Partial<ChatLockSnapshot>
  const settings = obj.settings ?? DEFAULT_CHAT_LOCK_SETTINGS

  return {
    cooldownUntil: typeof obj.cooldownUntil === 'number' && Number.isFinite(obj.cooldownUntil) ? obj.cooldownUntil : null,
    failedAttempts: typeof obj.failedAttempts === 'number' && Number.isFinite(obj.failedAttempts) ? obj.failedAttempts : 0,
    hasPasscode: obj.hasPasscode === true,
    hasRecoveryPassphrase: obj.hasRecoveryPassphrase === true,
    lockFilePath: typeof obj.lockFilePath === 'string' ? obj.lockFilePath : '',
    lockedSessionIds: Array.isArray(obj.lockedSessionIds)
      ? obj.lockedSessionIds.filter((id): id is string => typeof id === 'string' && id.length > 0)
      : [],
    settings: {
      idleMinutes: typeof settings.idleMinutes === 'number' ? settings.idleMinutes : DEFAULT_CHAT_LOCK_SETTINGS.idleMinutes,
      lockOnAllWindowsBlur:
        typeof settings.lockOnAllWindowsBlur === 'boolean'
          ? settings.lockOnAllWindowsBlur
          : DEFAULT_CHAT_LOCK_SETTINGS.lockOnAllWindowsBlur,
      lockOnClose:
        typeof settings.lockOnClose === 'boolean' ? settings.lockOnClose : DEFAULT_CHAT_LOCK_SETTINGS.lockOnClose,
      lockOnOsLock:
        typeof settings.lockOnOsLock === 'boolean' ? settings.lockOnOsLock : DEFAULT_CHAT_LOCK_SETTINGS.lockOnOsLock
    },
    stateError: obj.stateError === 'unreadable' ? 'unreadable' : null,
    unlockedSessionIds: Array.isArray(obj.unlockedSessionIds)
      ? obj.unlockedSessionIds.filter((id): id is string => typeof id === 'string' && id.length > 0)
      : []
  }
}

function initialSnapshot(): ChatLockSnapshot {
  const bridge = readBridge()

  return bridge?.snapshot ? sanitizeSnapshot(bridge.snapshot) : createEmptyChatLockSnapshot()
}

export type ChatLockDialogState =
  | null
  | { kind: 'change' }
  | { kind: 'recovery'; mode: 'regenerate' | 'set' }
  | { kind: 'remove'; sessionId: string }
  | { kind: 'reset' }
  | { kind: 'setup'; sessionId?: string }

export const $chatLock = atom<ChatLockSnapshot>(initialSnapshot())
export const $chatLockDialog = atom<ChatLockDialogState>(null)
export const $chatLockFocusUnlockTick = atom(0)

const EMPTY_SET: ReadonlySet<string> = new Set<string>()

export const $configuredLockedSessionIds = computed($chatLock, snapshot => {
  if (!snapshot.hasPasscode || snapshot.lockedSessionIds.length === 0) {
    return EMPTY_SET
  }

  return new Set(snapshot.lockedSessionIds)
})

export const $lockedHiddenSessionIds = computed($chatLock, snapshot => {
  if (!snapshot.hasPasscode || snapshot.lockedSessionIds.length === 0) {
    return EMPTY_SET
  }

  const unlocked = new Set(snapshot.unlockedSessionIds)
  const hidden = snapshot.lockedSessionIds.filter(id => !unlocked.has(id))

  return hidden.length === 0 ? EMPTY_SET : new Set(hidden)
})

let boundBridge: DesktopChatLockBridge | undefined
let unsubscribeBridge: (() => void) | null = null

export function ensureChatLockSync(): void {
  if (!hostHas('chatLock')) {
    return
  }

  const bridge = readBridge()

  if (!bridge || bridge === boundBridge) {
    return
  }

  unsubscribeBridge?.()
  boundBridge = bridge

  if (bridge.snapshot) {
    $chatLock.set(sanitizeSnapshot(bridge.snapshot))
  }

  unsubscribeBridge = bridge.onChanged(snapshot => {
    $chatLock.set(sanitizeSnapshot(snapshot))
  })

  void bridge
    .status()
    .then(snapshot => {
      if (boundBridge === bridge) {
        $chatLock.set(sanitizeSnapshot(snapshot))
      }
    })
    .catch(() => undefined)
}

export function resolveChatLockTargetId(sessionId: string, lineageRootId?: string | null): string {
  const trimmed = sessionId.trim()

  if (!trimmed) {
    return ''
  }

  const configured = $configuredLockedSessionIds.get()

  if (configured.has(trimmed)) {
    return trimmed
  }

  const trimmedRoot = lineageRootId?.trim()

  if (trimmedRoot && configured.has(trimmedRoot)) {
    return trimmedRoot
  }

  const row = ownerLookupSessionRows().find(candidate => sessionMatchesStoredId(candidate, trimmed))

  if (row) {
    const durable = sessionPinId(row)

    if (configured.has(row.id)) {
      return row.id
    }

    if (configured.has(durable)) {
      return durable
    }

    return durable
  }

  return trimmedRoot || trimmed
}

function matchesLockSet(
  set: ReadonlySet<string>,
  sessionId?: string | null,
  lineageRootId?: string | null
): boolean {
  if (set.size === 0 || !hostHas('chatLock')) {
    return false
  }

  const id = sessionId?.trim()

  if (id && set.has(id)) {
    return true
  }

  const root = lineageRootId?.trim()

  if (root && set.has(root)) {
    return true
  }

  if (id) {
    const row = ownerLookupSessionRows().find(candidate => sessionMatchesStoredId(candidate, id))

    if (row) {
      if (set.has(row.id)) {
        return true
      }

      const durable = sessionPinId(row)

      if (durable && set.has(durable)) {
        return true
      }
    }
  }

  return false
}

export function isSessionLockedHidden(sessionId?: string | null, lineageRootId?: string | null): boolean {
  if (hostHas('chatLock') && $chatLock.get().stateError === 'unreadable') {
    return Boolean(sessionId?.trim())
  }

  return matchesLockSet($lockedHiddenSessionIds.get(), sessionId, lineageRootId)
}

export function isSessionLockConfigured(sessionId?: string | null, lineageRootId?: string | null): boolean {
  return matchesLockSet($configuredLockedSessionIds.get(), sessionId, lineageRootId)
}

export function maskedSessionTitle(
  session: SessionInfo,
  t?: { chatLock?: { lockedChatTitle: string } }
): string {
  if (isSessionLockedHidden(session.id, session._lineage_root_id)) {
    const chatLockCopy = t ? (t.chatLock ?? enChatLock) : (runtimeTranslations().chatLock ?? enChatLock)

    return chatLockCopy.lockedChatTitle
  }

  return sessionTitle(session)
}

export function matchUnlockedResumeSession(
  sessions: readonly SessionInfo[],
  query: string
): SessionInfo | undefined {
  const lower = query.toLowerCase()
  const unlocked = sessions.filter(session => !isSessionLockedHidden(session.id, session._lineage_root_id))

  return (
    sessions.find(session => session.id === query) ||
    unlocked.find(session => maskedSessionTitle(session).toLowerCase().includes(lower)) ||
    unlocked.find(session => (session.preview ?? '').toLowerCase().includes(lower))
  )
}

const LINEAGE_ROW_STORES = [$sessions, $cronSessions, $messagingSessions, $unlistedSessionOwnerRows].filter(Boolean)

export function useIsSessionLockedHidden(sessionId?: string | null, lineageRootId?: string | null): boolean {
  return useStoresSelector([$lockedHiddenSessionIds, ...LINEAGE_ROW_STORES], () =>
    isSessionLockedHidden(sessionId, lineageRootId)
  )
}

export function useSessionLockState(
  sessionId?: string | null,
  lineageRootId?: string | null
): { configured: boolean; hasPasscode: boolean; hidden: boolean } {
  const packed = useStoresSelector([$chatLock, ...LINEAGE_ROW_STORES], () => {
    if (!hostHas('chatLock')) {
      return '000'
    }

    const snapshot = $chatLock.get()
    const has = snapshot.hasPasscode ? '1' : '0'
    const configured = isSessionLockConfigured(sessionId, lineageRootId) ? '1' : '0'
    const hidden = isSessionLockedHidden(sessionId, lineageRootId) ? '1' : '0'

    return `${has}${configured}${hidden}`
  })

  return {
    configured: packed[1] === '1',
    hasPasscode: packed[0] === '1',
    hidden: packed[2] === '1'
  }
}

function unsupportedResult(): ChatLockActionResult {
  return { error: 'unsupported', ok: false, snapshot: $chatLock.get() }
}

function adoptActionResult(result: ChatLockActionResult): ChatLockActionResult {
  const snapshot = sanitizeSnapshot(result.snapshot)
  $chatLock.set(snapshot)

  return { ...result, snapshot }
}

export async function refreshChatLockStatus(): Promise<ChatLockSnapshot> {
  if (!hostHas('chatLock')) {
    return createEmptyChatLockSnapshot()
  }

  ensureChatLockSync()
  const bridge = readBridge()

  if (!bridge) {
    return $chatLock.get()
  }

  const snapshot = sanitizeSnapshot(await bridge.status())
  $chatLock.set(snapshot)

  return snapshot
}

export async function setChatLockPasscode(
  passcode: string,
  recoveryPassphrase?: string
): Promise<ChatLockActionResult> {
  const bridge = hostHas('chatLock') ? readBridge() : undefined

  if (!bridge) {
    return unsupportedResult()
  }

  ensureChatLockSync()

  return adoptActionResult(await bridge.setPasscode(passcode, recoveryPassphrase))
}

export async function changeChatLockPasscode(
  currentPasscode: string,
  nextPasscode: string
): Promise<ChatLockActionResult> {
  const bridge = hostHas('chatLock') ? readBridge() : undefined

  if (!bridge) {
    return unsupportedResult()
  }

  ensureChatLockSync()

  return adoptActionResult(await bridge.changePasscode(currentPasscode, nextPasscode))
}

export async function regenerateChatLockRecoveryPassphrase(
  currentPasscode: string,
  recoveryPassphrase: string
): Promise<ChatLockActionResult> {
  const bridge = hostHas('chatLock') ? readBridge() : undefined

  if (!bridge) {
    return unsupportedResult()
  }

  ensureChatLockSync()

  return adoptActionResult(await bridge.regenerateRecoveryPassphrase(currentPasscode, recoveryPassphrase))
}

export async function resetChatLockPasscode(recoveryPassphrase: string): Promise<ChatLockActionResult> {
  const bridge = hostHas('chatLock') ? readBridge() : undefined

  if (!bridge) {
    return unsupportedResult()
  }

  ensureChatLockSync()

  return adoptActionResult(await bridge.resetPasscode(recoveryPassphrase))
}

export async function lockChatSession(sessionId: string, lineageRootId?: string | null): Promise<ChatLockActionResult> {
  const bridge = hostHas('chatLock') ? readBridge() : undefined

  if (!bridge) {
    return unsupportedResult()
  }

  ensureChatLockSync()
  const targetId = resolveChatLockTargetId(sessionId, lineageRootId)

  return adoptActionResult(await bridge.lockSession(targetId))
}

export async function unlockChatSession(
  sessionId: string,
  passcode: string,
  lineageRootId?: string | null
): Promise<ChatLockActionResult> {
  const bridge = hostHas('chatLock') ? readBridge() : undefined

  if (!bridge) {
    return unsupportedResult()
  }

  ensureChatLockSync()
  const targetId = resolveChatLockTargetId(sessionId, lineageRootId)

  return adoptActionResult(await bridge.unlockSession(targetId, passcode))
}

export async function removeChatSessionLock(
  sessionId: string,
  passcode: string,
  lineageRootId?: string | null
): Promise<ChatLockActionResult> {
  const bridge = hostHas('chatLock') ? readBridge() : undefined

  if (!bridge) {
    return unsupportedResult()
  }

  ensureChatLockSync()
  const targetId = resolveChatLockTargetId(sessionId, lineageRootId)

  return adoptActionResult(await bridge.removeLock(targetId, passcode))
}

export async function lockAllChats(): Promise<ChatLockSnapshot> {
  const bridge = hostHas('chatLock') ? readBridge() : undefined

  if (!bridge) {
    return $chatLock.get()
  }

  ensureChatLockSync()
  const snapshot = sanitizeSnapshot(await bridge.lockAll())
  $chatLock.set(snapshot)

  return snapshot
}

/** Reveal chat-lock.json in the OS file manager (unreadable-state recovery UI). */
export async function revealChatLockFile(): Promise<boolean> {
  const bridge = hostHas('chatLock') ? readBridge() : undefined

  if (!bridge) {
    return false
  }

  try {
    return await bridge.revealLockFile()
  } catch {
    return false
  }
}

export async function updateChatLockSettings(patch: Partial<ChatLockSettings>): Promise<ChatLockSnapshot> {
  const bridge = hostHas('chatLock') ? readBridge() : undefined

  if (!bridge) {
    return $chatLock.get()
  }

  ensureChatLockSync()
  const snapshot = sanitizeSnapshot(await bridge.updateSettings(patch))
  $chatLock.set(snapshot)

  return snapshot
}

export function openChatLockSetupDialog(sessionId?: string): void {
  $chatLockDialog.set({ kind: 'setup', sessionId })
}

export function openRemoveChatLockDialog(sessionId: string): void {
  $chatLockDialog.set({ kind: 'remove', sessionId })
}

export function openChangePasscodeDialog(): void {
  $chatLockDialog.set({ kind: 'change' })
}

export function openResetChatLockDialog(): void {
  $chatLockDialog.set({ kind: 'reset' })
}

export function openRecoveryPassphraseDialog(mode: 'regenerate' | 'set'): void {
  $chatLockDialog.set({ kind: 'recovery', mode })
}

export function closeChatLockDialog(): void {
  $chatLockDialog.set(null)
}

export function requestUnlockInputFocus(): void {
  $chatLockFocusUnlockTick.set($chatLockFocusUnlockTick.get() + 1)
}

export function resetChatLockForTests(): void {
  unsubscribeBridge?.()
  unsubscribeBridge = null
  boundBridge = undefined
  $chatLock.set(createEmptyChatLockSnapshot())
  $chatLockDialog.set(null)
  $chatLockFocusUnlockTick.set(0)
}

const RESET_CHAT_LOCK_SYMBOL = Symbol.for('hermes.desktop.resetChatLock')
;(globalThis as Record<symbol, (() => void) | undefined>)[RESET_CHAT_LOCK_SYMBOL] = resetChatLockForTests
