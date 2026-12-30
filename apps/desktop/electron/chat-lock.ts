/**
 * chat-lock.ts
 *
 * Pure, standalone desktop per-chat padlock store (no `import 'electron'`,
 * zero `safeStorage` / OS keychain calls — follows secret-storage-policy.ts).
 *
 * Persisted `chat-lock.json` shape under userData:
 * ```json
 * {
 *   "version": 1,
 *   "scope": "device-global",
 *   "verifier": {
 *     "salt": "<32-char hex>",
 *     "hash": "<64-char hex>",
 *     "params": { "N": 131072, "r": 8, "p": 1, "keylen": 32 }
 *   } | null,
 *   "recoverySalt": "<32-char hex>" | null,
 *   "recoveryHash": "<64-char hex>" | null,
 *   "recoveryParams": { "N": 131072, "r": 8, "p": 1, "keylen": 32 } | null,
 *   "lockedSessionIds": ["<session-id>"],
 *   "failedAttempts": 0,
 *   "cooldownUntil": 0,
 *   "settings": {
 *     "lockOnClose": true,
 *     "lockOnOsLock": true,
 *     "idleMinutes": 15,
 *     "lockOnAllWindowsBlur": false
 *   }
 * }
 * ```
 *
 * Locked session IDs in `chat-lock.json` are device-global across profiles
 * (see apps/desktop/AGENTS.md:50) rather than rekeyed per profile. Currently-
 * unlocked session IDs live strictly in memory and are shared across all open
 * windows until locked or quit.
 */

import { randomBytes, scryptSync, timingSafeEqual } from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'

export const CHAT_LOCK_FILE = 'chat-lock.json'
export const MIN_PASSCODE_LENGTH = 6
export const MIN_RECOVERY_PASSPHRASE_LENGTH = 12
export const MAX_PASSCODE_LENGTH = 256
export const MAX_FAILED_ATTEMPTS = 5
export const PASSCODE_COOLDOWN_MS = 30_000
export const MAX_IDLE_MINUTES = 1440

const SCRYPT_N = 131_072
const SCRYPT_MIN_N = 1_024
const SCRYPT_MAX_N = 131_072
const SCRYPT_R = 8
const SCRYPT_MAX_R = 32
const SCRYPT_P = 1
const SCRYPT_MAX_P = 16
const SCRYPT_KEYLEN = 32
const SCRYPT_MAXMEM = 256 * 1024 * 1024
const SALT_BYTES = 16
const HEX_PATTERN = /^[0-9a-f]+$/i
const HASH_HEX_PATTERN = /^[0-9a-f]{64}$/i

export interface ChatLockSettings {
  lockOnClose: boolean
  lockOnOsLock: boolean
  idleMinutes: number
  lockOnAllWindowsBlur: boolean
}

export const DEFAULT_CHAT_LOCK_SETTINGS: Readonly<ChatLockSettings> = Object.freeze({
  idleMinutes: 15,
  lockOnAllWindowsBlur: false,
  lockOnClose: true,
  lockOnOsLock: true
})

export interface ChatLockSnapshot {
  hasPasscode: boolean
  hasRecoveryPassphrase: boolean
  /** Absolute path of chat-lock.json on this device (shown when unreadable). */
  lockFilePath?: string
  stateError: 'unreadable' | null
  lockedSessionIds: string[]
  unlockedSessionIds: string[]
  failedAttempts: number
  cooldownUntil: number | null
  settings: ChatLockSettings
}

export type ChatLockErrorCode =
  | 'already_set'
  | 'cooldown'
  | 'invalid_session'
  | 'no_passcode'
  | 'no_recovery_passphrase'
  | 'recovery_equals_passcode'
  | 'recovery_too_short'
  | 'state_unreadable'
  | 'too_long'
  | 'too_short'
  | 'unsupported'
  | 'untrusted_sender'
  | 'wrong_passcode'
  | 'wrong_recovery_passphrase'

export interface ChatLockActionResult {
  ok: boolean
  error?: ChatLockErrorCode
  snapshot: ChatLockSnapshot
}

export interface ChatLockIo {
  readText: () => string | null
  writeText: (text: string) => void
}

interface ScryptParams {
  N: number
  r: number
  p: number
  keylen: number
}

interface StoredVerifier {
  salt: string
  hash: string
  params: ScryptParams
}

interface PersistedChatLock {
  version: 1
  // Locked session IDs are device-global across profiles (apps/desktop/AGENTS.md:50).
  scope: 'device-global'
  verifier: StoredVerifier | null
  recoverySalt: string | null
  recoveryHash: string | null
  recoveryParams: ScryptParams | null
  lockedSessionIds: string[]
  failedAttempts: number
  cooldownUntil: number
  settings: ChatLockSettings
}

export interface ChatLockStore {
  status: () => ChatLockSnapshot
  isSessionLocked: (sessionId: string | null | undefined) => boolean
  setPasscode: (passcode: string, recoveryPassphrase?: string) => ChatLockActionResult
  changePasscode: (currentPasscode: string, nextPasscode: string) => ChatLockActionResult
  regenerateRecoveryPassphrase: (currentPasscode: string, nextRecoveryPassphrase: string) => ChatLockActionResult
  resetPasscode: (recoveryPassphrase: string) => ChatLockActionResult
  lockSession: (sessionId: string) => ChatLockActionResult
  unlockSession: (sessionId: string, passcode: string) => ChatLockActionResult
  removeLock: (sessionId: string, passcode: string) => ChatLockActionResult
  lockAll: () => ChatLockSnapshot
  updateSettings: (patch: Partial<ChatLockSettings>) => ChatLockSnapshot
}

export interface ChatLockStoreOptions {
  io: ChatLockIo
  /** Absolute path of the lock file; surfaced in snapshots for the unreadable-state UI. */
  lockFilePath?: string
  now?: () => number
}

export function createFileChatLockIo(filePath: string, fsImpl: typeof fs = fs): ChatLockIo {
  return {
    readText: () => {
      try {
        return fsImpl.readFileSync(filePath, 'utf8')
      } catch (error) {
        if ((error as NodeJS.ErrnoException)?.code === 'ENOENT') {
          return null
        }

        throw error
      }
    },
    writeText: text => {
      const dir = path.dirname(filePath)
      fsImpl.mkdirSync(dir, { recursive: true })
      const temp = path.join(dir, `.${path.basename(filePath)}.${process.pid}.${Date.now()}.tmp`)

      try {
        fsImpl.writeFileSync(temp, text, { encoding: 'utf8', mode: 0o600 })
        fsImpl.renameSync(temp, filePath)
      } catch (error) {
        try {
          fsImpl.rmSync(temp, { force: true })
        } catch {
          // Best-effort temp cleanup.
        }

        throw error
      }
    }
  }
}

function normalizePasscode(passcode: unknown): string | null {
  return typeof passcode === 'string' ? passcode.normalize('NFKC') : null
}

function validateNewPasscode(passcode: unknown): { error?: ChatLockErrorCode; value?: string } {
  const normalized = normalizePasscode(passcode)
  const codePointLength = normalized === null ? 0 : [...normalized].length

  if (normalized === null || normalized.trim().length === 0 || codePointLength < MIN_PASSCODE_LENGTH) {
    return { error: 'too_short' }
  }

  if (codePointLength > MAX_PASSCODE_LENGTH) {
    return { error: 'too_long' }
  }

  return { value: normalized }
}

function validateNewRecoveryPassphrase(passphrase: unknown): { error?: ChatLockErrorCode; value?: string } {
  const normalized = normalizePasscode(passphrase)

  if (normalized === null || normalized.trim().length === 0 || [...normalized].length < MIN_RECOVERY_PASSPHRASE_LENGTH) {
    return { error: 'recovery_too_short' }
  }

  if ([...normalized].length > MAX_PASSCODE_LENGTH) {
    return { error: 'too_long' }
  }

  return { value: normalized }
}

function normalizeSessionId(sessionId: unknown): string | null {
  if (typeof sessionId !== 'string') {
    return null
  }

  const trimmed = sessionId.trim()

  return trimmed.length > 0 ? trimmed : null
}

function clampIdleMinutes(value: unknown, fallback: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return fallback
  }

  return Math.max(0, Math.min(MAX_IDLE_MINUTES, Math.round(value)))
}

function normalizeSettings(raw: unknown, base: ChatLockSettings = DEFAULT_CHAT_LOCK_SETTINGS): ChatLockSettings {
  const obj = raw && typeof raw === 'object' && !Array.isArray(raw) ? (raw as Record<string, unknown>) : {}

  return {
    idleMinutes: clampIdleMinutes(obj.idleMinutes, base.idleMinutes),
    lockOnAllWindowsBlur:
      typeof obj.lockOnAllWindowsBlur === 'boolean' ? obj.lockOnAllWindowsBlur : base.lockOnAllWindowsBlur,
    lockOnClose: typeof obj.lockOnClose === 'boolean' ? obj.lockOnClose : base.lockOnClose,
    lockOnOsLock: typeof obj.lockOnOsLock === 'boolean' ? obj.lockOnOsLock : base.lockOnOsLock
  }
}

function isPowerOfTwo(value: number): boolean {
  return Number.isInteger(value) && value > 0 && (value & (value - 1)) === 0
}

function isValidScryptParams(params: Record<string, unknown>): params is Record<string, number> & ScryptParams {
  const { N, keylen, p, r } = params

  if (
    typeof N !== 'number' ||
    typeof r !== 'number' ||
    typeof p !== 'number' ||
    typeof keylen !== 'number' ||
    !isPowerOfTwo(N) ||
    N < SCRYPT_MIN_N ||
    N > SCRYPT_MAX_N ||
    !Number.isInteger(r) ||
    r < 1 ||
    r > SCRYPT_MAX_R ||
    !Number.isInteger(p) ||
    p < 1 ||
    p > SCRYPT_MAX_P ||
    keylen !== SCRYPT_KEYLEN
  ) {
    return false
  }

  return 128 * N * r <= SCRYPT_MAXMEM
}

function parseVerifier(raw: unknown): StoredVerifier | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return null
  }

  const obj = raw as Record<string, unknown>
  const paramsRaw =
    obj.params && typeof obj.params === 'object' && !Array.isArray(obj.params)
      ? (obj.params as Record<string, unknown>)
      : null

  if (
    typeof obj.salt !== 'string' ||
    typeof obj.hash !== 'string' ||
    obj.salt.length < 16 ||
    obj.salt.length % 2 !== 0 ||
    !HEX_PATTERN.test(obj.salt) ||
    !HASH_HEX_PATTERN.test(obj.hash) ||
    !paramsRaw ||
    !isValidScryptParams(paramsRaw)
  ) {
    return null
  }

  return {
    hash: obj.hash,
    params: {
      N: paramsRaw.N,
      keylen: paramsRaw.keylen,
      p: paramsRaw.p,
      r: paramsRaw.r
    },
    salt: obj.salt
  }
}

function createVerifier(passcode: string): StoredVerifier {
  const salt = randomBytes(SALT_BYTES).toString('hex')
  const params: ScryptParams = { N: SCRYPT_N, keylen: SCRYPT_KEYLEN, p: SCRYPT_P, r: SCRYPT_R }
  const hash = scryptSync(passcode, Buffer.from(salt, 'hex'), params.keylen, {
    N: params.N,
    maxmem: SCRYPT_MAXMEM,
    p: params.p,
    r: params.r
  }).toString('hex')

  return { hash, params, salt }
}

function verifyWithStored(passcode: string, verifier: StoredVerifier): boolean {
  const expected = Buffer.from(verifier.hash, 'hex')
  const actual = scryptSync(passcode, Buffer.from(verifier.salt, 'hex'), verifier.params.keylen, {
    N: verifier.params.N,
    maxmem: SCRYPT_MAXMEM,
    p: verifier.params.p,
    r: verifier.params.r
  })

  return expected.length === actual.length && timingSafeEqual(expected, actual)
}

function parseRecoveryVerifier(parsed: Record<string, unknown>): StoredVerifier | null {
  return parseVerifier({
    hash: parsed.recoveryHash,
    params: parsed.recoveryParams,
    salt: parsed.recoverySalt
  })
}

function hasAnyRecoveryField(parsed: Record<string, unknown>): boolean {
  return (
    (parsed.recoverySalt !== undefined && parsed.recoverySalt !== null) ||
    (parsed.recoveryHash !== undefined && parsed.recoveryHash !== null) ||
    (parsed.recoveryParams !== undefined && parsed.recoveryParams !== null)
  )
}

function salvageLockedIds(raw: string): string[] {
  const match = /"lockedSessionIds"\s*:\s*\[([^\]]*)\]/.exec(raw)

  if (!match) {
    return []
  }

  const ids: string[] = []
  const stringPattern = /"((?:\\.|[^"\\])+)"/g
  let item = stringPattern.exec(match[1])

  while (item) {
    try {
      const normalized = normalizeSessionId(JSON.parse(`"${item[1]}"`))

      if (normalized) {
        ids.push(normalized)
      }
    } catch {
      // Skip malformed entry during best-effort salvage.
    }

    item = stringPattern.exec(match[1])
  }

  return [...new Set(ids)]
}

interface LoadedChatLockState {
  persisted: PersistedChatLock
  stateError: 'unreadable' | null
}

function unreadableLoadedState(lockedSessionIds: string[] = []): LoadedChatLockState {
  return {
    persisted: { ...defaultPersistedState(), lockedSessionIds },
    stateError: 'unreadable'
  }
}

function parseLockedIds(rawIds: unknown): string[] {
  if (!Array.isArray(rawIds)) {
    return []
  }

  return [...new Set(rawIds.map(normalizeSessionId).filter((id): id is string => id !== null))]
}

function parsePersistedCounter(value: unknown, max?: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
    return 0
  }

  const floored = Math.floor(value)

  return max === undefined ? value : Math.min(max, floored)
}

function parsePersistedObject(parsed: Record<string, unknown>): LoadedChatLockState {
  const lockedSessionIds = parseLockedIds(parsed.lockedSessionIds)
  const hasRawVerifier = parsed.verifier !== undefined && parsed.verifier !== null
  const verifier = hasRawVerifier ? parseVerifier(parsed.verifier) : null
  const hasRawRecovery = hasAnyRecoveryField(parsed)
  const recovery = hasRawRecovery ? parseRecoveryVerifier(parsed) : null

  if ((hasRawVerifier && !verifier) || (hasRawRecovery && !recovery) || (!verifier && lockedSessionIds.length > 0)) {
    return {
      persisted: {
        ...defaultPersistedState(),
        lockedSessionIds,
        settings: normalizeSettings(parsed.settings)
      },
      stateError: 'unreadable'
    }
  }

  return {
    persisted: {
      cooldownUntil: verifier ? parsePersistedCounter(parsed.cooldownUntil) : 0,
      failedAttempts: verifier ? parsePersistedCounter(parsed.failedAttempts, MAX_FAILED_ATTEMPTS) : 0,
      lockedSessionIds,
      recoveryHash: recovery?.hash ?? null,
      recoveryParams: recovery?.params ?? null,
      recoverySalt: recovery?.salt ?? null,
      scope: 'device-global',
      settings: normalizeSettings(parsed.settings),
      verifier,
      version: 1
    },
    stateError: null
  }
}

function loadPersistedState(io: ChatLockIo): LoadedChatLockState {
  let raw: string | null

  try {
    raw = io.readText()
  } catch {
    return unreadableLoadedState()
  }

  // Only ENOENT returns null -> clean initial state with no lock file yet.
  if (raw === null) {
    return { persisted: defaultPersistedState(), stateError: null }
  }

  let parsedUnknown: unknown

  try {
    parsedUnknown = JSON.parse(raw)
  } catch {
    return unreadableLoadedState(salvageLockedIds(raw))
  }

  if (!parsedUnknown || typeof parsedUnknown !== 'object' || Array.isArray(parsedUnknown)) {
    return unreadableLoadedState()
  }

  return parsePersistedObject(parsedUnknown as Record<string, unknown>)
}

function defaultPersistedState(): PersistedChatLock {
  return {
    cooldownUntil: 0,
    failedAttempts: 0,
    lockedSessionIds: [],
    recoveryHash: null,
    recoveryParams: null,
    recoverySalt: null,
    scope: 'device-global',
    settings: { ...DEFAULT_CHAT_LOCK_SETTINGS },
    verifier: null,
    version: 1
  }
}

export function createChatLockStore({ io, lockFilePath = '', now = Date.now }: ChatLockStoreOptions): ChatLockStore {
  const { persisted: initial, stateError } = loadPersistedState(io)
  let verifier: StoredVerifier | null = initial.verifier
  let recoveryVerifier: StoredVerifier | null =
    initial.recoverySalt && initial.recoveryHash && initial.recoveryParams
      ? { hash: initial.recoveryHash, params: initial.recoveryParams, salt: initial.recoverySalt }
      : null
  const lockedSessionIds = new Set<string>(initial.lockedSessionIds)
  const unlockedSessionIds = new Set<string>()
  let failedAttempts = initial.failedAttempts
  let cooldownUntil = initial.cooldownUntil
  let settings: ChatLockSettings = { ...initial.settings }

  const writePersistedDoc = (overrides: Partial<{
    cooldownUntil: number
    failedAttempts: number
    lockedSessionIds: string[]
    recoveryVerifier: StoredVerifier | null
    settings: ChatLockSettings
    verifier: StoredVerifier | null
  }> = {}) => {
    const nextVerifier = overrides.verifier !== undefined ? overrides.verifier : verifier
    const nextRecovery = overrides.recoveryVerifier !== undefined ? overrides.recoveryVerifier : recoveryVerifier
    const doc: PersistedChatLock = {
      cooldownUntil: overrides.cooldownUntil ?? cooldownUntil,
      failedAttempts: overrides.failedAttempts ?? failedAttempts,
      lockedSessionIds: overrides.lockedSessionIds ?? [...lockedSessionIds],
      recoveryHash: nextRecovery?.hash ?? null,
      recoveryParams: nextRecovery?.params ?? null,
      recoverySalt: nextRecovery?.salt ?? null,
      // Locked session IDs are device-global across profiles (apps/desktop/AGENTS.md:50).
      scope: 'device-global',
      settings: { ...(overrides.settings ?? settings) },
      verifier: nextVerifier,
      version: 1
    }

    io.writeText(`${JSON.stringify(doc, null, 2)}\n`)
  }

  const refreshExpiredCooldown = () => {
    // Cooldown uses wall clock and is a speed bump, not a lock.
    if (cooldownUntil > 0 && now() >= cooldownUntil) {
      cooldownUntil = 0
      failedAttempts = 0
    }
  }

  const status = (): ChatLockSnapshot => {
    refreshExpiredCooldown()

    return {
      cooldownUntil: cooldownUntil > now() ? cooldownUntil : null,
      failedAttempts,
      hasPasscode: verifier !== null,
      hasRecoveryPassphrase: verifier !== null && recoveryVerifier !== null,
      lockFilePath,
      lockedSessionIds: [...lockedSessionIds],
      settings: { ...settings },
      stateError,
      unlockedSessionIds: [...unlockedSessionIds].filter(id => lockedSessionIds.has(id))
    }
  }

  const unreadableResult = (): ChatLockActionResult => ({
    error: 'state_unreadable',
    ok: false,
    snapshot: status()
  })

  const verifySecretOrRecordFailure = (
    secret: unknown,
    expectedVerifier: StoredVerifier,
    wrongError: 'wrong_passcode' | 'wrong_recovery_passphrase'
  ): ChatLockErrorCode | null => {
    const currentTime = now()
    refreshExpiredCooldown()

    if (cooldownUntil > currentTime) {
      return 'cooldown'
    }

    const normalized = normalizePasscode(secret)

    if (
      normalized !== null &&
      [...normalized].length <= MAX_PASSCODE_LENGTH &&
      verifyWithStored(normalized, expectedVerifier)
    ) {
      if (failedAttempts !== 0 || cooldownUntil !== 0) {
        writePersistedDoc({ cooldownUntil: 0, failedAttempts: 0 })
        failedAttempts = 0
        cooldownUntil = 0
      }

      return null
    }

    const nextAttempts = Math.min(MAX_FAILED_ATTEMPTS, failedAttempts + 1)
    const nextCooldown = nextAttempts >= MAX_FAILED_ATTEMPTS ? currentTime + PASSCODE_COOLDOWN_MS : cooldownUntil
    writePersistedDoc({ cooldownUntil: nextCooldown, failedAttempts: nextAttempts })
    failedAttempts = nextAttempts
    cooldownUntil = nextCooldown

    return nextAttempts >= MAX_FAILED_ATTEMPTS ? 'cooldown' : wrongError
  }

  const verifyPasscodeOrRecordFailure = (passcode: unknown): ChatLockErrorCode | null => {
    if (stateError) {
      return 'state_unreadable'
    }

    if (!verifier) {
      return 'no_passcode'
    }

    return verifySecretOrRecordFailure(passcode, verifier, 'wrong_passcode')
  }

  return {
    changePasscode: (currentPasscode, nextPasscode) => {
      if (stateError) {
        return unreadableResult()
      }

      const verifyError = verifyPasscodeOrRecordFailure(currentPasscode)

      if (verifyError) {
        return { error: verifyError, ok: false, snapshot: status() }
      }

      const validated = validateNewPasscode(nextPasscode)

      if (validated.error || !validated.value) {
        return { error: validated.error ?? 'too_short', ok: false, snapshot: status() }
      }

      if (recoveryVerifier && verifyWithStored(validated.value, recoveryVerifier)) {
        return { error: 'recovery_equals_passcode', ok: false, snapshot: status() }
      }

      const nextVerifier = createVerifier(validated.value)
      writePersistedDoc({ cooldownUntil: 0, failedAttempts: 0, verifier: nextVerifier })
      verifier = nextVerifier
      failedAttempts = 0
      cooldownUntil = 0

      return { ok: true, snapshot: status() }
    },
    isSessionLocked: sessionId => {
      const id = normalizeSessionId(sessionId)

      if (!id) {
        return false
      }

      if (stateError) {
        return true
      }

      if (!verifier) {
        return false
      }

      return lockedSessionIds.has(id) && !unlockedSessionIds.has(id)
    },
    lockAll: () => {
      unlockedSessionIds.clear()

      return status()
    },
    lockSession: sessionId => {
      if (stateError) {
        return unreadableResult()
      }

      if (!verifier) {
        return { error: 'no_passcode', ok: false, snapshot: status() }
      }

      const id = normalizeSessionId(sessionId)

      if (!id) {
        return { error: 'invalid_session', ok: false, snapshot: status() }
      }

      if (!lockedSessionIds.has(id)) {
        writePersistedDoc({ lockedSessionIds: [...lockedSessionIds, id] })
        lockedSessionIds.add(id)
      }

      unlockedSessionIds.delete(id)

      return { ok: true, snapshot: status() }
    },
    regenerateRecoveryPassphrase: (currentPasscode, nextRecoveryPassphrase) => {
      if (stateError) {
        return unreadableResult()
      }

      const verifyError = verifyPasscodeOrRecordFailure(currentPasscode)

      if (verifyError) {
        return { error: verifyError, ok: false, snapshot: status() }
      }

      const validatedRecovery = validateNewRecoveryPassphrase(nextRecoveryPassphrase)

      if (validatedRecovery.error || !validatedRecovery.value) {
        return { error: validatedRecovery.error ?? 'recovery_too_short', ok: false, snapshot: status() }
      }

      if (verifier && verifyWithStored(validatedRecovery.value, verifier)) {
        return { error: 'recovery_equals_passcode', ok: false, snapshot: status() }
      }

      const nextRecovery = createVerifier(validatedRecovery.value)
      writePersistedDoc({ cooldownUntil: 0, failedAttempts: 0, recoveryVerifier: nextRecovery })
      recoveryVerifier = nextRecovery
      failedAttempts = 0
      cooldownUntil = 0

      return { ok: true, snapshot: status() }
    },
    removeLock: (sessionId, passcode) => {
      if (stateError) {
        return unreadableResult()
      }

      const id = normalizeSessionId(sessionId)

      if (!id) {
        return { error: 'invalid_session', ok: false, snapshot: status() }
      }

      const verifyError = verifyPasscodeOrRecordFailure(passcode)

      if (verifyError) {
        return { error: verifyError, ok: false, snapshot: status() }
      }

      if (lockedSessionIds.has(id)) {
        writePersistedDoc({ lockedSessionIds: [...lockedSessionIds].filter(existing => existing !== id) })
        lockedSessionIds.delete(id)
      }

      unlockedSessionIds.delete(id)

      return { ok: true, snapshot: status() }
    },
    resetPasscode: recoveryPassphrase => {
      if (stateError) {
        return unreadableResult()
      }

      if (!verifier) {
        return { error: 'no_passcode', ok: false, snapshot: status() }
      }

      if (!recoveryVerifier) {
        return { error: 'no_recovery_passphrase', ok: false, snapshot: status() }
      }

      const verifyError = verifySecretOrRecordFailure(
        recoveryPassphrase,
        recoveryVerifier,
        'wrong_recovery_passphrase'
      )

      if (verifyError) {
        return { error: verifyError, ok: false, snapshot: status() }
      }

      writePersistedDoc({
        cooldownUntil: 0,
        failedAttempts: 0,
        lockedSessionIds: [],
        recoveryVerifier: null,
        verifier: null
      })
      verifier = null
      recoveryVerifier = null
      lockedSessionIds.clear()
      unlockedSessionIds.clear()
      failedAttempts = 0
      cooldownUntil = 0

      return { ok: true, snapshot: status() }
    },
    setPasscode: (passcode, recoveryPassphrase) => {
      if (stateError) {
        return unreadableResult()
      }

      if (verifier) {
        return { error: 'already_set', ok: false, snapshot: status() }
      }

      const validated = validateNewPasscode(passcode)

      if (validated.error || !validated.value) {
        return { error: validated.error ?? 'too_short', ok: false, snapshot: status() }
      }

      let nextRecovery: StoredVerifier | null = null

      if (recoveryPassphrase !== undefined) {
        const validatedRecovery = validateNewRecoveryPassphrase(recoveryPassphrase)

        if (validatedRecovery.error || !validatedRecovery.value) {
          return { error: validatedRecovery.error ?? 'recovery_too_short', ok: false, snapshot: status() }
        }

        if (validatedRecovery.value === validated.value) {
          return { error: 'recovery_equals_passcode', ok: false, snapshot: status() }
        }

        nextRecovery = createVerifier(validatedRecovery.value)
      }

      const nextVerifier = createVerifier(validated.value)
      writePersistedDoc({
        cooldownUntil: 0,
        failedAttempts: 0,
        recoveryVerifier: nextRecovery,
        verifier: nextVerifier
      })
      verifier = nextVerifier
      recoveryVerifier = nextRecovery
      failedAttempts = 0
      cooldownUntil = 0

      return { ok: true, snapshot: status() }
    },
    status,
    unlockSession: (sessionId, passcode) => {
      if (stateError) {
        return unreadableResult()
      }

      const id = normalizeSessionId(sessionId)

      if (!id) {
        return { error: 'invalid_session', ok: false, snapshot: status() }
      }

      const verifyError = verifyPasscodeOrRecordFailure(passcode)

      if (verifyError) {
        return { error: verifyError, ok: false, snapshot: status() }
      }

      if (lockedSessionIds.has(id)) {
        unlockedSessionIds.add(id)
      }

      return { ok: true, snapshot: status() }
    },
    updateSettings: patch => {
      if (stateError) {
        return status()
      }

      const nextSettings = normalizeSettings(patch, settings)
      writePersistedDoc({ settings: nextSettings })
      settings = nextSettings

      return status()
    }
  }
}
