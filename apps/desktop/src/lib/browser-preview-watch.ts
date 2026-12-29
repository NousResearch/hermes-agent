import { fileUrlToNativePath, pathToFileUrl } from '@hermes/shared'

import type {
  HermesApiRequest,
  HermesPreviewFileChanged,
  HermesPreviewWatch,
  HermesPreviewWatchOptions,
  HermesReadFileErrorResult
} from '@/global'
import { BrowserApiError, BrowserReauthRequiredError } from '@/lib/browser-transport'
import { isUnroutedRestPath } from '@/lib/gateway-rpc'

export const PREVIEW_WATCH_POLL_MS = 1_500
export const PREVIEW_WATCH_DEBOUNCE_MS = 120
export const PREVIEW_WATCH_TIMEOUT_MS = 10_000
export const PREVIEW_WATCH_MAX_BACKOFF_MS = 15_000

const MISSING_FAST_RETRIES = 3

interface FsStatResponse {
  mtimeMs?: number
  path?: string
  size?: number
  stamp?: string
}

interface TargetRecord {
  connectionId: string
  debounceTimer: null | number
  failures: number
  inFlight: boolean
  key: string
  missing: boolean
  path: string
  pollAgain: boolean
  pollTimer: null | number
  profile: null | string
  requestPath: string
  sessionId?: string
  stamp: string
  watchIds: Set<string>
}

export interface BrowserPreviewWatchOptions {
  api: <T>(request: HermesApiRequest) => Promise<T>
  currentConnectionId: () => string
  currentProfile: () => null | string
}

export interface BrowserPreviewWatchController {
  bridge: Pick<Window['hermesDesktop'], 'onPreviewFileChanged' | 'stopPreviewFileWatch' | 'watchPreviewFile'>
  dispose: () => void
  pause: () => void
  resume: () => void
}

type StatErrorKind = 'forbidden' | 'invalid' | 'missing' | 'transient' | 'unsupported'

function normalizeWatchTarget(rawUrl: string): { ok: true; path: string } | HermesReadFileErrorResult {
  const raw = String(rawUrl || '').trim()

  if (!raw) {
    return { error: 'EINVAL', message: 'Preview file path is required', ok: false, path: rawUrl }
  }

  const isWindowsDrive = /^[a-z]:[\\/]/i.test(raw)
  const isFileUrl = /^file:/i.test(raw)

  if (!isFileUrl && !isWindowsDrive && /^[a-z][a-z0-9+.-]*:/i.test(raw)) {
    return { error: 'EINVAL', message: 'Only file previews can be watched', ok: false, path: raw }
  }

  if (isFileUrl) {
    const native = fileUrlToNativePath(raw)

    if (!native) {
      return { error: 'EINVAL', message: 'Invalid file preview URL', ok: false, path: raw }
    }

    return { ok: true, path: native }
  }

  return { ok: true, path: raw }
}

function parsedDetail(body: string): string {
  try {
    const parsed = JSON.parse(body) as { detail?: unknown }

    return typeof parsed?.detail === 'string' ? parsed.detail : ''
  } catch {
    return ''
  }
}

function classifyStatError(error: unknown): { detail: string; kind: StatErrorKind } {
  if (error instanceof BrowserReauthRequiredError) {
    return { detail: error.message, kind: 'forbidden' }
  }

  if (isUnroutedRestPath(error)) {
    return { detail: error instanceof Error ? error.message : String(error), kind: 'unsupported' }
  }

  if (error instanceof BrowserApiError) {
    const detail = parsedDetail(error.body) || error.message

    if (error.status === 405 || (error.status === 404 && detail === 'Not Found')) {
      return { detail, kind: 'unsupported' }
    }

    if (error.status === 404) {
      return { detail, kind: 'missing' }
    }

    if (error.status === 401 || error.status === 403 || error.status === 409) {
      return { detail, kind: 'forbidden' }
    }

    if (error.status === 400) {
      return { detail, kind: 'invalid' }
    }

    return { detail, kind: 'transient' }
  }

  return { detail: error instanceof Error ? error.message : String(error), kind: 'transient' }
}

function statRoutePath(filePath: string, sessionId?: string): string {
  const query = new URLSearchParams({ path: filePath })

  if (sessionId) {
    query.set('session_id', sessionId)
  }

  return `/api/fs/stat?${query.toString()}`
}

function isDocumentHidden(): boolean {
  return typeof document !== 'undefined' && document.visibilityState === 'hidden'
}

/** Server-backed file-change detection for browser-hosted previews. Each unique
 *  `(connectionId, profile, sessionId, requestPath)` owns an independent poll
 *  loop so slow/retrying targets never block healthy siblings and duplicate
 *  watches on the same file share one `/api/fs/stat` schedule. */
export function createBrowserPreviewWatchBridge({
  api,
  currentConnectionId,
  currentProfile
}: BrowserPreviewWatchOptions): BrowserPreviewWatchController {
  const debounceMs = PREVIEW_WATCH_DEBOUNCE_MS
  const pollMs = PREVIEW_WATCH_POLL_MS
  const timeoutMs = PREVIEW_WATCH_TIMEOUT_MS
  const targets = new Map<string, TargetRecord>()
  const watchToTarget = new Map<string, TargetRecord>()
  const inertWatches = new Set<string>()
  const listeners = new Set<(payload: HermesPreviewFileChanged) => void>()

  let disposed = false
  let nextId = 0
  let visibilityAttached = false

  const clearTargetTimers = (target: TargetRecord) => {
    if (target.pollTimer !== null) {
      window.clearTimeout(target.pollTimer)
      target.pollTimer = null
    }

    if (target.debounceTimer !== null) {
      window.clearTimeout(target.debounceTimer)
      target.debounceTimer = null
    }
  }

  const detachVisibility = () => {
    if (visibilityAttached && typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', onVisibilityChange)
      visibilityAttached = false
    }
  }

  const attachVisibility = () => {
    if (!visibilityAttached && typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', onVisibilityChange)
      visibilityAttached = true
    }
  }

  const backoffDelay = (failures: number) => Math.min(PREVIEW_WATCH_MAX_BACKOFF_MS, pollMs * 2 ** Math.min(failures, 4))

  const dropTarget = (target: TargetRecord) => {
    if (targets.get(target.key) !== target) {
      return
    }

    clearTargetTimers(target)
    targets.delete(target.key)

    for (const id of target.watchIds) {
      watchToTarget.delete(id)
    }

    target.watchIds.clear()

    if (targets.size === 0) {
      detachVisibility()
    }
  }

  const removeWatch = (id: string): boolean => {
    const target = watchToTarget.get(id)

    if (!target) {
      return false
    }

    watchToTarget.delete(id)
    target.watchIds.delete(id)

    if (target.watchIds.size === 0) {
      dropTarget(target)
    }

    return true
  }

  const emitChange = (target: TargetRecord) => {
    if (disposed || targets.get(target.key) !== target || target.missing || target.watchIds.size === 0) {
      return
    }

    const url = pathToFileUrl(target.path)
    const activeWatchIds = [...target.watchIds]

    for (const id of activeWatchIds) {
      if (!target.watchIds.has(id)) {
        continue
      }

      const payload: HermesPreviewFileChanged = { id, path: target.path, url }

      for (const listener of [...listeners]) {
        try {
          listener(payload)
        } catch {
          // One listener throwing must not break sibling preview watchers.
        }
      }
    }
  }

  const scheduleEmit = (target: TargetRecord) => {
    if (target.debounceTimer !== null) {
      window.clearTimeout(target.debounceTimer)
    }

    target.debounceTimer = window.setTimeout(() => {
      target.debounceTimer = null
      emitChange(target)
    }, debounceMs)
  }

  const statTarget = (connectionId: string, requestPath: string, profile: null | string, sessionId?: string) =>
    api<FsStatResponse>({
      connectionId,
      path: statRoutePath(requestPath, sessionId),
      profile: profile || undefined,
      timeoutMs
    })

  const scheduleTargetPoll = (target: TargetRecord, delayMs: number) => {
    if (disposed || targets.get(target.key) !== target || isDocumentHidden() || target.inFlight) {
      return
    }

    if (target.pollTimer !== null) {
      window.clearTimeout(target.pollTimer)
    }

    target.pollTimer = window.setTimeout(
      () => {
        target.pollTimer = null
        void pollTarget(target)
      },
      Math.max(50, delayMs)
    )
  }

  const handlePollFailure = (target: TargetRecord, error: unknown): null | number => {
    const classified = classifyStatError(error)

    if (classified.kind === 'missing') {
      target.missing = true
      target.failures += 1

      return target.failures <= MISSING_FAST_RETRIES ? pollMs : backoffDelay(target.failures - MISSING_FAST_RETRIES)
    }

    if (classified.kind === 'unsupported' || classified.kind === 'forbidden' || classified.kind === 'invalid') {
      dropTarget(target)

      return null
    }

    target.failures += 1

    return backoffDelay(target.failures)
  }

  const pollTarget = async (target: TargetRecord): Promise<void> => {
    if (disposed || targets.get(target.key) !== target || isDocumentHidden()) {
      return
    }

    if (target.inFlight) {
      target.pollAgain = true

      return
    }

    target.inFlight = true
    let nextDelay: null | number = pollMs

    try {
      const response = await statTarget(target.connectionId, target.requestPath, target.profile, target.sessionId)

      if (targets.get(target.key) !== target) {
        return
      }

      const nextStamp = typeof response?.stamp === 'string' ? response.stamp : ''

      if (nextStamp) {
        target.failures = 0
        if (response.path) {
          target.path = response.path
        }

        if (target.missing || nextStamp !== target.stamp) {
          target.missing = false
          target.stamp = nextStamp
          scheduleEmit(target)
        }
      }
    } catch (error) {
      if (targets.get(target.key) !== target) {
        return
      }

      nextDelay = handlePollFailure(target, error)
    } finally {
      target.inFlight = false

      if (nextDelay !== null && targets.get(target.key) === target && !disposed && !isDocumentHidden()) {
        if (target.pollAgain) {
          target.pollAgain = false
          void pollTarget(target)
        } else {
          scheduleTargetPoll(target, nextDelay)
        }
      } else {
        target.pollAgain = false
      }
    }
  }

  const pause = () => {
    for (const target of targets.values()) {
      if (target.pollTimer !== null) {
        window.clearTimeout(target.pollTimer)
        target.pollTimer = null
      }
    }
  }

  const resume = () => {
    if (disposed || isDocumentHidden()) {
      return
    }

    for (const target of [...targets.values()]) {
      if (target.pollTimer !== null) {
        window.clearTimeout(target.pollTimer)
        target.pollTimer = null
      }

      void pollTarget(target)
    }
  }

  function onVisibilityChange() {
    if (isDocumentHidden()) {
      pause()

      return
    }

    resume()
  }

  const attachOrRegisterTarget = (
    id: string,
    key: string,
    params: {
      connectionId: string
      delayMs: number
      failures: number
      path: string
      profile: null | string
      requestPath: string
      sessionId?: string
      stamp: string
    }
  ): HermesPreviewWatch => {
    const raced = targets.get(key)

    if (raced) {
      raced.watchIds.add(id)
      watchToTarget.set(id, raced)

      return { id, path: raced.path }
    }

    const record: TargetRecord = {
      connectionId: params.connectionId,
      debounceTimer: null,
      failures: params.failures,
      inFlight: false,
      key,
      missing: false,
      path: params.path,
      pollAgain: false,
      pollTimer: null,
      profile: params.profile,
      requestPath: params.requestPath,
      sessionId: params.sessionId,
      stamp: params.stamp,
      watchIds: new Set([id])
    }

    targets.set(key, record)
    watchToTarget.set(id, record)
    attachVisibility()
    scheduleTargetPoll(record, params.delayMs)

    return { id, path: params.path }
  }

  const handleStartupError = (
    id: string,
    key: string,
    connectionId: string,
    profile: null | string,
    sessionId: string | undefined,
    requestPath: string,
    error: unknown
  ): HermesPreviewWatch | HermesReadFileErrorResult => {
    const classified = classifyStatError(error)
    const terminalError: Partial<Record<StatErrorKind, HermesReadFileErrorResult['error']>> = {
      forbidden: 'EACCES',
      invalid: 'EINVAL',
      missing: 'ENOENT'
    }
    const code = terminalError[classified.kind]

    if (code) {
      return { error: code, message: classified.detail, ok: false, path: requestPath }
    }

    if (classified.kind === 'unsupported' || disposed) {
      inertWatches.add(id)

      return { id, path: requestPath }
    }

    // Transient startup error (503, timeout, network blip): register a retryable target
    // armed with backoff instead of leaving the preview permanently unwatched.
    return attachOrRegisterTarget(id, key, {
      connectionId,
      delayMs: backoffDelay(1),
      failures: 1,
      path: requestPath,
      profile,
      requestPath,
      sessionId,
      stamp: ''
    })
  }

  const watchPreviewFile = async (
    rawUrl: string,
    options?: HermesPreviewWatchOptions
  ): Promise<HermesPreviewWatch | HermesReadFileErrorResult> => {
    const normalized = normalizeWatchTarget(rawUrl)

    if (!normalized.ok) {
      return normalized
    }

    const connectionId = options?.connectionId?.trim() || currentConnectionId()
    const profile = options?.profile !== undefined ? options.profile.trim() || null : currentProfile()
    const sessionId = options?.sessionId?.trim() || undefined
    const key = JSON.stringify([connectionId, profile ?? '', sessionId ?? '', normalized.path])
    const id = `browser-watch-${++nextId}`

    const existing = targets.get(key)

    if (existing && !disposed) {
      existing.watchIds.add(id)
      watchToTarget.set(id, existing)

      return { id, path: existing.path }
    }

    try {
      const initial = await statTarget(connectionId, normalized.path, profile, sessionId)
      const resolvedPath = initial?.path || normalized.path
      const stamp = typeof initial?.stamp === 'string' ? initial.stamp : ''

      if (disposed || !stamp) {
        inertWatches.add(id)

        return { id, path: resolvedPath }
      }

      return attachOrRegisterTarget(id, key, {
        connectionId,
        delayMs: pollMs,
        failures: 0,
        path: resolvedPath,
        profile,
        requestPath: normalized.path,
        sessionId,
        stamp
      })
    } catch (error) {
      return handleStartupError(id, key, connectionId, profile, sessionId, normalized.path, error)
    }
  }

  const stopPreviewFileWatch = async (id: string): Promise<boolean> => {
    if (inertWatches.delete(id)) {
      return true
    }

    return removeWatch(id)
  }

  const onPreviewFileChanged = (callback: (payload: HermesPreviewFileChanged) => void): (() => void) => {
    listeners.add(callback)

    return () => {
      listeners.delete(callback)
    }
  }

  const dispose = () => {
    disposed = true
    detachVisibility()

    for (const target of targets.values()) {
      clearTargetTimers(target)
      target.watchIds.clear()
    }

    targets.clear()
    watchToTarget.clear()
    inertWatches.clear()
    listeners.clear()
  }

  return {
    bridge: {
      onPreviewFileChanged,
      stopPreviewFileWatch,
      watchPreviewFile
    },
    dispose,
    pause,
    resume
  }
}
