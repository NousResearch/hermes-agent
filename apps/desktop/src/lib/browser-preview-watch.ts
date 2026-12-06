import { fileUrlToNativePath } from '@hermes/shared'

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

interface WatchEntry {
  connectionId: string
  debounceTimer: null | number
  failures: number
  id: string
  missing: boolean
  nextPollAt: number
  path: string
  profile: null | string
  requestPath: string
  sessionId?: string
  stamp: string
}

export interface BrowserPreviewWatchOptions {
  api: <T>(request: HermesApiRequest) => Promise<T>
  currentConnectionId: () => string
  currentProfile: () => null | string
  debounceMs?: number
  pollMs?: number
  timeoutMs?: number
}

export interface BrowserPreviewWatchController {
  bridge: Pick<Window['hermesDesktop'], 'onPreviewFileChanged' | 'stopPreviewFileWatch' | 'watchPreviewFile'>
  dispose: () => void
}

type StatErrorKind = 'forbidden' | 'invalid' | 'missing' | 'transient' | 'unsupported'

function fileUrlForPath(filePath: string): string {
  const isWindowsUnc = filePath.startsWith('\\\\')
  const normalized = isWindowsUnc || /^[a-z]:[\\/]/i.test(filePath) ? filePath.replace(/\\/g, '/') : filePath

  const encoded = normalized
    .split('/')
    .map(part => encodeURIComponent(part))
    .join('/')

  if (isWindowsUnc) {
    return `file://${encoded.slice(2)}`
  }

  return `file://${encoded.startsWith('/') ? encoded : `/${encoded}`}`
}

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

/** Server-backed file-change detection for browser-hosted previews. Polls `/api/fs/stat`
 *  through the active (or session-pinned) gateway connection, pauses while hidden,
 *  coalesces bursts, and degrades silently on older gateways without `/api/fs/stat`. */
export function createBrowserPreviewWatchBridge({
  api,
  currentConnectionId,
  currentProfile,
  debounceMs = PREVIEW_WATCH_DEBOUNCE_MS,
  pollMs = PREVIEW_WATCH_POLL_MS,
  timeoutMs = PREVIEW_WATCH_TIMEOUT_MS
}: BrowserPreviewWatchOptions): BrowserPreviewWatchController {
  const watches = new Map<string, WatchEntry>()
  const inertWatches = new Set<string>()
  const listeners = new Set<(payload: HermesPreviewFileChanged) => void>()

  let disposed = false
  let nextId = 0
  let pollTimer: null | number = null
  let pollTimerDueAt = Number.POSITIVE_INFINITY
  let polling = false
  let pollAgain = false
  let visibilityAttached = false

  const clearPollTimer = () => {
    if (pollTimer !== null) {
      window.clearTimeout(pollTimer)
      pollTimer = null
      pollTimerDueAt = Number.POSITIVE_INFINITY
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

  const backoffDelay = (failures: number) =>
    Math.min(PREVIEW_WATCH_MAX_BACKOFF_MS, pollMs * 2 ** Math.min(failures, 4))

  const removeWatch = (id: string): boolean => {
    const entry = watches.get(id)

    if (!entry) {
      return false
    }

    if (entry.debounceTimer !== null) {
      window.clearTimeout(entry.debounceTimer)
      entry.debounceTimer = null
    }

    watches.delete(id)

    if (watches.size === 0) {
      clearPollTimer()
      detachVisibility()
    }

    return true
  }

  const emitChange = (entry: WatchEntry) => {
    if (disposed || watches.get(entry.id) !== entry || entry.missing) {
      return
    }

    const payload: HermesPreviewFileChanged = {
      id: entry.id,
      path: entry.path,
      url: fileUrlForPath(entry.path)
    }

    for (const listener of [...listeners]) {
      try {
        listener(payload)
      } catch {
        // One listener throwing must not break sibling preview watchers.
      }
    }
  }

  const scheduleEmit = (entry: WatchEntry) => {
    if (entry.debounceTimer !== null) {
      window.clearTimeout(entry.debounceTimer)
    }

    entry.debounceTimer = window.setTimeout(() => {
      entry.debounceTimer = null
      emitChange(entry)
    }, debounceMs)
  }

  const statTarget = (connectionId: string, requestPath: string, profile: null | string, sessionId?: string) =>
    api<FsStatResponse>({
      connectionId,
      path: statRoutePath(requestPath, sessionId),
      profile: profile || undefined,
      timeoutMs
    })

  const scheduleNextPoll = () => {
    if (disposed || watches.size === 0 || isDocumentHidden() || polling) {
      return
    }

    const now = Date.now()
    let earliest = Number.POSITIVE_INFINITY

    for (const entry of watches.values()) {
      if (entry.nextPollAt < earliest) {
        earliest = entry.nextPollAt
      }
    }

    if (pollTimer !== null && pollTimerDueAt <= earliest) {
      return
    }

    clearPollTimer()
    const delay = Math.max(50, earliest - now)
    pollTimerDueAt = now + delay
    pollTimer = window.setTimeout(() => {
      pollTimer = null
      pollTimerDueAt = Number.POSITIVE_INFINITY
      void runPollCycle(false)
    }, delay)
  }

  const applyStatSuccess = (entry: WatchEntry, response: FsStatResponse, now: number) => {
    if (watches.get(entry.id) !== entry) {
      return
    }

    const nextStamp = typeof response?.stamp === 'string' ? response.stamp : ''

    if (!nextStamp) {
      entry.nextPollAt = now + pollMs

      return
    }

    entry.failures = 0
    entry.nextPollAt = now + pollMs

    if (response.path) {
      entry.path = response.path
    }

    if (entry.missing || nextStamp !== entry.stamp) {
      entry.missing = false
      entry.stamp = nextStamp
      scheduleEmit(entry)
    }
  }

  const applyStatError = (entry: WatchEntry, error: unknown, now: number) => {
    if (watches.get(entry.id) !== entry) {
      return
    }

    const classified = classifyStatError(error)

    if (classified.kind === 'missing') {
      entry.missing = true
      entry.failures += 1
      entry.nextPollAt =
        now + (entry.failures <= MISSING_FAST_RETRIES ? pollMs : backoffDelay(entry.failures - MISSING_FAST_RETRIES))

      return
    }

    if (classified.kind === 'unsupported' || classified.kind === 'forbidden' || classified.kind === 'invalid') {
      removeWatch(entry.id)

      return
    }

    entry.failures += 1
    entry.nextPollAt = now + backoffDelay(entry.failures)
  }

  const runPollCycle = async (forceAll: boolean): Promise<void> => {
    if (disposed || watches.size === 0 || isDocumentHidden()) {
      return
    }

    if (polling) {
      pollAgain = true

      return
    }

    polling = true

    try {
      const now = Date.now()
      const groups = new Map<string, WatchEntry[]>()

      for (const entry of watches.values()) {
        if (!forceAll && entry.nextPollAt > now) {
          continue
        }

        const key = JSON.stringify([entry.connectionId, entry.profile ?? '', entry.sessionId ?? '', entry.requestPath])
        const bucket = groups.get(key)

        if (bucket) {
          bucket.push(entry)
        } else {
          groups.set(key, [entry])
        }
      }

      await Promise.allSettled(
        [...groups.values()].map(async group => {
          const sample = group[0]!

          try {
            const response = await statTarget(sample.connectionId, sample.requestPath, sample.profile, sample.sessionId)
            const finishedAt = Date.now()

            for (const entry of group) {
              applyStatSuccess(entry, response, finishedAt)
            }
          } catch (error) {
            const failedAt = Date.now()

            for (const entry of group) {
              applyStatError(entry, error, failedAt)
            }
          }
        })
      )
    } finally {
      polling = false

      if (pollAgain && !disposed && watches.size > 0 && !isDocumentHidden()) {
        pollAgain = false
        void runPollCycle(true)
      } else {
        pollAgain = false
        scheduleNextPoll()
      }
    }
  }

  function onVisibilityChange() {
    if (isDocumentHidden()) {
      clearPollTimer()

      return
    }

    if (!disposed && watches.size > 0) {
      clearPollTimer()
      void runPollCycle(true)
    }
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
    const id = `browser-watch-${++nextId}`

    try {
      const initial = await statTarget(connectionId, normalized.path, profile, sessionId)
      const resolvedPath = initial?.path || normalized.path
      const stamp = typeof initial?.stamp === 'string' ? initial.stamp : ''

      if (disposed || !stamp) {
        inertWatches.add(id)

        return { id, path: resolvedPath }
      }

      watches.set(id, {
        connectionId,
        debounceTimer: null,
        failures: 0,
        id,
        missing: false,
        nextPollAt: Date.now() + pollMs,
        path: resolvedPath,
        profile,
        requestPath: normalized.path,
        sessionId,
        stamp
      })

      attachVisibility()
      scheduleNextPoll()

      return { id, path: resolvedPath }
    } catch (error) {
      const classified = classifyStatError(error)

      if (classified.kind === 'missing') {
        return { error: 'ENOENT', message: classified.detail, ok: false, path: normalized.path }
      }

      if (classified.kind === 'forbidden') {
        return { error: 'EACCES', message: classified.detail, ok: false, path: normalized.path }
      }

      if (classified.kind === 'invalid') {
        return { error: 'EINVAL', message: classified.detail, ok: false, path: normalized.path }
      }

      if (classified.kind === 'unsupported') {
        inertWatches.add(id)

        return { id, path: normalized.path }
      }

      throw error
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
    clearPollTimer()
    detachVisibility()

    for (const entry of watches.values()) {
      if (entry.debounceTimer !== null) {
        window.clearTimeout(entry.debounceTimer)
      }
    }

    watches.clear()
    inertWatches.clear()
    listeners.clear()
  }

  return {
    bridge: {
      onPreviewFileChanged,
      stopPreviewFileWatch,
      watchPreviewFile
    },
    dispose
  }
}
