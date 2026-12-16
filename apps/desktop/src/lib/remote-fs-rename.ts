import { atom } from 'nanostores'

import { hermesApi } from '@/api/client'

export interface RemoteFsRenameTarget {
  cacheKey: string
  connectionId?: string
  profile?: string
}

/** Per-connection/profile support for `POST /api/fs/rename`, keyed by `desktopFsCacheKey()`.
 *  Absent means unknown (fail closed — keeps the HADESK-135 F2/Enter guard active until
 *  `/api/status` explicitly confirms `fs_rename: true`). */
export const $remoteFsRenameByKey = atom<Record<string, boolean>>({})

/** Re-probe confirmed `false` capability after a short window so gateway upgrades or
 *  backend switches (e.g. Docker -> Local/SSH) unlock Rename without reloading the app. */
export const REMOTE_FS_RENAME_FALSE_TTL_MS = 30_000

/** Bounded backoff delays after a transient `/api/status` probe failure. */
export const REMOTE_FS_RENAME_RETRY_DELAYS_MS = [2_000, 5_000, 10_000] as const

const inFlightProbes = new Map<string, Promise<boolean>>()
const falseProbedAt = new Map<string, number>()
const failedProbeKeys = new Set<string>()
const pendingProbeKeys = new Set<string>()

export function isRemoteFsRenameSupported(
  cacheKey: string,
  supportMap: Record<string, boolean> = $remoteFsRenameByKey.get()
): boolean {
  return supportMap[cacheKey] === true
}

export function didRemoteFsRenameProbeFail(cacheKey: string): boolean {
  return failedProbeKeys.has(cacheKey)
}

export function isRemoteFsRenameProbePending(cacheKey: string): boolean {
  return pendingProbeKeys.has(cacheKey)
}

export function markRemoteFsRenameSupport(cacheKey: string, supported: boolean): void {
  failedProbeKeys.delete(cacheKey)
  pendingProbeKeys.delete(cacheKey)

  if (supported) {
    falseProbedAt.delete(cacheKey)
  } else {
    falseProbedAt.set(cacheKey, Date.now())
  }

  const current = $remoteFsRenameByKey.get()

  if (current[cacheKey] === supported) {
    return
  }

  $remoteFsRenameByKey.set({ ...current, [cacheKey]: supported })
}

export function resetRemoteFsRenameSupport(): void {
  inFlightProbes.clear()
  falseProbedAt.clear()
  failedProbeKeys.clear()
  pendingProbeKeys.clear()
  $remoteFsRenameByKey.set({})
}

/** True when a `POST /api/fs/rename` failure indicates the target gateway lacks the route
 *  (405 Method Not Allowed, gateway/backend-level 501 Not Implemented, or route-missing
 *  404 "Not Found") rather than a missing source file (`404: {"detail":"Path not found"}`)
 *  or a per-filesystem atomic-rename refusal (`501` with `code: "atomic_rename_unsupported"`). */
export function isUnsupportedRenameRouteError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')
  const body =
    typeof error === 'object' &&
    error !== null &&
    'body' in error &&
    typeof (error as { body?: unknown }).body === 'string'
      ? (error as { body: string }).body
      : message

  let status: number | null = null

  if (
    typeof error === 'object' &&
    error !== null &&
    'status' in error &&
    typeof (error as { status?: unknown }).status === 'number'
  ) {
    status = (error as { status: number }).status
  } else {
    const match = message.match(/(?:^|Error:\s*)(404|405|501)(?:\b|:)/)
    if (match) {
      status = Number(match[1])
    }
  }

  if (status === 405) {
    return true
  }

  if (status === 501) {
    return !/"code"\s*:\s*"atomic_rename_unsupported"/i.test(body)
  }

  if (status === 404) {
    return /"detail"\s*:\s*"Not Found"/i.test(body) || /^404:\s*Not Found\b/i.test(message)
  }

  return false
}

export function probeRemoteFsRenameSupport(target: RemoteFsRenameTarget): Promise<boolean> {
  const current = $remoteFsRenameByKey.get()

  if (target.cacheKey in current) {
    if (current[target.cacheKey] === true) {
      return Promise.resolve(true)
    }

    const probedAt = falseProbedAt.get(target.cacheKey) ?? 0

    if (Date.now() - probedAt < REMOTE_FS_RENAME_FALSE_TTL_MS) {
      return Promise.resolve(false)
    }
  }

  const existing = inFlightProbes.get(target.cacheKey)

  if (existing) {
    return existing
  }

  if (typeof window === 'undefined' || !window.hermesDesktop?.api) {
    return Promise.resolve(false)
  }

  const probe = hermesApi<{ fs_rename?: boolean; fs_rename_pending?: boolean }>({
    connectionId: target.connectionId,
    path: '/api/status',
    profile: target.profile
  })
    .then(status => {
      // Gateway is asynchronously probing an SSH workspace off the liveness path: keep
      // the rename guard active and let mounted File Browser trees keep polling until settled.
      if (status?.fs_rename_pending === true && status?.fs_rename !== true) {
        failedProbeKeys.delete(target.cacheKey)
        pendingProbeKeys.add(target.cacheKey)

        return false
      }

      const supported = status?.fs_rename === true
      markRemoteFsRenameSupport(target.cacheKey, supported)

      return supported
    })
    .catch(() => {
      pendingProbeKeys.delete(target.cacheKey)
      failedProbeKeys.add(target.cacheKey)

      return false
    })
    .finally(() => {
      inFlightProbes.delete(target.cacheKey)
    })

  inFlightProbes.set(target.cacheKey, probe)

  return probe
}

/** Subscribe to remote `fs_rename` capability discovery for `target`.
 *  Owns the full probe lifecycle in one place: capped-interval polling while the
 *  gateway reports an asynchronous SSH probe (`fs_rename_pending: true`), bounded
 *  backoff on transient transport failures, immediate stop on confirmed true/false,
 *  timer cancellation on cleanup, and optional refresh triggers for expired
 *  confirmed-`false` entries routed back through the same watcher. */
export function watchRemoteFsRenameSupport(
  target: RemoteFsRenameTarget,
  subscribeRefresh?: (onRefresh: () => void) => () => void
): () => void {
  let cancelled = false
  let probing = false
  let pendingAttempts = 0
  let failureAttempts = 0
  let timer: ReturnType<typeof setTimeout> | undefined

  const runProbe = async () => {
    if (cancelled || probing) {
      return
    }

    probing = true

    try {
      await probeRemoteFsRenameSupport(target)
    } finally {
      probing = false
    }

    if (cancelled) {
      return
    }

    let delayMs: number | undefined

    if (pendingProbeKeys.has(target.cacheKey)) {
      delayMs =
        REMOTE_FS_RENAME_RETRY_DELAYS_MS[Math.min(pendingAttempts++, REMOTE_FS_RENAME_RETRY_DELAYS_MS.length - 1)]
    } else if (failedProbeKeys.has(target.cacheKey) && failureAttempts < REMOTE_FS_RENAME_RETRY_DELAYS_MS.length) {
      delayMs = REMOTE_FS_RENAME_RETRY_DELAYS_MS[failureAttempts++]
    }

    if (delayMs === undefined) {
      return
    }

    timer = setTimeout(() => {
      timer = undefined
      void runProbe()
    }, delayMs)
  }

  const unsubscribeRefresh = subscribeRefresh?.(() => {
    // Ignore refresh ticks while the watcher is already active, pending, or in a failed/exhausted state.
    if (
      cancelled ||
      probing ||
      timer !== undefined ||
      pendingProbeKeys.has(target.cacheKey) ||
      failedProbeKeys.has(target.cacheKey)
    ) {
      return
    }

    if ($remoteFsRenameByKey.get()[target.cacheKey] !== false) {
      return
    }

    const probedAt = falseProbedAt.get(target.cacheKey) ?? 0

    if (Date.now() - probedAt < REMOTE_FS_RENAME_FALSE_TTL_MS) {
      return
    }

    pendingAttempts = 0
    failureAttempts = 0
    void runProbe()
  })

  void runProbe()

  return () => {
    cancelled = true
    unsubscribeRefresh?.()

    if (timer !== undefined) {
      clearTimeout(timer)
      timer = undefined
    }
  }
}
