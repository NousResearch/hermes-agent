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

const inFlightProbes = new Map<string, Promise<boolean>>()

export function isRemoteFsRenameSupported(
  cacheKey: string,
  supportMap: Record<string, boolean> = $remoteFsRenameByKey.get()
): boolean {
  return supportMap[cacheKey] === true
}

export function markRemoteFsRenameSupport(cacheKey: string, supported: boolean): void {
  const current = $remoteFsRenameByKey.get()

  if (current[cacheKey] === supported) {
    return
  }

  $remoteFsRenameByKey.set({ ...current, [cacheKey]: supported })
}

export function resetRemoteFsRenameSupport(): void {
  inFlightProbes.clear()
  $remoteFsRenameByKey.set({})
}

/** True when a `POST /api/fs/rename` failure indicates the target gateway lacks the route
 *  (405 Method Not Allowed, 501 Not Implemented, or route-missing 404 "Not Found") rather than
 *  a missing source file (`404: {"detail":"Path not found"}`). */
export function isUnsupportedRenameRouteError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')
  const body =
    typeof error === 'object' && error !== null && 'body' in error && typeof (error as { body?: unknown }).body === 'string'
      ? (error as { body: string }).body
      : message

  let status: number | null = null

  if (typeof error === 'object' && error !== null && 'status' in error && typeof (error as { status?: unknown }).status === 'number') {
    status = (error as { status: number }).status
  } else {
    const match = message.match(/(?:^|Error:\s*)(404|405|501)(?:\b|:)/)
    if (match) {
      status = Number(match[1])
    }
  }

  if (status === 405 || status === 501) {
    return true
  }

  if (status === 404) {
    return /"detail"\s*:\s*"Not Found"/i.test(body) || /^404:\s*Not Found\b/i.test(message)
  }

  return false
}

export function probeRemoteFsRenameSupport(target: RemoteFsRenameTarget): Promise<boolean> {
  const current = $remoteFsRenameByKey.get()

  if (target.cacheKey in current) {
    return Promise.resolve(current[target.cacheKey] === true)
  }

  const existing = inFlightProbes.get(target.cacheKey)

  if (existing) {
    return existing
  }

  if (typeof window === 'undefined' || !window.hermesDesktop?.api) {
    return Promise.resolve(false)
  }

  const probe = hermesApi<{ fs_rename?: boolean }>({
    connectionId: target.connectionId,
    path: '/api/status',
    profile: target.profile
  })
    .then(status => {
      const supported = status?.fs_rename === true
      markRemoteFsRenameSupport(target.cacheKey, supported)

      return supported
    })
    .catch(() => false)
    .finally(() => {
      inFlightProbes.delete(target.cacheKey)
    })

  inFlightProbes.set(target.cacheKey, probe)

  return probe
}
