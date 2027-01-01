import { atom } from 'nanostores'

import { translateNow } from '@/i18n'
import { desktopFsRequestRouteKey } from '@/lib/desktop-fs'
import { isSamePath, isWindowsAbsolutePath } from '@/lib/path-compare'

import { withFileSaveLock } from './file-actions'
import { $gateway } from './gateway'
import { $previewTabs } from './preview'
import { $dirtyPreviewUrls } from './preview-edit'
import { currentSessionId } from './preview-ownership'
import { $activeSessionId, $selectedStoredSessionId } from './session'
import { ambientRequestFor } from './session-gone-latch'
import { assertSessionOwnerResolved } from './session-owner-resolution'
import { requestForSessionProfile, type SessionOwnerScope } from './session-request-router'
import { $sessionStates, $sessionTiles, knownOwnerForSession } from './session-states'
import { notifyWorkspaceChanged } from './workspace-events'

/**
 * VERSION HISTORY of one file: the checkpoints of the chat that changed it, read and restored on the
 * machine that chat runs on (`rollback.file_history` / `rollback.file_restore`, routed like `/rollback`).
 */

export interface FileVersion {
  hash: string
  reason: string
  /** Epoch seconds. */
  timestamp: number
}

export interface FileVersionPreview {
  /** Unified diff from the file on disk to this version. */
  diff?: string
  /** Raster `data:` URL. */
  image?: string
  text?: string
  unavailable?: string
}

export interface FileHistory {
  /** Digest of the file on disk. A restore sends it back, so a file changed since is refused. */
  current_hash: string
  enabled: boolean
  /** The version equal to the file on disk. */
  matches?: string
  preview?: FileVersionPreview
  versions: FileVersion[]
}

export type FileHistoryTarget = {
  name: string
  /** The chat's owner when the dialog opened: a later switch of agent or connection never moves the request. */
  owner: SessionOwnerScope
  path: string
  routeKey: string
} & (
  | {
      /** The chat on this machine that owns the file: its live id, looked up per request. */
      kind: 'live'
      runtimeId: null | string
      /** The chat as the Library stored it, which finds it when another chat is on screen. */
      storedId: null | string
    }
  | {
      /** A chat the Library names by its stored id. It need not be open: that id answers the request as it is. */
      kind: 'stored'
      storedId: string
    }
)

/** The chat is not open on its gateway, so nothing can say which checkpoints are its own. */
export class FileHistoryNoSessionError extends Error {
  constructor() {
    super('This file has no open chat')
    this.name = 'FileHistoryNoSessionError'
  }
}

export const $fileHistoryTarget = atom<FileHistoryTarget | null>(null)

/** Announces a restore, so an open preview of that file reads it again and keeps its editor draft. */
export const $restoredFile = atom<null | { path: string; routeKey: string }>(null)

const routeKeyFor = (sessionId: null | string, owner?: SessionOwnerScope) =>
  desktopFsRequestRouteKey({
    sessionScope: { owner: typeof owner === 'string' ? { profile: owner } : (owner ?? undefined), sessionId }
  })

/** A preview opened outside any chat belongs to the chat on screen only when both use the same machine and agent. */
function chatOnScreen(): null | string {
  const runtimeId = $activeSessionId.get()

  return runtimeId && routeKeyFor(runtimeId) === routeKeyFor(null) ? runtimeId : null
}

export function absoluteFilePath(path: string, cwd?: null | string): string {
  return !cwd || /^[/~]/.test(path) || isWindowsAbsolutePath(path) ? path : `${cwd.replace(/[\\/]+$/, '')}/${path}`
}

export function openFileHistory(file: {
  cwd?: null | string
  path: string
  runtimeId?: null | string
  storedId?: null | string
}): void {
  const storedId = currentSessionId(file.storedId)
  const runtimeId = file.runtimeId ?? (storedId ? null : chatOnScreen())
  const path = absoluteFilePath(file.path, file.cwd)

  $fileHistoryTarget.set({
    name: path.split(/[\\/]/).pop() || path,
    owner: knownOwnerForSession(storedId ?? runtimeId),
    path,
    routeKey: routeKeyFor(storedId ?? runtimeId),
    kind: 'live',
    runtimeId,
    storedId
  })
}

/** The history of a file listed outside its chat (the Library). The list names the chat's machine and agent, so
 *  neither the chat on screen nor one with the same id elsewhere can answer for it. The owner reads a stored
 *  chat's checkpoints by its stored id: the chat need not be open. */
export function openStoredFileHistory(file: { owner: SessionOwnerScope; path: string; storedId: string }): void {
  $fileHistoryTarget.set({
    name: file.path.split(/[\\/]/).pop() || file.path,
    owner: file.owner,
    path: file.path,
    routeKey: storedFileRouteKey(file.owner, file.storedId),
    kind: 'stored',
    storedId: file.storedId
  })
}

/** What `$restoredFile` carries for a file opened with `openStoredFileHistory`. */
export const storedFileRouteKey = (owner: SessionOwnerScope, storedId: string) => routeKeyFor(storedId, owner)

export function closeFileHistory(): void {
  $fileHistoryTarget.set(null)
}

/** The session a request names. A stored chat answers as it is; a live chat's id is looked up per request,
 *  since a reconnect gives the same chat a new one. */
function requestSessionId(target: FileHistoryTarget): null | string {
  if (target.kind === 'stored') {
    return target.storedId
  }

  const { runtimeId, storedId } = target

  if (!storedId) {
    return runtimeId
  }

  const id = currentSessionId(storedId)

  if (id === $selectedStoredSessionId.get() && $activeSessionId.get()) {
    return $activeSessionId.get()
  }

  return (
    $sessionTiles.get().find(tile => tile.storedSessionId === id)?.runtimeId ??
    Object.entries($sessionStates.get()).find(([, state]) => state.storedSessionId === id)?.[0] ??
    null
  )
}

async function request<T>(target: FileHistoryTarget, method: string, params: Record<string, unknown>): Promise<T> {
  const sessionId = requestSessionId(target)

  if (!sessionId) {
    throw new FileHistoryNoSessionError()
  }

  assertSessionOwnerResolved(target.owner, { method, sessionId })

  return requestForSessionProfile<T>(
    target.owner,
    async <R>(name: string, body?: Record<string, unknown>) => {
      const gateway = $gateway.get()

      if (!gateway) {
        throw new Error(translateNow('notifications.errors.gatewayNotConnected'))
      }

      return ambientRequestFor(gateway)<R>(name, body)
    },
    method,
    { path: target.path, session_id: sessionId, ...params }
  )
}

/** The file's versions, newest first; with `hash`, also that version's content. */
export async function fetchFileHistory(target: FileHistoryTarget, hash?: string): Promise<FileHistory> {
  const history = await request<FileHistory>(target, 'rollback.file_history', hash ? { hash } : {})

  return { ...history, versions: [...(history.versions ?? [])].sort((a, b) => b.timestamp - a.timestamp) }
}

/** Whether an open editor holds text for this file that a restore would strand. */
export function hasUnsavedEdits(
  path: string,
  dirty: Record<string, true> = $dirtyPreviewUrls.get(),
  tabs = $previewTabs.get()
): boolean {
  return tabs.some(({ id, target }) => dirty[id] && isSamePath(target.path || target.source, path))
}

export type RestoreOutcome = { kind: 'failed'; reason: string } | { kind: 'restored' } | { kind: 'unsaved' }

/** Put one file back. `currentHash` is the digest of the file the user compared against. */
export function restoreFileVersion(
  target: FileHistoryTarget,
  hash: string,
  currentHash: string
): Promise<RestoreOutcome> {
  // The same lock as the preview's Save: a save in flight lands first, and the digest then refuses.
  return withFileSaveLock(target.routeKey, target.path, async () => {
    if (hasUnsavedEdits(target.path)) {
      return { kind: 'unsaved' }
    }

    try {
      const result = await request<{ error?: string; ok: boolean }>(target, 'rollback.file_restore', {
        current_hash: currentHash,
        hash
      })

      return result.ok ? { kind: 'restored' } : { kind: 'failed', reason: result.error ?? '' }
    } catch (error) {
      return { kind: 'failed', reason: error instanceof Error ? error.message : String(error) }
    } finally {
      // Also after a failure: a lost reply says nothing about the disk.
      $restoredFile.set({ path: target.path, routeKey: target.routeKey })
      notifyWorkspaceChanged(target.path)
    }
  })
}
