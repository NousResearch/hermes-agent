import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { atom } from 'nanostores'

import { translateNow } from '@/i18n'
import {
  captureDesktopFsOperationScope,
  copyTextToClipboard,
  desktopFsCacheKey,
  type DesktopFsOperationScope,
  desktopFsRequestRouteKey,
  isDesktopFsRemoteMode,
  renameDesktopPath,
  revealDesktopPath,
  trashDesktopPath
} from '@/lib/desktop-fs'
import { hostHas } from '@/lib/host-capabilities'
import { prepareRemoteHtmlTarget } from '@/lib/local-preview'
import { downloadGatewayFileWithFeedback } from '@/lib/media'
import { isWindowsAbsolutePath } from '@/lib/path-compare'
import { notify, notifyError } from '@/store/notifications'
import {
  applyPreparedPreviewTarget,
  findPreviewTabTokensForRename,
  getPreviewScope,
  retargetPreviewTabsForRename
} from '@/store/preview'
import { normalizeProfileKey } from '@/store/profile'
import { $connection } from '@/store/session'
import { notifyWorkspaceChanged } from '@/store/workspace-events'

// Shared file-row actions for BOTH trees (the file browser + the review/git
// tree): reveal, copy path, download (remote), rename, delete. Rename/delete
// route through a single dialog set (driven by this atom, rendered once by
// `FileActionDialogs`) instead of one dialog per row. After a successful
// mutation we bump the workspace tick so every git-/fs-mirroring surface
// refreshes.

export interface FileActionTarget {
  isDirectory: boolean
  /** Display name (basename) shown in dialogs. */
  name: string
  /** Absolute path on disk. */
  path: string
}

// Delete routes through a single confirm dialog (rendered once). Rename is
// INLINE (VS Code style — an input in the row), driven by `$renamingPath`.
export type FileActionDialog = { kind: 'delete' } & FileActionTarget

export const $fileActionDialog = atom<FileActionDialog | null>(null)

export function requestFileDelete(target: FileActionTarget): void {
  $fileActionDialog.set({ kind: 'delete', ...target })
}

export function closeFileActionDialog(): void {
  $fileActionDialog.set(null)
}

// Absolute path of the row currently being renamed inline, or null. A row whose
// path matches renders an edit input in place of its label; F2 / Enter (on a
// focused row) and the context-menu "Rename" all set this.
export const $renamingPath = atom<null | string>(null)
export const $renamingScope = atom<DesktopFsOperationScope | null>(null)

export function beginInlineRename(path: string): void {
  $renamingScope.set(captureDesktopFsOperationScope())
  $renamingPath.set(path)
}

export function cancelInlineRename(): void {
  $renamingPath.set(null)
  $renamingScope.set(null)
}

// Switching connections or profiles invalidates any in-progress inline rename
// so an editor opened for gateway A can never submit a path against gateway B.
$connection.listen(() => {
  if ($renamingPath.get()) {
    cancelInlineRename()
  }
})

// ── Direct (no-dialog) actions ───────────────────────────────────────────────

export async function revealFile(path: string): Promise<void> {
  try {
    await revealDesktopPath(path)
  } catch (error) {
    notifyError(error, translateNow('errors.genericFailure'))
  }
}

export async function copyFilePath(path: string): Promise<void> {
  try {
    await copyTextToClipboard(path)
    notify({ durationMs: 1500, kind: 'info', message: translateNow('fileMenu.pathCopied') })
  } catch (error) {
    notifyError(error, translateNow('common.copyFailed'))
  }
}

/** Whether "Open containing folder" can work for a session's workspace: only
 *  when that session's backend is this computer. A row tagged with a Connections
 *  gateway other than `local` runs there; an untagged row runs on the window's
 *  primary, remote or not (the rule the sidebar menus already apply). In a
 *  Webapp tab `local` is the gateway serving the page, not this computer. */
export function shouldOfferLocalReveal(
  connectionId: null | string | undefined,
  primaryRemote = isDesktopFsRemoteMode()
): boolean {
  const tagged = String(connectionId || '').trim()

  return tagged ? tagged === LOCAL_CONNECTION_ID && hostHas('nativeHostFiles') : !primaryRemote
}

/** Remote Files panel can list gateway files; Reveal and Delete (OS Trash) are
 *  local-only, while Download saves a local copy and Rename uses `/api/fs/rename`
 *  when supported. Folders stay out — `/api/fs/download` streams a single file. */
export function shouldOfferRemoteFileDownload(isDirectory: boolean, remote = isDesktopFsRemoteMode()): boolean {
  return remote && !isDirectory
}

export function downloadRemoteFile(path: string): Promise<void> {
  return downloadGatewayFileWithFeedback(path)
}

/** Strip a `relativeTo` prefix to produce a repo/cwd-relative path. */
export function toRelativePath(path: string, relativeTo: string): string {
  const base = relativeTo.replace(/[\\/]+$/, '')

  if (path === base) {
    return path
  }

  return path.startsWith(`${base}/`) || path.startsWith(`${base}\\`) ? path.slice(base.length + 1) : path
}

// ── Save / rename path coordination ──────────────────────────────────────────

interface ActiveFileMutation {
  done: Promise<void>
  paths: string[]
  scopeKey: string
}

const activeFileMutations: ActiveFileMutation[] = []
const MAX_RECENT_FILE_RENAMES = 64
let fileRenameSeq = 0
const recentFileRenames: Array<{ oldPath: string; scopeKey: string; seq: number }> = []

function normalizeMutationPath(raw: string): string {
  const cleaned = raw.replace(/^file:\/\//i, '')

  if (isWindowsAbsolutePath(cleaned)) {
    const slashed = cleaned.replace(/\\/g, '/').toLowerCase()

    return slashed.length > 3 ? slashed.replace(/\/+$/, '') : slashed
  }

  return cleaned.length > 1 ? cleaned.replace(/\/+$/, '') : cleaned
}

function sameOrDescendantMutationPath(candidate: string, ancestor: string): boolean {
  if (!candidate || !ancestor) {
    return false
  }

  if (candidate === ancestor) {
    return true
  }

  const prefix = ancestor.endsWith('/') ? ancestor : `${ancestor}/`

  return candidate.startsWith(prefix)
}

function mutationPathsOverlap(a: readonly string[], b: readonly string[]): boolean {
  return a.some(left =>
    b.some(right => sameOrDescendantMutationPath(left, right) || sameOrDescendantMutationPath(right, left))
  )
}

function siblingRenameTarget(path: string, newName: string): string | null {
  const trimmed = newName.trim()

  if (!trimmed || trimmed.includes('/') || trimmed.includes('\\') || trimmed.includes('\0')) {
    return null
  }

  const normalized = normalizeMutationPath(path)
  const sepIndex = normalized.lastIndexOf('/')

  if (sepIndex < 0) {
    return null
  }

  const parent = sepIndex === 0 ? '/' : normalized.slice(0, sepIndex)

  return parent.endsWith('/') ? `${parent}${trimmed}` : `${parent}/${trimmed}`
}

function recordCommittedFileRename(scopeKey: string, oldPath: string): void {
  const normalized = normalizeMutationPath(oldPath)

  if (!normalized) {
    return
  }

  fileRenameSeq += 1
  recentFileRenames.push({ oldPath: normalized, scopeKey, seq: fileRenameSeq })

  if (recentFileRenames.length > MAX_RECENT_FILE_RENAMES) {
    recentFileRenames.shift()
  }
}

export function getFileRenameSeq(): number {
  return fileRenameSeq
}

export function wasFilePathRenamedSince(sinceSeq: number, scopeKey: string, filePath: string): boolean {
  if (fileRenameSeq === sinceSeq) {
    return false
  }

  const oldest = recentFileRenames[0]

  if (oldest && sinceSeq < oldest.seq - 1) {
    return true
  }

  const candidate = normalizeMutationPath(filePath)

  if (!candidate) {
    return false
  }

  return recentFileRenames.some(
    entry =>
      entry.seq > sinceSeq &&
      entry.scopeKey === scopeKey &&
      sameOrDescendantMutationPath(candidate, entry.oldPath)
  )
}

async function withFileMutationLock<T>(
  scopeKey: string,
  rawPaths: readonly string[],
  fn: () => Promise<T>
): Promise<T> {
  const paths = [...new Set(rawPaths.map(normalizeMutationPath).filter(Boolean))]

  if (paths.length === 0) {
    return fn()
  }

  while (true) {
    const blockers = activeFileMutations.filter(
      entry => entry.scopeKey === scopeKey && mutationPathsOverlap(entry.paths, paths)
    )

    if (blockers.length === 0) {
      break
    }

    await Promise.allSettled(blockers.map(entry => entry.done))
  }

  let release!: () => void
  const done = new Promise<void>(resolve => {
    release = resolve
  })
  const handle: ActiveFileMutation = { done, paths, scopeKey }
  activeFileMutations.push(handle)

  try {
    return await fn()
  } finally {
    const idx = activeFileMutations.indexOf(handle)

    if (idx >= 0) {
      activeFileMutations.splice(idx, 1)
    }

    release()
  }
}

/** Serialize spot-editor saves with in-flight file/folder renames for the same
 *  filesystem request route so a pending save cannot write to a renamed-away
 *  path and recreate the old file. */
export function withFileSaveLock<T>(routeKey: string, filePath: string, fn: () => Promise<T>): Promise<T> {
  return withFileMutationLock(routeKey, [filePath], fn)
}

// ── Dialog-confirmed mutations (called by FileActionDialogs) ──────────────────

export async function executeFileRename(
  path: string,
  newName: string,
  scope?: DesktopFsOperationScope
): Promise<string> {
  const resolvedScope = scope ?? captureDesktopFsOperationScope()
  // Capture the preview profile bucket before queuing so a primary connection
  // without an explicit `profile` still retargets its original bucket if the
  // user switches preview profiles mid-flight, while locking on the actual
  // filesystem request route used by `renameDesktopPath`.
  const originProfileKey = resolvedScope.profile
    ? normalizeProfileKey(resolvedScope.profile) || 'default'
    : getPreviewScope()
  const requestRouteKey = desktopFsRequestRouteKey({ operationScope: resolvedScope })
  const targetHint = siblingRenameTarget(path, newName)
  const lockPaths = targetHint ? [path, targetHint] : [path]

  const { activeKey, isActiveScope, pendingHtmlTabs, remote, renamedPath } = await withFileMutationLock(
    requestRouteKey,
    lockPaths,
    async () => {
      // Snapshot non-reusable open-tab tokens for ambiguous legacy connections
      // (no connectionId) right before issuing the request, and pass
      // `resolvedScope` so a queued rename rejects cleanly if the connection
      // switched while waiting behind a save.
      const originTabTokens = resolvedScope.connectionId
        ? undefined
        : findPreviewTabTokensForRename(path, {
            connectionId: resolvedScope.connectionId,
            profile: originProfileKey
          })
      const nextPath = await renameDesktopPath(path, newName, resolvedScope)
      recordCommittedFileRename(requestRouteKey, path)

      const activeConnection = $connection.get()
      const currentActiveKey = desktopFsCacheKey(activeConnection)
      const activeScope = resolvedScope.cacheKey === currentActiveKey && getPreviewScope() === originProfileKey
      const isRemote = resolvedScope.mode === 'remote'

      // Always retarget the original owner's stored preview tabs after the server
      // rename succeeds — even if the user switched connections/profiles while the
      // request was in flight — so returning to that profile never restores stale
      // pre-rename paths. Only foreground refresh and HTML preparation depend on
      // the currently active connection/profile.
      const pending = retargetPreviewTabsForRename(path, nextPath, {
        allowedTabTokens: originTabTokens,
        connectionId: resolvedScope.connectionId,
        isActiveScope: activeScope,
        profile: originProfileKey,
        remote: isRemote
      })

      return {
        activeKey: currentActiveKey,
        isActiveScope: activeScope,
        pendingHtmlTabs: pending,
        remote: isRemote,
        renamedPath: nextPath
      }
    }
  )

  if (isActiveScope) {
    notifyWorkspaceChanged()

    if (remote && pendingHtmlTabs.length > 0) {
      await Promise.allSettled(
        pendingHtmlTabs.map(async entry => {
          const prepared = await prepareRemoteHtmlTarget(entry.target, { sessionId: entry.sessionId })

          if (desktopFsCacheKey() === activeKey) {
            applyPreparedPreviewTarget(entry.id, entry.target.url, prepared)
          }
        })
      )
    }
  }

  return renamedPath
}

export async function executeFileDelete(path: string): Promise<void> {
  await trashDesktopPath(path)
  notifyWorkspaceChanged()
}
