import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { atom } from 'nanostores'

import { translateNow } from '@/i18n'
import {
  captureDesktopFsOperationScope,
  copyTextToClipboard,
  desktopFsCacheKey,
  type DesktopFsOperationScope,
  isDesktopFsRemoteMode,
  renameDesktopPath,
  revealDesktopPath,
  trashDesktopPath
} from '@/lib/desktop-fs'
import { prepareRemoteHtmlTarget } from '@/lib/local-preview'
import { downloadGatewayFileWithFeedback } from '@/lib/media'
import { notify, notifyError } from '@/store/notifications'
import { applyPreparedPreviewTarget, retargetPreviewTabsForRename } from '@/store/preview'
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
 *  primary, remote or not (the rule the sidebar menus already apply). */
export function shouldOfferLocalReveal(
  connectionId: null | string | undefined,
  primaryRemote = isDesktopFsRemoteMode()
): boolean {
  const tagged = String(connectionId || '').trim()

  return tagged ? tagged === LOCAL_CONNECTION_ID : !primaryRemote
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

// ── Dialog-confirmed mutations (called by FileActionDialogs) ──────────────────

export async function executeFileRename(
  path: string,
  newName: string,
  scope?: DesktopFsOperationScope
): Promise<string> {
  const resolvedScope = scope ?? captureDesktopFsOperationScope()
  const renamedPath = await renameDesktopPath(path, newName, scope)
  const activeConnection = $connection.get()
  const activeKey = desktopFsCacheKey(activeConnection)
  const isActiveScope = resolvedScope.cacheKey === activeKey
  const remote = resolvedScope.mode === 'remote'

  // Always retarget the original owner's stored preview tabs after the server
  // rename succeeds — even if the user switched connections/profiles while the
  // request was in flight — so returning to that profile never restores stale
  // pre-rename paths. Only foreground refresh and HTML preparation depend on
  // the currently active connection/profile.
  const pendingHtmlTabs = retargetPreviewTabsForRename(path, renamedPath, {
    connectionId: resolvedScope.connectionId ?? (isActiveScope ? activeConnection?.connectionId : undefined),
    isActiveScope,
    profile: resolvedScope.profile ?? (isActiveScope ? activeConnection?.profile : undefined),
    remote
  })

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
