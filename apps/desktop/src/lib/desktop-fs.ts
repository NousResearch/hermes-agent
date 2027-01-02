import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { getApiRequestConnection, hermesApi, sessionFileOwnerScope } from '@/api/client'
import type {
  HermesConnection,
  HermesReadDirResult,
  HermesReadFileErrorResult,
  HermesReadFileTextResult,
  HermesSelectPathsOptions
} from '@/global'
import { translateNow } from '@/i18n'
import { hostHas } from '@/lib/host-capabilities'
import { isWindowsAbsolutePath } from '@/lib/path-compare'
import { chatRunsElsewhere } from '@/lib/profile-override'
import {
  $remoteFsRenameByKey,
  isRemoteFsRenameSupported,
  isUnsupportedRenameRouteError,
  markRemoteFsRenameSupport,
  type RemoteFsRenameTarget,
  watchRemoteFsRenameSupport
} from '@/lib/remote-fs-rename'
import { $connection } from '@/store/session'
import { $workspaceChangeTick } from '@/store/workspace-events'

export interface DesktopFsRemotePicker {
  /** `scope` names whose filesystem to browse (listing and New folder); absent = the window's. */
  selectPaths: (options?: HermesSelectPathsOptions, scope?: DesktopFsSessionScope) => Promise<string[]>
}

let remotePicker: DesktopFsRemotePicker | null = null

export function setDesktopFsRemotePicker(next: DesktopFsRemotePicker | null) {
  remotePicker = next
}

function connectionCacheKey(connection: HermesConnection | null) {
  if (!connection) {
    return 'local:'
  }

  // A profile belongs to a registry connection, not the whole Desktop. The
  // registry id is the isolation boundary, including for SSH connections; the
  // stable host identity below is only the fallback for legacy connections.
  if (connection.connectionId) {
    return `connection:${connection.connectionId}:${connection.profile || ''}`
  }

  const target =
    connection.remoteKind === 'ssh'
      ? connection.remoteIdentity || connection.remoteHost || ''
      : connection.baseUrl || ''

  return `${connection.mode || 'local'}:${connection.remoteKind || ''}:${connection.profile || ''}:${target}`
}

export function desktopFsCacheKey(connection: HermesConnection | null = $connection.get()) {
  return connectionCacheKey(connection)
}

export function isDesktopFsRemoteMode(scope?: DesktopFsSessionScope) {
  const connectionId = scope && fsRoute(scope).owner.connectionId

  return (
    $connection.get()?.mode === 'remote' ||
    !hostHas('nativeHostFiles') ||
    Boolean(connectionId && connectionId !== LOCAL_CONNECTION_ID)
  )
}

/** Whether a request for `scope` goes to a gateway rather than this computer's disk: the window
 *  is remote, or the scope's owner (named, else its session's) is another machine (a local
 *  window's remote agent, HADESK-814). */
function routesToGateway(scope?: DesktopFsSessionScope): boolean {
  return isDesktopFsRemoteMode(scope)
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

// Active profile for FS/git REST calls. Without it the Electron api bridge
// hits the primary (local) backend even when the user switched to a remote profile.
export function desktopFsProfile(): string | undefined {
  return $connection.get()?.profile || undefined
}

/** The chat a gateway file belongs to. A Docker agent's `/workspace` is that session's own
 *  sandbox, so a gateway read names it; a local (native) read has no use for it. */
export interface DesktopFsSessionScope {
  owner?: { connectionId?: string; profile?: string }
  sessionId?: null | string
}

/** A Docker chat's file as the chat names it. The preview reads it on this disk, where another sandbox's copy
 *  can stand in for a lost one, so an edit goes to the chat's gateway: it refuses to change that copy. */
export interface AgentFile extends DesktopFsSessionScope {
  path: string
}

interface FsRoute {
  owner: { connectionId?: string; profile?: string }
  sessionId?: string
}

/** Where a gateway file request goes. A session id travels only with the profile (and
 *  connection) that owns it: a Bot or pooled chat's owner can differ from the window's. With
 *  no known owner the request names no session and goes to the window's profile. */
export function fsRoute(scope?: DesktopFsSessionScope): FsRoute {
  const sessionId = scope?.sessionId || undefined
  const explicitOwner = scope?.owner?.connectionId || scope?.owner?.profile ? scope.owner : null
  const owner = explicitOwner ?? (sessionId ? sessionFileOwnerScope(sessionId) : null)

  return owner ? { owner, sessionId } : { owner: { profile: desktopFsProfile() } }
}

/** The connection/profile a session's file requests go to right now. Capture it when work starts so a
 *  later action on that work (open the export, show it in a folder) stays on the same host after the
 *  user switches gateway or profile. */
export function desktopFsSessionOwner(scope?: DesktopFsSessionScope): { connectionId?: string; profile?: string } {
  return { ...fsRoute(scope).owner }
}

/** Whether a file request (read or write) uses this machine's disk: only when the window's primary is
 *  local AND the owner route is too. A session owned by another registry connection keeps its files
 *  there, so its requests go through that connection even from a local-primary window. */
function readsThisMachine(route: FsRoute): boolean {
  return !isDesktopFsRemoteMode({ owner: route.owner })
}

/** `readsThisMachine`, plus the chat whose profile's own saved override sends it to another gateway. */
async function usesThisDisk(route: FsRoute, scope?: DesktopFsSessionScope): Promise<boolean> {
  return readsThisMachine(route) && !(await chatRunsElsewhere(scope))
}

/** Canonical key for the exact filesystem backend + profile that a read, write,
 *  or rename request actually targets. Used to coordinate concurrent spot-editor
 *  saves and renames on the same host/profile while keeping genuinely distinct
 *  request routes independent. */
export function desktopFsRequestRouteKey(options?: {
  operationScope?: DesktopFsOperationScope
  sessionScope?: DesktopFsSessionScope
}): string {
  const connection = $connection.get()
  const sessionRoute = fsRoute(options?.sessionScope)
  const mode = options?.operationScope?.mode ?? (readsThisMachine(sessionRoute) ? 'local' : 'remote')

  if (mode === 'local') {
    return 'local'
  }

  const routeOwner = options?.operationScope
    ? { connectionId: options.operationScope.connectionId, profile: options.operationScope.profile }
    : sessionRoute.owner
  const effectiveProfile = (routeOwner.profile ?? '').trim() || 'default'
  const effectiveConnectionId =
    routeOwner.connectionId?.trim() || getApiRequestConnection()?.trim() || connection?.connectionId?.trim() || ''

  if (effectiveConnectionId) {
    return `connection:${effectiveConnectionId}:${effectiveProfile}`
  }

  const target =
    connection?.remoteKind === 'ssh'
      ? connection.remoteIdentity || connection.remoteHost || ''
      : connection?.baseUrl || ''

  return `remote:${connection?.remoteKind || ''}:${effectiveProfile}:${target}`
}

function fsPath(endpoint: string, filePath: string, sessionId?: string) {
  const session = sessionId ? `&session_id=${encodeURIComponent(sessionId)}` : ''

  return `/api/fs/${endpoint}?path=${encodeURIComponent(filePath)}${session}`
}

function bridge() {
  const desktop = window.hermesDesktop

  if (!desktop) {
    throw new Error('Hermes Desktop bridge is unavailable')
  }

  return desktop
}

function remoteFsApi<T>(
  path: string,
  body?: Record<string, unknown>,
  owner = fsRoute().owner,
  options?: { timeoutMs: number }
): Promise<T> {
  return hermesApi<T>(body ? { ...owner, ...options, body, method: 'POST', path } : { ...owner, ...options, path })
}

/** A file route that only the gateway serves (no Electron twin), sent to the gateway owning the
 *  file's session: the local gateway for a local window. GET carries `path` and `session_id` as
 *  query params; POST adds `session_id` to the body. */
export function desktopFsGatewayApi<T>(
  endpoint: string,
  filePath: string,
  scope?: DesktopFsSessionScope,
  body?: Record<string, unknown>,
  options?: { timeoutMs: number }
): Promise<T> {
  const route = fsRoute(scope)

  if (body) {
    const session = route.sessionId ? { session_id: route.sessionId } : {}

    return remoteFsApi<T>(`/api/fs/${endpoint}`, { ...body, path: filePath, ...session }, route.owner, options)
  }

  return remoteFsApi<T>(fsPath(endpoint, filePath, route.sessionId), undefined, route.owner, options)
}

/** True when a bridge read returned the main process's structured "file is not
 *  on disk" answer (the main process returns this instead of rejecting, so a
 *  restored preview tab or transcript reference to a deleted/moved file does
 *  not spam Electron's console with a stack trace per probe). Callers that
 *  already try/catch their read get the same behavior as a rejection: throw
 *  with the original message. */
export function isReadFileErrorResult(value: unknown): value is HermesReadFileErrorResult {
  return !!value && typeof value === 'object' && (value as { ok?: unknown }).ok === false
}

function throwForReadErrorResult(result: HermesReadFileErrorResult): never {
  throw new DesktopFileMissingError(result)
}

/** Thrown by the facade when the main process answered that the file is simply
 *  not on disk (the structured `{ ok:false }` result). Callers that need to
 *  tell expected absence apart from real failures check `instanceof`; everyone
 *  else sees an ordinary error whose message matches the old rejection. */
export class DesktopFileMissingError extends Error {
  readonly code: string

  constructor(result: HermesReadFileErrorResult) {
    super(result.message || `File read failed: ${result.error}`)
    this.name = 'DesktopFileMissingError'
    this.code = result.error
  }
}

export async function readDesktopDir(path: string, scope?: DesktopFsSessionScope): Promise<HermesReadDirResult> {
  if (!routesToGateway(scope)) {
    return bridge().readDir(path)
  }

  return remoteFsApi<HermesReadDirResult>(fsPath('list', path), undefined, fsRoute(scope).owner)
}

export async function readDesktopFileText(
  path: string,
  scope?: DesktopFsSessionScope,
  options?: boolean | { automatic?: boolean; full?: boolean; workspaceRoot?: string }
): Promise<HermesReadFileTextResult> {
  const route = fsRoute(scope)
  const fullHtml = options === true
  const full = fullHtml || Boolean(typeof options === 'object' && options?.full)

  if (await usesThisDisk(route, scope)) {
    const flags = typeof options === 'object' ? options : full ? { full: true } : undefined
    const result = flags ? await bridge().readFileText(path, flags) : await bridge().readFileText(path)

    if (isReadFileErrorResult(result)) {
      throwForReadErrorResult(result)
    }

    return result
  }

  const baseUrl = fsPath('read-text', path, route.sessionId)
  const url = fullHtml ? `${baseUrl}&full_html=true` : full ? `${baseUrl}&full=1` : baseUrl

  return remoteFsApi<HermesReadFileTextResult>(url, undefined, route.owner)
}

export type TextFileSource = Pick<HermesReadFileTextResult, 'exactWrites' | 'path'>

// Desktop and gateway update separately. A Windows gateway without `exactWrites` saves in text mode, which
// adds a CR before every LF, so CRLF text goes to it as LF.
function textWriteFields(content: string, source?: TextFileSource) {
  if (source?.exactWrites) {
    return { content, exact: true }
  }

  return { content: isWindowsAbsolutePath(source?.path ?? '') ? content.replace(/\r\n/g, '\n') : content }
}

// Save UTF-8 text back to a file. Local writes go through the hardened Electron
// IPC; remote writes hit the dashboard's POST /api/fs/write-text (same path
// hardening, parent-must-exist, size cap) so the editor behaves identically in
// both modes. Stale-on-disk detection is the caller's job (re-read before save).
// A gateway save names the session the file was read for, so it lands where that read did.
// `source` is the read the text came from: with it, the file's own line endings are kept.
// `agentFile` is the file's name and chat when `path` is only where this disk reads it.
export async function writeDesktopFileText(
  path: string,
  content: string,
  scope?: DesktopFsSessionScope,
  source?: TextFileSource,
  agentFile?: AgentFile
): Promise<{ path: string }> {
  const desktop = bridge()
  const route = fsRoute(agentFile ?? scope)

  if (!agentFile && (await usesThisDisk(route, scope))) {
    if (!desktop.writeTextFile) {
      throw new Error('Saving is not available')
    }

    return desktop.writeTextFile(path, content)
  }

  const result = await remoteFsApi<{ ok?: boolean; path?: string }>(
    '/api/fs/write-text',
    {
      ...textWriteFields(content, source),
      path: agentFile?.path ?? path,
      ...(route.sessionId ? { session_id: route.sessionId } : {})
    },
    route.owner
  )

  return { path: result.path || path }
}

// Create a folder on the connected backend (POST /api/files/mkdir). Remote-only:
// in local mode the picker is the native dialog, which creates folders itself.
export async function createRemoteDir(path: string, scope?: DesktopFsSessionScope): Promise<string> {
  const result = await remoteFsApi<{ path?: string }>('/api/files/mkdir', { path }, fsRoute(scope).owner)

  return result.path || path
}

export async function readDesktopFileDataUrl(path: string, scope?: DesktopFsSessionScope): Promise<string> {
  const route = fsRoute(scope)

  if (await usesThisDisk(route, scope)) {
    const result = await bridge().readFileDataUrl(path)

    if (isReadFileErrorResult(result)) {
      throwForReadErrorResult(result)
    }

    return result
  }

  const result = await remoteFsApi<string | { dataUrl?: string }>(
    fsPath('read-data-url', path, route.sessionId),
    undefined,
    route.owner
  )

  return typeof result === 'string' ? result : result.dataUrl || ''
}

/**
 * Read a composer image local-shell first, even when the active agent is
 * remote. Picker, clipboard, and OS-drop paths belong to this machine; in-app
 * project-tree paths may belong only to the gateway and fall back there.
 */
export async function readDesktopFileDataUrlLocalFirst(path: string): Promise<string> {
  try {
    const local = await window.hermesDesktop?.readFileDataUrl?.(path)

    if (local && !isReadFileErrorResult(local)) {
      return local
    }

    // A structured missing-file result from local is the same outcome as a
    // rejection: fall through to the remote fallback below (or throw in local
    // mode via readDesktopFileDataUrl's own guard).
  } catch (error) {
    if (!isDesktopFsRemoteMode()) {
      throw error
    }

    // Not on this machine (or unreadable locally) — try the active gateway.
  }

  return readDesktopFileDataUrl(path)
}

/** Whether git for `scope` runs on this computer rather than through the gateway that owns it. */
function gitRunsHere(scope?: DesktopFsSessionScope): boolean {
  // A session tagged `local` is on this computer even when the window's primary is remote.
  const taggedLocal = scope?.owner?.connectionId?.trim() === LOCAL_CONNECTION_ID && hostHas('nativeHostFiles')

  return taggedLocal || !isDesktopFsRemoteMode(scope)
}

export async function desktopGitRoot(path: string, scope?: DesktopFsSessionScope): Promise<string | null> {
  if (gitRunsHere(scope)) {
    const desktop = typeof window === 'undefined' ? undefined : window.hermesDesktop

    return desktop?.gitRoot ? desktop.gitRoot(path) : null
  }

  return (await remoteFsApi<{ root: string | null }>(fsPath('git-root', path), undefined, fsRoute(scope).owner)).root
}

export async function desktopDefaultCwd(scope?: DesktopFsSessionScope): Promise<{ branch: string; cwd: string } | null> {
  if (!routesToGateway(scope)) {
    return null
  }

  return remoteFsApi<{ branch: string; cwd: string }>('/api/fs/default-cwd', undefined, fsRoute(scope).owner)
}

// Reveal a path in the OS file manager (Finder / Explorer / Files). Local only.
// The bridge answers `false` when the path is not on this computer (a remote
// backend's workspace) — surface it instead of a silent no-op.
export async function revealDesktopPath(path: string): Promise<void> {
  const revealed = await bridge().revealPath?.(path)

  if (revealed === false) {
    throw new Error(translateNow('fileMenu.revealMissing'))
  }
}

export interface DesktopFsOperationScope {
  cacheKey: string
  connectionId?: string
  mode: 'local' | 'remote'
  profile?: string
}

export function assertSafeEntryName(rawName: string): string {
  if (rawName.includes('\0')) {
    throw new Error('Invalid name')
  }

  const name = rawName.trim()

  if (!name || name === '.' || name === '..' || name.includes('/') || name.includes('\\')) {
    throw new Error('Invalid name')
  }

  return name
}

/** `scope` names whose files the operation acts on (absent = the window's), so a row listed from
 *  another machine is renamed on that machine. `cacheKey` stays the window's: it is what the
 *  stale-window check and the foreground refresh after a rename compare against. */
export function captureDesktopFsOperationScope(scope?: DesktopFsSessionScope): DesktopFsOperationScope {
  const connection = $connection.get()
  const owner = scope ? fsRoute(scope).owner : { connectionId: connection?.connectionId, profile: connection?.profile }

  return {
    cacheKey: desktopFsCacheKey(connection),
    connectionId: owner.connectionId || undefined,
    mode: isDesktopFsRemoteMode(scope) ? 'remote' : 'local',
    profile: owner.profile || undefined
  }
}

/** The gateway whose `fs_rename` support gates Rename for `scope`'s files. A window-wide answer is
 *  keyed by the window's connection; an owner's by its request route. */
function renameSupportTarget(scope?: DesktopFsSessionScope): RemoteFsRenameTarget {
  const operation = captureDesktopFsOperationScope(scope)

  return {
    cacheKey: scope ? desktopFsRequestRouteKey({ operationScope: operation }) : operation.cacheKey,
    connectionId: operation.connectionId,
    profile: operation.profile
  }
}

export function canRenameDesktopFiles(remoteMap = $remoteFsRenameByKey.get(), scope?: DesktopFsSessionScope): boolean {
  if (!isDesktopFsRemoteMode(scope)) {
    return true
  }

  return isRemoteFsRenameSupported(renameSupportTarget(scope).cacheKey, remoteMap)
}

export function watchCurrentRemoteFsRenameSupport(scope?: DesktopFsSessionScope): () => void {
  if (!isDesktopFsRemoteMode(scope)) {
    return () => undefined
  }

  return watchRemoteFsRenameSupport(renameSupportTarget(scope), onRefresh => $workspaceChangeTick.listen(onRefresh))
}

// Rename a file/folder in place; returns the new absolute path.
export async function renameDesktopPath(
  path: string,
  newName: string,
  scope?: DesktopFsOperationScope
): Promise<string> {
  const name = assertSafeEntryName(newName)
  const operation = scope ?? captureDesktopFsOperationScope()

  if (scope && scope.cacheKey !== desktopFsCacheKey()) {
    throw new Error('Workspace connection changed while renaming')
  }

  if (operation.mode === 'remote') {
    try {
      const result = await hermesApi<{ ok?: boolean; path?: string }>({
        body: { name, path },
        connectionId: operation.connectionId,
        method: 'POST',
        path: '/api/fs/rename',
        profile: operation.profile
      })

      return result?.path || path
    } catch (error) {
      if (isUnsupportedRenameRouteError(error)) {
        // Both keys renameSupportTarget can gate on: the window's, and the owner route's.
        markRemoteFsRenameSupport(operation.cacheKey, false)
        markRemoteFsRenameSupport(desktopFsRequestRouteKey({ operationScope: operation }), false)
        throw new Error('Rename is not supported by this gateway')
      }

      throw error
    }
  }

  const desktop = bridge()

  if (!desktop.renamePath) {
    throw new Error('Rename is not available')
  }

  const result = await desktop.renamePath(path, name)

  return result.path
}

// Move a file/folder to the OS trash (recoverable). Local only.
export async function trashDesktopPath(path: string): Promise<void> {
  const desktop = bridge()

  if (!desktop.trashPath) {
    throw new Error('Delete is not available')
  }

  await desktop.trashPath(path)
}

export async function copyTextToClipboard(text: string): Promise<void> {
  await bridge().writeClipboard(text)
}

// Working-tree-vs-HEAD diff for one file. Empty when unchanged / not a repo.
// Remote gateway → backend git (/api/git/file-diff); local → Electron git.
// `scope.owner` names the machine, as in `desktopGitRoot`.
export async function desktopFileDiff(
  repoRoot: string,
  filePath: string,
  scope?: DesktopFsSessionScope
): Promise<string> {
  if (!gitRunsHere(scope)) {
    const result = await remoteFsApi<{ diff: string }>(
      `/api/git/file-diff?path=${encodeURIComponent(repoRoot)}&file=${encodeURIComponent(filePath)}`,
      undefined,
      fsRoute(scope).owner
    )

    return result.diff || ''
  }

  const git = bridge().git

  return git?.fileDiff ? git.fileDiff(repoRoot, filePath) : ''
}

/** `scope` names whose folders a directory pick browses; another machine's owner gets the
 *  in-app picker over that machine's gateway even in a local window (HADESK-814). */
export async function selectDesktopPaths(
  options?: HermesSelectPathsOptions,
  scope?: DesktopFsSessionScope
): Promise<string[]> {
  const desktop = bridge()
  const profile = desktopFsProfile()
  const localOptions = profile ? { ...options, profile } : options

  if (!routesToGateway(scope)) {
    return desktop.selectPaths(localOptions)
  }

  if (!options?.directories) {
    return desktop.selectPaths(localOptions)
  }

  if (!remotePicker) {
    return []
  }

  const remoteOptions = { ...options, multiple: false }

  return scope ? remotePicker.selectPaths(remoteOptions, scope) : remotePicker.selectPaths(remoteOptions)
}
