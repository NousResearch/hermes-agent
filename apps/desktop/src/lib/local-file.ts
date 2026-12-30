/**
 * Is a file the agent shows on THIS computer? One rule for every "Show in Explorer" button.
 *
 * - The Webapp never knows: its page runs in a browser, beside the gateway's files, not the user's.
 * - An agent on this computer: its files are here, so existing on this disk is enough.
 * - An agent on another machine: the same path can name a different file on each machine, so
 *   existing here proves nothing by itself. The chat's own tool calls decide: the latest one that
 *   names the file must have run on this computer (`device: "user"`), and the file must be here.
 */

import { LOCAL_CONNECTION_ID, withoutLineReference } from '@hermes/shared'

import { sessionFileOwnerScope } from '@/api/client'
import { ranOnUserDevice } from '@/components/assistant-ui/tool/user-device-badge'
import { isDesktopFsRemoteMode } from '@/lib/desktop-fs'
import { hostHas } from '@/lib/host-capabilities'
import { deferNetworkPreview, filePathFromMediaPath, isInlineMediaSrc } from '@/lib/media'
import { chatRunsElsewhere } from '@/lib/profile-override'
import {
  callFailed,
  callNamesPath,
  effectiveToolCall,
  pathNeedle,
  type PathNeedle,
  type ToolCallLike
} from '@/lib/tool-media-renderers'
import { toolResultRecord } from '@/lib/tool-result-metadata'
import { $connection } from '@/store/session'
import { $userDevice } from '@/store/user-device'

/** A chat's messages, as the transcript store (`parts`) holds them. */
export interface ToolCallHolder {
  parts?: readonly unknown[]
}

export interface FileOrigin {
  /** Connection of the agent that showed the file; absent = resolved from the session, else the window's. */
  connectionId?: null | string
  cwd?: null | string
  /** The chat's messages, read when the file is looked up. */
  messages?: () => readonly ToolCallHolder[]
  /** Known to run on another gateway through its profile's own override (`settledOrigin`). */
  elsewhere?: boolean
  /** Already known to be on this computer (the Library's index read the tool calls). */
  onUserDevice?: boolean
  sessionId?: null | string
}

export interface LocalFile {
  directory: boolean
  path: string
}

/** Tools whose calls say which machine a path is on; any other tool only mentions it. */
const PATH_TOOLS = new Set(['patch', 'read_file', 'search_files', 'write_file'])
const FILE_TOOLS = new Set([...PATH_TOOLS, 'execute_code', 'terminal'])

/** Whether the chat's agent runs on this computer. False in a browser tab, where `local` is the gateway. */
export function agentIsHere({
  connectionId,
  elsewhere,
  sessionId
}: Pick<FileOrigin, 'connectionId' | 'elsewhere' | 'sessionId'>): boolean {
  if (elsewhere || !hostHas('nativeHostFiles')) {
    return false
  }

  const chat = sessionId ? sessionFileOwnerScope(sessionId) : null
  const owner = connectionId?.trim() || chat?.connectionId || ''
  const shown = $connection.get()

  // The window's own connection answers with its live mode: a `local` profile can be routed to SSH,
  // or by its own saved override to another gateway, whose connection is not the `local` one (#174620).
  const overridden = shown?.source === 'profile' && (!chat || chat.profile === shown.profile)
  const windowOwns = !owner || owner === shown?.connectionId || (owner === LOCAL_CONNECTION_ID && overridden)

  return windowOwns ? !isDesktopFsRemoteMode() : owner === LOCAL_CONNECTION_ID
}

/** `origin` with its profile's own saved override looked up: only the saved setting tells such a chat
 *  from one that runs here when the window is on this computer. */
export async function settledOrigin(origin: FileOrigin): Promise<FileOrigin> {
  const { connectionId, sessionId } = origin

  return agentIsHere(origin) &&
    (!connectionId || connectionId === LOCAL_CONNECTION_ID) &&
    (await chatRunsElsewhere({ sessionId }))
    ? { ...origin, elsewhere: true }
    : origin
}

/** `path` as this computer opens it: a Windows shell writes `/c/Users/a` for `C:/Users/a`. */
function nativePath(path: string): string {
  const drive = $userDevice.get()?.descriptor.os === 'windows' ? /^\/([a-z])(?=\/)/i.exec(path) : null

  return drive ? `${drive[1]!.toUpperCase()}:${path.slice(2)}` : path
}

/** Every spelling the user's machine gives the file: `C:\…`, `/c/…`, and `~/…` under their home. */
function spellings(path: string): PathNeedle {
  const home = $userDevice.get()?.descriptor.home
  const full = home && /^~[\\/]/.test(path) ? home + path.slice(1) : path
  const { needles, windows } = pathNeedle(full)
  const root = home ? pathNeedle(home).needles[0]!.replace(/\/$/, '') : ''
  const all = new Set(needles)

  for (const needle of needles) {
    if (root && needle.startsWith(`${root}/`)) {
      all.add(`~${needle.slice(root.length)}`)
    }

    if (windows) {
      all.add(needle.replace(/^([a-z]):/, '/$1'))
    }
  }

  return { needles: [...all], windows }
}

/** What a call says about where files are. A file tool acts on its path; the text it reads, writes or
 *  finds may name any file, on any machine. A command's own text and output are all there is. */
function pathEvidence(call: ToolCallLike): ToolCallLike {
  if (!PATH_TOOLS.has(call.toolName ?? '')) {
    return call
  }

  const { patch, path } = (call.args ?? {}) as { patch?: unknown; path?: unknown }
  const { files_created, files_modified, resolved_path } = toolResultRecord(call)

  const headers =
    typeof patch === 'string' ? [...patch.matchAll(/^\*\*\* (?:Add|Update) File: (.+)$/gm)].map(match => match[1]!) : []

  return { args: { headers, path }, result: { files_created, files_modified, resolved_path } }
}

function commandFailed(call: ToolCallLike): boolean {
  if (callFailed(call)) {
    return true
  }

  let payload = call.result

  if (typeof payload === 'string') {
    try {
      payload = JSON.parse(payload)
    } catch {
      return false
    }
  }

  const code = payload && typeof payload === 'object' ? (payload as { exit_code?: unknown }).exit_code : 0

  return typeof code === 'number' && code !== 0
}

/**
 * Whether the calls put `path` on this computer: the latest successful file or terminal call that
 * names it decides, by where it ran. A command run here may name the file only by its last part
 * (`cd ~/Desktop && make report.pdf`); that counts when no call names the whole path.
 */
export function calledOnUserDevice(calls: readonly ToolCallLike[], path: string): boolean {
  if (!calls.some(call => ranOnUserDevice(effectiveToolCall(call)))) {
    return false
  }

  // The agent links `main.py:42`; its calls name `main.py`.
  const target = spellings(nativePath(withoutLineReference(path) ?? path))
  const name = target.needles[0]?.split('/').pop() ?? ''
  let namedHere = false

  for (let at = calls.length - 1; at >= 0; at -= 1) {
    const call = effectiveToolCall(calls[at]!)
    const here = ranOnUserDevice(call)

    if ((!here && !FILE_TOOLS.has(call.toolName ?? '')) || call.result === undefined || commandFailed(call)) {
      continue
    }

    const evidence = pathEvidence(call)

    if (callNamesPath(evidence, target)) {
      return here
    }

    namedHere ||= here && Boolean(name) && callNamesPath(evidence, { needles: [name], windows: target.windows }, true)
  }

  return namedHere
}

function toolCalls(messages: readonly ToolCallHolder[]): ToolCallLike[] {
  return messages.flatMap(message =>
    ((message.parts ?? []) as ToolCallLike[]).filter(
      part => part?.type === 'tool-call' && typeof part.toolName === 'string'
    )
  )
}

/** Whether an agent on another machine put this file on the user's computer. */
export function isUserDeviceFile(path: string, origin: FileOrigin): boolean {
  if (!hostHas('nativeHostFiles') || !path || isInlineMediaSrc(path) || agentIsHere(origin)) {
    return false
  }

  return origin.onUserDevice ?? calledOnUserDevice(toolCalls(origin.messages?.() ?? []), filePathFromMediaPath(path))
}

/** Whether `path` names a file on this computer, before looking at the disk. */
export function fileBelongsHere(path: string, origin: FileOrigin): boolean {
  return Boolean(path) && !isInlineMediaSrc(path) && (agentIsHere(origin) || isUserDeviceFile(path, origin))
}

/** The file on this computer's disk, or null: not here, a network share (never dialled unasked), or gone. */
export async function findLocalFile(path: string, from: FileOrigin): Promise<LocalFile | null> {
  const normalize = window.hermesDesktop?.normalizePreviewTarget

  if (!normalize || !path || deferNetworkPreview(path)) {
    return null
  }

  const origin = await settledOrigin(from)

  if (!fileBelongsHere(path, origin)) {
    return null
  }

  try {
    // The chat's folder is on the agent's machine, so only an agent here resolves a relative path in it.
    const cwd = agentIsHere(origin) ? origin.cwd || undefined : undefined
    const found = await normalize(nativePath(path), cwd, 'automatic')

    return found?.kind === 'file' && found.path && found.previewKind !== 'missing'
      ? { directory: found.previewKind === 'directory', path: found.path }
      : null
  } catch {
    return null
  }
}

/** The path to read here when an agent on another machine put the file on this computer and it is
 *  still here; null sends the read to the agent's gateway, as for its other files. */
export async function userDevicePath(path: string, origin: FileOrigin): Promise<null | string> {
  return isUserDeviceFile(path, origin) ? ((await findLocalFile(path, origin))?.path ?? null) : null
}
