import type { NavigateFunction } from 'react-router'

import { type ArtifactRecord, openArtifactRecord } from '@/app/artifacts/artifact-utils'
import { translateNow } from '@/i18n'
import { resolveAgentHostPath } from '@/lib/agent-path'
import { DesktopFileMissingError, type DesktopFsSessionScope } from '@/lib/desktop-fs'
import { type FileOrigin, userDevicePath } from '@/lib/local-file'
import { downloadGatewayFileWithFeedback, isArtifactFilePath } from '@/lib/media'
import { $activeConnectionId } from '@/store/connections'
import type { IndexedChat } from '@/store/library-items'
import { notifyError } from '@/store/notifications'
import { setSessionOwnerHint } from '@/store/session'
import type { SessionOwnerScope } from '@/store/session-request-router'

import { openSessionFromPicker } from '../open-session'

const chatsOfList = new WeakMap<Record<string, IndexedChat>, Map<string, IndexedChat[]>>()

/** The chat an item came from, looked up in the owner's index (for its owner route and title). */
export function chatOfItem(chats: Record<string, IndexedChat>, item: ArtifactRecord): IndexedChat | undefined {
  let byChat = chatsOfList.get(chats)

  // One walk over a list's chats, however many of its items ask.
  if (!byChat) {
    byChat = new Map()

    for (const chat of Object.values(chats)) {
      const key = `${chat.profile}\n${chat.sessionId}`

      byChat.set(key, [...(byChat.get(key) ?? []), chat])
    }

    chatsOfList.set(chats, byChat)
  }

  const found = byChat.get(`${item.profile || 'default'}\n${item.sessionId}`) ?? []

  // Two machines can hold the same chat id and agent: the owner is the one listing this very record.
  return found.length > 1 ? (found.find(chat => chat.items.includes(item)) ?? found[0]) : found[0]
}

/** Open the item's chat on the machine and profile that own it, not on whichever is in front. */
export function openItemChat(item: ArtifactRecord, chat: IndexedChat | undefined, navigate: NavigateFunction): void {
  if (chat && chat.connectionId !== 'local') {
    setSessionOwnerHint(item.sessionId, { connectionId: chat.connectionId, profile: chat.profile })
  }

  openSessionFromPicker(item.sessionId, navigate)
}

/** The file's owner for the save bridge; this machine's own chats keep the ambient route. */
export const itemOwner = (chat: IndexedChat | undefined) =>
  chat && chat.connectionId !== 'local' ? { connectionId: chat.connectionId, profile: chat.profile } : undefined

/** The exact machine and agent of an item's chat. `local` is this computer once the window's connection has a
 *  name, also while that is another machine; with no named connection it is the window's own gateway. */
export const itemRoute = ({ connectionId, profile }: IndexedChat): SessionOwnerScope =>
  connectionId !== 'local' || $activeConnectionId.get() ? { connectionId, profile } : profile

/** A save reads this computer's chat here, not on the other machine the window is connected to. */
const saveOwner = (item: ArtifactRecord, chat: IndexedChat | undefined) => {
  const active = $activeConnectionId.get()
  const origin = owner(item, chat)

  return chat?.connectionId === 'local' && active && active !== 'local'
    ? { ...origin, owner: { connectionId: 'local', profile: chat.profile } }
    : origin
}

const owner = (item: ArtifactRecord, chat: IndexedChat | undefined) => ({
  owner: itemOwner(chat) ?? { profile: chat?.profile ?? item.profile },
  profile: item.profile,
  sessionId: item.sessionId
})

/** Save the item's real bytes: a file through the owning gateway's save bridge, a web or inline
 *  image through the app's image save. */
export async function downloadItem(item: ArtifactRecord, chat: IndexedChat | undefined): Promise<void> {
  if (isArtifactFilePath(item.value)) {
    await downloadGatewayFileWithFeedback(item.value, saveOwner(item, chat))

    return
  }

  try {
    await window.hermesDesktop?.saveImageFromUrl?.(item.href)
  } catch (error) {
    notifyError(error, translateNow('fileMenu.downloadFailed'), { durationMs: 0 })
  }
}

/** Open a file item as classic's Library does, through the gateway that owns its chat. */
export const openFileItem = (item: ArtifactRecord, chat: IndexedChat | undefined): Promise<void> =>
  openArtifactRecord(item, owner(item, chat), translateNow('artifacts.openFailed'))

/** Whether the item's file may be on this computer: by its chat's agent, or what the index read. */
export const itemOrigin = (item: ArtifactRecord, chat: IndexedChat | undefined): FileOrigin => ({
  connectionId: chat?.connectionId,
  onUserDevice: Boolean(item.onUserDevice),
  sessionId: item.sessionId
})

/** Where this computer has the item's file when an agent on another machine made it here, else null. */
export const filePathHere = async (path: string, origin: FileOrigin) =>
  origin.onUserDevice ? userDevicePath(path, origin) : null

/** An agent in Docker names a path only its sandbox has; this computer reads it at its host path. */
export async function readItemFile<T>(
  path: string,
  scope: DesktopFsSessionScope,
  read: (path: string, scope: DesktopFsSessionScope) => Promise<T>
): Promise<T> {
  try {
    return await read(path, scope)
  } catch (error) {
    const hostPath = error instanceof DesktopFileMissingError ? await resolveAgentHostPath(path, scope) : null

    if (!hostPath) {
      throw error
    }

    return read(hostPath, scope)
  }
}
