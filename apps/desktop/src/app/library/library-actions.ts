import type { NavigateFunction } from 'react-router'

import { type ArtifactRecord, openArtifactRecord } from '@/app/artifacts/artifact-utils'
import type { IndexedChat } from '@/app/artifacts/item-index-snapshot'
import { translateNow } from '@/i18n'
import type { FileOrigin } from '@/lib/local-file'
import { downloadGatewayFileWithFeedback, isArtifactFilePath } from '@/lib/media'
import { notifyError } from '@/store/notifications'
import { setSessionOwnerHint } from '@/store/session'

import { openSessionFromPicker } from '../open-session'

/** The chat an item came from, looked up in the owner's index (for its owner route and title). */
export function chatOfItem(chats: Record<string, IndexedChat>, item: ArtifactRecord): IndexedChat | undefined {
  const profile = item.profile || 'default'

  const found = Object.values(chats).filter(chat => chat.sessionId === item.sessionId && chat.profile === profile)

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

const owner = (item: ArtifactRecord, chat: IndexedChat | undefined) => ({
  owner: itemOwner(chat) ?? { profile: chat?.profile ?? item.profile },
  profile: item.profile,
  sessionId: item.sessionId
})

/** Save the item's real bytes: a file through the owning gateway's save bridge, a web or inline
 *  image through the app's image save. */
export async function downloadItem(item: ArtifactRecord, chat: IndexedChat | undefined): Promise<void> {
  if (isArtifactFilePath(item.value)) {
    await downloadGatewayFileWithFeedback(item.value, owner(item, chat))

    return
  }

  try {
    await window.hermesDesktop?.saveImageFromUrl?.(item.href)
  } catch (error) {
    notifyError(error, translateNow('fileMenu.downloadFailed'))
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
