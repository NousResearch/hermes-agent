import type { NavigateFunction } from 'react-router'

import { type ArtifactRecord, openArtifactRecord } from '@/app/artifacts/artifact-utils'
import type { IndexedChat } from '@/app/artifacts/item-index-snapshot'
import { translateNow } from '@/i18n'
import { downloadGatewayFileWithFeedback, isArtifactFilePath } from '@/lib/media'
import { notifyError } from '@/store/notifications'
import { setSessionOwnerHint } from '@/store/session'

import { openSessionFromPicker } from '../open-session'

/** The chat an item came from, looked up in the owner's index (for its owner route and title). */
export function chatOfItem(chats: Record<string, IndexedChat>, item: ArtifactRecord): IndexedChat | undefined {
  const profile = item.profile || 'default'

  return Object.values(chats).find(
    chat =>
      chat.sessionId === item.sessionId &&
      chat.profile === profile &&
      (!item.connectionId || chat.connectionId === item.connectionId)
  )
}

/** Open the item's chat on the machine and profile that own it, not on whichever is in front. */
export function openItemChat(item: ArtifactRecord, chat: IndexedChat | undefined, navigate: NavigateFunction): void {
  if (chat && chat.connectionId !== 'local') {
    setSessionOwnerHint(item.sessionId, { connectionId: chat.connectionId, profile: chat.profile })
  }

  openSessionFromPicker(item.sessionId, navigate)
}

/** The file owner stays pinned even when the chat was evicted or the foreground machine changed. */
export function itemOwner(item: ArtifactRecord, chat: IndexedChat | undefined) {
  const connectionId = item.connectionId ?? chat?.connectionId
  const profile = chat?.profile ?? item.profile

  return connectionId ? { connectionId, profile: profile || 'default' } : { profile }
}

const owner = (item: ArtifactRecord, chat: IndexedChat | undefined) => ({
  owner: itemOwner(item, chat),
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
