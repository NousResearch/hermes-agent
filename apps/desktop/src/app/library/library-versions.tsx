import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { Clock, Download } from '@/lib/icons'
import { filePathFromMediaPath, isArtifactFilePath } from '@/lib/media'
import { isSamePath } from '@/lib/path-compare'
import { $restoredFile, openStoredFileHistory, storedFileRouteKey } from '@/store/file-history'

import type { ArtifactRecord } from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'

import { downloadItem, itemRoute } from './library-actions'

/** Only a file on the agent's machine can have versions; a web or inline image has none. */
export const itemHasHistory = (item: ArtifactRecord, chat: IndexedChat | undefined): chat is IndexedChat =>
  Boolean(chat) && item.kind !== 'link' && isArtifactFilePath(item.value)

/** The saved versions of a listed file, asked of the machine and agent whose chat made it. */
export function openItemHistory(item: ArtifactRecord, chat: IndexedChat): void {
  openStoredFileHistory({ owner: itemRoute(chat), path: filePathFromMediaPath(item.value), storedId: item.sessionId })
}

/** Counts this file's restores, so a view of its content reads it again. */
export function useItemRestores(item: ArtifactRecord, chat: IndexedChat | undefined): number {
  const [restores, setRestores] = useState(0)

  useEffect(
    () =>
      $restoredFile.listen(file => {
        if (
          file &&
          itemHasHistory(item, chat) &&
          isSamePath(file.path, filePathFromMediaPath(item.value)) &&
          file.routeKey === storedFileRouteKey(itemRoute(chat), item.sessionId)
        ) {
          setRestores(count => count + 1)
        }
      }),
    [chat, item]
  )

  return restores
}

interface ItemActionProps {
  chat: IndexedChat | undefined
  item: ArtifactRecord
  size?: 'icon' | 'icon-xs'
}

export function ItemHistoryButton({ chat, item, size = 'icon' }: ItemActionProps) {
  const label = useI18n().t.preview.versionHistory.title

  return itemHasHistory(item, chat) ? (
    <Tip label={label}>
      <Button
        aria-label={label}
        className="shrink-0"
        onClick={() => openItemHistory(item, chat)}
        size={size}
        variant="ghost"
      >
        <Clock />
      </Button>
    </Tip>
  ) : null
}

/** A file row's own actions: its saved versions, and its current bytes saved where the user picks. */
export function ItemFileActions({ chat, item }: ItemActionProps) {
  const label = useI18n().t.preview.versionHistory.saveCopy

  return item.kind !== 'link' && isArtifactFilePath(item.value) ? (
    <>
      <ItemHistoryButton chat={chat} item={item} size="icon-xs" />
      <Tip label={label}>
        <Button
          aria-label={label}
          className="shrink-0"
          onClick={() => void downloadItem(item, chat)}
          size="icon-xs"
          variant="ghost"
        >
          <Download />
        </Button>
      </Tip>
    </>
  ) : null
}
