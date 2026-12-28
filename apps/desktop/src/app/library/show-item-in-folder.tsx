import { useMemo } from 'react'

import { ShowInFolderFrom } from '@/components/chat/show-in-folder'
import { isArtifactFilePath } from '@/lib/media'

import type { ArtifactRecord } from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'

import { itemOrigin } from './library-actions'

/** "Show in Explorer" for a listed item whose file is on this computer; nothing for any other. */
export function ShowItemInFolder(props: { chat: IndexedChat | undefined; className?: string; item: ArtifactRecord }) {
  const { chat, className, item } = props
  const origin = useMemo(() => itemOrigin(item, chat), [chat, item])

  return isArtifactFilePath(item.value) ? (
    <ShowInFolderFrom className={className} origin={origin} path={item.value} />
  ) : null
}
