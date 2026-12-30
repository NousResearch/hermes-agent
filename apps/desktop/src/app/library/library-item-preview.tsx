import { useMemo, useRef, useState } from 'react'

import type { ArtifactRecord } from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'

import { filePreviewKind } from './library-file-kind'
import { FilePreviewView } from './library-file-view'
import { ImageLightbox, ImagePreview } from './library-image-view'
import type { PreviewSteps } from './library-preview-parts'

interface PreviewedItem extends Omit<PreviewSteps, 'onIndex'> {
  kind: 'file' | 'image'
}

const NO_FILES: readonly ArtifactRecord[] = []

/** Where the previewed item stands among the listed images, or the listed files Hermes can show,
 *  plus any `found` elsewhere (a file whose text matched the search need not be in the list);
 *  null when nothing is previewed or the item is in neither. */
export function usePreviewedItem(
  id: null | string,
  images: readonly ArtifactRecord[],
  rows: readonly ArtifactRecord[],
  found: readonly ArtifactRecord[] = NO_FILES
): null | PreviewedItem {
  // A file can be both listed and found by its text: one id, one step, so the arrows never repeat it.
  const files = useMemo(() => {
    const byId = new Map([...rows, ...found].map(item => [item.id, item]))

    return [...byId.values()].filter(item => filePreviewKind(item) !== null)
  }, [found, rows])

  if (id === null) {
    return null
  }

  const image = images.findIndex(item => item.id === id)

  if (image >= 0) {
    return { index: image, items: images, kind: 'image' }
  }

  const file = files.findIndex(item => item.id === id)

  return file >= 0 ? { index: file, items: files, kind: 'file' } : null
}

interface ItemPreviewProps {
  previewed: PreviewedItem
  chats: Record<string, IndexedChat>
  backLabel: string
  onBack: () => void
  onDownload: (item: ArtifactRecord) => void
  onOpenChat: (item: ArtifactRecord) => void
  onOpenExternal: (item: ArtifactRecord) => void
  onPreview: (id: string) => void
}

/** The open item, over the list or beside it. An image's full-window view lives in here, so closing
 *  the preview closes it too. */
export function ItemPreview({ onOpenExternal, onPreview, previewed, ...view }: ItemPreviewProps) {
  const { index, items, kind } = previewed
  const [lightbox, setLightbox] = useState(false)
  const enlargeRef = useRef<HTMLButtonElement>(null)

  const steps: PreviewSteps = {
    index,
    items,
    onIndex: next => {
      if (items[next]) {
        onPreview(items[next].id)
      }
    }
  }

  if (kind === 'file') {
    return <FilePreviewView {...view} {...steps} onOpenExternal={onOpenExternal} />
  }

  return (
    <>
      <ImagePreview {...view} {...steps} enlargeRef={enlargeRef} onEnlarge={() => setLightbox(true)} />
      {lightbox && (
        <ImageLightbox
          {...steps}
          chats={view.chats}
          onClose={() => setLightbox(false)}
          onDownload={view.onDownload}
          onOpenChat={view.onOpenChat}
          returnFocus={enlargeRef}
        />
      )}
    </>
  )
}
