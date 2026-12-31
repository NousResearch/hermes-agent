import { type UIEvent, useMemo, useRef, useState } from 'react'

import type { ArtifactRecord } from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'

import { chatOfItem } from './library-actions'
import { formatItemTime, useItemImageSrc } from './library-collections'
import { useLibraryCopy } from './library-copy'
import { type ImageZoom, ZoomBar } from './library-image-zoom'
import { useLibraryPreviewCopy } from './library-preview-copy'
import type { PreviewSteps } from './library-preview-parts'

/** The image held against the open one. Its steps go through every other image, never the open one. */
export function useComparedImage({ index, items, onIndex }: PreviewSteps) {
  const [comparedId, setComparedId] = useState<null | string>(null)
  const others = useMemo(() => items.filter((_, at) => at !== index), [index, items])
  // It left the list, or became the open image: there is nothing to compare.
  const at = comparedId === null ? -1 : others.findIndex(item => item.id === comparedId)

  const steps: PreviewSteps = {
    index: at,
    items: others,
    onIndex: next => setComparedId(others[next]?.id ?? null)
  }

  return {
    compared: others[at],
    start: () => setComparedId((items[index + 1] ?? items[index - 1])?.id ?? null),
    steps,
    stop: () => setComparedId(null),
    swap: () => {
      setComparedId(items[index]!.id)
      onIndex(items.findIndex(item => item.id === comparedId))
    }
  }
}

interface ComparedSource {
  failed: boolean
  src: string
}

interface ImageCompareProps {
  open: ArtifactRecord
  /** The open image, already read for the preview. */
  openSource: ComparedSource
  compared: ArtifactRecord
  chats: Record<string, IndexedChat>
  zoom: ImageZoom
}

/** Two images side by side at one zoom; scrolling one scrolls the other to the same part. */
export function ImageCompare({ chats, compared, open, openSource, zoom }: ImageCompareProps) {
  const copy = useLibraryCopy()
  const previewCopy = useLibraryPreviewCopy()
  const comparedSource = useItemImageSrc(compared, chatOfItem(chats, compared), 'open')
  const stageRef = useRef<HTMLDivElement>(null)

  const scrollTogether = (event: UIEvent<HTMLDivElement>) => {
    const from = event.currentTarget

    const share = (offset: number, size: number, room: number) => (size > room ? offset / (size - room) : 0)
    const x = share(from.scrollLeft, from.scrollWidth, from.clientWidth)
    const y = share(from.scrollTop, from.scrollHeight, from.clientHeight)

    for (const pane of stageRef.current?.querySelectorAll('.library-compare-pane') ?? []) {
      const left = Math.round(x * (pane.scrollWidth - pane.clientWidth))
      const top = Math.round(y * (pane.scrollHeight - pane.clientHeight))

      // The followed pane's own scroll event lands here again: a pixel of rounding must not echo.
      if (pane !== from && (Math.abs(pane.scrollLeft - left) > 1 || Math.abs(pane.scrollTop - top) > 1)) {
        pane.scrollTo({ behavior: 'instant', left, top })
      }
    }
  }

  const side = (item: ArtifactRecord, { failed, src }: ComparedSource) => (
    <figure key={item.id}>
      <figcaption>
        <span className="library-card-name">{item.label}</span>
        <span className="library-card-sub">
          {chatOfItem(chats, item)?.title ?? item.sessionTitle} · {formatItemTime(item.timestamp)}
        </span>
      </figcaption>
      <div className="library-compare-pane" onScroll={scrollTogether}>
        {failed ? (
          <p className="library-preview-missing">{copy.imageUnavailable}</p>
        ) : (
          src && <img alt={item.label} src={src} style={zoom.style} />
        )}
      </div>
    </figure>
  )

  return (
    <div className="library-compare" ref={stageRef}>
      <p aria-live="polite" className="sr-only">
        {previewCopy.compared(open.label, compared.label)}
      </p>
      {side(open, openSource)}
      {side(compared, comparedSource)}
      <ZoomBar {...zoom} />
    </div>
  )
}
