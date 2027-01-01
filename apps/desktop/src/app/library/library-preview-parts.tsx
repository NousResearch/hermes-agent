import { useStore } from '@nanostores/react'
import type { KeyboardEvent } from 'react'

import { $widthClass } from '@/app/redesign/breakpoints'
import { Button } from '@/components/ui/button'
import { CopyButton } from '@/components/ui/copy-button'
import { PathText } from '@/components/ui/path-text'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { Tip } from '@/components/ui/tooltip'
import { Codecs, persistentAtom } from '@/lib/persisted'
import { fmtDateTime } from '@/lib/time'

import type { ArtifactRecord } from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'

import { ItemSourceButton } from './item-source-button'
import { itemTypeTag } from './library-collections'
import { useLibraryCopy } from './library-copy'
import { useLibraryPreviewCopy } from './library-preview-copy'
import { ItemHistoryButton } from './library-versions'
import { ShowItemInFolder } from './show-item-in-folder'

/** Previews open beside the list instead of over it, in windows wide enough for both. */
const $previewBeside = persistentAtom('hermes.desktop.library.previewBeside', false, Codecs.bool)

export function usePreviewBeside(): boolean {
  const beside = useStore($previewBeside)

  return useStore($widthClass) === 'wide' && beside
}

/** Moves the preview between the page and the pane beside the list; absent where only one fits. */
export function BesideToggle() {
  const copy = useLibraryPreviewCopy()
  const beside = useStore($previewBeside)
  const label = beside ? copy.fullPage : copy.beside

  if (useStore($widthClass) !== 'wide') {
    return null
  }

  return (
    <Tip label={label}>
      <Button
        aria-label={label}
        aria-pressed={beside}
        onClick={() => $previewBeside.set(!beside)}
        size="icon"
        variant="secondary"
      >
        <PixelIcon name="sidebar-right" />
      </Button>
    </Tip>
  )
}

export interface PreviewSteps {
  index: number
  items: readonly ArtifactRecord[]
  onIndex: (index: number) => void
}

/** Places that use the arrows themselves: typing, seeking a clip, scrolling a document. */
const OWN_ARROWS = 'input, textarea, audio, video, [data-preview-body]'

/** Left/right step through the items; the caller owns what Escape does. */
export function stepKeys(event: KeyboardEvent, { index, items, onIndex }: PreviewSteps) {
  const rtl = getComputedStyle(event.currentTarget).direction === 'rtl'
  const step = { ArrowLeft: rtl ? 1 : -1, ArrowRight: rtl ? -1 : 1 }[event.key]

  if (!step || (event.target as HTMLElement).closest(OWN_ARROWS)) {
    return
  }

  const next = index + step

  if (next >= 0 && next < items.length) {
    event.preventDefault()
    onIndex(next)
  }
}

interface StepButtonsProps extends PreviewSteps {
  previous: string
  next: string
}

export function StepButtons({ index, items, next, onIndex, previous }: StepButtonsProps) {
  return (
    <>
      <Tip label={previous}>
        <Button
          aria-label={previous}
          disabled={index <= 0}
          onClick={() => onIndex(index - 1)}
          size="icon"
          variant="secondary"
        >
          <PixelIcon name="chevron-left" />
        </Button>
      </Tip>
      <Tip label={next}>
        <Button
          aria-label={next}
          disabled={index >= items.length - 1}
          onClick={() => onIndex(index + 1)}
          size="icon"
          variant="secondary"
        >
          <PixelIcon name="chevron-right" />
        </Button>
      </Tip>
    </>
  )
}

interface PreviewMetaProps {
  item: ArtifactRecord
  chat: IndexedChat | undefined
  onDownload: (item: ArtifactRecord) => void
  onOpenChat: (item: ArtifactRecord) => void
  /** Hands the item to its own app (files only; an image has its full size view). */
  onOpenExternal?: (item: ArtifactRecord) => void
}

/** Under the preview: the item's chat, date and path, then what can be done with it. */
export function PreviewMeta({ chat, item, onDownload, onOpenChat, onOpenExternal }: PreviewMetaProps) {
  const copy = useLibraryCopy()
  const { openFile } = useLibraryPreviewCopy()

  return (
    <div className="library-preview-meta">
      <dl>
        <div>
          <dt>{copy.meta.chat}</dt>
          <dd>{chat?.title ?? item.sessionTitle}</dd>
        </div>
        <div>
          <dt>{copy.meta.created}</dt>
          <dd>{fmtDateTime.format(new Date(item.timestamp))}</dd>
        </div>
        <div className="library-preview-path">
          <dt>{copy.meta.path}</dt>
          <dd>{item.value.startsWith('data:') ? itemTypeTag(item) : <PathText path={item.value} />}</dd>
        </div>
      </dl>
      <div className="library-preview-actions">
        <CopyButton appearance="icon" buttonSize="icon" label={copy.copyPath} text={item.value} title={copy.copyPath} />
        <ShowItemInFolder chat={chat} className="size-8" item={item} />
        <ItemSourceButton className="size-8" item={item} />
        <ItemHistoryButton chat={chat} item={item} size="icon" />
        <Tip label={copy.download}>
          <Button aria-label={copy.download} onClick={() => onDownload(item)} size="icon" variant="ghost">
            <PixelIcon name="download" />
          </Button>
        </Tip>
        {onOpenExternal && (
          <Button onClick={() => onOpenExternal(item)} size="sm" variant="secondary">
            {openFile}
          </Button>
        )}
        <Button onClick={() => onOpenChat(item)}>{copy.openChat}</Button>
      </div>
    </div>
  )
}
