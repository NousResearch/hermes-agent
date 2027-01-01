import { useStore } from '@nanostores/react'
import { memo, type ReactNode, useEffect, useMemo, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { CopyButton } from '@/components/ui/copy-button'
import { PathText } from '@/components/ui/path-text'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { Tip } from '@/components/ui/tooltip'
import { useSeenOnce } from '@/hooks/use-seen-once'
import { useI18n } from '@/i18n'
import { desktopFsCacheKey } from '@/lib/desktop-fs'
import {
  type MediaReadIntent,
  mediaStreamUrl,
  resolveMediaDisplaySrc,
  resolveMediaPlaybackSrc
} from '@/lib/media'
import { coarseElapsed, fmtDayTime } from '@/lib/time'
import type { IndexedChat } from '@/store/library-items'

import { type ArtifactFilter, type ArtifactRecord, paginationItems } from '../artifacts/artifact-utils'
import { $widthClass } from '../redesign/breakpoints'
import { PageCard } from '../redesign/page-section'

import { ItemSourceButton } from './item-source-button'
import { chatOfItem, downloadItem, filePathHere, itemOwner } from './library-actions'
import { canAttachLibraryItem } from './library-attach'
import { useLibraryCopy } from './library-copy'
import { readImageOnce } from './library-image-reads'
import { KeepItemMenu } from './library-keep'
import { useLibraryKeepCopy } from './library-keep-copy'
import { LibraryRowMenu } from './library-row-menu'
import { LibrarySelectBox, useLibraryDrag } from './library-selection'
import { isTextFileItem, readItemText } from './library-text-search'
import { ShowItemInFolder } from './show-item-in-folder'

export const formatItemTime = (timestamp: number) => fmtDayTime.format(new Date(timestamp))

/** How long ago, in the fewest letters a locale has for it ("5m ago", "3h ago", "2d ago"); past a week,
 *  the day, with its year when that is not this one. */
export function shortAge(timestamp: number, locale: string, now = Date.now()): string {
  const { unit, value } = coarseElapsed(now - timestamp)

  if (unit === 'day' && value > 6) {
    const sameYear = new Date(timestamp).getFullYear() === new Date(now).getFullYear()

    return new Intl.DateTimeFormat(locale, {
      day: 'numeric',
      month: 'short',
      year: sameYear ? undefined : 'numeric'
    }).format(timestamp)
  }

  return new Intl.RelativeTimeFormat(locale, {
    numeric: unit === 'second' ? 'auto' : 'always',
    style: 'narrow'
  }).format(unit === 'second' ? 0 : -value, unit)
}

/** A card's second line: whose or what it is, cut short when the card is narrow, then how long ago,
 *  which is never cut. */
export function CardByline({ children, timestamp }: { children: ReactNode; timestamp: number }) {
  const { locale } = useI18n()

  return (
    <span className="library-card-sub">
      <span className="library-card-who">{children}</span>
      <time dateTime={new Date(timestamp).toISOString()} title={formatItemTime(timestamp)}>
        {shortAge(timestamp, locale)}
      </time>
    </span>
  )
}

/** The short type tag a row wears (MD, PNG): the extension, else the kind. */
export function itemTypeTag(item: ArtifactRecord): string {
  const name = item.value.split(/[?#]/)[0] ?? ''
  const ext = /\.([a-z0-9]{1,5})$/i.exec(name)?.[1]

  return ext ?? (item.value.startsWith('data:image/') ? item.value.slice(11).split(/[;,]/)[0] || 'image' : item.kind)
}

/** What a read of an item's file depends on. A refresh rebuilds every item and chat, so a read follows
 *  these values and not the objects: a card already drawn is not read again. */
function useItemPlace(item: ArtifactRecord, chat: IndexedChat | undefined) {
  const { sessionId, timestamp, value } = item
  const onUserDevice = Boolean(item.onUserDevice)
  const connectionId = itemOwner(chat)?.connectionId
  const profile = chat?.profile ?? item.profile

  return useMemo(
    () => ({
      connectionId,
      // The same path in another chat, profile or machine is another file, and so is the same path
      // written again: the time its chat last made it is part of what was read.
      key: JSON.stringify([desktopFsCacheKey(), connectionId, sessionId, value, profile, timestamp]),
      onUserDevice,
      profile,
      sessionId,
      value
    }),
    [connectionId, onUserDevice, profile, sessionId, timestamp, value]
  )
}

/** The image's displayable source, resolved on the machine that owns its chat. */
export function useItemImageSrc(
  item: ArtifactRecord,
  chat: IndexedChat | undefined,
  intent: MediaReadIntent = 'automatic',
  /** False holds the read back (a thumbnail that is not near the visible list yet). */
  wanted = true
): { failed: boolean; src: string } {
  const [state, setState] = useState({ failed: false, src: '' })
  const place = useItemPlace(item, chat)

  useEffect(() => {
    if (!wanted) {
      return
    }

    let live = true
    const { connectionId, profile, sessionId, value } = place
    const read = () => resolveMediaDisplaySrc(value, { connectionId, profile }, sessionId, intent, true)
    const source = intent === 'automatic' ? readImageOnce(place.key, read) : read()

    setState({ failed: false, src: '' })
    source.then(
      src => live && setState({ failed: !src, src }),
      () => live && setState({ failed: true, src: '' })
    )

    return () => {
      live = false
    }
  }, [intent, place, wanted])

  return state
}

/** About one row of cards ahead, so a preview is there by the time it is scrolled to. */
const THUMB_SEEN = { rootMargin: '160px', rootSelector: '.library-filmstrip, .library-stage' }

interface ThumbProps {
  item: ArtifactRecord
  chat: IndexedChat | undefined
  className?: string
}

/** An image as a cover-cropped thumbnail; a source that cannot be shown says so in place. */
export const ItemThumb = memo(function ItemThumb({ chat, className, item }: ThumbProps) {
  const ref = useRef<HTMLSpanElement>(null)
  // A page holds many whole images: each is read when it nears the visible part of its scroller.
  const near = useSeenOnce(ref, true, THUMB_SEEN)
  const { failed, src } = useItemImageSrc(item, chat, 'automatic', near)
  // Which source failed to decode: a replaced image is a different source, so it shows again.
  const [brokenSrc, setBrokenSrc] = useState<null | string>(null)
  const copy = useLibraryCopy()

  return (
    <span className={className} data-slot="library-thumb" ref={ref}>
      {failed || brokenSrc === src ? (
        <span className="library-thumb-missing">
          <PixelIcon name="image" />
          <span className="sr-only">{copy.imageUnavailable}</span>
        </span>
      ) : (
        src && (
          <img alt="" decoding="async" draggable={false} loading="lazy" onError={() => setBrokenSrc(src)} src={src} />
        )
      )}
    </span>
  )
})

/** What a card shows for a file that has no picture of its own: its type. */
function TypeTile({ item }: { item: ArtifactRecord }) {
  return (
    <>
      <PixelIcon className="size-6" name="file" />
      <span className="library-tag">{itemTypeTag(item)}</span>
    </>
  )
}

/** A video's first frame, streamed: the clip is not downloaded for its card. */
function VideoThumb({ chat, className, item }: ThumbProps) {
  const ref = useRef<HTMLSpanElement>(null)
  const near = useSeenOnce(ref, true, THUMB_SEEN)
  const [state, setState] = useState({ failed: false, src: '' })
  const place = useItemPlace(item, chat)
  const copy = useLibraryCopy()

  useEffect(() => {
    if (!near) {
      return
    }

    let live = true
    const { connectionId, profile, sessionId, value } = place

    filePathHere(value, place)
      .then(here =>
        here ? mediaStreamUrl(here) : resolveMediaPlaybackSrc(value, { connectionId, profile }, sessionId, true)
      )
      .then(
        src => live && setState({ failed: !src, src }),
        () => live && setState({ failed: true, src: '' })
      )

    return () => {
      live = false
    }
  }, [near, place])

  return (
    <span className={className} data-slot="library-thumb" ref={ref}>
      {state.failed ? (
        <TypeTile item={item} />
      ) : (
        state.src && (
          <video
            aria-hidden
            muted
            onError={() => setState({ failed: true, src: '' })}
            playsInline
            preload="metadata"
            src={state.src}
            tabIndex={-1}
          />
        )
      )}
      <span className="library-thumb-badge">
        <PixelIcon name="play" />
        <span className="sr-only">{copy.video}</span>
      </span>
    </span>
  )
}

/** How much of a text file a card shows: enough lines to fill it. */
const SNIPPET_CHARS = 600

/** The first lines of a text document, as the card's picture of it. */
function TextThumb({ chat, className, item }: ThumbProps) {
  const ref = useRef<HTMLSpanElement>(null)
  const near = useSeenOnce(ref, true, THUMB_SEEN)
  const [text, setText] = useState<null | string>(null)
  const place = useItemPlace(item, chat)

  useEffect(() => {
    if (!near) {
      return
    }

    let live = true

    // The same read as the preview's, so the card shows the file the preview opens: on this computer
    // when the copy is here, else on the machine of its chat.
    const read = () =>
      readItemText(item, chat).then(file => (file.binary ? '' : file.text.slice(0, SNIPPET_CHARS).trim()))

    readImageOnce(`text:${place.key}`, read).then(
      snippet => live && setText(snippet),
      () => live && setText('')
    )

    return () => {
      live = false
    }
    // `place` holds everything of the item and chat a read follows; a refresh rebuilds both objects.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [near, place])

  return (
    <span className={className} data-slot="library-thumb" data-text={text ? '' : undefined} ref={ref}>
      {text ? (
        <span aria-hidden className="library-thumb-text">
          {text}
        </span>
      ) : (
        text === '' && <TypeTile item={item} />
      )}
    </span>
  )
}

/** A card's picture of its item: the image, a video's first frame, a text document's first lines, else
 *  its type. A file that is not on the gateway's disk says so instead of trying to read it. */
export function ItemPicture({ chat, className, item }: ThumbProps) {
  const copy = useLibraryCopy()

  if (item.missing && !item.onUserDevice) {
    return (
      <span className={className} data-slot="library-thumb">
        <TypeTile item={item} />
        <span className="library-thumb-note">{copy.notOnDisk}</span>
      </span>
    )
  }

  if (item.kind === 'image') {
    return <ItemThumb chat={chat} className={className} item={item} />
  }

  if (item.kind === 'video') {
    return <VideoThumb chat={chat} className={className} item={item} />
  }

  if (isTextFileItem(item)) {
    return <TextThumb chat={chat} className={className} item={item} />
  }

  return (
    <span className={className} data-slot="library-thumb">
      <TypeTile item={item} />
    </span>
  )
}

interface ItemCardProps {
  item: ArtifactRecord
  chat: IndexedChat | undefined
  onOpen: (item: ArtifactRecord) => void
}

/** 1163:18113: the item's picture, its file name, then "chat · date". */
export const ItemCard = memo(function ItemCard({ chat, item, onOpen }: ItemCardProps) {
  const drag = useLibraryDrag(item, chat)

  return (
    <div className="library-card-frame">
      <div className="library-card-slot" {...drag}>
        <button className="library-card" data-library-id={item.id} onClick={() => onOpen(item)} type="button">
          <ItemPicture chat={chat} className="library-card-thumb" item={item} />
          <span className="library-card-meta">
            <span className="library-card-name">{item.label}</span>
            <CardByline timestamp={item.timestamp}>{chat?.title ?? item.sessionTitle}</CardByline>
          </span>
        </button>
        <LibrarySelectBox item={item} />
      </div>
      <KeepItemMenu item={item} />
    </div>
  )
})

interface ItemCardsProps {
  items: readonly ArtifactRecord[]
  chats: Record<string, IndexedChat>
  onOpen: (item: ArtifactRecord) => void
}

export function ItemCards({ chats, items, onOpen }: ItemCardsProps) {
  return (
    <div className="library-grid">
      {items.map(item => (
        <ItemCard chat={chatOfItem(chats, item)} item={item} key={`${item.profile}\n${item.id}`} onOpen={onOpen} />
      ))}
    </div>
  )
}

interface ItemTableProps {
  items: readonly ArtifactRecord[]
  chats: Record<string, IndexedChat>
  onOpen: (item: ArtifactRecord) => void
  onOpenChat: (item: ArtifactRecord) => void
  /** Attach a file row to the current unsent draft; absent = no attach action. */
  onAttach?: (item: ArtifactRecord) => void
}

/** 1163:18155: type tag, name, path, then the chat and its date. The name opens the item; the chat
 *  cell its chat. */
interface ItemTableRowProps {
  item: ArtifactRecord
  chat: IndexedChat | undefined
  /** Below 640 the location column is hidden: a menu column carries its actions. */
  compact: boolean
  copyPathLabel: string
  saveCopyLabel: string
  attachLabel: string
  onOpen: (item: ArtifactRecord) => void
  onOpenChat: (item: ArtifactRecord) => void
  onAttach?: (item: ArtifactRecord) => void
}

const ItemTableRow = memo(function ItemTableRow({
  attachLabel,
  chat,
  compact,
  copyPathLabel,
  item,
  saveCopyLabel,
  onAttach,
  onOpen,
  onOpenChat
}: ItemTableRowProps) {
  const drag = useLibraryDrag(item, chat)
  const { notOnDisk } = useLibraryCopy()

  return (
    <tr {...drag}>
      <td className="library-col-tag">
        <LibrarySelectBox item={item} />
        <span className="library-tag">{itemTypeTag(item)}</span>
      </td>
      <td className="library-col-name">
        <button className="library-row-open" data-library-id={item.id} onClick={() => onOpen(item)} type="button">
          {item.label}
        </button>
      </td>
      <td className="library-col-location">
        <div className="flex min-w-0 items-center gap-1.5">
          <span className="min-w-0 flex-1 truncate">
            <PathText path={item.value} />
          </span>
          {item.missing && !item.onUserDevice && <span className="library-thumb-note shrink-0">{notOnDisk}</span>}
          <CopyButton
            appearance="icon"
            buttonSize="icon-xs"
            className="shrink-0"
            label={copyPathLabel}
            text={item.value}
            title={copyPathLabel}
          />
          <ShowItemInFolder chat={chat} item={item} />
          <Tip label={saveCopyLabel}>
            <Button
              aria-label={`${saveCopyLabel}: ${item.label}`}
              className="shrink-0"
              onClick={() => void downloadItem(item, chat)}
              size="icon-xs"
              variant="ghost"
            >
              <PixelIcon name="download" />
            </Button>
          </Tip>
          {onAttach && canAttachLibraryItem(item) && (
            <Tip label={attachLabel}>
              <Button
                aria-label={`${attachLabel}: ${item.label}`}
                className="shrink-0"
                onClick={() => onAttach(item)}
                size="icon-xs"
                variant="ghost"
              >
                <PixelIcon name="attachment" />
              </Button>
            </Tip>
          )}
        </div>
      </td>
      <td className="library-col-chat">
        <div className="library-chat-line">
          <button className="library-chat-cell" onClick={() => onOpenChat(item)} type="button">
            <span className="library-chat-title">{chat?.title ?? item.sessionTitle}</span>
            <span className="library-chat-date">{formatItemTime(item.timestamp)}</span>
          </button>
          <ItemSourceButton className="shrink-0" item={item} />
        </div>
      </td>
      <td className="library-col-keep">
        <KeepItemMenu item={item} />
      </td>
      {compact && (
        <td className="library-col-menu">
          <LibraryRowMenu chat={chat} item={item} onOpenChat={onOpenChat} />
        </td>
      )}
    </tr>
  )
})

export function ItemTable({ chats, items, onAttach, onOpen, onOpenChat }: ItemTableProps) {
  const copy = useLibraryCopy()
  const saveCopyLabel = useI18n().t.preview.versionHistory.saveCopy
  const compact = useStore($widthClass) === 'compact'
  const { organize } = useLibraryKeepCopy()

  return (
    <PageCard className="library-table-card">
      <table className="library-table">
        <thead>
          <tr>
            <th aria-label={copy.columns.name} className="library-col-tag" />
            <th className="library-col-name">{copy.columns.name}</th>
            <th className="library-col-location">{copy.columns.path}</th>
            <th className="library-col-chat">{copy.columns.chat}</th>
            <th aria-label={organize} className="library-col-keep" />
            {compact && (
              <th className="library-col-menu">
                <span className="sr-only">{copy.columns.actions}</span>
              </th>
            )}
          </tr>
        </thead>
        <tbody>
          {items.map(item => (
            <ItemTableRow
              attachLabel={copy.attach.action}
              chat={chatOfItem(chats, item)}
              compact={compact}
              copyPathLabel={copy.copyPath}
              item={item}
              key={`${item.profile}\n${item.id}`}
              onAttach={onAttach}
              onOpen={onOpen}
              onOpenChat={onOpenChat}
              saveCopyLabel={saveCopyLabel}
            />
          ))}
        </tbody>
      </table>
    </PageCard>
  )
}

interface PagerProps {
  filter: ArtifactFilter
  page: number
  pageSize: number
  total: number
  onPage: (page: number) => void
}

/** "1–24 of 161 images ‹ 1 2 3 … 7 ›" (1163:18242). */
export function Pager({ filter, onPage, page, pageSize, total }: PagerProps) {
  const copy = useLibraryCopy()
  const pageCount = Math.max(1, Math.ceil(total / pageSize))
  const start = total ? (page - 1) * pageSize + 1 : 0
  const end = Math.min(total, page * pageSize)

  return (
    <nav aria-label={copy.pages} className="library-pager">
      <span className="library-pager-range">{copy.range(start, end, total, filter)}</span>
      {pageCount > 1 && (
        <>
          <button aria-label={copy.previousPage} disabled={page <= 1} onClick={() => onPage(page - 1)} type="button">
            <PixelIcon name="chevron-left" />
          </button>
          {paginationItems(page, pageCount).map((entry, index) =>
            entry === 'ellipsis' ? (
              <span aria-hidden className="library-pager-gap" key={`gap-${index}`}>
                …
              </span>
            ) : (
              <button
                aria-current={entry === page ? 'page' : undefined}
                aria-label={copy.page(entry)}
                key={entry}
                onClick={() => onPage(entry)}
                type="button"
              >
                {entry}
              </button>
            )
          )}
          <button
            aria-label={copy.nextPage}
            disabled={page >= pageCount}
            onClick={() => onPage(page + 1)}
            type="button"
          >
            <PixelIcon name="chevron-right" />
          </button>
        </>
      )}
    </nav>
  )
}
