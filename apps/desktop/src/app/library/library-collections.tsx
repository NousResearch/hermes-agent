import { useStore } from '@nanostores/react'
import { memo, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { CopyButton } from '@/components/ui/copy-button'
import { PathText } from '@/components/ui/path-text'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { Tip } from '@/components/ui/tooltip'
import { useSeenOnce } from '@/hooks/use-seen-once'
import { desktopFsCacheKey } from '@/lib/desktop-fs'
import { ExternalLink, hostPathLabel, urlSlugTitleLabel, useLinkTitle } from '@/lib/external-link'
import { type MediaReadIntent, resolveMediaDisplaySrc } from '@/lib/media'
import { fmtDayTime } from '@/lib/time'

import { type ArtifactFilter, type ArtifactRecord, paginationItems } from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'
import { $widthClass } from '../redesign/breakpoints'
import { PageCard } from '../redesign/page-section'

import { ItemSourceButton } from './item-source-button'
import { chatOfItem, itemOwner } from './library-actions'
import { canAttachLibraryItem } from './library-attach'
import { type LibraryCopy, useLibraryCopy } from './library-copy'
import { readImageOnce } from './library-image-reads'
import { KeepItemMenu } from './library-keep'
import { useLibraryKeepCopy } from './library-keep-copy'
import { LibraryRowMenu } from './library-row-menu'
import { LibrarySelectBox, useLibraryDrag } from './library-selection'
import { ItemFileActions, useItemRestores } from './library-versions'
import { ShowItemInFolder } from './show-item-in-folder'
import { useLibraryKeepContext } from './use-library-keep'

export const formatItemTime = (timestamp: number) => fmtDayTime.format(new Date(timestamp))

/** The short type tag a row wears (LINK, MD, PNG): the extension, else the kind. */
export function itemTypeTag(item: ArtifactRecord): string {
  if (item.kind === 'link') {
    return 'link'
  }

  const name = item.value.split(/[?#]/)[0] ?? ''
  const ext = /\.([a-z0-9]{1,5})$/i.exec(name)?.[1]

  return ext ?? (item.value.startsWith('data:image/') ? item.value.slice(11).split(/[;,]/)[0] || 'image' : item.kind)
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
  const connectionId = itemOwner(chat)?.connectionId
  const profile = chat?.profile ?? item.profile
  const restores = useItemRestores(item, chat)

  useEffect(() => {
    if (!wanted) {
      return
    }

    let live = true
    const read = () => resolveMediaDisplaySrc(item.value, { connectionId, profile }, item.sessionId, intent, true)

    // The same path in another chat, profile or machine is another file.
    const key = JSON.stringify([desktopFsCacheKey(), connectionId, item.sessionId, item.value, profile, restores])
    const source = intent === 'automatic' ? readImageOnce(key, read) : read()

    setState({ failed: false, src: '' })
    source.then(
      src => live && setState({ failed: !src, src }),
      () => live && setState({ failed: true, src: '' })
    )

    return () => {
      live = false
    }
  }, [connectionId, intent, item.sessionId, item.value, profile, restores, wanted])

  return state
}

/** About one row of cards ahead, so an image is there by the time it is scrolled to. */
const THUMB_SEEN = { rootMargin: '160px', rootSelector: '.library-filmstrip, .library-stage' }

interface ThumbProps {
  item: ArtifactRecord
  chat: IndexedChat | undefined
  className?: string
}

/** An image as a cover-cropped thumbnail; a source that cannot be shown says so in place. */
export const ItemThumb = memo(function ItemThumb({ chat, className, item }: ThumbProps) {
  const ref = useRef<HTMLSpanElement>(null)
  // A page holds up to 24 whole images: each is read when it nears the visible part of its scroller.
  const near = useSeenOnce(ref, true, THUMB_SEEN)
  const { failed, src } = useItemImageSrc(item, chat, 'automatic', near)
  // Which source failed to decode: a restored or replaced image is a different source, so it shows again.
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

interface ImageCardProps {
  item: ArtifactRecord
  chat: IndexedChat | undefined
  onOpen: (item: ArtifactRecord) => void
}

/** 1163:18113: the thumbnail, the file name, then "chat · date". */
export const ImageCard = memo(function ImageCard({ chat, item, onOpen }: ImageCardProps) {
  const drag = useLibraryDrag(item, chat)

  return (
    <div className="library-card-slot" {...drag}>
      <button className="library-card" data-library-id={item.id} onClick={() => onOpen(item)} type="button">
        <ItemThumb chat={chat} className="library-card-thumb" item={item} />
        <span className="library-card-meta">
          <span className="library-card-name">{item.label}</span>
          <span className="library-card-sub">
            {chat?.title ?? item.sessionTitle} · {formatItemTime(item.timestamp)}
          </span>
        </span>
      </button>
      <LibrarySelectBox item={item} />
    </div>
  )
})

interface ImageGridProps {
  items: readonly ArtifactRecord[]
  chats: Record<string, IndexedChat>
  onOpen: (item: ArtifactRecord) => void
}

export function ImageGrid({ chats, items, onOpen }: ImageGridProps) {
  return (
    <div className="library-grid">
      {items.map(item => (
        <div className="library-card-frame" key={item.id}>
          <ImageCard chat={chatOfItem(chats, item)} item={item} onOpen={onOpen} />
          <KeepItemMenu item={item} />
        </div>
      ))}
    </div>
  )
}

export function ItemGrid({ items, chats, onOpen }: ImageGridProps) {
  const keep = useLibraryKeepContext()

  return (
    <div className="library-grid">
      {items.map(item => {
        const chat = chatOfItem(chats, item)
        if (item.kind === 'image') {
          return (
            <div className="library-card-frame" key={item.id}>
              <ImageCard chat={chat} item={item} onOpen={onOpen} />
              <KeepItemMenu item={item} />
            </div>
          )
        }
        const card = (
          <>
            <span className="library-card-thumb flex flex-col items-center justify-center gap-2 rounded-(--portal-radius-floating) bg-(--portal-surface-control) text-muted-foreground">
              <PixelIcon className="size-8" name={item.kind === 'link' ? 'external-link' : 'file'} />
              <span className="library-tag">{itemTypeTag(item)}</span>
            </span>
            <span className="library-card-meta">
              <span className="library-card-name">{item.kind === 'link' ? <LinkName item={item} /> : item.label}</span>
              <span className="library-card-sub">
                {chat?.title ?? item.sessionTitle} · {formatItemTime(item.timestamp)}
              </span>
            </span>
          </>
        )
        return (
          <div className="library-card-frame" key={item.id}>
            {item.kind === 'link' ? (
              <ExternalLink
                className="library-card"
                href={item.href}
                onClick={() => keep?.noteOpened(item)}
                title={item.value}
              >
                {card}
              </ExternalLink>
            ) : (
              <button className="library-card" data-library-id={item.id} onClick={() => onOpen(item)} type="button">
                {card}
              </button>
            )}
            <KeepItemMenu item={item} />
          </div>
        )
      })}
    </div>
  )
}

function LinkName({ item }: { item: ArtifactRecord }) {
  const title = useLinkTitle(item.href)

  return <>{title || urlSlugTitleLabel(item.href)}</>
}

const locationHeader = (filter: ArtifactFilter, copy: LibraryCopy) =>
  filter === 'file' ? copy.columns.path : filter === 'link' ? copy.columns.url : copy.columns.location

interface ItemTableProps {
  items: readonly ArtifactRecord[]
  chats: Record<string, IndexedChat>
  filter: ArtifactFilter
  onOpen: (item: ArtifactRecord) => void
  onOpenChat: (item: ArtifactRecord) => void
  /** Attach a file row to the current unsent draft; absent = no attach action. */
  onAttach?: (item: ArtifactRecord) => void
}

/** 1163:18155: type tag, name, location (path or URL), then the chat and its date. The name opens
 *  the item (a link through the app's link rules, a file with `onOpen`); the chat cell its chat. */
interface ItemTableRowProps {
  item: ArtifactRecord
  chat: IndexedChat | undefined
  /** Below 640 the location column is hidden: a menu column carries its actions. */
  compact: boolean
  copyPathLabel: string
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
  onAttach,
  onOpen,
  onOpenChat
}: ItemTableRowProps) {
  const link = item.kind === 'link'
  const drag = useLibraryDrag(item, chat)
  const keep = useLibraryKeepContext()
  const noteOpened = () => keep?.noteOpened(item)

  return (
    <tr {...drag}>
      <td className="library-col-tag">
        <LibrarySelectBox item={item} />
        <span className="library-tag">{itemTypeTag(item)}</span>
      </td>
      <td className="library-col-name">
        {link ? (
          <ExternalLink className="library-row-open" href={item.href} onClick={noteOpened} title={item.value}>
            <LinkName item={item} />
          </ExternalLink>
        ) : (
          <button className="library-row-open" data-library-id={item.id} onClick={() => onOpen(item)} type="button">
            {item.label}
          </button>
        )}
      </td>
      <td className="library-col-location">
        <div className="flex min-w-0 items-center gap-1.5">
          <span className="min-w-0 flex-1 truncate">
            {link ? (
              <ExternalLink
                className="library-url hover:underline"
                href={item.href}
                onClick={noteOpened}
                title={item.value}
              >
                {hostPathLabel(item.value)}
              </ExternalLink>
            ) : (
              <PathText path={item.value} />
            )}
          </span>
          <CopyButton
            appearance="icon"
            buttonSize="icon-xs"
            className="shrink-0"
            label={link ? 'Copy URL' : copyPathLabel}
            text={item.value}
            title={link ? 'Copy URL' : copyPathLabel}
          />
          {!link && <ShowItemInFolder chat={chat} item={item} />}
          <ItemFileActions chat={chat} item={item} />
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

export function ItemTable({ chats, filter, items, onAttach, onOpen, onOpenChat }: ItemTableProps) {
  const copy = useLibraryCopy()
  const compact = useStore($widthClass) === 'compact'
  const { organize } = useLibraryKeepCopy()

  return (
    <PageCard className="library-table-card">
      <table className="library-table">
        <thead>
          <tr>
            <th aria-label={copy.columns.name} className="library-col-tag" />
            <th className="library-col-name">{copy.columns.name}</th>
            <th className="library-col-location">{locationHeader(filter, copy)}</th>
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
              key={item.id}
              onAttach={onAttach}
              onOpen={onOpen}
              onOpenChat={onOpenChat}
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
