import './library.css'

import { type ComponentProps, type ReactNode, useCallback, useDeferredValue, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/ui/empty-state'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { SearchField } from '@/components/ui/search-field'
import { Skeleton } from '@/components/ui/skeleton'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { isMarkdownDocumentPath } from '@/lib/media'
import { normalize } from '@/lib/text'

import {
  ARTIFACT_FILTERS,
  type ArtifactFilter,
  type ArtifactRecord,
  isMediaArtifactKind
} from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'
import { useRefreshHotkey } from '../hooks/use-refresh-hotkey'
import { useRouteEnumParam } from '../hooks/use-route-enum-param'
import { PageHeader, PageHeaderSentinel, PageStickyBar, PageTabs, usePageStickyTitle } from '../redesign/page-header'
import { PageCard, PageSection, PageSectionHeader } from '../redesign/page-section'

import { chatOfItem, downloadItem, openFileItem, openItemChat } from './library-actions'
import { ImageGrid, ItemTable, Pager, VideoGrid } from './library-collections'
import { useLibraryCopy } from './library-copy'
import { ImageLightbox, ImagePreview } from './library-image-view'
import { MarkdownPreviewView } from './library-markdown-view'
import { useItemIndex } from './use-item-index'

const MEDIA_PAGE = 24
const TABLE_PAGE = 100
/** The All view's strips (1163:17585): one row of images or videos, a short table. */
const ALL_IMAGES = 4
const ALL_ROWS = 6
/** All's table strips, each the head of its own tab. */
const TABLE_KINDS = ['file', 'link'] as const

// Filter tabs now render horizontally via Foundations 03.1 PageTabs (HADESK-265 §6).

function matches(item: ArtifactRecord, chat: IndexedChat | undefined, query: string): boolean {
  return (
    !query ||
    item.label.toLowerCase().includes(query) ||
    item.value.toLowerCase().includes(query) ||
    (chat?.title ?? item.sessionTitle).toLowerCase().includes(query)
  )
}

const isMarkdownItem = (item: ArtifactRecord) => item.kind === 'file' && isMarkdownDocumentPath(item.value)

function findPreviewMarkdown(
  preview: null | string,
  previewIndex: number,
  rows: readonly ArtifactRecord[]
): ArtifactRecord | null {
  if (preview === null || previewIndex >= 0) {
    return null
  }

  return rows.find(item => item.id === preview && isMarkdownItem(item)) ?? null
}

const isPreviewMissing = (preview: null | string, previewIndex: number, previewMarkdown: ArtifactRecord | null) =>
  preview !== null && previewIndex < 0 && previewMarkdown === null

function LibrarySkeleton({ label }: { label: string }) {
  return (
    <div aria-busy="true" aria-label={label} className="library-skeleton" role="status">
      <div className="library-grid">
        {Array.from({ length: ALL_IMAGES }, (_, index) => (
          <Skeleton className="library-skeleton-card" key={index} />
        ))}
      </div>
      <PageCard className="library-table-card">
        {Array.from({ length: ALL_ROWS }, (_, index) => (
          <div className="library-skeleton-row" key={index}>
            <Skeleton className="h-3 w-1/3" />
            <Skeleton className="ml-auto h-3 w-24" />
          </div>
        ))}
      </PageCard>
    </div>
  )
}

function SectionHead({ count, label, onViewAll }: { count: number; label: string; onViewAll: () => void }) {
  const copy = useLibraryCopy()

  return (
    <PageSectionHeader
      action={
        <Button aria-label={`${copy.viewAll}: ${label}`} onClick={onViewAll} size="sm" variant="secondary">
          {copy.viewAll}
          <PixelIcon name="chevron-right" />
        </Button>
      }
      title={
        <>
          {label} <span className="library-section-count">{count}</span>
        </>
      }
    />
  )
}

interface LibraryBodyProps {
  tab: ArtifactFilter
  images: ArtifactRecord[]
  videos: ArtifactRecord[]
  rows: ArtifactRecord[]
  chats: Record<string, IndexedChat>
  page: number
  onPage: (page: number) => void
  onTab: (tab: ArtifactFilter) => void
  onOpenImage: (item: ArtifactRecord) => void
  onOpenItem: (item: ArtifactRecord) => void
  onOpenChat: (item: ArtifactRecord) => void
}

/** The stage under the header: All's two strips, the Images grid, or the Files / Links table. */
function LibraryBody({
  chats,
  images,
  onOpenChat,
  onOpenImage,
  onOpenItem,
  onPage,
  onTab,
  page,
  rows,
  tab,
  videos
}: LibraryBodyProps) {
  const copy = useLibraryCopy()

  const table = (items: ArtifactRecord[], filter: ArtifactFilter = tab) => (
    <ItemTable chats={chats} filter={filter} items={items} onOpen={onOpenItem} onOpenChat={onOpenChat} />
  )

  const videoGrid = (items: ArtifactRecord[]) => (
    <VideoGrid chats={chats} items={items} onOpen={onOpenItem} onOpenChat={onOpenChat} />
  )

  if (tab === 'all') {
    return (
      <>
        {images.length > 0 && (
          <PageSection className="library-section">
            <SectionHead count={images.length} label={copy.tabs.image} onViewAll={() => onTab('image')} />
            <ImageGrid chats={chats} items={images.slice(0, ALL_IMAGES)} onOpen={onOpenImage} />
          </PageSection>
        )}
        {videos.length > 0 && (
          <PageSection className="library-section">
            <SectionHead count={videos.length} label={copy.tabs.video} onViewAll={() => onTab('video')} />
            {videoGrid(videos.slice(0, ALL_IMAGES))}
          </PageSection>
        )}
        {TABLE_KINDS.map(kind => {
          const kept = rows.filter(item => item.kind === kind)

          return (
            kept.length > 0 && (
              <PageSection className="library-section" key={kind}>
                <SectionHead count={kept.length} label={copy.tabs[kind]} onViewAll={() => onTab(kind)} />
                {table(kept.slice(0, ALL_ROWS), kind)}
              </PageSection>
            )
          )
        })}
      </>
    )
  }

  const list = tab === 'image' ? images : tab === 'video' ? videos : rows
  const size = isMediaArtifactKind(tab) ? MEDIA_PAGE : TABLE_PAGE
  const shown = list.slice((page - 1) * size, page * size)

  return (
    <PageSection className="library-section">
      <Pager filter={tab} onPage={onPage} page={page} pageSize={size} total={list.length} />
      {tab === 'image' ? (
        <ImageGrid chats={chats} items={shown} onOpen={onOpenImage} />
      ) : tab === 'video' ? (
        videoGrid(shown)
      ) : (
        table(shown)
      )}
    </PageSection>
  )
}

interface LibraryStateProps {
  body: ReactNode
  error: unknown
  loading: boolean
  /** The search that found nothing ('' when none is typed). */
  noMatches: string
  shown: number
  onRetry: () => void
}

/** What the stage shows under its header: the error (over whatever was found before), the first
 *  load's skeleton, an empty or no-match state, or the items. */
function LibraryState({ body, error, loading, noMatches, onRetry, shown }: LibraryStateProps) {
  const copy = useLibraryCopy()

  return (
    <>
      {Boolean(error) && (
        <div role="alert">
          <EmptyState
            action={
              <Button onClick={onRetry} variant="secondary">
                {copy.retry}
              </Button>
            }
            description={copy.errorDescription}
            title={copy.errorTitle}
          />
        </div>
      )}
      {loading ? (
        <LibrarySkeleton label={copy.loading} />
      ) : shown > 0 ? (
        body
      ) : (
        !error &&
        (noMatches ? (
          <EmptyState description={copy.noMatchesDescription(noMatches)} title={copy.noMatchesTitle} />
        ) : (
          <EmptyState description={copy.emptyDescription} title={copy.emptyTitle} />
        ))
      )}
    </>
  )
}

/** The redesign's Library (Figma 1163:17584): the page panel with the kinds and their counts, the
 *  stage with the current kind, an image's preview on the stage and its full-window view. It paints
 *  from the shared item index (store/item-index.ts), so a revisit shows the last list at once. */
export function LibraryPage(props: ComponentProps<'section'>) {
  const { t } = useI18n()
  const copy = useLibraryCopy()
  const navigate = useNavigate()
  const index = useItemIndex()
  const [tab, setTab] = useRouteEnumParam('tab', ARTIFACT_FILTERS, 'all')
  const [queries, setQueries] = useState<Record<ArtifactFilter, string>>({
    all: '',
    image: '',
    video: '',
    file: '',
    link: ''
  })
  const [pages, setPages] = useState<Record<ArtifactFilter, number>>({
    all: 1,
    image: 1,
    video: 1,
    file: 1,
    link: 1
  })
  const [preview, setPreview] = useState<null | string>(null)
  const [lightbox, setLightbox] = useState(false)
  const [scrollNode, setScrollNode] = useState<HTMLDivElement | null>(null)
  const [sentinelNode, setSentinelNode] = useState<HTMLDivElement | null>(null)
  const stickyPinned = usePageStickyTitle(scrollNode, sentinelNode)
  const searchRef = useRef<HTMLInputElement>(null)
  const enlargeRef = useRef<HTMLButtonElement>(null)
  // What opened the preview: its focus returns there when the preview closes.
  const openerRef = useRef<HTMLElement | null>(null)
  const { chats, items } = index

  useRefreshHotkey(() => void index.refresh())

  const deferredQuery = useDeferredValue(queries[tab])
  const query = normalize(deferredQuery)

  const { images, rows, videos } = useMemo(() => {
    const kept = items.filter(
      item => (tab === 'all' || item.kind === tab) && matches(item, chatOfItem(chats, item), query)
    )

    return {
      images: kept.filter(item => item.kind === 'image'),
      videos: kept.filter(item => item.kind === 'video'),
      rows: kept.filter(item => !isMediaArtifactKind(item.kind))
    }
  }, [chats, items, query, tab])

  const counts = useMemo(() => {
    const count = (kind: ArtifactFilter) =>
      kind === 'all' ? items.length : items.filter(item => item.kind === kind).length

    return Object.fromEntries(ARTIFACT_FILTERS.map(kind => [kind, count(kind)])) as Record<ArtifactFilter, number>
  }, [items])

  const pageCount = Math.max(
    1,
    tab === 'image' || tab === 'video'
      ? Math.ceil((tab === 'image' ? images : videos).length / MEDIA_PAGE)
      : Math.ceil(rows.length / TABLE_PAGE)
  )

  const page = Math.min(pages[tab], pageCount)
  const previewIndex = preview ? images.findIndex(item => item.id === preview) : -1

  // The full-window view lives inside a preview: closing the preview closes it too.
  const closePreview = useCallback(() => {
    setPreview(null)
    setLightbox(false)
    const opener = openerRef.current
    openerRef.current = null

    // The row that opened it is gone with the preview: the search field is the page's fallback.
    requestAnimationFrame(() => {
      if (opener?.isConnected) {
        opener.focus()

        return
      }

      searchRef.current?.focus()
    })
  }, [])

  const openPreview = useCallback((item: ArtifactRecord) => {
    openerRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null
    setPreview(item.id)
  }, [])

  const previewMarkdown = findPreviewMarkdown(preview, previewIndex, rows)

  // The previewed item left the list (a refresh dropped its chat): close it here, so neither view
  // reopens by itself should the item come back.
  if (isPreviewMissing(preview, previewIndex, previewMarkdown)) {
    closePreview()
  }
  const selectTab = useCallback(
    (next: ArtifactFilter) => {
      closePreview()
      setTab(next)
    },
    [closePreview, setTab]
  )

  const openChat = useCallback(
    (item: ArtifactRecord) => openItemChat(item, chatOfItem(chats, item), navigate),
    [chats, navigate]
  )

  const download = useCallback((item: ArtifactRecord) => void downloadItem(item, chatOfItem(chats, item)), [chats])

  const openFileExternal = useCallback(
    (item: ArtifactRecord) => void openFileItem(item, chatOfItem(chats, item)),
    [chats]
  )
  const openItem = useCallback(
    (item: ArtifactRecord) => {
      if (isMarkdownItem(item)) {
        openPreview(item)

        return
      }

      void openFileItem(item, chatOfItem(chats, item))
    },
    [chats, openPreview]
  )

  const loading = items.length === 0 && (index.checkedAt === null || index.refreshing) && !index.error
  const refresh = (
    <Tip label={index.refreshing ? copy.refreshing : copy.refresh}>
      <Button
        aria-label={index.refreshing ? copy.refreshing : copy.refresh}
        className="library-refresh"
        data-busy={index.refreshing || undefined}
        disabled={index.refreshing}
        onClick={() => void index.refresh()}
        size="icon"
        variant="secondary"
      >
        <PixelIcon name={index.refreshing ? 'loader' : 'refresh'} />
      </Button>
    </Tip>
  )

  const search = (
    <SearchField
      aria-label={copy.search[tab]}
      containerClassName="library-search"
      escapeClears
      inputRef={searchRef}
      onChange={value => {
        setQueries(current => ({ ...current, [tab]: value }))
        setPages(current => ({ ...current, [tab]: 1 }))
      }}
      placeholder={copy.search[tab]}
      value={queries[tab]}
      variant="box"
    />
  )

  const body = (
    <LibraryBody
      chats={chats}
      images={images}
      onOpenChat={openChat}
      onOpenImage={openPreview}
      onOpenItem={openItem}
      onPage={next => setPages(current => ({ ...current, [tab]: next }))}
      onTab={selectTab}
      page={page}
      rows={rows}
      tab={tab}
      videos={videos}
    />
  )

  const viewImage =
    previewIndex >= 0 ? { chats, index: previewIndex, items: images, onDownload: download, onOpenChat: openChat } : null

  const tabItems = useMemo(
    () =>
      ARTIFACT_FILTERS.map(kind => ({
        id: kind,
        label: copy.tabs[kind],
        meta: loading ? null : counts[kind]
      })),
    [copy.tabs, counts, loading]
  )

  return (
    <section {...props} aria-label={t.simplifiedAgents.library} className="library-page" data-page-surface="">
      <div className="library-stage page-stage" data-scrolls="" ref={setScrollNode}>
        {viewImage ? (
          <ImagePreview
            {...viewImage}
            backLabel={copy.tabs[tab]}
            enlargeRef={enlargeRef}
            onBack={closePreview}
            onEnlarge={() => setLightbox(true)}
            onIndex={next => setPreview(images[next]?.id ?? null)}
          />
        ) : previewMarkdown ? (
          <MarkdownPreviewView
            backLabel={copy.tabs[tab]}
            chats={chats}
            item={previewMarkdown}
            key={previewMarkdown.id}
            onBack={closePreview}
            onDownload={download}
            onOpenChat={openChat}
            onOpenExternal={openFileExternal}
          />
        ) : (
          <>
            <PageHeader description={t.pageDescriptions.library} title={t.simplifiedAgents.library} />
            <PageHeaderSentinel ref={setSentinelNode} />
            <PageStickyBar
              showTitle={stickyPinned}
              tabs={
                <PageTabs
                  label={t.simplifiedAgents.library}
                  onChange={id => selectTab(id as ArtifactFilter)}
                  tabs={tabItems}
                  value={tab}
                />
              }
              title={t.simplifiedAgents.library}
            >
              {search}
              {refresh}
            </PageStickyBar>
            <LibraryState
              body={body}
              error={index.error}
              loading={loading}
              noMatches={query ? queries[tab] : ''}
              onRetry={() => void index.refresh()}
              shown={images.length + videos.length + rows.length}
            />
          </>
        )}
      </div>

      {viewImage && lightbox && (
        <ImageLightbox
          {...viewImage}
          onClose={() => setLightbox(false)}
          onIndex={next => setPreview(images[next]?.id ?? null)}
          returnFocus={enlargeRef}
        />
      )}
    </section>
  )
}
