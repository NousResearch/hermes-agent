import './library.css'

import { useStore } from '@nanostores/react'
import {
  type ComponentProps,
  type ReactNode,
  useCallback,
  useDeferredValue,
  useEffect,
  useMemo,
  useRef,
  useState
} from 'react'
import { useLocation, useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/ui/empty-state'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { SearchField } from '@/components/ui/search-field'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Skeleton } from '@/components/ui/skeleton'
import { Switch } from '@/components/ui/switch'
import { Tip } from '@/components/ui/tooltip'
import { translateNow, useI18n } from '@/i18n'
import { isMarkdownDocumentPath } from '@/lib/media'
import { normalize } from '@/lib/text'
import { $indexUploads, setIndexUploads } from '@/store/item-index'

import {
  ARTIFACT_FILTERS,
  ARTIFACT_FORMAT_FILTERS,
  ARTIFACT_ORIGIN_FILTERS,
  type ArtifactFilter,
  type ArtifactFormatFilter,
  type ArtifactOriginFilter,
  type ArtifactRecord,
  matchesArtifactFacets
} from '../artifacts/artifact-utils'
import { BriefingsStrip, openBriefingEdition } from '../artifacts/briefings-strip'
import type { IndexedChat } from '../artifacts/item-index-snapshot'
import { useRefreshHotkey } from '../hooks/use-refresh-hotkey'
import { useRouteEnumParam } from '../hooks/use-route-enum-param'
import { PageHeader, PageHeaderSentinel, PageStickyBar, PageTabs, usePageStickyTitle } from '../redesign/page-header'
import { PageCard, PageSection, PageSectionHeader } from '../redesign/page-section'

import { chatOfItem, downloadItem, openFileItem, openItemChat } from './library-actions'
import { ImageGrid, ItemTable, Pager } from './library-collections'
import { useLibraryCopy } from './library-copy'
import { ImageLightbox, ImagePreview } from './library-image-view'
import { type MachineLabel, useMachineLabel } from './library-machines'
import { MarkdownPreviewView } from './library-markdown-view'
import { $itemIndexScope, useItemIndex } from './use-item-index'

const IMAGE_PAGE = 24
const TABLE_PAGE = 100
/** The All view's strips (1163:17585): one row of images, a short table. */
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
  rows: ArtifactRecord[]
  chats: Record<string, IndexedChat>
  machine: MachineLabel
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
  machine,
  onOpenChat,
  onOpenImage,
  onOpenItem,
  onPage,
  onTab,
  page,
  rows,
  tab
}: LibraryBodyProps) {
  const copy = useLibraryCopy()

  const table = (items: ArtifactRecord[], filter: ArtifactFilter = tab) => (
    <ItemTable
      chats={chats}
      filter={filter}
      items={items}
      machine={machine}
      onOpen={onOpenItem}
      onOpenChat={onOpenChat}
    />
  )

  if (tab === 'all') {
    return (
      <>
        {images.length > 0 && (
          <PageSection className="library-section">
            <SectionHead count={images.length} label={copy.tabs.image} onViewAll={() => onTab('image')} />
            <ImageGrid chats={chats} items={images.slice(0, ALL_IMAGES)} machine={machine} onOpen={onOpenImage} />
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

  const list = tab === 'image' ? images : rows
  const size = tab === 'image' ? IMAGE_PAGE : TABLE_PAGE
  const shown = list.slice((page - 1) * size, page * size)

  return (
    <PageSection className="library-section">
      <Pager filter={tab} onPage={onPage} page={page} pageSize={size} total={list.length} />
      {tab === 'image' ? <ImageGrid chats={chats} items={shown} machine={machine} onOpen={onOpenImage} /> : table(shown)}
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

function showBriefings(tab: ArtifactFilter, query: string): boolean {
  return (tab === 'all' || tab === 'file') && !query
}

/** The redesign's Library (Figma 1163:17584): the page panel with the kinds and their counts, the
 *  stage with the current kind, an image's preview on the stage and its full-window view. It paints
 *  from the shared item index (store/item-index.ts), so a revisit shows the last list at once. */
export function LibraryPage(props: ComponentProps<'section'>) {
  const { t } = useI18n()
  const copy = useLibraryCopy()
  const navigate = useNavigate()
  const [tab, setTab] = useRouteEnumParam('tab', ARTIFACT_FILTERS, 'all')
  const [queries, setQueries] = useState<Record<ArtifactFilter, string>>({ all: '', image: '', file: '', link: '' })
  const [pages, setPages] = useState<Record<ArtifactFilter, number>>({ all: 1, image: 1, file: 1, link: 1 })
  const [preview, setPreview] = useState<null | string>(null)
  const [lightbox, setLightbox] = useState(false)
  const [scrollNode, setScrollNode] = useState<HTMLDivElement | null>(null)
  const [sentinelNode, setSentinelNode] = useState<HTMLDivElement | null>(null)
  const stickyPinned = usePageStickyTitle(scrollNode, sentinelNode)
  const searchRef = useRef<HTMLInputElement>(null)
  const enlargeRef = useRef<HTMLButtonElement>(null)
  // What opened the preview: its focus returns there when the preview closes.
  const openerRef = useRef<HTMLElement | null>(null)
  // Origin defaults to agent output, so uploads appear only when asked for.
  const [routeOrigin, setOrigin] = useRouteEnumParam('origin', ARTIFACT_ORIGIN_FILTERS, 'generated')
  // Uploads are indexed only once the user opts in; until then the only origin is agent output.
  const uploadsOn = useStore($indexUploads)
  const origin: ArtifactOriginFilter = uploadsOn ? routeOrigin : 'generated'
  // One row per file within the picked origin: an upload never hides output at the same path.
  const index = useItemIndex({ origin })
  const [format, setFormat] = useRouteEnumParam('format', ARTIFACT_FORMAT_FILTERS, 'any')
  const { chats } = index
  const machine = useMachineLabel(chats)
  const { hash, pathname, search: routeSearch } = useLocation()

  // Another machine or profile is another list: its facets, searches, pages and preview start over
  // instead of narrowing the new list by what was picked on the old one.
  useEffect(
    () =>
      $itemIndexScope.listen(() => {
        const params = new URLSearchParams(routeSearch)

        if (params.has('origin') || params.has('format')) {
          params.delete('origin')
          params.delete('format')
          const qs = params.toString()
          void navigate({ hash, pathname, search: qs ? `?${qs}` : '' }, { replace: true })
        }

        setQueries({ all: '', image: '', file: '', link: '' })
        setPages({ all: 1, image: 1, file: 1, link: 1 })
        setPreview(null)
        setLightbox(false)
      }),
    [hash, navigate, pathname, routeSearch]
  )

  const items = useMemo(
    () => index.items.filter(item => matchesArtifactFacets(item, origin, format)),
    [format, index.items, origin]
  )

  useRefreshHotkey(() => void index.refresh())

  const deferredQuery = useDeferredValue(queries[tab])
  const query = normalize(deferredQuery)

  const { images, rows } = useMemo(() => {
    const kept = items.filter(
      item => (tab === 'all' || item.kind === tab) && matches(item, chatOfItem(chats, item), query)
    )

    return { images: kept.filter(item => item.kind === 'image'), rows: kept.filter(item => item.kind !== 'image') }
  }, [chats, items, query, tab])

  const counts = useMemo(() => {
    const count = (kind: ArtifactFilter) =>
      kind === 'all' ? items.length : items.filter(item => item.kind === kind).length

    return Object.fromEntries(ARTIFACT_FILTERS.map(kind => [kind, count(kind)])) as Record<ArtifactFilter, number>
  }, [items])

  const pageCount = Math.max(
    1,
    Math.ceil((tab === 'image' ? images : rows).length / (tab === 'image' ? IMAGE_PAGE : TABLE_PAGE))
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

  // A briefing opens through the machine and profile that own its chat; a Markdown edition previews here.
  const briefingItems = useMemo(
    () =>
      items.map(item => {
        if (!item.report) {
          return item
        }

        const connectionId = item.connectionId
        const owner = connectionId ? undefined : chatOfItem(chats, item)?.connectionId

        return owner ? { ...item, connectionId: owner } : item
      }),
    [chats, items]
  )

  const openBriefing = useCallback(
    async (item: ArtifactRecord) => {
      if (isMarkdownItem(item)) {
        openPreview(item)

        return true
      }

      return openBriefingEdition(item, translateNow('artifacts.openFailed'))
    },
    [openPreview]
  )

  const loading = index.items.length === 0 && (index.checkedAt === null || index.refreshing) && !index.error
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

  const facets = (
    <>
      <label className="library-uploads-toggle">
        <Switch aria-label={copy.indexUploads} checked={uploadsOn} onCheckedChange={setIndexUploads} />
        <span>{copy.indexUploads}</span>
      </label>
      <Select
        onValueChange={value => {
          setOrigin(value as ArtifactOriginFilter)
          setPages({ all: 1, image: 1, file: 1, link: 1 })
        }}
        value={origin}
      >
        <SelectTrigger aria-label={copy.originLabel} className="library-facet" disabled={!uploadsOn} size="sm">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {ARTIFACT_ORIGIN_FILTERS.filter(id => uploadsOn || id === 'generated').map(id => (
            <SelectItem key={id} value={id}>
              {copy.origins[id]}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      <Select
        onValueChange={value => {
          setFormat(value as ArtifactFormatFilter)
          setPages({ all: 1, image: 1, file: 1, link: 1 })
        }}
        value={format}
      >
        <SelectTrigger aria-label={copy.formatLabel} className="library-facet" size="sm">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {ARTIFACT_FORMAT_FILTERS.map(id => (
            <SelectItem key={id} value={id}>
              {copy.formats[id]}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </>
  )

  // Briefing series sit above All and Files, built from the same facet-filtered rows, so a picked
  // format or origin narrows them too; a search shows plain matches instead.
  const briefings = showBriefings(tab, query) && (
    <BriefingsStrip
      artifacts={briefingItems}
      className="library-section"
      machine={machine}
      onOpen={openBriefing}
    />
  )

  const body = (
    <>
      {briefings}
      <LibraryBody
        chats={chats}
        images={images}
        machine={machine}
        onOpenChat={openChat}
        onOpenImage={openPreview}
        onOpenItem={openItem}
        onPage={next => setPages(current => ({ ...current, [tab]: next }))}
        onTab={selectTab}
        page={page}
        rows={rows}
        tab={tab}
      />
    </>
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
            {/* The tab bar keeps row 1 to itself; search, the upload switch, both facets and
                Refresh share the bar's wrapping second row, so translated labels and compact
                widths wrap the tools instead of crushing the search or pushing Refresh off-page. */}
            <PageStickyBar
              secondary={
                <div className="portal-page-sticky-controls portal-page-sticky-controls-secondary library-tools">
                  {search}
                  {facets}
                  {refresh}
                </div>
              }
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
            />
            <LibraryState
              body={body}
              error={index.error}
              loading={loading}
              noMatches={query ? queries[tab] : ''}
              onRetry={() => void index.refresh()}
              shown={images.length + rows.length}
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
