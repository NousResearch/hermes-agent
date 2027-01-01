import './library.css'

import { useStore } from '@nanostores/react'
import {
  type ComponentProps,
  type ReactNode,
  useCallback,
  useDeferredValue,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState
} from 'react'
import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/ui/empty-state'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { SearchField } from '@/components/ui/search-field'
import { Skeleton } from '@/components/ui/skeleton'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { CachedLinkTitlesOnly } from '@/lib/external-link'
import { normalize } from '@/lib/text'
import { $artifactIgnoreRules } from '@/store/artifact-ignore'
import type { SavedSearch } from '@/store/library-keep'

import { ARTIFACT_FILTERS, type ArtifactFilter, type ArtifactRecord } from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'
import { useRefreshHotkey } from '../hooks/use-refresh-hotkey'
import { useRouteEnumParam } from '../hooks/use-route-enum-param'
import { PageHeader, PageHeaderSentinel, PageStickyBar, PageTabs, usePageStickyTitle } from '../redesign/page-header'
import { PageCard, PageSection, PageSectionHeader } from '../redesign/page-section'

import { ItemSourceDialog } from './item-source-dialog'
import { chatOfItem, downloadItem, openFileItem, openItemChat } from './library-actions'
import { attachLibraryItemToDraft } from './library-attach'
import {
  activeFilters,
  browseChatsFor,
  browseItems,
  browseScope,
  bulkBrowse,
  chatsWithoutHidden,
  initialBrowse,
  LibraryBrowse,
  type LibraryView,
  reconcileBrowse,
  scopedChats
} from './library-browse'
import { ImageGrid, ItemGrid, ItemTable, Pager } from './library-collections'
import { useLibraryCopy } from './library-copy'
import { filePreviewKind } from './library-file-kind'
import { LibraryHistory } from './library-history'
import { forgetImageReads } from './library-image-reads'
import { ItemPreview, usePreviewedItem } from './library-item-preview'
import { CollectionDialog, KeepEmptyState, KeepViewBar, SavedMenu } from './library-keep'
import { useLibraryPreviewCopy } from './library-preview-copy'
import { usePreviewBeside } from './library-preview-parts'
import { LibrarySelectionScope, useLibrarySelection } from './library-selection'
import { LibraryTextResults, textHitKey } from './library-text-results'
import { useItemIndex } from './use-item-index'
import { LibraryKeepContext, useLibraryKeep } from './use-library-keep'
import { useLibraryTextSearch } from './use-library-text-search'

const IMAGE_PAGE = 24
const TABLE_PAGE = 100
/** The All view's strips (1163:17585): one row of images, a short table. */
const ALL_IMAGES = 4
const ALL_ROWS = 6
/** All's table strips, each the head of its own tab. */
const TABLE_KINDS = ['file', 'link'] as const
/** The tabs that list a passage found inside a file: elsewhere a hit cannot stand in for "no matches". */
const INSIDE_TABS: Partial<Record<ArtifactFilter, true>> = { all: true, file: true }

// Filter tabs now render horizontally via Foundations 03.1 PageTabs (HADESK-265 §6).

function matches(item: ArtifactRecord, chat: IndexedChat | undefined, query: string): boolean {
  return (
    !query ||
    item.label.toLowerCase().includes(query) ||
    item.value.toLowerCase().includes(query) ||
    (chat?.title ?? item.sessionTitle).toLowerCase().includes(query)
  )
}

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

function pageSize(view: LibraryView, tab: ArtifactFilter) {
  return view === 'grid' || (view === 'grouped' && tab === 'image') ? IMAGE_PAGE : TABLE_PAGE
}

interface LibraryBodyProps {
  view: LibraryView
  results: ArtifactRecord[]
  tab: ArtifactFilter
  images: ArtifactRecord[]
  rows: ArtifactRecord[]
  chats: Record<string, IndexedChat>
  page: number
  onPage: (page: number) => void
  onTab: (tab: ArtifactFilter) => void
  onOpenImage: (item: ArtifactRecord) => void
  onOpenItem: (item: ArtifactRecord) => void
  onOpenChat: (item: ArtifactRecord) => void
  onAttach: (item: ArtifactRecord) => void
}

/** The stage under the header: All's two strips, the Images grid, or the Files / Links table. */
function LibraryBody({
  view,
  results,
  chats,
  images,
  onAttach,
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

  const table = (items: ArtifactRecord[], onOpen = onOpenItem, filter: ArtifactFilter = tab) => (
    <ItemTable
      chats={chats}
      filter={filter}
      items={items}
      onAttach={onAttach}
      onOpen={onOpen}
      onOpenChat={onOpenChat}
    />
  )

  if (view === 'grouped' && tab === 'all') {
    return (
      <>
        {images.length > 0 && (
          <PageSection className="library-section">
            <SectionHead count={images.length} label={copy.tabs.image} onViewAll={() => onTab('image')} />
            <ImageGrid chats={chats} items={images.slice(0, ALL_IMAGES)} onOpen={onOpenImage} />
          </PageSection>
        )}
        {TABLE_KINDS.map(kind => {
          const kept = rows.filter(item => item.kind === kind)

          return (
            kept.length > 0 && (
              <PageSection className="library-section" key={kind}>
                <SectionHead count={kept.length} label={copy.tabs[kind]} onViewAll={() => onTab(kind)} />
                {table(kept.slice(0, ALL_ROWS), onOpenItem, kind)}
              </PageSection>
            )
          )
        })}
      </>
    )
  }

  const size = pageSize(view, tab)
  const shown = results.slice((page - 1) * size, page * size)
  const open = (item: ArtifactRecord) => (item.kind === 'image' ? onOpenImage(item) : onOpenItem(item))

  return (
    <PageSection className="library-section">
      <Pager filter={tab} onPage={onPage} page={page} pageSize={size} total={results.length} />
      {view === 'grid' ? (
        <ItemGrid chats={chats} items={shown} onOpen={open} />
      ) : view === 'grouped' && tab === 'image' ? (
        <ImageGrid chats={chats} items={shown} onOpen={onOpenImage} />
      ) : (
        table(shown, open)
      )}
    </PageSection>
  )
}

interface LibraryStateProps {
  filtered: boolean
  body: ReactNode
  error: unknown
  /** The shown kind's items the index holds, hidden ones included. */
  indexed: number
  /** The shown kind's items the view's list names, hidden ones included. */
  listed: number
  loading: boolean
  /** The search that found nothing ('' when none is typed). */
  noMatches: string
  /** Search inside files found some, so "no matches" would be wrong. */
  foundInside: boolean
  shown: number
  tab: ArtifactFilter
  onRetry: () => void
}

/** What the stage shows under its header: the error (over whatever was found before), the first
 *  load's skeleton, an empty or no-match state, or the items. */
function LibraryState({
  body,
  error,
  filtered,
  foundInside,
  indexed,
  listed,
  loading,
  noMatches,
  onRetry,
  shown,
  tab
}: LibraryStateProps) {
  const { t } = useI18n()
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
        !foundInside &&
        (filtered ? (
          <EmptyState description={t.catalog.tryAnother} title={copy.noMatchesTitle} />
        ) : noMatches ? (
          <EmptyState description={copy.noMatchesDescription(noMatches)} title={copy.noMatchesTitle} />
        ) : (
          <KeepEmptyState
            fallback={<EmptyState description={copy.emptyDescription} title={copy.emptyTitle} />}
            indexed={indexed}
            listed={listed}
            tab={tab}
          />
        ))
      )}
    </>
  )
}

/** Whether the open preview still names an item the view lists or a chat still holds. */
function previewStillListed(
  preview: null | string,
  items: readonly ArtifactRecord[],
  chats: Record<string, IndexedChat>,
  keyOf: (item: ArtifactRecord) => string
) {
  return (
    preview === null ||
    items.some(item => keyOf(item) === preview) ||
    Object.values(chats).some(chat => chat.items.some(item => keyOf(item) === preview))
  )
}

function previewContainer(beside: boolean, label: string) {
  return beside
    ? { 'aria-label': label, className: 'library-pane', role: 'complementary' }
    : { className: 'library-stage page-stage', 'data-scrolls': '' }
}

/** The redesign's Library (Figma 1163:17584): the page panel with the kinds and their counts, the
 *  stage with the current kind, an image's preview on the stage and its full-window view. It paints
 *  from the shared item index (store/item-index.ts), so a revisit shows the last list at once. */
export function LibraryPage(props: ComponentProps<'section'>) {
  const { t } = useI18n()
  const copy = useLibraryCopy()
  const previewCopy = useLibraryPreviewCopy()
  const navigate = useNavigate()
  const ignore = useStore($artifactIgnoreRules)
  const index = useItemIndex()
  const [tab, setTab] = useRouteEnumParam('tab', ARTIFACT_FILTERS, 'all')
  const [searchText, setSearchText] = useState('')
  const [pages, setPages] = useState<Record<ArtifactFilter, number>>({ all: 1, image: 1, file: 1, link: 1 })
  const [preview, setPreview] = useState<null | string>(null)
  const [scrollNode, setScrollNode] = useState<HTMLDivElement | null>(null)
  const [sentinelNode, setSentinelNode] = useState<HTMLDivElement | null>(null)
  const stickyPinned = usePageStickyTitle(scrollNode, sentinelNode)
  const searchRef = useRef<HTMLInputElement>(null)
  // Where the list was when the preview opened: it returns there when the preview closes.
  const returnTo = useRef<{ id: string; top: number } | null>(null)
  const { chats, context: keep, items, kinds, missing } = useLibraryKeep(index, searchRef)
  const { noteOpened, setView } = keep
  const [browse, setBrowse] = useState(initialBrowse)
  // A source filter must not rebuild the list from the chats' own items: that would drop the saved
  // list's rules. Scope each chat to the view's items, including older saved ones it no longer lists.
  const viewChats = useMemo(() => scopedChats(items, chats), [chats, items])
  // Everything keeps every source's own mention; a saved list scopes the chats to its own items.
  const allChats = useMemo(() => chatsWithoutHidden(chats, keep.keep.hidden), [chats, keep.keep.hidden])
  const browseChats = browseChatsFor(keep.view, allChats, viewChats)
  // A refresh can drop the agent, machine, or chat a filter named; set it aside then.
  const filters = reconcileBrowse(browseChats, browse)
  const ordered = useMemo(() => browseItems(items, browseChats, filters, ignore), [browseChats, filters, ignore, items])
  const selection = useLibrarySelection(items, chats)
  const checkIndex = index.refresh

  // The browse filters decide which files a search may read; its sort is only a display order, so
  // the newest files are still the ones the 200-file cap keeps.
  const searchable = useMemo(
    () => (filters.sort === 'newest' ? ordered : [...ordered].sort((a, b) => b.timestamp - a.timestamp)),
    [filters.sort, ordered]
  )

  const typed = useDeferredValue(searchText).trim()
  const query = normalize(typed)
  const inside = useLibraryTextSearch(searchable, chats, typed, browseScope(filters))

  const refreshItems = useCallback(() => {
    inside.clear()
    forgetImageReads()

    return checkIndex()
  }, [checkIndex, inside])

  useEffect(() => forgetImageReads, [])
  useRefreshHotkey(() => void refreshItems())

  const { images, rows, counts, results } = useMemo(() => {
    const counts = { all: 0, image: 0, file: 0, link: 0 }
    const images: ArtifactRecord[] = []
    const rows: ArtifactRecord[] = []
    const results: ArtifactRecord[] = []

    for (const item of ordered) {
      if (!matches(item, chatOfItem(chats, item), query)) {
        continue
      }

      counts.all++
      counts[item.kind]++
      if (tab === 'all' || tab === item.kind) {
        results.push(item)
        const list = item.kind === 'image' ? images : rows
        list.push(item)
      }
    }

    return { images, rows, counts, results }
  }, [chats, ordered, query, tab])

  const pageCount = Math.max(1, Math.ceil(results.length / pageSize(filters.view, tab)))

  const indexed = useMemo(() => {
    const perKind: Record<ArtifactFilter, number> = { all: index.items.length, image: 0, file: 0, link: 0 }

    for (const item of index.items) {
      perKind[item.kind]++
    }

    return perKind
  }, [index.items])

  const page = Math.min(pages[tab], pageCount)

  // A file found by its text need not match the search by name, so it can be missing from `rows`.
  const foundFiles = useMemo(() => inside.scan?.hits.map(hit => hit.item) ?? [], [inside.scan])

  // The machine and profile each item came from: a chat copied to another one names the same file,
  // and id, twice.
  const machineOf = useMemo(() => {
    const machine = new Map<ArtifactRecord, string>()

    for (const chat of Object.values(chats)) {
      for (const item of chat.items) {
        machine.set(item, `${chat.connectionId ?? ''}\n${chat.profile}`)
      }
    }

    return machine
  }, [chats])
  // A refresh replaces the records in `chats`, while a hit keeps the one it was found on; the hit's
  // own owner keeps the two spelling the same file.
  const hitOwner = useMemo(() => {
    const machine = new Map<ArtifactRecord, string>()

    for (const hit of inside.scan?.hits ?? []) {
      machine.set(hit.item, `${hit.machine}\n${hit.profile}`)
    }

    return machine
  }, [inside.scan])
  const itemKey = useCallback(
    (item: ArtifactRecord) => `${machineOf.get(item) ?? hitOwner.get(item) ?? ''}\n${item.id}`,
    [hitOwner, machineOf]
  )

  const previewed = usePreviewedItem(preview, images, rows, foundFiles, itemKey)
  const beside = usePreviewBeside() && previewed !== null

  const closePreview = useCallback(() => {
    setPreview(null)
  }, [])

  const openPreview = useCallback(
    (item: ArtifactRecord, returnId = item.id) => {
      returnTo.current = { id: returnId, top: scrollNode?.scrollTop ?? 0 }
      setPreview(itemKey(item))
      noteOpened(item)
    },
    [itemKey, noteOpened, scrollNode]
  )

  // Stepping through the preview remembers each opened item too.
  const stepPreview = useCallback(
    (item: ArtifactRecord) => {
      setPreview(itemKey(item))
      noteOpened(item)
    },
    [itemKey, noteOpened]
  )

  // The previewed item left the Library (a refresh dropped its chat): close it here, so neither view
  // reopens by itself should the item come back. Ask the chats, not `items`: that list keeps only the
  // newest mention of a repeated file, while a filtered source lists its own older mention.
  const stillIndexed = previewStillListed(preview, items, chats, itemKey)

  if (!stillIndexed) {
    closePreview()
  }

  const selectTab = useCallback(
    (next: ArtifactFilter) => {
      closePreview()
      setTab(next)
    },
    [closePreview, setTab]
  )

  // Opening a preview replaces the list (unless it sits beside it), so its stage starts at the top;
  // closing it puts the list back where it was and focuses what opened the preview.
  useLayoutEffect(() => {
    if (!scrollNode) {
      return
    }

    if (preview !== null) {
      if (!beside) {
        scrollNode.scrollTop = 0
      }

      return
    }

    const saved = returnTo.current

    if (!saved) {
      return
    }

    returnTo.current = null
    scrollNode.scrollTop = saved.top

    // A search beside the open preview dropped its item: the typing goes on.
    if (document.activeElement === searchRef.current) {
      return
    }

    const opener = Array.from(scrollNode.querySelectorAll<HTMLElement>('[data-library-id]')).find(
      node => node.dataset.libraryId === saved.id
    )

    if (opener) {
      opener.focus({ preventScroll: true })
    } else {
      searchRef.current?.focus()
    }
  }, [beside, preview, scrollNode])

  const openSearch = useCallback(
    ({ browse: saved, query: text, tab, view }: SavedSearch) => {
      closePreview()
      setView(view)
      setBrowse(saved)
      setTab(tab)
      setSearchText(text)
      setPages({ all: 1, image: 1, file: 1, link: 1 })
    },
    [setTab, closePreview, setView]
  )

  const openChat = useCallback(
    (item: ArtifactRecord) => openItemChat(item, chatOfItem(chats, item), navigate),
    [chats, navigate]
  )

  const download = useCallback((item: ArtifactRecord) => void downloadItem(item, chatOfItem(chats, item)), [chats])

  const attach = useCallback(
    (item: ArtifactRecord) => void attachLibraryItemToDraft(item, chatOfItem(chats, item)),
    [chats]
  )

  const openFileExternal = useCallback(
    (item: ArtifactRecord) => void openFileItem(item, chatOfItem(chats, item)),
    [chats]
  )
  const openItem = useCallback(
    (item: ArtifactRecord, returnId?: string) => {
      if (filePreviewKind(item)) {
        openPreview(item, returnId)

        return
      }

      noteOpened(item)
      void openFileItem(item, chatOfItem(chats, item))
    },
    [chats, noteOpened, openPreview]
  )

  // An item picked in another's details: list its own kind unfiltered, so its preview has a place.
  const openRelated = useCallback(
    (item: ArtifactRecord) => {
      const listed = items.find(entry => entry.id === item.id)

      if (!listed || (item.kind !== 'image' && !filePreviewKind(item))) {
        void openFileItem(item, chatOfItem(chats, item))

        return
      }

      setSearchText('')
      setBrowse(current => ({ ...current, chat: '', connection: '', days: '', profile: '' }))
      selectTab(tab === 'all' ? tab : item.kind)
      openPreview(listed)
    },
    [chats, items, openPreview, selectTab, tab]
  )

  const loading = items.length === 0 && (index.checkedAt === null || index.refreshing) && !index.error
  const refresh = (
    <Tip label={index.refreshing ? copy.refreshing : copy.refresh}>
      <Button
        aria-label={index.refreshing ? copy.refreshing : copy.refresh}
        className="library-refresh"
        data-busy={index.refreshing || undefined}
        disabled={index.refreshing}
        onClick={() => void refreshItems()}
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
        // A preview this list no longer shows must not come back with the next search.
        setPreview(null)
        setSearchText(value)
        setPages({ all: 1, image: 1, file: 1, link: 1 })
      }}
      placeholder={copy.search[tab]}
      value={searchText}
      variant="box"
    />
  )

  const body = (
    <CachedLinkTitlesOnly.Provider
      value={bulkBrowse(filters)}
    >
      <LibrarySelectionScope selection={selection}>
        <LibraryBody
          chats={chats}
          images={images}
          onAttach={attach}
          onOpenChat={openChat}
          onOpenImage={openPreview}
          onOpenItem={openItem}
          onPage={next => setPages(current => ({ ...current, [tab]: next }))}
          onTab={selectTab}
          page={page}
          results={results}
          rows={rows}
          tab={tab}
          view={filters.view}
        />
      </LibrarySelectionScope>
    </CachedLinkTitlesOnly.Provider>
  )

  const tabItems = useMemo(
    () =>
      ARTIFACT_FILTERS.map(kind => ({
        id: kind,
        label: copy.tabs[kind],
        meta: loading ? null : counts[kind]
      })),
    [copy.tabs, counts, loading]
  )

  const previewView = previewed && (
    <ItemPreview
      backLabel={copy.tabs[tab]}
      chats={chats}
      onBack={closePreview}
      onDownload={download}
      onOpenChat={openChat}
      onOpenExternal={openFileExternal}
      onPreview={stepPreview}
      previewed={previewed}
    />
  )

  const surface = (
    <section
      {...props}
      aria-label={t.simplifiedAgents.library}
      className="library-page"
      data-page-surface=""
      data-preview-beside={beside ? '' : undefined}
      onKeyDown={event => {
        // Beside the list, Escape closes the preview from the list too.
        if (beside && event.key === 'Escape' && !event.defaultPrevented) {
          event.preventDefault()
          closePreview()
        }
      }}
    >
      {(!previewView || beside) && (
        <div className="library-stage page-stage" data-scrolls="" ref={setScrollNode}>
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
            <SavedMenu onSearch={openSearch} search={{ browse, query: searchText, tab }} />
            {refresh}
          </PageStickyBar>
          {(items.length > 0 || browse !== initialBrowse) && (
            <LibraryBrowse
              chats={browseChats}
              filters={filters}
              onChange={next => {
                setPreview(null)
                setBrowse(next)
                setPages({ all: 1, image: 1, file: 1, link: 1 })
              }}
            />
          )}
          <LibraryTextResults
            chats={chats}
            onOpen={hit => openItem(hit.item, textHitKey(hit))}
            search={inside}
            tab={tab}
          />
          <KeepViewBar missing={missing} />
          <LibraryState
            body={body}
            error={index.error}
            filtered={activeFilters(filters) > 0}
            foundInside={Boolean(INSIDE_TABS[tab] && inside.scan?.hits.length)}
            indexed={indexed[tab]}
            listed={kinds[tab]}
            loading={loading}
            noMatches={query ? searchText : ''}
            onRetry={() => void refreshItems()}
            shown={images.length + rows.length}
            tab={tab}
          />
          <LibraryHistory
            checkedAt={index.checkedAt}
            history={index.history}
            loading={loading}
            onRetry={refreshItems}
          />
        </div>
      )}

      {/* One element in both places: moving the preview would reload its document and restart its clip. */}
      {previewView && <div {...previewContainer(beside, previewCopy.pane)}>{previewView}</div>}
      <ItemSourceDialog chats={chats} onOpen={openRelated} />
      <CollectionDialog />
    </section>
  )
  return <LibraryKeepContext value={keep}>{surface}</LibraryKeepContext>
}
