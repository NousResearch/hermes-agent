import './library.css'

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

import type { HostedArtifact } from '@/api/hosted-artifacts'
import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/ui/empty-state'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { SearchField } from '@/components/ui/search-field'
import { Skeleton } from '@/components/ui/skeleton'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { normalize } from '@/lib/text'
import { DAY, fmtDate, startOfLocalDay } from '@/lib/time'
import { drawsArtifactsInline } from '@/store/hosted-artifact-list'
import type { IndexedChat } from '@/store/library-items'
import { sameSearch, type SavedSearch } from '@/store/library-keep'

import { ARTIFACT_FILTERS, type ArtifactFilter, type ArtifactRecord, FILTER_OF_KIND } from '../artifacts/artifact-utils'
import { useRefreshHotkey } from '../hooks/use-refresh-hotkey'
import { useRouteEnumParam } from '../hooks/use-route-enum-param'
import { PageHeader, PageHeaderSentinel, PageStickyBar, PageTabs, usePageStickyTitle } from '../redesign/page-header'
import { PageCard, PageSection, PageSectionHeader } from '../redesign/page-section'

import { HostedArtifactViewer, openArtifactInPortal } from './artifact-viewer'
import { ItemSourceDialog } from './item-source-dialog'
import { chatOfItem, downloadItem, openFileItem, openItemChat } from './library-actions'
import {
  type ArtifactBrowse,
  artifactBrowseOf,
  ArtifactCards,
  ArtifactsTab,
  browseArtifacts,
  type HostedArtifactsView,
  initialArtifactBrowse,
  matchingArtifacts,
  useHostedArtifacts
} from './library-artifacts'
import { useLibraryArtifactsCopy } from './library-artifacts-copy'
import { attachLibraryItemToDraft } from './library-attach'
import {
  activeFilters,
  browseChatsFor,
  browseItems,
  browseScope,
  chatsWithoutHidden,
  initialBrowse,
  LibraryBrowse,
  reconcileBrowse,
  scopedChats
} from './library-browse'
import { ItemCards, ItemTable, Pager } from './library-collections'
import { useLibraryCopy } from './library-copy'
import { filePreviewKind } from './library-file-kind'
import { forgetImageReads } from './library-image-reads'
import { ItemPreview, usePreviewedItem } from './library-item-preview'
import { CollectionDialog, KeepEmptyState, KeepViewBar, SavedMenu } from './library-keep'
import { useLibraryPreviewCopy } from './library-preview-copy'
import { usePreviewBeside } from './library-preview-parts'
import { LibrarySelectionScope, useLibrarySelection } from './library-selection'
import { LibraryTextResults, textHitKey } from './library-text-results'
import { useLibraryItems } from './use-library-items'
import { LibraryKeepContext, useLibraryKeep } from './use-library-keep'
import { useLibraryTextSearch } from './use-library-text-search'

const CARD_PAGE = 48
const TABLE_PAGE = 100
/** Cards a shelf draws before it knows how many fit in its row. */
const SHELF_CARDS = 6
/** The tabs that list files, in the order All shelves them. */
const FILE_TABS = ['media', 'document', 'other'] as const
type FileTab = (typeof FILE_TABS)[number]
const FIRST_PAGES: Record<ArtifactFilter, number> = { all: 1, artifact: 1, document: 1, media: 1, other: 1 }
/** The tabs that list a passage found inside a file: elsewhere a hit cannot stand in for "no matches". */
const INSIDE_TABS: Partial<Record<ArtifactFilter, true>> = { all: true, document: true, other: true }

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
        {Array.from({ length: 4 }, (_, index) => (
          <Skeleton className="library-skeleton-card" key={index} />
        ))}
      </div>
      <PageCard className="library-table-card">
        {Array.from({ length: 6 }, (_, index) => (
          <div className="library-skeleton-row" key={index}>
            <Skeleton className="h-3 w-1/3" />
            <Skeleton className="ml-auto h-3 w-24" />
          </div>
        ))}
      </PageCard>
    </div>
  )
}

/** How many cards fit in one row of the grid this wraps, as the grid itself resolved its columns. */
function useRowOfCards(): [(node: HTMLDivElement | null) => void, number] {
  const [node, setNode] = useState<HTMLDivElement | null>(null)
  const [columns, setColumns] = useState(SHELF_CARDS)

  useLayoutEffect(() => {
    const grid = node?.firstElementChild

    if (!grid) {
      return
    }

    const measure = () => setColumns(Math.max(1, getComputedStyle(grid).gridTemplateColumns.split(' ').length))
    const observer = new ResizeObserver(measure)

    measure()
    observer.observe(grid)

    return () => observer.disconnect()
  }, [node])

  return [setNode, columns]
}

interface ShelfProps<T> {
  items: readonly T[]
  label: string
  onViewAll: () => void
  children: (row: readonly T[]) => ReactNode
}

/** One kind on All: its name and count, one row of its newest, and the way to the rest. */
function Shelf<T>({ children, items, label, onViewAll }: ShelfProps<T>) {
  const copy = useLibraryCopy()
  const [row, columns] = useRowOfCards()

  return (
    <PageSection className="library-section">
      <PageSectionHeader
        action={
          <Button aria-label={`${copy.viewAll}: ${label}`} onClick={onViewAll} size="sm" variant="secondary">
            {copy.viewAll}
            <PixelIcon name="chevron-right" />
          </Button>
        }
        title={
          <>
            {label} <span className="library-section-count">{items.length}</span>
          </>
        }
      />
      <div ref={row}>{children(items.slice(0, columns))}</div>
    </PageSection>
  )
}

/** Items in the order given, cut where the day changes. */
function byDay(items: readonly ArtifactRecord[]): Array<{ day: number; items: ArtifactRecord[] }> {
  const days: Array<{ day: number; items: ArtifactRecord[] }> = []

  for (const item of items) {
    const day = startOfLocalDay(item.timestamp)

    if (days.at(-1)?.day === day) {
      days.at(-1)!.items.push(item)
    } else {
      days.push({ day, items: [item] })
    }
  }

  return days
}

function dayLabel(day: number, locale: string): string {
  const ago = Math.round((startOfLocalDay(Date.now()) - day) / DAY)

  return ago === 0 || ago === 1
    ? new Intl.RelativeTimeFormat(locale, { numeric: 'auto' }).format(-ago, 'day')
    : fmtDate.format(new Date(day))
}

interface LibraryBodyProps {
  tab: ArtifactFilter
  /** What the search and filters leave, per file tab. */
  found: Record<FileTab, ArtifactRecord[]>
  artifacts: HostedArtifactsView
  foundArtifacts: HostedArtifact[]
  /** Of those, what the Artifacts tab's own choices leave. */
  tabArtifacts: HostedArtifact[]
  artifactBrowse: ArtifactBrowse
  onArtifactBrowse: (next: ArtifactBrowse) => void
  /** Days apply to a list in time order; one sorted by name is a single run. */
  grouped: boolean
  chats: Record<string, IndexedChat>
  page: number
  onPage: (page: number) => void
  onTab: (tab: ArtifactFilter) => void
  onOpen: (item: ArtifactRecord) => void
  onOpenArtifact: (item: HostedArtifact) => void
  onOpenChat: (item: ArtifactRecord) => void
  onAttach: (item: ArtifactRecord) => void
}

/** The stage under the header: All's shelves, the artifacts, the grid of images and videos by day, or a
 *  table of documents or other files. */
function LibraryBody({
  artifactBrowse,
  artifacts,
  chats,
  found,
  foundArtifacts,
  grouped,
  onArtifactBrowse,
  onAttach,
  onOpen,
  onOpenArtifact,
  onOpenChat,
  onPage,
  onTab,
  page,
  tab,
  tabArtifacts
}: LibraryBodyProps) {
  const copy = useLibraryCopy()
  const { locale } = useI18n()
  const artifactCards = { onOpen: onOpenArtifact, owner: artifacts.owner, portalUrl: artifacts.portalUrl }

  if (tab === 'all') {
    return (
      <>
        {foundArtifacts.length > 0 && (
          <Shelf
            items={foundArtifacts}
            label={copy.tabs.artifact}
            onViewAll={() => {
              // The shelf shows every artifact found, so the tab it leads to does too.
              onArtifactBrowse({ ...artifactBrowse, access: '', scope: 'all' })
              onTab('artifact')
            }}
          >
            {row => <ArtifactCards items={row} {...artifactCards} />}
          </Shelf>
        )}
        {FILE_TABS.map(
          kind =>
            found[kind].length > 0 && (
              <Shelf items={found[kind]} key={kind} label={copy.tabs[kind]} onViewAll={() => onTab(kind)}>
                {row => <ItemCards chats={chats} items={row} onOpen={onOpen} />}
              </Shelf>
            )
        )}
      </>
    )
  }

  if (tab === 'artifact') {
    return (
      <PageSection className="library-section">
        <ArtifactsTab browse={artifactBrowse} items={tabArtifacts} onBrowse={onArtifactBrowse} {...artifactCards} />
      </PageSection>
    )
  }

  const size = tab === 'media' ? CARD_PAGE : TABLE_PAGE
  const shown = found[tab].slice((page - 1) * size, page * size)

  return (
    <PageSection className="library-section">
      <Pager filter={tab} onPage={onPage} page={page} pageSize={size} total={found[tab].length} />
      {tab !== 'media' ? (
        <ItemTable chats={chats} items={shown} onAttach={onAttach} onOpen={onOpen} onOpenChat={onOpenChat} />
      ) : grouped ? (
        byDay(shown).map(({ day, items }) => (
          <section className="library-day" key={day}>
            <h3 className="library-day-label">{dayLabel(day, locale)}</h3>
            <ItemCards chats={chats} items={items} onOpen={onOpen} />
          </section>
        ))
      ) : (
        <ItemCards chats={chats} items={shown} onOpen={onOpen} />
      )}
    </PageSection>
  )
}

interface LibraryStateProps {
  filtered: boolean
  body: ReactNode
  error: unknown
  /** The shown kind's items the list holds, hidden ones included. */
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

/** The Library: what Hermes made. Tabs name the kinds that have something, each with its count; All
 *  shelves one row of each, hosted artifacts first. It paints from the gateway's last list
 *  (store/library-items.ts) and asks again when it opens; what arrives while it is being read waits
 *  behind a small control instead of moving rows. */
export function LibraryPage(props: ComponentProps<'section'>) {
  const { t } = useI18n()
  const copy = useLibraryCopy()
  const previewCopy = useLibraryPreviewCopy()
  const navigate = useNavigate()
  const index = useLibraryItems()
  const hosted = useHostedArtifacts()
  const [routeTab, setTab] = useRouteEnumParam('tab', ARTIFACT_FILTERS, 'all')
  const [searchText, setSearchText] = useState('')
  const [pages, setPages] = useState(FIRST_PAGES)
  const [preview, setPreview] = useState<null | string>(null)
  const [opened, setOpened] = useOpenedArtifact(hosted)
  const [scrollNode, setScrollNode] = useState<HTMLDivElement | null>(null)
  const [sentinelNode, setSentinelNode] = useState<HTMLDivElement | null>(null)
  const stickyPinned = usePageStickyTitle(scrollNode, sentinelNode)
  const searchRef = useRef<HTMLInputElement>(null)
  // Where the list was when a preview or an artifact opened: it returns there when that closes.
  const returnTo = useRef<{ id: string; top: number } | null>(null)
  const { chats, context: keep, items, kinds, missing } = useLibraryKeep(index, searchRef)
  const { noteOpened, setView } = keep
  const [browse, setBrowse] = useState(initialBrowse)
  const [artifactBrowse, setArtifactBrowse] = useState(initialArtifactBrowse)
  const [held, setHeld] = useState<null | SavedSearch>(null)
  // A source filter must not rebuild the list from the chats' own items: that would drop the saved
  // list's rules. Scope each chat to the view's items, including older saved ones it no longer lists.
  const viewChats = useMemo(() => scopedChats(items, chats), [chats, items])
  // Everything keeps every source's own mention; a saved list scopes the chats to its own items.
  const allChats = useMemo(() => chatsWithoutHidden(chats, keep.keep.hidden), [chats, keep.keep.hidden])
  const browseChats = browseChatsFor(keep.view, allChats, viewChats)
  // A refresh can drop the agent, machine, or chat a filter named; set it aside then.
  const filters = reconcileBrowse(browseChats, browse)
  const ordered = useMemo(() => browseItems(items, browseChats, filters), [browseChats, filters, items])
  const selection = useLibrarySelection(items, chats)
  // The saved search in front, for as long as nothing it holds was changed.
  const saved = heldSearch(held, { artifacts: artifactBrowse, browse, query: searchText, tab: routeTab, view: keep.view })
  // Artifacts are the account's, not a chat's: a saved list or a chat filter holds none.
  const filesOnly = Boolean(saved?.files)
  const artifacts = filesOnly ? NO_ARTIFACTS : shownArtifacts(keep.view, filters, hosted.items)

  const typed = useDeferredValue(searchText).trim()
  const query = normalize(typed)
  const loading = listIsLoading(items.length, index)

  // A kind with nothing has no tab. What the address names is kept while the list is still on its way.
  const tabs = useMemo(
    () =>
      ARTIFACT_FILTERS.filter(kind => kind === 'all' || (kind === 'artifact' ? artifacts.length > 0 : kinds[kind] > 0)),
    [artifacts.length, kinds]
  )
  // A saved search keeps its kind when nothing of that kind is left: it finds nothing, and no other kind.
  const tab = loading || saved || tabs.includes(routeTab) ? routeTab : 'all'

  // The tab in front, the saved list and the browse filters decide which files a search may read:
  // another tab or list is another search.
  const searchable = useMemo(() => filesToSearch(ordered, filters.sort, tab), [filters.sort, ordered, tab])
  const inside = useLibraryTextSearch(searchable, chats, typed, `${tab}|${keep.view}|${browseScope(filters)}`)

  const refreshItems = useCallback(() => {
    inside.clear()
    forgetImageReads()

    return Promise.all([index.refresh(), hosted.refresh()])
  }, [hosted, index, inside])

  useEffect(() => forgetImageReads, [])
  useRefreshHotkey(() => void refreshItems())

  const found = useMemo(() => {
    const found: Record<FileTab, ArtifactRecord[]> = { document: [], media: [], other: [] }

    for (const item of ordered) {
      if (matches(item, chatOfItem(chats, item), query) && !(filesOnly && item.kind === 'image')) {
        found[FILTER_OF_KIND[item.kind]].push(item)
      }
    }

    return found
  }, [chats, filesOnly, ordered, query])

  const foundArtifacts = useMemo(() => matchingArtifacts(artifacts, query), [artifacts, query])
  const tabArtifacts = useMemo(() => browseArtifacts(foundArtifacts, artifactBrowse), [artifactBrowse, foundArtifacts])

  const counts: Record<ArtifactFilter, number> = {
    all: foundArtifacts.length + found.media.length + found.document.length + found.other.length,
    artifact: tabArtifacts.length,
    document: found.document.length,
    media: found.media.length,
    other: found.other.length
  }

  // What the previews step through: the images of the shown tab, and its other files.
  const { images, rows } = useMemo(() => {
    const listed = tab === 'all' ? FILE_TABS.flatMap(kind => found[kind]) : tab === 'artifact' ? [] : found[tab]

    return {
      images: listed.filter(item => item.kind === 'image'),
      rows: listed.filter(item => item.kind !== 'image')
    }
  }, [found, tab])

  const pageCount = Math.max(1, Math.ceil(counts[tab] / (tab === 'media' ? CARD_PAGE : TABLE_PAGE)))
  const page = Math.min(pages[tab], pageCount)

  const indexed = useMemo(() => {
    const perKind: Record<ArtifactFilter, number> = { ...FIRST_PAGES, all: index.items.length, artifact: 0 }

    for (const kind of FILE_TABS) {
      perKind[kind] = index.items.filter(item => FILTER_OF_KIND[item.kind] === kind).length
    }

    return perKind
  }, [index.items])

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
  const stillListed = previewStillListed(preview, items, chats, itemKey)

  if (!stillListed) {
    closePreview()
  }

  // An artifact fills the page here; a host with no guest view opens it in a tab of its own.
  const openArtifact = useCallback(
    (item: HostedArtifact) => {
      if (!drawsArtifactsInline()) {
        openArtifactInPortal(hosted.portalUrl, item.id)

        return
      }

      returnTo.current = { id: item.id, top: scrollNode?.scrollTop ?? 0 }
      setPreview(null)
      setOpened(item)
    },
    [hosted.portalUrl, scrollNode, setOpened]
  )

  const selectTab = useCallback(
    (next: ArtifactFilter) => {
      closePreview()
      setTab(next)
    },
    [closePreview, setTab]
  )

  // Opening a preview replaces the list (unless it sits beside it), so its stage starts at the top;
  // closing it, or an artifact, puts the list back where it was and focuses what opened it.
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
    (search: SavedSearch) => {
      closePreview()
      setHeld(search)
      setView(search.view)
      setBrowse(search.browse)
      setArtifactBrowse(artifactBrowseOf(search.artifacts))
      setTab(search.tab)
      setSearchText(search.query)
      setPages(FIRST_PAGES)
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
      if (item.kind === 'image' || filePreviewKind(item)) {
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
      const listed = items.find(entry => entry.id === item.id && entry.profile === item.profile)

      if (!listed || (item.kind !== 'image' && !filePreviewKind(item))) {
        void openFileItem(item, chatOfItem(chats, item))

        return
      }

      setSearchText('')
      setBrowse(current => ({ ...current, chat: '', connection: '', days: '', profile: '' }))
      selectTab(tab === 'all' ? tab : FILTER_OF_KIND[item.kind])
      openPreview(listed)
    },
    [chats, items, openPreview, selectTab, tab]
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
        setPages(FIRST_PAGES)
      }}
      placeholder={copy.search[tab]}
      value={searchText}
      variant="box"
    />
  )

  const body = (
    <LibrarySelectionScope selection={selection}>
      <LibraryBody
        artifactBrowse={artifactBrowse}
        artifacts={hosted}
        chats={chats}
        found={found}
        foundArtifacts={foundArtifacts}
        grouped={filters.sort !== 'name'}
        onArtifactBrowse={setArtifactBrowse}
        onAttach={attach}
        onOpen={openItem}
        onOpenArtifact={openArtifact}
        onOpenChat={openChat}
        onPage={next => setPages(current => ({ ...current, [tab]: next }))}
        onTab={selectTab}
        page={page}
        tab={tab}
        tabArtifacts={tabArtifacts}
      />
    </LibrarySelectionScope>
  )

  const tabItems = tabs.map(kind => ({ id: kind, label: copy.tabs[kind], meta: loading ? null : counts[kind] }))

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
      data-preview-beside={flag(beside)}
      data-selecting={flag(selection.ids.size > 0)}
      onKeyDown={event => {
        // Beside the list, Escape closes the preview from the list too.
        if (beside && event.key === 'Escape' && !event.defaultPrevented) {
          event.preventDefault()
          closePreview()
        }
      }}
    >
      {opened ? (
        <OpenedArtifact backLabel={copy.tabs[tab]} hosted={hosted} onBack={() => setOpened(null)} opened={opened} />
      ) : (
        (!previewView || beside) && (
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
              <NewItems hosted={hosted} index={index} />
              {search}
              <SavedMenu
                onSearch={openSearch}
                search={{ artifacts: artifactBrowse, browse, query: searchText, tab, ...(filesOnly && { files: true }) }}
              />
              <RefreshButton onRefresh={() => void refreshItems()} refreshing={index.refreshing || hosted.refreshing} />
            </PageStickyBar>
            {showsBrowse(tab, items.length, browse) && (
              <LibraryBrowse
                chats={browseChats}
                filters={filters}
                onChange={next => {
                  setPreview(null)
                  setBrowse(next)
                  setPages(FIRST_PAGES)
                }}
              />
            )}
            <LibraryNotes hosted={hosted} index={index} />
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
              indexed={filesOfTab(tab, indexed)}
              listed={filesOfTab(tab, kinds)}
              loading={loading}
              noMatches={query ? searchText : ''}
              onRetry={() => void refreshItems()}
              shown={counts[tab]}
              tab={tab}
            />
          </div>
        )
      )}

      {/* One element in both places: moving the preview would reload its document and restart its clip. */}
      {!opened && previewView && <div {...previewContainer(beside, previewCopy.pane)}>{previewView}</div>}
      <ItemSourceDialog chats={chats} onOpen={openRelated} />
      <CollectionDialog />
    </section>
  )
  return <LibraryKeepContext value={keep}>{surface}</LibraryKeepContext>
}

const NO_ARTIFACTS: HostedArtifact[] = []

/** The saved search that was opened, while the page still says what it holds: its kind, and an earlier
 *  Library's "files only", outlast a kind that has no tab now. */
function heldSearch(held: null | SavedSearch, now: Omit<SavedSearch, 'id'>): null | SavedSearch {
  return held && sameSearch(held, { ...now, files: held.files }) ? held : null
}

/** The files of one tab, newest first: a search inside files reads the newest up to its cap, whatever
 *  order the list is shown in. */
function filesToSearch(ordered: ArtifactRecord[], sort: string, tab: ArtifactFilter): ArtifactRecord[] {
  const shown = tab === 'all' ? ordered : ordered.filter(item => FILTER_OF_KIND[item.kind] === tab)

  return sort === 'newest' ? shown : [...shown].sort((a, b) => b.timestamp - a.timestamp)
}

/** The artifact that fills the page. It stays open only while it is still this connection's account's:
 *  after a sign-out, a lost feature or another connection, nothing of it stays on screen. */
function useOpenedArtifact(hosted: ReturnType<typeof useHostedArtifacts>) {
  const [opened, setOpened] = useState<null | { item: HostedArtifact; owner: string }>(null)
  const still = opened && opened.owner === hosted.owner && hosted.items.some(item => item.id === opened.item.id)
  const open = useCallback((item: HostedArtifact | null) => setOpened(item && { item, owner: hosted.owner }), [hosted.owner])

  return [still ? opened.item : null, open] as const
}

type ListedItems = ReturnType<typeof useLibraryItems>
type ListedArtifacts = ReturnType<typeof useHostedArtifacts>

/** A data attribute that is there or not. */
const flag = (on: boolean) => (on ? '' : undefined)

/** Nothing listed yet and nothing said about why: the first list is still on its way. */
const listIsLoading = (listed: number, index: Pick<ListedItems, 'checkedAt' | 'error' | 'outdated'>) =>
  listed === 0 && index.checkedAt === null && !index.error && !index.outdated

/** Artifacts are the account's, not a chat's: a saved list or a chat filter holds none. */
const shownArtifacts = (view: string, filters: ReturnType<typeof reconcileBrowse>, artifacts: HostedArtifact[]) =>
  view === 'all' && activeFilters(filters) === 0 ? artifacts : NO_ARTIFACTS

/** The browse filters belong to files, and stay while one of them is what emptied the list. */
const showsBrowse = (tab: ArtifactFilter, listed: number, browse: typeof initialBrowse) =>
  tab !== 'artifact' && (listed > 0 || browse !== initialBrowse)

/** How many files a tab holds; the Artifacts tab holds none. */
const filesOfTab = (tab: ArtifactFilter, perKind: Record<Exclude<ArtifactFilter, 'artifact'>, number>) =>
  tab === 'artifact' ? 0 : perKind[tab]

function RefreshButton({ onRefresh, refreshing }: { onRefresh: () => void; refreshing: boolean }) {
  const copy = useLibraryCopy()
  const label = refreshing ? copy.refreshing : copy.refresh

  return (
    <Tip label={label}>
      <Button
        aria-label={label}
        className="library-refresh"
        data-busy={refreshing || undefined}
        disabled={refreshing}
        onClick={onRefresh}
        size="icon"
        variant="secondary"
      >
        <PixelIcon name={refreshing ? 'loader' : 'refresh'} />
      </Button>
    </Tip>
  )
}

/** What arrived since the page was read: shown when asked for, so no row moves under the reader. */
function NewItems({ hosted, index }: { hosted: ListedArtifacts; index: ListedItems }) {
  const copy = useLibraryCopy()
  const waiting = (index.waiting?.added ?? 0) + (hosted.waiting?.added ?? 0)

  if (waiting === 0) {
    return null
  }

  const show = () => {
    index.showWaiting()
    hosted.showWaiting()
  }

  return (
    <Button className="library-new" onClick={show} size="sm" variant="secondary">
      {copy.newItems(waiting)}
    </Button>
  )
}

/** What the lists could not do: an older machine, profiles left unread, a Portal out of reach. */
function LibraryNotes({ hosted, index }: { hosted: ListedArtifacts; index: ListedItems }) {
  const copy = useLibraryCopy()
  const artifactsCopy = useLibraryArtifactsCopy()

  return (
    <>
      {index.outdated && <p className="library-note">{copy.outdated}</p>}
      {index.unread.length > 0 && <p className="library-note">{copy.unreadProfiles(index.unread.join(', '))}</p>}
      {hosted.offline && hosted.items.length > 0 && <p className="library-note">{artifactsCopy.offline}</p>}
    </>
  )
}

/** An opened artifact fills the page. The viewer names it and holds its menu: this bar is only the way
 *  back and the way out. */
function OpenedArtifact({
  backLabel,
  hosted,
  onBack,
  opened
}: {
  backLabel: string
  hosted: ListedArtifacts
  onBack: () => void
  opened: HostedArtifact
}) {
  const copy = useLibraryArtifactsCopy()

  return (
    <div className="library-artifact-stage">
      <div className="library-artifact-bar">
        <Button onClick={onBack} size="sm" variant="ghost">
          <PixelIcon name="chevron-left" />
          {backLabel}
        </Button>
        <Button onClick={() => openArtifactInPortal(hosted.portalUrl, opened.id)} size="sm" variant="ghost">
          {copy.openInPortal}
          <PixelIcon name="external-link" />
        </Button>
      </div>
      <HostedArtifactViewer id={opened.id} owner={hosted.owner} portalUrl={hosted.portalUrl} title={opened.title} />
    </div>
  )
}
