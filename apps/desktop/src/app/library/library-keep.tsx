import { type FormEvent, useId, useRef, useState } from 'react'

import type { HostedAudience } from '@/api/hosted-artifacts'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { EmptyState } from '@/components/ui/empty-state'
import { Field, FieldHint } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { useI18n } from '@/i18n'
import {
  addCollection,
  collectionNameTaken,
  type KeepList,
  type LibraryKeep,
  type LibraryView,
  newKeepId,
  renameCollection,
  sameSearch,
  type SavedSearch,
  setInCollection,
  setListed
} from '@/store/library-keep'

import type { ArtifactFilter, ArtifactRecord } from '../artifacts/artifact-utils'

import { type ArtifactScope, useLibraryArtifactsCopy } from './library-artifacts-copy'
import { activeFilters } from './library-browse'
import { useLibraryCopy } from './library-copy'
import { type LibraryKeepCopy, useLibraryKeepCopy } from './library-keep-copy'
import { type CollectionDraft, type LibraryKeepView, useLibraryKeepContext } from './use-library-keep'

const LISTS = ['all', 'favorites', 'recent', 'hidden'] as const

function viewName(keep: LibraryKeep, view: LibraryView, copy: LibraryKeepCopy): string {
  return (
    LISTS.filter(list => list === view).map(list => copy.views[list])[0] ??
    keep.collections.find(entry => `collection:${entry.id}` === view)?.name ??
    ''
  )
}

/** The count beside a list: hidden items count only in Hidden. */
const countOf = (keep: LibraryKeep, list: KeepList): number =>
  Object.keys(list).filter(key => list === keep.hidden || !(key in keep.hidden)).length

// ── The item's menu ────────────────────────────────────────────────────────

function ItemMenuItems({ item, view }: { item: ArtifactRecord; view: LibraryKeepView }) {
  const copy = useLibraryKeepCopy()
  const { apply, connectionOf, hide, keep, keyOf, setDraft } = view
  const key = keyOf(item)
  const favorite = key in keep.favorites

  return (
    <>
      <DropdownMenuItem onSelect={() => apply(setListed('favorites', connectionOf(item), item, !favorite))}>
        <Codicon name={favorite ? 'star-full' : 'star-empty'} />
        {favorite ? copy.removeFavorite : copy.addFavorite}
      </DropdownMenuItem>
      <DropdownMenuSub>
        <DropdownMenuSubTrigger>
          <PixelIcon name="folder" />
          {copy.collections}
        </DropdownMenuSubTrigger>
        <DropdownMenuSubContent className="library-keep-menu">
          {keep.collections.map(entry => (
            <DropdownMenuCheckboxItem
              checked={key in entry.items}
              key={entry.id}
              onCheckedChange={member => apply(setInCollection(entry.id, connectionOf(item), item, member === true))}
            >
              <span className="truncate">{entry.name}</span>
            </DropdownMenuCheckboxItem>
          ))}
          {keep.collections.length > 0 && <DropdownMenuSeparator />}
          <DropdownMenuItem onSelect={() => setDraft({ item })}>
            <PixelIcon name="folder-plus" />
            {copy.newCollection}
          </DropdownMenuItem>
        </DropdownMenuSubContent>
      </DropdownMenuSub>
      <DropdownMenuSeparator />
      {key in keep.hidden ? (
        <DropdownMenuItem onSelect={() => apply(setListed('hidden', connectionOf(item), item, false))}>
          <PixelIcon name="eye" />
          {copy.unhide}
        </DropdownMenuItem>
      ) : (
        <DropdownMenuItem onSelect={() => hide(item)}>
          <PixelIcon name="eye-off" />
          {copy.hide}
        </DropdownMenuItem>
      )}
    </>
  )
}

/** A card's or row's organizing menu, with a star when the item is a favorite. Renders nothing
 *  where the page's kept lists are not provided. */
export function KeepItemMenu({ item }: { item: ArtifactRecord }) {
  const view = useLibraryKeepContext()
  const copy = useLibraryKeepCopy()
  const triggerRef = useRef<HTMLButtonElement>(null)

  if (!view) {
    return null
  }

  return (
    <span className="library-keep-item">
      {view.keyOf(item) in view.keep.favorites && (
        <span className="library-keep-star">
          <PixelIcon name="star-filled" />
          <span className="sr-only">{copy.favorite}</span>
        </span>
      )}
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button aria-label={copy.organize} ref={triggerRef} size="icon-xs" variant="ghost">
            <PixelIcon name="more-horizontal" />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent
          align="end"
          className="library-keep-menu"
          onCloseAutoFocus={() => {
            // The change took this row or card off the list, and its menu button with it.
            if (!triggerRef.current) {
              view.focusFallback()
            }
          }}
        >
          <ItemMenuItems item={item} view={view} />
        </DropdownMenuContent>
      </DropdownMenu>
    </span>
  )
}

// ── The page's Saved menu ──────────────────────────────────────────────────

interface SavedMenuProps {
  /** What the search field, tab and filters say now; query is '' when none is typed. */
  search: Pick<SavedSearch, 'artifacts' | 'browse' | 'files' | 'query' | 'tab'>
  onSearch: (search: SavedSearch) => void
}

function SavedSearchItems({ onSearch, search, view }: SavedMenuProps & { view: LibraryKeepView }) {
  const copy = useLibraryKeepCopy()
  const { browse, tabs } = useLibraryCopy()
  const artifactCopy = useLibraryArtifactsCopy()
  const { apply, keep } = view
  const current = { ...search, query: search.query.trim(), view: view.view }
  const saved = keep.searches.find(entry => sameSearch(entry, current))

  if (!current.query && activeFilters(current.browse) === 0 && !keep.searches.length) {
    return null
  }

  // Whose artifacts and how widely shared distinguish two searches of the Artifacts tab.
  const artifactNames = ({ artifacts, tab }: SavedSearch) =>
    tab === 'artifact' && artifacts
      ? [
          artifacts.scope !== 'all' && artifactCopy.scope[artifacts.scope as ArtifactScope],
          artifactCopy.access[artifacts.access as HostedAudience]
        ]
      : []

  // Active source and date filters distinguish two searches with the same words.
  const filterNames = (entry: SavedSearch) =>
    [
      entry.browse.profile,
      entry.browse.connection,
      entry.browse.chat.split('\u0000').pop(),
      { '1': browse.day, '30': browse.month, '7': browse.week }[entry.browse.days],
      ...artifactNames(entry)
    ].filter(Boolean)

  const name = (entry: SavedSearch) =>
    [
      `“${entry.query}”`,
      entry.tab !== 'all' && tabs[entry.tab],
      entry.view !== 'all' && viewName(keep, entry.view, copy),
      ...filterNames(entry)
    ]
      .filter(Boolean)
      .join(' · ')

  return (
    <>
      <DropdownMenuSeparator />
      <DropdownMenuLabel>{copy.savedSearches}</DropdownMenuLabel>
      {keep.searches.map(entry => (
        <DropdownMenuCheckboxItem checked={entry === saved} key={entry.id} onCheckedChange={() => onSearch(entry)}>
          <span className="truncate">{name(entry)}</span>
        </DropdownMenuCheckboxItem>
      ))}
      {saved ? (
        <DropdownMenuItem
          onSelect={() => apply(now => ({ ...now, searches: now.searches.filter(entry => entry.id !== saved.id) }))}
        >
          <PixelIcon name="trash" />
          {copy.removeSearch}
        </DropdownMenuItem>
      ) : (
        (current.query || activeFilters(current.browse) > 0) && (
          <DropdownMenuItem
            onSelect={() =>
              apply(now =>
                now.searches.some(entry => sameSearch(entry, current))
                  ? now
                  : { ...now, searches: [...now.searches, { ...current, id: newKeepId() }] }
              )
            }
          >
            <Codicon name="add" />
            {copy.saveSearch}
          </DropdownMenuItem>
        )
      )}
    </>
  )
}

/** Beside the search field: which list the Library shows, the user's collections and saved searches. */
export function SavedMenu({ onSearch, search }: SavedMenuProps) {
  const view = useLibraryKeepContext()
  const copy = useLibraryKeepCopy()

  if (!view) {
    return null
  }

  const { keep, setDraft, setView } = view

  const option = (value: LibraryView, label: string, count?: number) => (
    <DropdownMenuRadioItem key={value} value={value}>
      <span className="truncate">{label}</span>
      {Boolean(count) && <span className="library-section-count">{count}</span>}
    </DropdownMenuRadioItem>
  )

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button aria-label={copy.menu} className="library-saved" variant="secondary">
          <PixelIcon name={view.view === 'all' ? 'bookmark' : 'bookmark-filled'} />
          <span className="library-saved-label">{copy.menu}</span>
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="library-keep-menu">
        <DropdownMenuRadioGroup onValueChange={next => setView(next as LibraryView)} value={view.view}>
          {LISTS.map(list => option(list, copy.views[list], list === 'all' ? undefined : countOf(keep, keep[list])))}
          <DropdownMenuSeparator />
          <DropdownMenuLabel>{copy.collections}</DropdownMenuLabel>
          {keep.collections.map(entry => option(`collection:${entry.id}`, entry.name, countOf(keep, entry.items)))}
        </DropdownMenuRadioGroup>
        <DropdownMenuItem onSelect={() => setDraft({})}>
          <PixelIcon name="folder-plus" />
          {copy.newCollection}
        </DropdownMenuItem>
        <SavedSearchItems onSearch={onSearch} search={search} view={view} />
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

// ── The shown list ─────────────────────────────────────────────────────────

/** Names the list on the stage, with the way back to everything and a collection's own actions. A
 *  deleted collection's Undo waits here: a notice could expire unseen behind another one. */
export function KeepViewBar({ missing }: { missing: number }) {
  const { t } = useI18n()
  const view = useLibraryKeepContext()
  const copy = useLibraryKeepCopy()

  if (view?.deleted) {
    return (
      <div className="library-view-bar" role="status">
        <p>{copy.deletedNotice(view.deleted.name)}</p>
        <Button onClick={view.undoDelete} size="sm" variant="secondary">
          {copy.undo}
        </Button>
        <Button aria-label={t.common.close} onClick={view.dismissDeleted} size="icon-xs" variant="ghost">
          <PixelIcon name="close" />
        </Button>
      </div>
    )
  }

  if (!view || view.view === 'all') {
    return null
  }

  const collection = view.keep.collections.find(entry => `collection:${entry.id}` === view.view)

  return (
    <div className="library-view-bar">
      <h2>{viewName(view.keep, view.view, copy)}</h2>
      {collection && (
        <>
          <Button onClick={() => view.setDraft({ id: collection.id })} size="sm" variant="ghost">
            {copy.rename}
          </Button>
          <Button onClick={() => view.deleteCollection(collection.id)} size="sm" variant="ghost">
            {t.common.delete}
          </Button>
        </>
      )}
      <Button onClick={() => view.setView('all')} size="sm" variant="secondary">
        <PixelIcon name="close" />
        {copy.views.all}
      </Button>
      {missing > 0 && <p className="library-view-missing">{copy.missing(missing)}</p>}
    </div>
  )
}

/** Why the shown list is empty; null when the shown kind itself has nothing to show. A kind with no
 *  items is the Library's own empty tab, never a list that was filtered down to nothing. */
export function useKeepEmptyState({
  indexed,
  listed,
  tab
}: {
  /** Items of the shown kind the index holds, hidden ones included. */
  indexed: number
  /** Items of that kind the view's list holds, hidden ones included. */
  listed: number
  tab: ArtifactFilter
}) {
  const view = useLibraryKeepContext()?.view ?? 'all'
  const { empty } = useLibraryKeepCopy()

  if (view === 'all') {
    return indexed > 0 ? empty.allHidden : null
  }

  if (listed === 0) {
    // Only the everything tab can be empty because the list itself is empty; an empty kind tab
    // reads as the empty kind it is.
    return tab === 'all'
      ? view === 'favorites' || view === 'recent' || view === 'hidden'
        ? empty[view]
        : empty.collection
      : null
  }

  return empty.allHidden
}

export function KeepEmptyState({
  fallback,
  indexed,
  listed,
  tab
}: {
  fallback: React.ReactNode
  indexed: number
  listed: number
  tab: ArtifactFilter
}) {
  const empty = useKeepEmptyState({ indexed, listed, tab })

  return empty ? <EmptyState {...empty} /> : fallback
}

// ── Naming a collection ────────────────────────────────────────────────────

function CollectionForm({ draft, view }: { draft: CollectionDraft; view: LibraryKeepView }) {
  const { t } = useI18n()
  const copy = useLibraryKeepCopy()
  const { apply, connectionOf, keep, setDraft } = view
  const [name, setName] = useState(keep.collections.find(entry => entry.id === draft.id)?.name ?? '')
  const field = useId()
  const taken = collectionNameTaken(keep, name, draft.id)

  const save = (event: FormEvent) => {
    event.preventDefault()

    if (!name.trim() || taken) {
      return
    }

    const id = draft.id ?? newKeepId()
    const { item } = draft

    const saved = apply(now => {
      const named = draft.id
        ? renameCollection(id, name.trim())(now)
        : addCollection({ id, items: {}, name: name.trim() })(now)

      return item ? setInCollection(id, connectionOf(item), item, true)(named) : named
    })

    if (saved) {
      setDraft(null)
    }
  }

  return (
    <form className="grid gap-4" onSubmit={save}>
      <DialogHeader>
        <DialogTitle>{draft.id ? copy.renameCollection : copy.newCollection.replace('…', '')}</DialogTitle>
        {draft.item && <DialogDescription>{draft.item.label}</DialogDescription>}
      </DialogHeader>
      <Field htmlFor={field} label={copy.collectionName}>
        <Input autoFocus id={field} maxLength={80} onChange={event => setName(event.target.value)} value={name} />
        {taken && <FieldHint error>{copy.nameTaken}</FieldHint>}
      </Field>
      <DialogFooter>
        <Button onClick={() => setDraft(null)} type="button" variant="secondary">
          {t.common.cancel}
        </Button>
        <Button disabled={!name.trim() || taken} type="submit">
          {t.common.save}
        </Button>
      </DialogFooter>
    </form>
  )
}

export function CollectionDialog() {
  const view = useLibraryKeepContext()

  return (
    <Dialog onOpenChange={open => !open && view?.setDraft(null)} open={Boolean(view?.draft)}>
      <DialogContent className="w-[min(24rem,calc(100vw-2rem))]" showCloseButton={false}>
        {view?.draft && <CollectionForm draft={view.draft} view={view} />}
      </DialogContent>
    </Dialog>
  )
}
