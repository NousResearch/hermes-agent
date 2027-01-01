import { useStore } from '@nanostores/react'
import { useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useI18n } from '@/i18n'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { ownerItems } from '@/store/item-index'
import { keepKey, type KeepList } from '@/store/library-keep'

import type { ArtifactRecord } from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'

import { chatOfItem } from './library-actions'
import { useLibraryCopy } from './library-copy'

export type LibraryView = 'grouped' | 'list' | 'grid'
export const initialBrowse = {
  view: 'grouped' as LibraryView,
  sort: 'newest',
  days: '',
  profile: '',
  connection: '',
  chat: ''
}
type Browse = typeof initialBrowse

export function activeFilters(filters: Browse) {
  return [filters.profile, filters.chat, filters.connection, filters.days].filter(Boolean).length
}

/** The filters a list's contents depend on, as one key: `view` and `sort` only change how the
 *  same items are drawn. A change here means work done for the old filters no longer applies. */
export function browseScope(filters: Browse) {
  return [filters.profile, filters.connection, filters.chat, filters.days].join('|')
}

/** True when a stage lists many items at once, where reading every unseen link's title would be a
 *  burst of requests: those views reuse cached titles only. */
export function bulkBrowse(filters: Browse) {
  return filters.view !== 'grouped' || filters.sort !== 'newest' || activeFilters(filters) > 0
}

/** Drop a source filter whose agent, machine, or chat is gone (or has no items) after a refresh,
 *  so the filters never hide every item behind a choice the dropdown can no longer show. */
export function reconcileBrowse(chats: Record<string, IndexedChat>, filters: Browse) {
  const profiles = new Set<string>()
  const machines = new Set<string>()
  const chatsWithItems = new Set<string>()

  for (const chat of Object.values(chats)) {
    profiles.add(chat.profile)
    machines.add(chat.connectionId)

    if (chat.items.length) {
      chatsWithItems.add(chat.key)
    }
  }

  const profile = filters.profile && !profiles.has(filters.profile) ? '' : filters.profile
  const connection = filters.connection && !machines.has(filters.connection) ? '' : filters.connection
  const chatKey = filters.chat && !chatsWithItems.has(filters.chat) ? '' : filters.chat

  return profile === filters.profile && connection === filters.connection && chatKey === filters.chat
    ? filters
    : { ...filters, profile, connection, chat: chatKey }
}

/** The chats the agent, machine and chat filters leave. */
function sourceChats(chats: Record<string, IndexedChat>, { profile, connection, chat: key }: Browse) {
  return Object.fromEntries(
    Object.entries(chats).filter(
      ([, chat]) =>
        (!profile || chat.profile === profile) &&
        (!connection || chat.connectionId === connection) &&
        (!key || chat.key === key)
    )
  )
}

/** Every chat's items narrowed to a saved view's list: a source filter then lists only those. */
export function scopedChats(items: readonly ArtifactRecord[], chats: Record<string, IndexedChat>) {
  const scoped: Record<string, IndexedChat> = Object.fromEntries(
    Object.entries(chats).map(([key, chat]) => [key, { ...chat, items: [] as ArtifactRecord[] }])
  )

  for (const item of items) {
    const chat = chatOfItem(chats, item)
    const slot = chat ? scoped[chat.key] : undefined

    if (slot) {
      slot.items.push(item)
    }
  }

  return scoped
}

/** Everything every chat names; a saved list only the chat's saved items. */
export const browseChatsFor = (
  view: string,
  chats: Record<string, IndexedChat>,
  scoped: Record<string, IndexedChat>
) => (view === 'all' ? chats : scoped)

/** Everything keeps each chat's own mentions, but never an item Hidden leaves out. */
export function chatsWithoutHidden(chats: Record<string, IndexedChat>, hidden: KeepList) {
  const keys = new Set(Object.keys(hidden))

  return Object.fromEntries(
    Object.entries(chats).map(([key, chat]) => [
      key,
      { ...chat, items: chat.items.filter(item => !keys.has(keepKey(chat.connectionId, item))) }
    ])
  )
}

export function browseItems(items: ArtifactRecord[], chats: Record<string, IndexedChat>, filters: Browse, ignore: readonly RegExp[] = []) {
  if (filters === initialBrowse) {
    return items
  }
  const since = filters.days ? Date.now() - Number(filters.days) * 86_400_000 : 0
  // `items` keeps only the newest mention of a repeated file or link, so a source lists its own.
  const listed =
    filters.profile || filters.connection || filters.chat
      ? ownerItems({ chats: sourceChats(chats, filters) }, ignore)
      : items
  const kept = listed.filter(item => !since || item.timestamp >= since)
  // The index is already newest first. Never sort the shared snapshot in place.
  if (filters.sort === 'oldest') {
    kept.sort((a, b) => a.timestamp - b.timestamp)
  }
  if (filters.sort === 'name') {
    const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' })
    kept.sort((a, b) => collator.compare(a.label, b.label))
  }
  return kept
}

function Choice({
  label,
  value,
  options,
  onChange
}: {
  label: string
  value: string
  options: Map<string, string>
  onChange: (value: string) => void
}) {
  // Use ordinal option values so the clear choice can't collide with an agent's name.
  const keys = Array.from(options.keys())
  return (
    <Select
      onValueChange={id => {
        const key = keys[Number(id)]
        if (key !== undefined) {
          onChange(key)
        }
      }}
      // Option 0 is always the clear choice; a value the options no longer hold shows it too.
      value={String(Math.max(0, keys.indexOf(value)))}
    >
      <SelectTrigger aria-label={label} className="w-auto min-w-0 max-w-full sm:max-w-56" size="sm">
        <SelectValue placeholder={label} />
      </SelectTrigger>
      <SelectContent>
        {keys.map((key, i) => (
          <SelectItem key={key} value={String(i)}>
            {options.get(key)}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

export function LibraryBrowse({
  chats,
  filters,
  onChange
}: {
  chats: Record<string, IndexedChat>
  filters: Browse
  onChange: (next: Browse) => void
}) {
  const { t } = useI18n()
  const b = useLibraryCopy().browse
  const registry = useStore($connectionsRegistry)
  const [expanded, setExpanded] = useState(false)
  const { profiles, machines, sources } = useMemo(() => {
    const profiles = new Map([['', b.agents]])
    const machines = new Map([['', b.machines]])
    const sources = new Map([['', b.chats]])
    for (const chat of Object.values(chats)) {
      const machine = registry?.connections.find(c => c.id === chat.connectionId)?.label ?? chat.connectionId
      profiles.set(chat.profile, chat.profile)
      machines.set(chat.connectionId, machine)
      if (chat.items.length) {
        sources.set(chat.key, chat.title)
      }
    }
    return { profiles, machines, sources }
  }, [b, chats, registry])
  const active = activeFilters(filters)
  const update = (patch: Partial<Browse>) => onChange({ ...filters, ...patch })
  return (
    <div className="flex shrink-0 flex-col gap-2" data-slot="library-browse">
      <div className="flex flex-wrap items-center gap-2">
        <SegmentedControl
          onChange={(view: LibraryView) => update({ view })}
          options={[
            { id: 'grouped', label: b.grouped },
            { id: 'list', label: b.list },
            { id: 'grid', label: b.grid }
          ]}
          sizing="content"
          value={filters.view}
        />
        <Choice
          label={t.catalog.sortBy}
          onChange={sort => update({ sort })}
          options={
            new Map([
              ['newest', t.catalog.newest],
              ['oldest', b.oldest],
              ['name', t.catalog.alphabetical]
            ])
          }
          value={filters.sort}
        />
        <Button aria-expanded={expanded} onClick={() => setExpanded(!expanded)} size="sm" variant="secondary">
          {active ? t.catalog.filtersActive(active) : t.catalog.filters}
        </Button>
        {!!active && (
          <Button
            onClick={() => onChange({ ...initialBrowse, view: filters.view, sort: filters.sort })}
            size="sm"
            variant="ghost"
          >
            {t.catalog.clearFilters}
          </Button>
        )}
      </div>
      {expanded && (
        <div className="flex flex-wrap items-center gap-2">
          <Choice
            label={b.anyDate}
            onChange={days => update({ days })}
            options={
              new Map([
                ['', b.anyDate],
                ['1', b.day],
                ['7', b.week],
                ['30', b.month]
              ])
            }
            value={filters.days}
          />
          {(profiles.size > 2 || filters.profile) && (
            <Choice
              label={b.agents}
              onChange={profile => update({ profile })}
              options={profiles}
              value={filters.profile}
            />
          )}
          {(machines.size > 2 || filters.connection) && (
            <Choice
              label={b.machines}
              onChange={connection => update({ connection })}
              options={machines}
              value={filters.connection}
            />
          )}
          <Choice label={b.chats} onChange={chat => update({ chat })} options={sources} value={filters.chat} />
        </div>
      )}
    </div>
  )
}
