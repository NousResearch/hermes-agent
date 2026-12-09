import './messaging.css'

import type * as React from 'react'
import { useMemo, useState } from 'react'

import type { StatusTone } from '@/components/status-dot'
import { Codicon } from '@/components/ui/codicon'
import { Popover, PopoverAnchor, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import type { MessagingCatalogPlatform, MessagingPlatformInfo } from '@/hermes'
import { type Translations, useI18n } from '@/i18n'
import { ShieldCheck, Star } from '@/lib/icons'
import { platformStatusTone } from '@/lib/platform-status'
import { normalize, prettyName } from '@/lib/text'
import { cn } from '@/lib/utils'

import { PageStickyControls } from '../page-search-shell'
import { catalogDescription } from '../capabilities/connectors/connector-row-card'
import { PageCard, PageSection } from '../redesign/page-section'

import { PlatformAvatar } from './platform-icon'

/** The Messaging page's status filter: every platform tone, or all of them. */
export type MessagingStatusFilter = 'all' | StatusTone

const FILTER_TONES: StatusTone[] = ['good', 'warn', 'bad', 'muted']

export function messagingMatches(platform: MessagingPlatformInfo, filter: MessagingStatusFilter, query: string) {
  const needle = normalize(query)

  return (
    (filter === 'all' || platformStatusTone(platform) === filter) &&
    (!needle ||
      [platform.id, platform.name, platform.description, platform.state]
        .filter(Boolean)
        .some(value => String(value).toLowerCase().includes(needle)))
  )
}

export function messagingFilterCounts(platforms: readonly MessagingPlatformInfo[]) {
  const counts: Record<MessagingStatusFilter, number> = { all: platforms.length, bad: 0, good: 0, muted: 0, warn: 0 }

  for (const platform of platforms) {
    counts[platformStatusTone(platform)] += 1
  }

  return counts
}

/** Only tones some platform is actually in get an option (plus All). */
export function availableMessagingTones(platforms: readonly MessagingPlatformInfo[]): StatusTone[] {
  return FILTER_TONES.filter(tone => platforms.some(platform => platformStatusTone(platform) === tone))
}

/** A filter whose last matching platform changed state falls back to All instead of an empty list. */
export function clampMessagingFilter(
  filter: MessagingStatusFilter,
  platforms: readonly MessagingPlatformInfo[]
): MessagingStatusFilter {
  const tones = availableMessagingTones(platforms)

  return filter !== 'all' && tones.length > 1 && tones.includes(filter) ? filter : 'all'
}

/** Team Gateway owns the platform's connection, so it is set up from the relay, not a direct bot. */
const platformIsSetUp = (platform: MessagingPlatformInfo) =>
  platform.configured || Boolean(platform.relay_exclusive)

const CHIP_TONES: Record<StatusTone, 'danger' | 'good' | 'neutral' | 'warn'> = {
  bad: 'danger',
  good: 'good',
  muted: 'neutral',
  warn: 'warn'
}

/** The one status chip a row carries, plus the waiting count beside it. */
export function platformChip(
  platform: MessagingPlatformInfo,
  m: Translations['messaging']
): null | { label: string; tone: 'attention' | 'danger' | 'good' | 'neutral' | 'warn' } {
  // Team Gateway fronts this platform even before a direct bot is configured: its own link flow
  // is the setup, so it must never wear the direct adapter's "Needs setup" pill.
  if (platform.relay_exclusive) {
    return { label: m.relayLink.title, tone: 'good' }
  }

  if (!platform.configured) {
    return { label: m.needsSetup, tone: 'warn' }
  }

  if (platform.state === 'connected') {
    return { label: m.states.connected, tone: 'good' }
  }

  if (platform.state === 'pending_restart') {
    return { label: m.states.pending_restart, tone: 'attention' }
  }

  if (platform.state === 'startup_failed' || platform.state === 'fatal') {
    return { label: m.states.startup_failed, tone: 'danger' }
  }

  if (platform.state === 'not_configured') {
    return { label: m.needsSetup, tone: 'warn' }
  }

  // A configured platform's resting or transitional state still needs a pill: an empty chip would
  // read as "nothing wrong" while the gateway is stopped, disconnected, starting, or off.
  return {
    label: platform.state ? (m.states[platform.state] ?? prettyName(platform.state)) : m.unknown,
    tone: CHIP_TONES[platformStatusTone(platform)]
  }
}

/** A platform status chip (Figma `2937:10668`): reads as plain text, painted by tone. */
export function MessagingChips({
  pending,
  platform
}: {
  pending?: number
  platform: MessagingPlatformInfo
}) {
  const { t } = useI18n()
  const m = t.messaging
  const chip = platformChip(platform, m)

  return (
    <span className="msg-chips">
      {chip && (
        <span className={cn('msg-chip', `is-${chip.tone}`)} data-tone={chip.tone}>
          <span aria-hidden className="msg-chip-dot" />
          <span>{chip.label}</span>
        </span>
      )}
      {pending ? (
        <span className="msg-chip is-warn" data-tone="warn" title={m.pendingAria(pending)}>
          {m.waitingChip(pending)}
        </span>
      ) : null}
    </span>
  )
}

/** Official (star) or Verified (shield-check) catalog badge, per Figma `2937:10668`. */
export function CatalogInfoBadge({ badge }: { badge: MessagingCatalogPlatform['badge'] }) {
  const { t } = useI18n()
  const Icon = badge === 'official' ? Star : ShieldCheck

  return (
    <span className="msg-info-badge">
      <Icon aria-hidden className="msg-info-icon" />
      {t.messaging.catalog.badges[badge]}
    </span>
  )
}

/** Search + status filter, matching the Apps tab's one-row toolbar. */
export function MessagingToolbar({
  filter,
  onFilterChange,
  onQueryChange,
  placeholder,
  platforms,
  query
}: {
  filter: MessagingStatusFilter
  onFilterChange: (next: MessagingStatusFilter) => void
  onQueryChange: (next: string) => void
  placeholder: string
  platforms: readonly MessagingPlatformInfo[]
  query: string
}) {
  const { t } = useI18n()
  const m = t.messaging
  const counts = useMemo(() => messagingFilterCounts(platforms), [platforms])
  const tones = useMemo(() => availableMessagingTones(platforms), [platforms])
  const showFilter = tones.length > 1
  const activeFilter = clampMessagingFilter(filter, platforms)
  const [open, setOpen] = useState(false)
  const active = activeFilter !== 'all' ? counts[activeFilter] : 0

  return (
    <div className="conn-toolbar-wrap">
      <div className="conn-toolbar msg-toolbar">
        <div className="conn-search msg-search" data-slot="search-field">
          <Codicon aria-hidden className="conn-search-icon" name="search" size="1rem" />
          <input
            aria-label={placeholder}
            onChange={event => onQueryChange(event.target.value)}
            placeholder={placeholder}
            type="text"
            value={query}
          />
          {query ? (
            <button
              aria-label={m.clearSearch}
              className="conn-search-clear"
              onClick={() => onQueryChange('')}
              type="button"
            >
              <Codicon aria-hidden name="close" size="0.75rem" />
            </button>
          ) : null}
        </div>

        {showFilter ? (
          <Popover onOpenChange={setOpen} open={open}>
            <PopoverAnchor>
              <PopoverTrigger asChild>
                <button
                  aria-expanded={open}
                  className={cn('conn-filter-btn msg-filter-btn', (open || activeFilter !== 'all') && 'is-active')}
                  type="button"
                >
                  <span>{m.filter}</span>
                  {activeFilter === 'all' ? null : <span className="conn-filter-badge msg-filter-dot">·</span>}
                  {activeFilter === 'all' ? null : (
                    <span className="conn-filter-badge msg-filter-count">{active}</span>
                  )}
                  <Codicon aria-hidden className="msg-filter-chevron" name="chevron-down" size="0.75rem" />
                </button>
              </PopoverTrigger>
            </PopoverAnchor>
            <PopoverContent align="end" className="msg-filter-popover" sideOffset={8} variant="menu">
              <p className="msg-filter-label">{m.filterShow}</p>
              <div aria-label={m.filter} className="msg-filter-options" role="radiogroup">
                {(['all', ...tones] as const).map(tone => {
                  const selected = activeFilter === tone

                  return (
                    <button
                      aria-checked={selected}
                      className={cn('msg-filter-option', selected && 'is-selected')}
                      key={tone}
                      onClick={() => {
                        onFilterChange(tone)
                        setOpen(false)
                      }}
                      role="radio"
                      type="button"
                    >
                      <span aria-hidden className="msg-filter-check">
                        {selected ? <Codicon name="check" size="0.875rem" /> : null}
                      </span>
                      <span className="msg-filter-option-label">{m.statusFilter[tone]}</span>
                      <span className="msg-filter-option-count">{counts[tone]}</span>
                    </button>
                  )
                })}
              </div>
            </PopoverContent>
          </Popover>
        ) : null}
      </div>
    </div>
  )
}

function MessagingRow({
  onOpen,
  pending,
  platform
}: {
  onOpen: () => void
  pending: number
  platform: MessagingPlatformInfo
}) {
  const { t } = useI18n()
  const m = t.messaging
  const setup = platformIsSetUp(platform)

  return (
    <div className="conn-app-row msg-app-row">
      <button className="conn-app-trigger" onClick={onOpen} type="button">
        <span className="conn-logo-tile">
          <PlatformAvatar
            className="conn-logo-mark"
            platformId={platform.id}
            platformName={platform.name}
          />
        </span>
        <span className="conn-app-text">
          <span className="msg-app-name-row">
            <span className="conn-app-name">{platform.name}</span>
            {/* A "Not set up" row is its own state: its Set up button is the only cue it needs. */}
            {setup ? <MessagingChips pending={pending} platform={platform} /> : null}
          </span>
          <span className="conn-app-desc msg-app-desc">{catalogDescription(platform.description)}</span>
        </span>
      </button>
      <button className="conn-cta-btn is-manage msg-row-action" onClick={onOpen} type="button">
        {setup ? m.manage : m.setUp}
      </button>
    </div>
  )
}

function CatalogRow({
  onOpen,
  row
}: {
  onOpen: () => void
  row: MessagingCatalogPlatform
}) {
  const { t } = useI18n()

  return (
    <div className="conn-app-row msg-app-row">
      <button className="conn-app-trigger" onClick={onOpen} type="button">
        <span className="conn-logo-tile">
          <PlatformAvatar className="conn-logo-mark" platformId={row.name} platformName={row.title} />
        </span>
        <span className="conn-app-text">
          <span className="msg-app-name-row">
            <span className="conn-app-name">{row.title}</span>
            <CatalogInfoBadge badge={row.badge} />
          </span>
          <span className="conn-app-desc msg-app-desc">{catalogDescription(row.summary)}</span>
        </span>
      </button>
      <button className="conn-cta-btn is-manage msg-row-action" onClick={onOpen} type="button">
        {t.messaging.catalog.install}
      </button>
    </div>
  )
}

interface SectionSpec<T> {
  id: 'available' | 'not-set-up' | 'set-up'
  items: readonly T[]
  title: string
}

/** Set up, Not set up, Available to install: one sentence-case head and one two-column card each. */
export function MessagingList({
  catalog,
  filter,
  onFilterChange,
  onOpenCatalog,
  onOpenPlatform,
  onQueryChange,
  pendingByPlatform,
  platforms,
  query,
  restartNotice
}: {
  catalog: readonly MessagingCatalogPlatform[]
  filter: MessagingStatusFilter
  onFilterChange: (next: MessagingStatusFilter) => void
  onOpenCatalog: (row: MessagingCatalogPlatform) => void
  onOpenPlatform: (platform: MessagingPlatformInfo) => void
  onQueryChange: (next: string) => void
  pendingByPlatform: Record<string, number>
  platforms: readonly MessagingPlatformInfo[]
  query: string
  restartNotice?: React.ReactNode
}) {
  const { t } = useI18n()
  const m = t.messaging
  const needle = normalize(query)
  const activeFilter = clampMessagingFilter(filter, platforms)
  const visiblePlatforms = platforms.filter(platform => messagingMatches(platform, activeFilter, query))
  const visibleCatalog = catalog.filter(
    row => activeFilter === 'all' && (!needle || normalize(`${row.title} ${row.name}`).includes(needle))
  )

  const sections: SectionSpec<MessagingPlatformInfo | MessagingCatalogPlatform>[] = [
    {
      id: 'set-up',
      items: visiblePlatforms.filter(platform => platformIsSetUp(platform)),
      title: m.sections.setUp
    },
    {
      id: 'not-set-up',
      items: visiblePlatforms.filter(platform => !platformIsSetUp(platform)),
      title: m.sections.notSetUp
    },
    { id: 'available', items: visibleCatalog, title: m.catalog.sectionTitle }
  ]
  const populated = sections.filter(section => section.items.length > 0)

  return (
    <>
      <PageStickyControls>
        <MessagingToolbar
          filter={activeFilter}
          onFilterChange={onFilterChange}
          onQueryChange={onQueryChange}
          placeholder={m.search}
          platforms={platforms}
          query={query}
        />
      </PageStickyControls>
      {restartNotice ? <div className="msg-notices">{restartNotice}</div> : null}

      {populated.length === 0 ? (
        <PageCard className="conn-empty msg-empty">
          <p className="conn-empty-title">{m.emptyTitle}</p>
          <p className="conn-empty-body">{query ? m.emptyQuery(query) : m.emptyBody}</p>
        </PageCard>
      ) : (
        <div className="conn-sections msg-sections">
          {populated.map(section => (
            <PageSection
              className="conn-section msg-section"
              key={section.id}
              meta={section.items.length}
              title={section.title}
            >
              <PageCard>
                <div className="conn-grid msg-grid">
                  {section.id === 'available'
                    ? (section.items as MessagingCatalogPlatform[]).map(row => (
                        <CatalogRow key={row.name} onOpen={() => onOpenCatalog(row)} row={row} />
                      ))
                    : (section.items as MessagingPlatformInfo[]).map(platform => (
                        <MessagingRow
                          key={platform.id}
                          onOpen={() => onOpenPlatform(platform)}
                          pending={pendingByPlatform[platform.id] ?? 0}
                          platform={platform}
                        />
                      ))}
                </div>
              </PageCard>
            </PageSection>
          ))}
        </div>
      )}
    </>
  )
}
