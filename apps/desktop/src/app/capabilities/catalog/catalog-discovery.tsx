import './catalog-discovery.css'

import { featuredPicks, groupCatalogPlugins, isOfficialSkillSource, PLUGIN_CATEGORIES } from '@hermes/shared'
import { memo, type ReactNode, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { memoArgs } from '@/lib/memo-args'

import { BENTO_COLUMNS, packBento } from './catalog-bento'
import type { CatalogCardVariant } from './catalog-card'
import { pluginTier, type PluginTier } from './catalog-curation'
import { type CatalogEntry, type CatalogKind, catalogLabel } from './catalog-data'
import { CatalogDeveloper } from './catalog-developer'
import { CatalogFeaturedSlider } from './catalog-featured-slider'
import { CatalogMoreButton } from './catalog-more-button'
import { catalogCategories } from './catalog-query'

/** Fewest cards a category needs for its own shelf; smaller ones share "More to explore". */
const MIN_SHELF = 3

/** The provider sources with a further page, the ones loading it, and the fetch that loads the next page of the named ones. */
export interface SourceMore {
  sources: string[]
  pending: string[]
  onMore: (sources: string[]) => void
}

/** A provider's "Load more" in the shelf idiom: under the rows it extends, for the sources with a page left
 *  (`sources` narrows them to one shelf; a list ends with every source it shows). */
export function ProviderMoreButton({
  more,
  sources,
  labels
}: {
  more: SourceMore | undefined
  sources?: string[]
  labels?: Record<string, string>
}) {
  const { t } = useI18n()
  const pending = (sources ?? more?.sources ?? []).filter(source => more?.sources.includes(source))

  if (!more || pending.length === 0) {
    return null
  }

  return (
    <Button
      className="mt-4"
      disabled={pending.some(source => more.pending.includes(source))}
      onClick={() => more.onMore(pending)}
      size="sm"
      variant="text"
    >
      {t.catalog.provider.more(pending.map(source => labels?.[source] ?? source).join(', '))}
    </Button>
  )
}

/** A shelf ranks by its most-starred entry, so the strongest categories lead. */
const topStars = (items: CatalogEntry[]) => items.reduce((top, entry) => Math.max(top, entry.stars ?? -1), -1)

/** Skill shelves in one pass over the feed: it is ~100k rows, and a filter per category froze the
 *  Capabilities page for seconds on every visit. */
function skillSections(entries: CatalogEntry[]): [string, string, CatalogEntry[]][] {
  const buckets = new Map<string, CatalogEntry[]>()

  for (const entry of entries) {
    const bucket = buckets.get(entry.category)

    if (bucket) {
      bucket.push(entry)
    } else {
      buckets.set(entry.category, [entry])
    }
  }

  return catalogCategories(entries).map(([key, meta]) => [key, meta.label, buckets.get(key) ?? []])
}

/** Plugin tiers in page order; community keeps its category shelves. */
const PLUGIN_TIERS: Exclude<PluginTier, 'community'>[] = ['official', 'verified']

/** Category shelves shown at first, and how many more each viewport batch / "Show more" adds. */
const CATEGORY_PAGE = 3

/** Initial rows rendered for large tiered shelves (Official / Verified) before "Show more". */
const TIER_ROWS_PAGE = 4

/** Rows of the mixed "More to explore" shelf shown at first, and per "Show more". */
const LOOSE_ROWS_PAGE = 2
const WEEK_MS = 7 * 24 * 60 * 60 * 1000

/** The featured rotation's clock: it turns weekly, so the shelves below re-derive at most weekly. */
const currentWeek = () => Math.floor(Date.now() / WEEK_MS)

/** Partition once: provider shelves must not add one whole-feed scan per source. */
function providerSections(entries: CatalogEntry[], kind: CatalogKind, sources?: Record<string, string>) {
  const shelves =
    kind === 'skills'
      ? Object.entries(sources ?? {}).map(([source, label]) => ({ source, label, items: [] as CatalogEntry[] }))
      : []
  const buckets = new Map(shelves.map(shelf => [shelf.source, shelf.items]))

  if (!buckets.size) {
    return { providerShelves: [], publicEntries: entries }
  }

  const publicEntries: CatalogEntry[] = []

  for (const entry of entries) {
    const bucket = entry.provider ? buckets.get(entry.source) : undefined

    if (bucket) {
      bucket.push(entry)
    } else {
      publicEntries.push(entry)
    }
  }

  return { providerShelves: shelves.filter(shelf => shelf.items.length), publicEntries }
}

/** The discovery page's picks and shelves: one pass over the (~100k-row) feed, memoized on its
 *  identity so a revisit renders from the last result instead of regrouping the feed. */
const discoveryShelves = memoArgs(
  (
    entries: CatalogEntry[],
    kind: CatalogKind,
    narrowed: boolean,
    byCategory: boolean,
    week: number,
    sources: Record<string, string> | undefined
  ) => {
    const { providerShelves, publicEntries } = providerSections(entries, kind, sources)

    // Same pick as the website: curated ranks from the feed, rotated weekly.
    // Every curated pick, this week's first; more than one becomes a slider.
    const featured = narrowed
      ? []
      : featuredPicks(
          publicEntries,
          entry => ({
            featured: entry.featured,
            official: kind === 'plugins' ? pluginTier(entry) === 'official' : isOfficialSkillSource(entry.source),
            pictured: Boolean(entry.imageUrl),
            addedAt: entry.addedAt,
            stars: entry.stars
          }),
          week * WEEK_MS
        )

    // A slide leaves its shelf, as the single hero always did.
    const slides = new Set(featured)
    const others = publicEntries.filter(entry => !slides.has(entry))
    const byTier = kind === 'plugins' && !byCategory

    const tiers = byTier
      ? PLUGIN_TIERS.map(tier => ({ tier, items: others.filter(entry => pluginTier(entry) === tier) })).filter(
          ({ items }) => items.length
        )
      : []

    const remaining = byTier ? others.filter(entry => pluginTier(entry) === 'community') : others

    // Plugins with an unlisted category land in `general`, as in every other plugin grouping.
    const sections: [string, string, CatalogEntry[]][] = (
      kind === 'plugins'
        ? groupCatalogPlugins(remaining).map(
            ([key, items]) => [key, PLUGIN_CATEGORIES[key].label, items] as [string, string, CatalogEntry[]]
          )
        : skillSections(remaining)
    ).sort((a, b) => topStars(b[2]) - topStars(a[2]))

    return { featured, tiers, sections, providerShelves }
  }
)

export const CatalogDiscovery = memo(function CatalogDiscovery({
  entries,
  kind,
  card,
  onCategory,
  onSource,
  sources,
  sourceMore,
  actions,
  narrowed,
  byCategory
}: {
  entries: CatalogEntry[]
  kind: CatalogKind
  card: (entry: CatalogEntry, index: number, variant: CatalogCardVariant, placement?: React.CSSProperties) => ReactNode
  onCategory: (category: string) => void
  onSource?: (source: string) => void
  sources?: Record<string, string>
  /** Provider sources with a further page: their shelves end with that source's "Load more". */
  sourceMore?: SourceMore
  actions?: ReactNode
  /** A tier filter is on: the shelves show only those tiers, so no hero pick. */
  narrowed?: boolean
  /** Several categories picked: one shelf per category, tiers and small-shelf folding off. */
  byCategory?: boolean
}) {
  const { t } = useI18n()
  const [categoryLimit, setCategoryLimit] = useState(CATEGORY_PAGE)
  const [looseRows, setLooseRows] = useState(LOOSE_ROWS_PAGE)
  const [tierRows, setTierRows] = useState<Record<string, number>>({})
  // Provider shelves the user asked to extend: each one then lays out every card it has loaded,
  // so its "Load more" reveals the next cards in place instead of only filling the hidden tail.
  const [expandedSources, setExpandedSources] = useState<string[]>([])
  const moreShelvesRef = useRef<HTMLDivElement>(null)
  const title = kind === 'plugins' ? t.skills.tabPlugins : t.skills.tabSkills
  const { featured, tiers, sections, providerShelves } = discoveryShelves(
    entries,
    kind,
    Boolean(narrowed),
    Boolean(byCategory),
    currentWeek(),
    sources
  )
  const tiered = tiers.map(({ tier, items }) => ({ tier, ...t.catalog.tiers[tier], items }))

  // A category too small to fill a row reads as a stray full-width strip; those
  // fold into one mixed shelf at the end instead.
  // (A category the user picked always gets its own shelf, however small.)
  const minShelf = byCategory ? 1 : MIN_SHELF
  const shelves = sections.filter(([, , items]) => items.length >= minShelf)
  const loose = sections.filter(([, , items]) => items.length < minShelf).flatMap(([, , items]) => items)
  const hasMoreShelves = shelves.length > categoryLimit

  // Incrementally reveal the next batch of category shelves as the user approaches the bottom.
  useEffect(() => {
    const sentinel = moreShelvesRef.current

    if (!hasMoreShelves || !sentinel || typeof IntersectionObserver === 'undefined') {
      return
    }

    const observer = new IntersectionObserver(
      observed => {
        if (observed.some(entry => entry.isIntersecting)) {
          setCategoryLimit(value => value + CATEGORY_PAGE)
        }
      },
      { rootMargin: '600px 0px' }
    )

    observer.observe(sentinel)

    return () => observer.disconnect()
  }, [hasMoreShelves, categoryLimit])
  const renderPacked = (packed: ReturnType<typeof packBento>) => (
    <div className="catalog-bento" data-catalog-hover-group>
      {packed.map(tile =>
        card(tile.entry, tile.row, tile.variant, {
          '--bento-x': tile.column + 1,
          '--bento-y': tile.row + 1,
          '--bento-w': tile.w,
          '--bento-h': tile.h
        } as React.CSSProperties)
      )}
    </div>
  )

  return (
    <div className="catalog-discovery">
      {featured.length > 0 && (
        <section data-catalog-section="featured">
          <header className="catalog-section-heading">
            <h2>{t.catalog.discoverKind(title)}</h2>
          </header>
          <CatalogFeaturedSlider slides={featured.map((entry, index) => card(entry, index, 'hero'))} />
        </section>
      )}
      {providerShelves.map(({ source, label, items }, index) => {
        const expanded = expandedSources.includes(source)
        const packed = packBento(
          items,
          BENTO_COLUMNS,
          expanded ? Math.max(3, Math.ceil(items.length / BENTO_COLUMNS)) : undefined,
          index % 2 === 1
        )
        const shelfMore = sourceMore && {
          ...sourceMore,
          onMore: (named: string[]) => {
            setExpandedSources(current => [...new Set([...current, ...named])])
            sourceMore.onMore(named)
          }
        }

        return (
          <section data-catalog-section={source} key={source}>
            <header className="catalog-section-heading">
              <h2>
                <Button
                  className="text-[length:inherit] font-[inherit] text-(--ui-text-primary) hover:text-(--ui-text-primary)"
                  onClick={() => onSource?.(source)}
                  size="inline"
                  variant="text"
                >
                  {label}
                </Button>
              </h2>
              {items.length > packed.length && (
                <Button onClick={() => onSource?.(source)} size="inline" variant="text">
                  {t.catalog.seeAll}
                  <Codicon name="arrow-right" />
                </Button>
              )}
            </header>
            {renderPacked(packed)}
            <ProviderMoreButton labels={sources} more={shelfMore} sources={[source]} />
          </section>
        )
      })}
      {tiered.map(({ tier, title: tierTitle, blurb, items }, index) => {
        const rows = tierRows[tier] ?? TIER_ROWS_PAGE
        const packed = packBento(items, BENTO_COLUMNS, rows, index % 2 === 1)

        return (
          <section data-catalog-section={tier} data-catalog-tier={tier} key={tier}>
            <header className="catalog-section-heading">
              <div>
                <h2>{tierTitle}</h2>
                <p>{blurb}</p>
              </div>
            </header>
            {renderPacked(packed)}
            {items.length > packed.length && (
              <CatalogMoreButton
                className="mt-4"
                onMore={() =>
                  setTierRows(current => ({ ...current, [tier]: (current[tier] ?? TIER_ROWS_PAGE) + TIER_ROWS_PAGE }))
                }
              />
            )}
          </section>
        )
      })}
      {shelves.slice(0, categoryLimit).map(([category, label, items], index) => {
        const packed = packBento(items, BENTO_COLUMNS, undefined, index % 2 === 1)

        return (
          <section data-catalog-section={category} key={category}>
            <header className="catalog-section-heading">
              <div>
                <h2>
                  <Button
                    className="text-[length:inherit] font-[inherit] text-(--ui-text-primary) hover:text-(--ui-text-primary)"
                    onClick={() => onCategory(category)}
                    size="inline"
                    variant="text"
                  >
                    {catalogLabel(label)}
                  </Button>
                </h2>
                <p>
                  {kind === 'plugins' ? PLUGIN_CATEGORIES[category]?.blurb : t.catalog.skillsFor(catalogLabel(label))}
                </p>
              </div>
              {items.length > packed.length && (
                <Button onClick={() => onCategory(category)} size="inline" variant="text">
                  {t.catalog.seeAll}
                  <Codicon name="arrow-right" />
                </Button>
              )}
            </header>
            {renderPacked(packed)}
          </section>
        )
      })}
      {hasMoreShelves && (
        <div ref={moreShelvesRef}>
          <CatalogMoreButton onMore={() => setCategoryLimit(value => value + CATEGORY_PAGE)} />
        </div>
      )}
      {loose.length > 0 && shelves.length <= categoryLimit && (
        <section data-catalog-section="more">
          <header className="catalog-section-heading">
            <div>
              <h2>{t.catalog.moreToExplore}</h2>
              <p>{t.catalog.moreToExploreBlurb}</p>
            </div>
          </header>
          {(() => {
            const packedLoose = packBento(loose, BENTO_COLUMNS, looseRows)

            return (
              <>
                {renderPacked(packedLoose)}
                {loose.length > packedLoose.length && (
                  <CatalogMoreButton className="mt-4" onMore={() => setLooseRows(value => value + LOOSE_ROWS_PAGE)} />
                )}
              </>
            )
          })()}
        </section>
      )}
      <CatalogDeveloper actions={actions} kind={kind} />
    </div>
  )
})
