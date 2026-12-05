import { PLUGIN_CATEGORIES } from '@hermes/shared'
import { useCallback, useLayoutEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'

import { type CatalogKind, catalogLabel } from './catalog-data'
import type { CatalogFacets } from './catalog-query'

export interface CatalogDrilldown {
  category: string
  /** The facets Back puts back: the same chips and rank the shelf was reached under. */
  previousFacets: CatalogFacets
  /** The page's scroll offset at the click; restored once the shelves are mounted again. */
  scrollTop: number
}

interface UseCatalogDrilldownOptions {
  facets: CatalogFacets
  /** The redesigned catalog only: Classic keeps its plain category filter. */
  enabled: boolean
  /** The page's scroller (the redesign scrolls the page; Classic scrolls the tab). */
  scroller: () => HTMLElement | null
  onChoose: (category: string) => void
  onRestore: (facets: CatalogFacets) => void
}

/** A shelf's "See all" opens one category as its own page. Back returns the exact facets and
 *  scroll offset the caller had, instead of dropping them at a filtered top. */
export function useCatalogDrilldown({ facets, enabled, scroller, onChoose, onRestore }: UseCatalogDrilldownOptions) {
  const [open, setOpen] = useState<CatalogDrilldown | null>(null)
  const pendingScroll = useRef<number | null>(null)
  // A chip change that leaves the drilled category no longer describes this page, so the trail is
  // derived from the facets rather than cleared in an effect (no one-frame stale Back).
  const active =
    enabled && open && facets.categories.length === 1 && facets.categories[0] === open.category ? open : null

  const drill = useCallback(
    (category: string) => {
      if (!enabled) {
        onChoose(category)

        return
      }

      // Chaining from the open category keeps the caller's original shelf and offset; entering
      // from the shelves again starts a fresh Back target.
      setOpen({
        category,
        previousFacets: active?.previousFacets ?? facets,
        scrollTop: active?.scrollTop ?? scroller()?.scrollTop ?? 0
      })
      onChoose(category)
      // The new page opens at its head, so its Back is on screen; Back restores the captured offset.
      const node = scroller()

      if (node) {
        node.scrollTop = 0
      }
    },
    [active, enabled, facets, onChoose, scroller]
  )

  const back = useCallback(() => {
    if (!active) {
      return
    }

    pendingScroll.current = active.scrollTop
    onRestore(active.previousFacets)
    setOpen(null)
  }, [active, onRestore])

  // Back restores the offset only after the shelves (and their paging) are back in the DOM.
  useLayoutEffect(() => {
    const top = pendingScroll.current

    if (top === null) {
      return
    }

    pendingScroll.current = null
    const node = scroller()

    if (!node) {
      return
    }

    node.scrollTop = top

    if (typeof requestAnimationFrame === 'function') {
      requestAnimationFrame(() => {
        node.scrollTop = top
      })
    }
  }, [active, scroller])

  return { active, back, drill }
}

/** The drilled category's own head: the way back, then the category and what it holds. */
export function CatalogDrilldownHead({
  active,
  count,
  kind,
  onBack
}: {
  active: CatalogDrilldown | null
  count: number
  kind: CatalogKind
  onBack: () => void
}) {
  const { t } = useI18n()

  if (!active) {
    return null
  }

  const label = catalogLabel(active.category)
  const blurb = kind === 'plugins' ? PLUGIN_CATEGORIES[active.category]?.blurb : t.catalog.skillsFor(label)

  return (
    <header className="catalog-drilldown-head">
      <Button onClick={onBack} size="sm" variant="text">
        <Codicon name="arrow-left" />
        {t.catalog.back}
      </Button>
      <div>
        <h2>{label}</h2>
        <p>
          {blurb ? `${blurb} · ` : null}
          {t.catalog.results(count)}
        </p>
      </div>
    </header>
  )
}
