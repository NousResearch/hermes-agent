import '../catalog/catalog-discovery.css'

import { type ReactNode, useId, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { useI18n } from '@/i18n'
import { Category as IconCategory, Database as IconDatabase, Filter2 as IconFilter2 } from '@/lib/icons'

import { type BrowseModel, type BrowseStatus } from './browse'
import { useConnectionsCopy } from './redesign/connections-copy'
import type { ConnectionCategoryKey } from './redesign/taxonomy'
import type { ConnectorSegmentId, ConnectorsFilter, ConnectorSourceId } from './types'

/** Chips shown before the rest collapse behind "+N"; a picked chip always shows. */
const VISIBLE_CHIPS = 4

interface ChipRow {
  count: number
  id: string
  label: string
}

export interface ConnectorsFilterBarProps {
  categoryName: (id: ConnectionCategoryKey) => string
  filter: ConnectorsFilter
  model: BrowseModel
  onFilterChange: (next: ConnectorsFilter) => void
}

/**
 * The classic Connectors page's filter row, laid out like the Plugins catalog's: a Category /
 * Source switch, "All" plus chips (the rest behind "+N"), and a Filters popover with status,
 * categories and source. Same CSS classes as the catalog, so both pages read alike.
 */
export function ConnectorsFilterBar({ categoryName, filter, model, onFilterChange }: ConnectorsFilterBarProps) {
  const { t } = useI18n()
  const c = t.catalog
  const page = t.connectorsPage
  const conn = useConnectionsCopy()
  const panelId = useId()
  const [mode, setMode] = useState<'categories' | 'sources'>('categories')
  const [open, setOpen] = useState(false)
  const [more, setMore] = useState(false)

  const categories = filter.categories ?? []
  const sources = filter.sources ?? []
  const set = (patch: Partial<ConnectorsFilter>) => onFilterChange({ ...filter, ...patch })

  const sourceLabel = (id: ConnectorSourceId) => (id === 'managed' ? page.card.kindManaged : page.residencyLocal)
  const statusLabel = (id: BrowseStatus) => (id === 'local' ? page.residencyLocal : page.segment[id])

  const categoryRows: ChipRow[] = model.facets.categories.map(entry => ({
    count: entry.count,
    id: entry.id,
    label: categoryName(entry.id)
  }))
  const sourceRows: ChipRow[] = model.facets.sources
    .filter(entry => entry.count > 0 || sources.includes(entry.id))
    .map(entry => ({ count: entry.count, id: entry.id, label: sourceLabel(entry.id) }))

  const rows = mode === 'categories' ? categoryRows : sourceRows
  const selected: readonly string[] = mode === 'categories' ? categories : sources
  const isSelected = (row: ChipRow) => selected.includes(row.id)

  const toggle = (kind: 'categories' | 'sources', id: string) => {
    const current: readonly string[] = kind === 'categories' ? categories : sources
    const next = current.includes(id) ? current.filter(value => value !== id) : [...current, id]

    set(kind === 'categories' ? { categories: next } : { sources: next as ConnectorSourceId[] })
  }

  // A chip click picks just that one (like the Plugins chips); the popover toggles several.
  const pickOnly = (row: ChipRow | null) => {
    const next = row === null || (isSelected(row) && selected.length === 1) ? [] : [row.id]

    set(mode === 'categories' ? { categories: next } : { sources: next as ConnectorSourceId[] })
  }

  const visible = rows.filter((row, index) => index < VISIBLE_CHIPS || isSelected(row))
  const overflow = rows.filter(row => !visible.includes(row))

  return (
    <div className="catalog-filter-bar" data-connectors-filters>
      <div className="catalog-filter-row">
        <div className="catalog-filter-mode">
          <SegmentedControl
            onChange={setMode}
            options={[
              { id: 'categories', label: c.category, icon: IconCategory },
              { id: 'sources', label: c.source, icon: IconDatabase }
            ]}
            sizing="content"
            value={mode}
          />
        </div>

        <div className="catalog-filter-chips">
          <Button
            aria-pressed={selected.length === 0}
            onClick={() => pickOnly(null)}
            size="xs"
            variant={selected.length === 0 ? 'default' : 'outline'}
          >
            {t.skills.all}
          </Button>
          <span aria-hidden className="px-1 text-(--ui-text-quaternary)">
            /
          </span>
          {visible.map(row => (
            <Button
              aria-pressed={isSelected(row)}
              key={row.id}
              onClick={() => pickOnly(row)}
              size="xs"
              variant={isSelected(row) ? 'default' : 'outline'}
            >
              {row.label}
              <span className="ml-1 tabular-nums opacity-60">{row.count}</span>
            </Button>
          ))}
          {overflow.length > 0 ? (
            <Popover onOpenChange={setMore} open={more}>
              <PopoverTrigger asChild>
                <Button aria-label={c.more} size="xs" variant="secondary">{`+${overflow.length}`}</Button>
              </PopoverTrigger>
              <PopoverContent align="start" className="w-72 max-h-80 overflow-y-auto p-2" variant="menu">
                <div className="flex flex-wrap gap-1.5">
                  {overflow.map(row => (
                    <Button
                      aria-pressed={isSelected(row)}
                      key={row.id}
                      onClick={() => {
                        pickOnly(row)
                        setMore(false)
                      }}
                      size="xs"
                      variant={isSelected(row) ? 'default' : 'outline'}
                    >
                      {row.label}
                      <span className="ml-1 tabular-nums opacity-60">{row.count}</span>
                    </Button>
                  ))}
                </div>
              </PopoverContent>
            </Popover>
          ) : null}
        </div>

        <div className="catalog-filter-trigger">
          <Popover onOpenChange={setOpen} open={open}>
            <PopoverTrigger asChild>
              <Button
                aria-expanded={open}
                aria-label={model.active > 0 ? `${c.filters} · ${model.active}` : c.filters}
                className={model.active > 0 ? 'catalog-filter-btn is-filtered' : 'catalog-filter-btn'}
                data-active={model.active > 0 || undefined}
                size="sm"
                type="button"
                variant="ghost"
              >
                <IconFilter2 />
                <span className="catalog-filter-btn-label" id={`${panelId}-label`}>
                  {c.filters}
                  {model.active > 0 && ` · ${model.active}`}
                </span>
              </Button>
            </PopoverTrigger>
            <PopoverContent
              align="end"
              aria-label={c.filters}
              className="w-80 max-w-[calc(100vw-2rem)] p-4"
              side="bottom"
              variant="menu"
            >
              <div className="flex max-h-[min(60vh,28rem)] flex-col gap-4 overflow-y-auto" data-connectors-expanded-filters>
                <div className="flex items-center justify-between gap-3">
                  <span className="text-sm font-medium">{c.filters}</span>
                  <span className="flex items-center gap-3">
                    <span className="text-xs text-(--ui-text-tertiary)">{c.results(model.total)}</span>
                    <Button
                      onClick={() => set({ categories: [], segment: 'all', sources: [] })}
                      size="inline"
                      variant="text"
                    >
                      {c.clearFilters}
                    </Button>
                  </span>
                </div>

                <FacetGroup label={conn.filters.status}>
                  {model.facets.statuses.map(entry => (
                    <Button
                      aria-pressed={filter.segment === entry.id}
                      key={entry.id}
                      onClick={() => set({ segment: entry.id as ConnectorSegmentId })}
                      size="xs"
                      variant={filter.segment === entry.id ? 'default' : 'outline'}
                    >
                      {statusLabel(entry.id)}
                      <span className="ml-1 tabular-nums opacity-60">{entry.count}</span>
                    </Button>
                  ))}
                </FacetGroup>

                <FacetGroup label={conn.filters.categories}>
                  {categoryRows.map(row => (
                    <Button
                      aria-pressed={categories.includes(row.id)}
                      key={row.id}
                      onClick={() => toggle('categories', row.id)}
                      size="xs"
                      variant={categories.includes(row.id) ? 'default' : 'outline'}
                    >
                      {row.label}
                      <span className="ml-1 tabular-nums opacity-60">{row.count}</span>
                    </Button>
                  ))}
                </FacetGroup>

                {sourceRows.length > 1 || sources.length > 0 ? (
                  <FacetGroup label={c.source}>
                    {sourceRows.map(row => (
                      <Button
                        aria-pressed={sources.includes(row.id as ConnectorSourceId)}
                        key={row.id}
                        onClick={() => toggle('sources', row.id)}
                        size="xs"
                        variant={sources.includes(row.id as ConnectorSourceId) ? 'default' : 'outline'}
                      >
                        {row.label}
                        <span className="ml-1 tabular-nums opacity-60">{row.count}</span>
                      </Button>
                    ))}
                  </FacetGroup>
                ) : null}
              </div>
            </PopoverContent>
          </Popover>
        </div>
      </div>
    </div>
  )
}

function FacetGroup({ children, label }: { children: ReactNode; label: string }) {
  return (
    <div className="flex flex-col gap-2">
      <span className="text-xs text-(--ui-text-tertiary)">{label}</span>
      <div className="flex flex-wrap gap-1.5">{children}</div>
    </div>
  )
}
