import { useMemo, useState } from 'react'
import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { SearchField } from '@/components/ui/search-field'
import { useI18n } from '@/i18n'
import { Search } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { openCommandPalettePage } from '@/store/command-palette'

import { AskHermesSettingsRow } from '../command-palette/ask-hermes'
import { SETTINGS_ROUTE } from '../routes'

import { SETTINGS_PAGE_SEARCH_SLOT } from './page-search-focus'
import { SettingsCard } from './settings-card'
import { filterSettingsSearchEntries, type SettingsSearchEntry, settingsSearchTargetQuery } from './settings-search'

/** State for a page-level search: the query, whether it is active, and the scored hits. */
export interface SettingsPageSearchState {
  isSearching: boolean
  query: string
  results: SettingsSearchEntry[]
  setQuery: (query: string) => void
}

export function useSettingsPageSearch(entries: readonly SettingsSearchEntry[]): SettingsPageSearchState {
  const [query, setQuery] = useState('')
  const isSearching = query.trim().length > 0
  const results = useMemo(
    () => (isSearching ? filterSettingsSearchEntries([...entries], query) : []),
    [entries, isSearching, query]
  )

  return { isSearching, query, results, setQuery }
}

interface SettingsPageSearchFieldProps {
  onChange: (value: string) => void
  placeholder: string
  value: string
  className?: string
}

/** The top-of-page search: full width, under the page title/description, above the first group. */
export function SettingsPageSearchField({ className, onChange, placeholder, value }: SettingsPageSearchFieldProps) {
  return (
    <div className={cn('pb-4', className)} data-slot={SETTINGS_PAGE_SEARCH_SLOT}>
      <SearchField
        aria-label={placeholder}
        containerClassName="w-full"
        escapeClears
        onChange={onChange}
        placeholder={placeholder}
        value={value}
        variant="box"
      />
    </div>
  )
}

interface SettingsPageSearchResultsProps {
  entries: readonly SettingsSearchEntry[]
  /** Called when a hit is chosen, so the page can drop the query and reveal the target. */
  onSelect?: () => void
  query: string
}

/** Hits grouped under the page (sub-page) they live on, each row deep-linking to that row. */
export function SettingsPageSearchResults({ entries, onSelect, query }: SettingsPageSearchResultsProps) {
  const navigate = useNavigate()
  const groups = useMemo(() => {
    const grouped = new Map<string, SettingsSearchEntry[]>()

    for (const entry of entries) {
      const existing = grouped.get(entry.context)

      if (existing) {
        existing.push(entry)
      } else {
        grouped.set(entry.context, [entry])
      }
    }

    return [...grouped.entries()]
  }, [entries])

  if (groups.length === 0) {
    return <SettingsPageSearchEmpty query={query} />
  }

  return (
    <div className="flex flex-col gap-5" data-slot="settings-page-search-results">
      {groups.map(([heading, hits]) => (
        <section aria-label={heading} key={heading}>
          <h3 className="mb-2 text-xs font-semibold uppercase text-muted-foreground">{heading}</h3>
          <SettingsCard classicClassName="grid gap-1">
            {hits.map(entry => {
              const Icon = entry.icon

              return (
                <button
                  className="flex w-full items-start gap-3 px-3 py-2 text-left transition-colors hover:bg-accent/50 focus-visible:bg-accent/50 focus-visible:outline-none"
                  key={entry.id}
                  onClick={() => {
                    onSelect?.()
                    void navigate(`${SETTINGS_ROUTE}?${settingsSearchTargetQuery(entry.target)}`)
                  }}
                  type="button"
                >
                  <Icon className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
                  <span className="min-w-0">
                    <span className="block truncate text-[length:var(--conversation-text-font-size)] text-foreground">
                      {entry.label}
                    </span>
                    {entry.description && (
                      <span className="mt-0.5 block truncate text-[length:var(--conversation-caption-font-size)] text-muted-foreground">
                        {entry.description}
                      </span>
                    )}
                  </span>
                </button>
              )
            })}
          </SettingsCard>
        </section>
      ))}
      <AskHermesSettingsRow onSelect={onSelect} query={query} />
    </div>
  )
}

/** The shared "nothing here" state, with the exact query carried into the full settings palette. */
export function SettingsPageSearchEmpty({ query }: { query: string }) {
  const { t } = useI18n()

  return (
    <div className="flex flex-col items-center gap-2 px-2 py-10 text-center" data-slot="settings-page-search-empty">
      <Search className="size-5 text-muted-foreground" />
      <p className="text-[length:var(--conversation-text-font-size)] text-foreground">
        {t.settings.search.noResults(query)}
      </p>
      <Button
        onClick={() => openCommandPalettePage('settings', query)}
        size="inline"
        type="button"
        variant="textStrong"
      >
        <Codicon aria-hidden name="search" />
        {t.settings.search.searchAll}
      </Button>
      <AskHermesSettingsRow query={query} />
    </div>
  )
}
