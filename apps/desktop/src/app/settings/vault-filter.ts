import { useMemo, useState } from 'react'

export type VaultKindFilter = 'address' | 'all' | 'login' | 'payment'

/** Saved items before the list gets a search box: a handful is quicker to read than to filter. */
export const VAULT_SEARCH_FROM = 6

interface VaultFilterable {
  kind: string
  label: string
  origin: null | string
  /** Every site of a login that covers several; single-site items send only `origin`. */
  allowed_origins?: null | readonly string[]
  identifier?: null | string
}

const normalize = (value: null | string | undefined) => (value ?? '').trim().toLocaleLowerCase()

/** Items of `kind` whose label, identifier or any site contains `query` (case-insensitive). */
export function filterVaultItems<T extends VaultFilterable>(
  items: readonly T[],
  query: string,
  kind: VaultKindFilter
): T[] {
  const needle = normalize(query)

  return items.filter(
    item =>
      (kind === 'all' || item.kind === kind) &&
      [item.label, item.identifier, item.origin, ...(item.allowed_origins ?? [])].some(value =>
        normalize(value).includes(needle)
      )
  )
}

const noFilter = (owner: string) => ({ kind: 'all' as VaultKindFilter, owner, query: '' })

/** The list's search text and kind. They belong to one vault: another owner starts unfiltered, or a
 *  leftover search would make its vault look empty. */
export function useVaultFilter<T extends VaultFilterable>(items: readonly T[], owner: string) {
  const [saved, setSaved] = useState(() => noFilter(owner))
  const { kind, query } = saved.owner === owner ? saved : noFilter(owner)
  const visible = useMemo(() => filterVaultItems(items, query, kind), [items, kind, query])

  return {
    active: query.trim() !== '' || kind !== 'all',
    clear: () => setSaved(noFilter(owner)),
    kind,
    query,
    setKind: (next: VaultKindFilter) => setSaved({ kind: next, owner, query }),
    setQuery: (next: string) => setSaved({ kind, owner, query: next }),
    visible
  }
}

export type VaultFilter = Omit<ReturnType<typeof useVaultFilter>, 'visible'> & { shown: number }
