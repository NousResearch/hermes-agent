/**
 * Closing a tab returns to the tab that opened it (Chromium's opener order;
 * inspired by Poke/Cognition's Dec 4 2026 release note "Closing workspace tabs
 * returns to their opener").
 *
 * A tab strip remembers ONE relation: the tab just opened AND fronted, and the
 * tab that was active when it opened. Closing that tab while it is still the
 * active one goes back to its opener instead of whichever neighbour slides into
 * its slot. Activating any other tab forgets the relation, so once the user has
 * moved on, closing falls back to the strip's positional rule.
 */

export interface TabOpener {
  readonly opener: string
  readonly tab: string
}

/** The relation a newly fronted `tab` gets; null when nothing was active before it. */
export function openedFrom(tab: string, opener: null | string | undefined): null | TabOpener {
  return opener && opener !== tab ? { opener, tab } : null
}

/** The relation after `active` is fronted: kept only while its own tab stays in front. */
export function keepOpener(relation: null | TabOpener, active: null | string): null | TabOpener {
  return relation && relation.tab === active ? relation : null
}

/** The tab to front after closing the active `closed`: its opener when that is still open, else `fallback`. */
export function closeTarget<T extends null | string>(
  relation: null | TabOpener,
  closed: string,
  remaining: readonly string[],
  fallback: T
): string | T {
  return relation && relation.tab === closed && remaining.includes(relation.opener) ? relation.opener : fallback
}
