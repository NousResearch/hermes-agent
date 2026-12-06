import type { Contribution } from '@/contrib/types'

// Sidebar-nav preferences — the `sidebarNav.prefs` registry area. A plugin
// (the sidebar manager) hides nav rows or re-orders them by CONTRIBUTING a
// preference; core still owns rendering and merges every contribution at
// render, so a preference only ever moves or drops a row that would otherwise
// render, and an id naming a row that does not exist is inert.
//
// Why a contribution and not a persisted `host.sidebar.hide()` store: the
// `host` singleton cannot tell which plugin wrote a preference, so a persisted
// write would outlive the plugin that made it (a hidden row with nothing left
// to restore it) and two plugins would overwrite each other's order. A
// contribution is attributed, merged with a stated rule, and dropped by the
// loader's per-plugin disposer on disable/reload — the rows come back on their
// own. The USER's choices persist in the plugin's own `ctx.storage`; the plugin
// re-contributes them on register.

export const SIDEBAR_NAV_PREFS_AREA = 'sidebarNav.prefs'
export const SIDEBAR_NAV_ORGANIZER_AREA = 'sidebarNav.organizer'

export interface SidebarNavOrganizerState {
  order: string[]
  grouped: string[]
  expanded: boolean
}

/** The lowest order, then lexicographically first id owns this interactive layout.
 *  Its callback persists a complete replacement state in the contributing plugin. */
export interface SidebarNavOrganizerContribution {
  state: SidebarNavOrganizerState
  onChange: (nextState: SidebarNavOrganizerState) => void
}

/** Registry ties use registration sequence, which changes whenever a plugin
 * republishes its state. Resolve ownership independently of that sequence. */
export function resolveSidebarNavOrganizer(contributions: readonly Contribution[]): Contribution | undefined {
  return [...contributions].sort(
    (a, b) => (a.order ?? 0) - (b.order ?? 0) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0)
  )[0]
}

export function applySidebarNavOrganizer<T extends { id: string }>(
  items: readonly T[],
  contributions: readonly Contribution[]
): { main: T[]; group: T[]; expanded: boolean } | null {
  if (!contributions.length) {
    return null
  }

  const state = (resolveSidebarNavOrganizer(contributions)?.data as SidebarNavOrganizerContribution | undefined)?.state
  const byId = new Map(items.map(item => [item.id, item]))
  const grouped = new Set(cleanIds(state?.grouped))
  const ordered: T[] = []
  const seen = new Set<string>()

  for (const id of [...cleanIds(state?.order), ...items.map(item => item.id)]) {
    const item = byId.get(id)

    if (item && !seen.has(id)) {
      ordered.push(item)
      seen.add(id)
    }
  }

  return {
    main: ordered.filter(item => !grouped.has(item.id)),
    group: ordered.filter(item => grouped.has(item.id)),
    expanded: state?.expanded ?? true
  }
}

/** Move before a target row (or append to a lane); keep non-visible ids in
 *  the plugin's state so mode switches and flat hides do not erase choices. */
export function moveSidebarNavItem(
  state: SidebarNavOrganizerState,
  visibleIds: readonly string[],
  id: string,
  lane: 'main' | 'group',
  beforeId?: string
): SidebarNavOrganizerState {
  if (!visibleIds.includes(id) || id === beforeId) {
    return state
  }

  const grouped = new Set(cleanIds(state.grouped))

  if (lane === 'group') {
    grouped.add(id)
  } else {
    grouped.delete(id)
  }

  const all = [...new Set([...cleanIds(state.order), ...visibleIds])].filter(entry => entry !== id)
  const destination = all.findIndex(entry => entry === beforeId)

  if (destination >= 0) {
    all.splice(destination, 0, id)
  } else {
    const laneIds = all.filter(entry => visibleIds.includes(entry) && grouped.has(entry) === (lane === 'group'))
    const last = laneIds.at(-1)
    const after = last ? all.indexOf(last) + 1 : all.length
    all.splice(after, 0, id)
  }

  return { order: all, grouped: all.filter(entry => grouped.has(entry)), expanded: state.expanded }
}

/** Payload (`data`) of a `sidebarNav.prefs` contribution. Ids are the nav rows'
 *  own ids: the core rows `'new-session' | 'capabilities' | 'messaging' |
 *  'artifacts' | 'cron'` (see `SidebarNavId`) or a `sidebar.nav` contribution's
 *  REGISTERED id — `ctx.register` namespaces it to `${pluginId}:${id}`. */
export interface SidebarNavPrefsContribution {
  /** Rows to drop. Merged as the UNION across contributions; `capabilities`
   *  (the row that hosts the Plugins tab) is never dropped. */
  hide?: string[]
  /** Rows to place first, in this order. Contributions apply in the registry's
   *  area order (lowest `Contribution.order`, then registration); the first
   *  order wins, later ones place only ids not yet placed. */
  order?: string[]
}

/** Rows a preference may move but never hide: `capabilities` hosts the Plugins
 *  tab, the user's only path to a plugin's own off-switch. */
const NEVER_HIDDEN: ReadonlySet<string> = new Set(['capabilities'])

const cleanIds = (ids: unknown): string[] =>
  Array.isArray(ids) ? ids.filter((id): id is string => typeof id === 'string' && id.trim() !== '') : []

/** Apply every `sidebarNav.prefs` contribution to the nav rows, in the order
 *  given (the caller passes `registry.getArea`, so lowest `order` first, then
 *  registration). Pure so the arbitration is testable without a DOM:
 *  hidden = union of every `hide` minus `NEVER_HIDDEN` (hide beats order);
 *  `order` = first contribution first, later contributions place only ids not
 *  yet placed; rows no order names keep their default relative order after
 *  the named ones; unknown ids are inert. */
export function applySidebarNavPrefs<T extends { id: string }>(
  items: readonly T[],
  contributions: readonly Contribution[]
): T[] {
  const hidden = new Set<string>()
  const order: string[] = []

  for (const c of contributions) {
    const prefs = c.data as SidebarNavPrefsContribution | undefined

    cleanIds(prefs?.hide).forEach(id => {
      if (!NEVER_HIDDEN.has(id)) {
        hidden.add(id)
      }
    })
    order.push(...cleanIds(prefs?.order))
  }

  const byId = new Map(items.map(item => [item.id, item]))
  const placed = new Set<string>()
  const ordered: T[] = []

  for (const id of order) {
    const item = byId.get(id)

    if (item && !hidden.has(id) && !placed.has(id)) {
      ordered.push(item)
      placed.add(id)
    }
  }

  for (const item of items) {
    if (!hidden.has(item.id) && !placed.has(item.id)) {
      ordered.push(item)
    }
  }

  return ordered
}
