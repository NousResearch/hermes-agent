import { atom, type WritableAtom } from 'nanostores'

import { Codecs, persistentAtom } from '@/lib/persisted'

import { rekeyDismissedRoutineRuns } from './dismissed-routine-runs'
import { dropPortalAgentAvatar, rekeyPortalAgentAvatar } from './portal-agent-avatar'
import { dropPortalProjectOrder, rekeyPortalProjectOrder } from './portal-agent-order'
export interface AgentSidebarOwner {
  connectionId: string | null
  profile: string
}

/** Presentation identity uses the backend target profile, never its display name. */
export function agentSidebarKey(owner: AgentSidebarOwner): string {
  const connection = owner.connectionId?.trim()

  return JSON.stringify([!connection || connection === 'local' ? null : connection, owner.profile.trim() || 'default'])
}

/** Shared by every window and browser of this machine. An empty list is stored, not removed, so
 *  showing the last agent here keeps the ones another browser hid meanwhile. */
export const $hiddenSidebarAgents = persistentAtom<string[]>('hermes.desktop.hiddenSidebarAgents.v1', [], {
  decode: Codecs.stringArray.decode,
  encode: value => JSON.stringify(value)
})

const booleanRecord = Codecs.json<Record<string, boolean>>(value =>
  value && typeof value === 'object' && !Array.isArray(value)
    ? Object.fromEntries(Object.entries(value).filter(([, flag]) => typeof flag === 'boolean'))
    : {}
)

export const $sidebarAgentExpanded = persistentAtom<Record<string, boolean>>(
  'hermes.desktop.sidebarAgentExpanded.v1',
  {},
  booleanRecord
)
export const $sidebarAgentScroll = persistentAtom(
  'hermes.desktop.sidebarAgentScroll.v1',
  0,
  Codecs.json(value => (typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : 0))
)
export const $hiddenSidebarAgentsExpanded = persistentAtom(
  'hermes.desktop.hiddenSidebarAgentsExpanded.v1',
  false,
  Codecs.bool
)

/** Redesign-only Pinned section disclosure. Global: one window presentation preference, never
 *  shared with classic's Pinned section, which keeps its own (session-only) `$sidebarPinsOpen`. */
export const $portalPinnedSectionOpen = persistentAtom(
  'hermes.desktop.portalSidebar.pinnedOpen.global.v1',
  true,
  Codecs.bool
)

/** Redesign-only Group chats section disclosure. Global like the other portal sections: the Bots
 *  plugin's own roster keeps its section state separately. */
export const $portalGroupChatsSectionOpen = persistentAtom(
  'hermes.desktop.portalSidebar.groupChatsOpen.global.v1',
  true,
  Codecs.bool
)

const sanitizeSectionHeight = (value: unknown): null | number =>
  typeof value === 'number' && Number.isFinite(value) && value > 0 ? Math.round(value) : null

/** Redesign-only Pinned height the user dragged to (px), or null for the stock cap (45% of the
 *  sections column). The sections' own flexbox still shrinks it when the window is shorter. */
export const $portalPinnedSectionHeight = persistentAtom<null | number>(
  'hermes.desktop.portalSidebar.pinnedHeight.global.v1',
  null,
  Codecs.json(sanitizeSectionHeight)
)

/** Redesign-only Group chats height the user dragged to (px), or null for the stock split: its rows,
 *  shrunk as far as Agents' floor allows. The sections' own flexbox still shrinks it when the window
 *  is shorter than what was dragged. */
export const $portalGroupChatsSectionHeight = persistentAtom<null | number>(
  'hermes.desktop.portalSidebar.groupChatsHeight.global.v1',
  null,
  Codecs.json(sanitizeSectionHeight)
)

/** What Pinned can be ordered by: the hand-built pin order, recent activity, or titles alphabetically. */
export const PINNED_SORT_KEYS = ['manual', 'updated', 'name'] as const
export type PinnedSortKey = (typeof PINNED_SORT_KEYS)[number]

/** Only the view follows activity or titles. Keep the stored pin order for a switch back to Manual.
 *  The key predates the Name option and stored a boolean; those values still decode to their order. */
export const $portalPinnedSortKey = persistentAtom<PinnedSortKey>(
  'hermes.desktop.portalSidebar.pinnedByActivity.global.v1',
  'manual',
  {
    decode: raw => (raw === 'name' ? 'name' : raw === 'updated' || raw === 'true' ? 'updated' : 'manual'),
    encode: value => value
  }
)

/** Redesign-only: whether Pinned rows show their agent and machine (`Hermes · Max`) beside the
 *  age. On by default; only an explicit 'false' hides them, so a stray stored value never does,
 *  and the default encodes as removal. */
export const $portalPinnedShowDetails = persistentAtom<boolean>(
  'hermes.desktop.portalSidebar.pinnedDetails.global.v1',
  true,
  { decode: raw => raw !== 'false', encode: value => (value ? null : 'false') }
)

/** A hand-made order for one agent's chats: durable session ids as arranged, and when. */
export interface AgentChatOrder {
  at: number
  ids: string[]
}

const isAgentChatOrder = (value: unknown): value is AgentChatOrder =>
  Boolean(value) &&
  typeof value === 'object' &&
  typeof (value as AgentChatOrder).at === 'number' &&
  Array.isArray((value as AgentChatOrder).ids) &&
  (value as AgentChatOrder).ids.every(id => typeof id === 'string')

/** Redesign-only: each agent's dragged chat order, keyed by `agentSidebarKey` (machine + profile). */
export const $portalAgentChatOrder = persistentAtom<Record<string, AgentChatOrder>>(
  'hermes.desktop.portalSidebar.agentChatOrder.v1',
  {},
  Codecs.json(value =>
    value && typeof value === 'object' && !Array.isArray(value)
      ? Object.fromEntries(Object.entries(value).filter(([, order]) => isAgentChatOrder(order)))
      : {}
  )
)

export function setAgentChatOrder(owner: AgentSidebarOwner, order: AgentChatOrder): void {
  $portalAgentChatOrder.set({ ...$portalAgentChatOrder.get(), [agentSidebarKey(owner)]: order })
}

/** How far one agent's list is opened: the chats past its cap, and the page window
 *  (`$sessionsLimit`) and own depth (`$agentChatDepths`) those chats were loaded with, so a
 *  relaunch can load them again. */
export interface AgentChatExpansion {
  depth?: number
  extra: number
  window: number
}

const isPositive = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value) && value > 0

/** Redesign-only: where Show more / Load more left each agent's list, keyed by `agentSidebarKey`.
 *  Show less drops the entry. */
export const $portalAgentChatExpansion = persistentAtom<Record<string, AgentChatExpansion>>(
  'hermes.desktop.portalSidebar.agentChatExpansion.v1',
  {},
  Codecs.json(value =>
    value && typeof value === 'object' && !Array.isArray(value)
      ? Object.fromEntries(
          Object.entries(value).filter(([, entry]) => isPositive(entry?.extra) && isPositive(entry?.window))
        )
      : {}
  )
)

/** Remember an agent's expansion by its `agentSidebarKey`; no extra chats forgets it. */
export function setAgentChatExpansion(key: string, extra: number, window: number, depth?: number): void {
  const { [key]: _previous, ...rest } = $portalAgentChatExpansion.get()
  $portalAgentChatExpansion.set(extra > 0 ? { ...rest, [key]: { extra, window, ...(depth ? { depth } : {}) } } : rest)
}

/** Redesign-only: how many chats past its cap each project folder shows, by `agentSidebarKey` and
 *  project id. Show less drops the entry. */
export const $portalProjectChatExpansion = persistentAtom<Record<string, Record<string, number>>>(
  'hermes.desktop.portalSidebar.projectChatExpansion.v1',
  {},
  Codecs.json(value =>
    value && typeof value === 'object' && !Array.isArray(value)
      ? Object.fromEntries(
          Object.entries(value).map(([key, folders]) => [
            key,
            Object.fromEntries(Object.entries(folders ?? {}).filter(([, extra]) => isPositive(extra))) as Record<
              string,
              number
            >
          ])
        )
      : {}
  )
)

/** Remember how far one project folder is opened; no extra chats forgets it. */
export function setProjectChatExpansion(agentKey: string, projectId: string, extra: number): void {
  const all = $portalProjectChatExpansion.get()
  const { [projectId]: _previous, ...rest } = all[agentKey] ?? {}
  $portalProjectChatExpansion.set({ ...all, [agentKey]: extra > 0 ? { ...rest, [projectId]: extra } : rest })
}

/** How many of its own chats each expanded agent was left open at, by `agentSidebarKey`. */
export function savedAgentDepths(): Record<string, number> {
  return Object.fromEntries(
    Object.entries($portalAgentChatExpansion.get()).flatMap(([key, { depth }]) =>
      isPositive(depth) ? [[key, depth]] : []
    )
  )
}

/** How many of its own chats an agent's Load more has opened, by `agentSidebarKey`. `$sessionsLimit`
 *  is one page shared by every agent, so it cannot say this. */
export const $agentChatDepths = atom<Record<string, number>>(savedAgentDepths())

/** Move one agent's entry of a keyed preference to `to`, or drop it when `to` is absent. */
function rekeyAgentEntry<T>($record: WritableAtom<Record<string, T>>, from: string, to?: string): void {
  const record = $record.get()

  if (!Object.hasOwn(record, from)) {
    return
  }

  const { [from]: value, ...rest } = record
  $record.set(to === undefined ? rest : { ...rest, [to]: value })
}

// Every per-agent record: a rename carries each one, a deletion drops each one.
function rekeyAgentEntries(from: string, to?: string): void {
  rekeyAgentEntry($sidebarAgentExpanded, from, to)
  rekeyAgentEntry($portalAgentChatOrder, from, to)
  rekeyAgentEntry($portalAgentChatExpansion, from, to)
  rekeyAgentEntry($portalProjectChatExpansion, from, to)
  rekeyAgentEntry($agentChatDepths, from, to)
  rekeyDismissedRoutineRuns(from, to)

  if (to === undefined) {
    dropPortalProjectOrder(from)
  } else {
    rekeyPortalProjectOrder(from, to)
  }
}

export function setSidebarAgentHidden(owner: AgentSidebarOwner, hidden: boolean): void {
  const key = agentSidebarKey(owner)
  const current = $hiddenSidebarAgents.get()

  if (current.includes(key) !== hidden) {
    $hiddenSidebarAgents.set(hidden ? [...current, key] : current.filter(item => item !== key))
  }
}

export function dropAgentSidebarPreferences(owner: AgentSidebarOwner): void {
  setSidebarAgentHidden(owner, false)
  rekeyAgentEntries(agentSidebarKey(owner))
  dropPortalAgentAvatar(owner.profile, owner.connectionId)
}

export function migrateAgentSidebarPreferences(owner: AgentSidebarOwner, profile: string): void {
  const from = agentSidebarKey(owner)
  const to = agentSidebarKey({ ...owner, profile })

  if (from === to) {
    return
  }

  const hidden = $hiddenSidebarAgents.get()

  if (hidden.includes(from)) {
    $hiddenSidebarAgents.set([...new Set(hidden.map(key => (key === from ? to : key)))])
  }

  rekeyAgentEntries(from, to)
  rekeyPortalAgentAvatar(owner.profile, profile, owner.connectionId)
}
