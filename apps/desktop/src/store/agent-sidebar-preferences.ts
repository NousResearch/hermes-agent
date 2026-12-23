import type { WritableAtom } from 'nanostores'

import { Codecs, persistentAtom } from '@/lib/persisted'

import { dropPortalAgentAvatar, rekeyPortalAgentAvatar } from './portal-agent-avatar'
import { dropPortalProjectOrder, rekeyPortalProjectOrder } from './portal-agent-order'
export interface AgentSidebarOwner {
  connectionId: string | null
  profile: string
}

/** Presentation identity uses the backend target profile, never its display name. */
export function canonicalSidebarOwner(owner: AgentSidebarOwner): AgentSidebarOwner {
  const connection = owner.connectionId?.trim()

  return {
    connectionId: !connection || connection === 'local' ? null : connection,
    profile: owner.profile.trim() || 'default'
  }
}

export function agentSidebarKey(owner: AgentSidebarOwner): string {
  const { connectionId, profile } = canonicalSidebarOwner(owner)
  return JSON.stringify([connectionId, profile])
}

export const $hiddenSidebarAgents = persistentAtom('hermes.desktop.hiddenSidebarAgents.v1', [], Codecs.stringArray)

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

const sanitizePinnedHeight = (value: unknown): null | number =>
  typeof value === 'number' && Number.isFinite(value) && value > 0 ? Math.round(value) : null

/** Redesign-only Pinned height the user dragged to (px), or null for the stock cap (45% of the
 *  sections column). The sections' own flexbox still shrinks it when the window is shorter. */
export const $portalPinnedSectionHeight = persistentAtom<null | number>(
  'hermes.desktop.portalSidebar.pinnedHeight.global.v1',
  null,
  Codecs.json(sanitizePinnedHeight)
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
 *  (`$sessionsLimit`) those chats were loaded with, so a relaunch can load them again. */
export interface AgentChatExpansion {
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
export function setAgentChatExpansion(key: string, extra: number, window: number): void {
  const { [key]: _previous, ...rest } = $portalAgentChatExpansion.get()
  $portalAgentChatExpansion.set(extra > 0 ? { ...rest, [key]: { extra, window } } : rest)
}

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

type OwnerListener = (from: AgentSidebarOwner, to: AgentSidebarOwner | null) => void
const ownerListeners = new Set<OwnerListener>()

/** Explicit identity changes only. A temporarily absent machine is not a deletion. */
export function onSidebarOwnerChange(listener: OwnerListener): () => void {
  ownerListeners.add(listener)

  return () => void ownerListeners.delete(listener)
}

function notifyOwnerChange(from: AgentSidebarOwner, to: AgentSidebarOwner | null) {
  for (const listener of ownerListeners) {
    try {
      listener(canonicalSidebarOwner(from), to && canonicalSidebarOwner(to))
    } catch (error) {
      console.error('[plugins] sidebar owner listener failed', error)
    }
  }
}

export function dropAgentSidebarPreferences(owner: AgentSidebarOwner): void {
  setSidebarAgentHidden(owner, false)
  rekeyAgentEntries(agentSidebarKey(owner))
  dropPortalAgentAvatar(owner.profile, owner.connectionId)
  notifyOwnerChange(owner, null)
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
  notifyOwnerChange(owner, { ...owner, profile })
}
