import { atom } from '@hermes/plugin-sdk'

import type { CanonicalDriverStatus } from './canonical-group-activity'
import type { GroupMethods } from './canonical-group-capabilities'
import type { CanonicalGroupEvent } from './canonical-group-history'
import type {
  CanonicalGroupBinding,
  CanonicalPendingAction,
  CanonicalRoom,
  CanonicalRoomContext
} from './canonical-groups'
import type { MemberStatus } from './group-room-status'

export interface ActiveGroupOverview {
  /** Stable room identity key (`canonical:<connection>:<profile>:<roomId>`). */
  key: string
  /** Main-tab workspace pane id when mounted as a main tab, omitted for in-panel fallback. */
  paneId?: string
  binding: CanonicalGroupBinding
  room: CanonicalRoom
  context?: CanonicalRoomContext | null
  driver?: CanonicalDriverStatus<CanonicalPendingAction> & { routing_modes?: string[] }
  events: CanonicalGroupEvent[]
  statuses: Map<string, MemberStatus>
  working: boolean
  busy: boolean
  methods: GroupMethods
  /** Opens the Manage members dialog (undefined when the runtime does not support editing members). */
  onManageMembers?: (trigger: HTMLElement) => void
  /** Opens Group chat settings (purpose, shared notes, lead routing). */
  onOpenSettings?: () => void
  /** Refreshes room state after a mutation. */
  onSaved: () => Promise<void>
  /** Scrolls to and focuses a pending approval/retry/discard card in the group transcript. */
  onReviewAction?: (action: CanonicalPendingAction) => void
}

/** Live group chats currently visible in this window, keyed by `ActiveGroupOverview.key`. */
export const $groupOverviews = atom<Record<string, ActiveGroupOverview>>({})

export function publishGroupOverview(entry: ActiveGroupOverview): void {
  $groupOverviews.set({ ...$groupOverviews.get(), [entry.key]: entry })
}

export function unpublishGroupOverview(key: string): void {
  const current = $groupOverviews.get()

  if (!(key in current)) {
    return
  }

  const next = { ...current }
  delete next[key]
  $groupOverviews.set(next)
}

/** Which group overview owns the shared Overview side panel for the currently focused content pane. */
export function resolveActiveGroupOverview(
  overviews: Record<string, ActiveGroupOverview>,
  contentPane: null | string
): ActiveGroupOverview | null {
  const entries = Object.values(overviews)

  if (entries.length === 0) {
    return null
  }

  if (contentPane?.startsWith('plugin-workspace:hermes-bots:group:')) {
    return entries.find(entry => entry.paneId === contentPane) ?? null
  }

  if (contentPane) {
    return entries.find(entry => !entry.paneId) ?? null
  }

  return entries[0] ?? null
}
