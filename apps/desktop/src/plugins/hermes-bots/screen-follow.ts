/**
 * "Show Screen when selected": when the user selects a bot (or one of its
 * chats) whose `BotMeta.screenFollowSelection` is on, open or raise that bot's
 * Screen tab beside its chat. Opt-in per bot, default off.
 *
 * Same "offer, don't hijack" rules as `screen-autoraise.ts`:
 *   - only a CHANGE of selection acts. The selection restored at startup, and
 *     re-emissions while the same chat stays selected (session list refreshes,
 *     a late owner), never re-front anything, so a Screen the user closed stays
 *     closed until they select something else and come back;
 *   - only a bot whose host has a Screen (`display.status` supported);
 *   - the tab opens beside the chat, never over it, and keyboard focus stays
 *     where the user left it.
 */

import { host } from '@hermes/plugin-sdk'

import { $botMeta, $lastRoster } from './data'
import { botRosterMeta } from './routing'
import { botForEvent } from './screen-autoraise'
import { botHasScreen } from './screen-link'
import { openBotScreen } from './screen-open'
import type { RosterRow } from './types'

interface FocusedOwner {
  connectionId?: null | string
  profile?: null | string
}

/** Identity of "what is selected": the focused chat plus its resolved owner. */
export function selectionIdentity(storedId: null | string | undefined, owner: FocusedOwner | null | undefined): string {
  const connectionId = String(owner?.connectionId ?? '').trim()
  const profile = String(owner?.profile ?? '').trim()

  return `${String(storedId ?? '').trim()}|${connectionId}::${profile}`
}

/** The opted-in bot that owns the selection, or null. */
export function followedBotFor(
  owner: FocusedOwner | null | undefined,
  roster: RosterRow[] = $lastRoster.get(),
  meta = $botMeta.get()
): RosterRow | null {
  const profile = String(owner?.profile ?? '').trim()

  if (!profile) {
    return null
  }

  const bot = botForEvent(roster, { connectionId: owner?.connectionId || undefined, profile })

  return bot && botRosterMeta(bot, meta)?.screenFollowSelection ? bot : null
}

/** Run `open` and put keyboard focus back where it was if opening moved it. */
function withoutStealingFocus(open: () => void): void {
  const before = typeof document === 'undefined' ? null : document.activeElement

  open()

  if (!(before instanceof HTMLElement) || !before.isConnected) {
    return
  }

  const restore = () => {
    if (document.activeElement !== before && before.isConnected) {
      before.focus({ preventScroll: true })
    }
  }

  restore()

  // The pane mounts on the next frame; a viewer that grabs focus on mount is undone there too.
  if (typeof requestAnimationFrame === 'function') {
    requestAnimationFrame(restore)
  }
}

let lastIdentity: null | string = null
let lastStored: null | string = null
/** The user changed the selection while its owner was still unknown: act once it resolves. */
let pendingOwner = false
let generation = 0

const ownerKnown = (owner: FocusedOwner | null | undefined) => Boolean(String(owner?.profile ?? '').trim())

/** One emission of the selection atoms. Exported for tests; true when a Screen was opened. */
export async function handleSelectionChange(storedId: null | string, owner: FocusedOwner | null): Promise<boolean> {
  const identity = selectionIdentity(storedId, owner)

  if (identity === lastIdentity) {
    return false
  }

  const first = lastIdentity === null
  const sameChat = !first && storedId !== null && storedId === lastStored
  lastIdentity = identity
  lastStored = storedId

  if (first) {
    return false // the selection restored at startup is not the user selecting anything
  }

  const turn = ++generation // any later emission supersedes an open still waiting on the host

  // The same chat whose owner just resolved or changed is not a new selection, unless the
  // user selected it a moment ago while its owner was still unknown.
  if (sameChat && !pendingOwner) {
    return false
  }

  if (!ownerKnown(owner)) {
    pendingOwner = true

    return false
  }

  pendingOwner = false
  const bot = followedBotFor(owner)

  if (!bot || !(await botHasScreen(bot))) {
    return false
  }

  if (turn !== generation) {
    return false // the user moved on while we asked the host
  }

  withoutStealingFocus(() => openBotScreen(bot, botRosterMeta(bot, $botMeta.get()) ?? null, { beside: true }))

  return true
}

/** Wire the listener; returns the disposer. Feature-detected on older shells. */
export function startScreenFollowSelection(): () => void {
  const ownerAtom = host.state?.focusedSessionOwner
  const storedAtom = host.state?.focusedStoredSessionId

  if (!ownerAtom?.subscribe || !storedAtom?.get) {
    return () => undefined
  }

  const check = () => void handleSelectionChange(storedAtom.get() ?? null, ownerAtom.get() ?? null)
  const offOwner = ownerAtom.subscribe(check)
  const offStored = storedAtom.listen?.(check)

  return () => {
    offOwner()
    offStored?.()
  }
}

/** Test seam. */
export function resetScreenFollowSelection(): void {
  lastIdentity = null
  lastStored = null
  pendingOwner = false
  generation = 0
}
