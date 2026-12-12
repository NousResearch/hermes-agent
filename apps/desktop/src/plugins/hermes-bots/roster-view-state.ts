/**
 * ROSTER VIEW STATE — the roster's row filter and which sections are
 * collapsed, kept across restarts.
 *
 * Both were session state, which made two everyday gestures forgettable:
 * "Bots only" (the way to switch group chats off) and a collapsed Group Chats
 * section came back on every launch, so the user re-picked them several times
 * a day. A view is a preference, not a temporary condition — it should survive
 * the window it was set in.
 *
 * Why ONLY these two fields. The activity filter is relative to now ("recently
 * active" means recently) and a persisted one silently hides everything after
 * a night away; the gateway filter names connections that may not be connected
 * on the next launch. Both stay session-scoped for those reasons. The two kept
 * here describe layout, not freshness, so replaying them is always right.
 *
 * Shape, not identity: the pane holds a `Set` for `has()` on the render path,
 * storage holds an array (JSON has no Set), and this module is the one place
 * that converts between them.
 */

import { useEffect, useMemo, useRef, useState } from 'react'

import { getPluginCtx } from './shared'
import type { RosterKindFilter } from './types'

/** Plugin-scoped key. `hermes.plugin.<id>.` is prefixed by the host. */
export const ROSTER_VIEW_KEY = 'bot-roster-view-v1'

/**
 * Upper bound on remembered collapses. Every section key is a stable id, so the
 * list cannot grow with user action alone — but it can grow with gateway
 * connections that come and go, and storage is not the place to keep a history
 * of them. Dropping the tail only forgets an old collapse.
 */
const MAX_COLLAPSED = 200

const KINDS: readonly RosterKindFilter[] = ['all', 'bots', 'groups']

export interface RosterViewState {
  collapsed: string[]
  kind: RosterKindFilter
}

export const DEFAULT_ROSTER_VIEW: RosterViewState = { collapsed: [], kind: 'all' }

/**
 * Storage is user-writable and survives downgrades, so read it defensively: an
 * unknown kind falls back to `all` (never to a filter that would hide rows the
 * user did not choose to hide), and anything that is not a non-empty string is
 * not a section key. Always returns a fresh object — callers put it in state.
 */
export function normalizeRosterViewState(value: unknown): RosterViewState {
  const raw = (value && typeof value === 'object' ? value : {}) as Partial<RosterViewState>
  const kind = KINDS.includes(raw.kind as RosterKindFilter) ? (raw.kind as RosterKindFilter) : 'all'
  const seen = new Set<string>()
  const collapsed: string[] = []

  for (const entry of Array.isArray(raw.collapsed) ? raw.collapsed : []) {
    if (collapsed.length >= MAX_COLLAPSED) {
      break
    }

    const key = typeof entry === 'string' ? entry.trim() : ''

    if (key && !seen.has(key)) {
      seen.add(key)
      collapsed.push(key)
    }
  }

  return { collapsed, kind }
}

/** The stored view, or the default one when storage is absent or unusable. */
export function loadRosterViewState(): RosterViewState {
  try {
    return normalizeRosterViewState(getPluginCtx()?.storage?.get?.(ROSTER_VIEW_KEY, DEFAULT_ROSTER_VIEW))
  } catch {
    return { collapsed: [], kind: 'all' }
  }
}

/**
 * Persist the view. Best effort by design: a plugin storage failure (quota, a
 * host without the door) must not take the roster down with it — the session
 * keeps the view it has and the next launch falls back to the default.
 */
export function saveRosterViewState(state: RosterViewState): void {
  try {
    getPluginCtx()?.storage?.set?.(ROSTER_VIEW_KEY, normalizeRosterViewState(state))
  } catch {
    // See above: presentation state is never worth an exception.
  }
}

export interface RosterView {
  /** Collapsed section keys, as a Set for the render path's `has()`. */
  collapsed: Set<string>
  kind: RosterKindFilter
  setKind: (kind: RosterKindFilter) => void
  toggleSection: (key: string) => void
}

/**
 * The pane's view state: loaded once at mount, written back on every change.
 *
 * One record, one writer. Two independent `useEffect`s (one per field) would
 * each replay the other's stale value, so the effect below depends on the whole
 * state object instead of its parts.
 *
 * Nothing is written until the user changes something. The latch is set by the
 * setters, not by an effect: an "is this the first render" ref written inside
 * an effect both lags a render and is the discouraged mirror-a-value-into-a-ref
 * pattern. It also matters for correctness — a store that failed to read would
 * otherwise have defaults written over the user's real view on the way past.
 */
export function useRosterViewState(): RosterView {
  const [state, setState] = useState<RosterViewState>(loadRosterViewState)
  const changed = useRef(false)

  const commit = (next: (previous: RosterViewState) => RosterViewState): void => {
    changed.current = true
    setState(next)
  }

  useEffect(() => {
    if (changed.current) {
      saveRosterViewState(state)
    }
  }, [state])

  const collapsed = useMemo(() => new Set(state.collapsed), [state.collapsed])

  return {
    collapsed,
    kind: state.kind,
    setKind: kind => commit(previous => ({ ...previous, kind })),
    toggleSection: key =>
      commit(previous =>
        previous.collapsed.includes(key)
          ? { ...previous, collapsed: previous.collapsed.filter(entry => entry !== key) }
          : { ...previous, collapsed: [...previous.collapsed, key] }
      )
  }
}
