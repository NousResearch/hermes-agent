import { atom, computed, onStop, type ReadableAtom } from 'nanostores'

import { persistStore } from '@/lib/persist-store'
import { persistBoolean, storedBoolean } from '@/lib/storage'
import { modeBound } from '@/store/interface-mode'

export type ToolViewMode = 'product' | 'technical'

type ToolDisclosureStates = Record<string, boolean>

const TOOL_VIEW_TECHNICAL_STORAGE_KEY = 'hermes.desktop.toolView.technical'
const HIDE_CODE_DIFFS_STORAGE_KEY = 'hermes.desktop.toolView.hideCodeDiffs'
const KEEP_OPENED_STORAGE_KEY = 'hermes.desktop.toolView.keepOpened'
const TOOL_DISCLOSURE_STORAGE_KEY = 'hermes.desktop.toolDisclosure.v1'
const MAX_DISCLOSURE_STATES = 240

/**
 * Disclosure ids owned by the live tool transcript: a single row
 * (`tool-entry:<messageId>:…`) or a run of activity (`tool-run:<messageId>:…`).
 *
 * Their open state is ephemeral by default. A drawer the user opened is
 * retracted when the agent starts its next step, and every tool drawer in a
 * finished turn rests collapsed — so an open drawer must never survive a
 * reload or come back when a finished message remounts. Turning on
 * `$keepOpenedToolRows` opts out of that for rows the user opened: they stay
 * open across steps and reloads. Other disclosures (if any are ever stored
 * here) keep the plain persisted behaviour.
 *
 * `tool-diff:` ids (a file edit's inline diff) deliberately do not match: that
 * diff is the deliverable under review, so it is neither retracted nor stripped
 * from storage.
 */
const TOOL_DRAWER_ID_RE = /^tool-(?:entry|run):/

export function isToolDrawerDisclosureId(id: string): boolean {
  return TOOL_DRAWER_ID_RE.test(id)
}

function toolDrawerMessagePrefix(messageId: string): readonly string[] {
  return [`tool-entry:${messageId}:`, `tool-run:${messageId}:`]
}

/** The assistant-message id a tool drawer disclosure belongs to, if it is one. */
export function toolDrawerMessageId(id: string): string | null {
  if (!isToolDrawerDisclosureId(id)) {
    return null
  }

  // `tool-entry:<messageId>:…` / `tool-run:<messageId>:…` — the message id is
  // the segment between the kind and the next colon.
  const rest = id.slice(id.indexOf(':') + 1)
  const end = rest.indexOf(':')

  return end > 0 ? rest.slice(0, end) : null
}

// Simple mode rests on product summaries, diffs folded, without touching either
// preference.
const $toolViewModePref = atom<ToolViewMode>(
  storedBoolean(TOOL_VIEW_TECHNICAL_STORAGE_KEY, false) ? 'technical' : 'product'
)

const $hideCodeDiffsPref = atom(storedBoolean(HIDE_CODE_DIFFS_STORAGE_KEY, false))

/** Rows the user opens stay open through the next step and reloads. Off by default: the shipped
 *  transcript is a drawer that retracts when the agent moves on. */
export const $keepOpenedToolRows = atom(storedBoolean(KEEP_OPENED_STORAGE_KEY, false))

export const $toolViewMode = modeBound('toolViewMode', $toolViewModePref, mode => $toolViewModePref.set(mode))
export const $hideCodeDiffs = modeBound('hideCodeDiffs', $hideCodeDiffsPref, hidden => $hideCodeDiffsPref.set(hidden))
export const $toolDisclosureStates = atom<ToolDisclosureStates>(loadToolDisclosureStates())
const disclosureOpenCache = new Map<string, ReadableAtom<boolean | undefined>>()
const anyDisclosureOpenCache = new Map<string, ReadableAtom<boolean>>()

persistStore(
  $toolViewModePref,
  (mode, options) => persistBoolean(TOOL_VIEW_TECHNICAL_STORAGE_KEY, mode === 'technical', options),
  'product'
)
persistStore(
  $hideCodeDiffsPref,
  (hidden, options) => persistBoolean(HIDE_CODE_DIFFS_STORAGE_KEY, hidden, options),
  false
)
persistStore($keepOpenedToolRows, (keep, options) => persistBoolean(KEEP_OPENED_STORAGE_KEY, keep, options), false)
$toolDisclosureStates.subscribe(persistToolDisclosureStates)

export function setToolViewMode(mode: ToolViewMode) {
  $toolViewMode.set(mode)
}

export function setHideCodeDiffs(hidden: boolean) {
  $hideCodeDiffs.set(hidden)
}

export function setKeepOpenedToolRows(keep: boolean) {
  $keepOpenedToolRows.set(keep)
}

export function $toolDisclosureOpen(id: string): ReadableAtom<boolean | undefined> {
  let cached = disclosureOpenCache.get(id)

  if (!cached) {
    cached = computed($toolDisclosureStates, states => states[id])
    onStop(cached, () => {
      if (disclosureOpenCache.get(id) === cached) {
        disclosureOpenCache.delete(id)
      }
    })
    disclosureOpenCache.set(id, cached)
  }

  return cached
}

/**
 * Whether any of a set of disclosures is open — a run asking about its rows.
 *
 * Computed rather than reading the whole map so a toggle anywhere in the
 * transcript only re-renders the runs whose own answer changed.
 */
export function $anyToolDisclosureOpen(ids: readonly string[]): ReadableAtom<boolean> {
  const key = ids.join('|')
  let cached = anyDisclosureOpenCache.get(key)

  if (!cached) {
    cached = computed($toolDisclosureStates, states => ids.some(id => Boolean(states[id])))
    onStop(cached, () => {
      if (anyDisclosureOpenCache.get(key) === cached) {
        anyDisclosureOpenCache.delete(key)
      }
    })
    anyDisclosureOpenCache.set(key, cached)
  }

  return cached
}

function loadToolDisclosureStates(): ToolDisclosureStates {
  if (typeof window === 'undefined') {
    return {}
  }

  try {
    const raw = window.localStorage.getItem(TOOL_DISCLOSURE_STORAGE_KEY)

    if (!raw) {
      return {}
    }

    const parsed = JSON.parse(raw) as unknown

    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return {}
    }

    return Object.fromEntries(
      Object.entries(parsed as Record<string, unknown>)
        .filter(
          (entry): entry is [string, boolean] =>
            typeof entry[0] === 'string' &&
            typeof entry[1] === 'boolean' &&
            // An open tool drawer is not restored unless the user opted into
            // keeping opened rows: a completed turn rests collapsed, and the
            // drawer a live turn had open belongs to a step the reload did not
            // resume.
            !(entry[1] && isToolDrawerDisclosureId(entry[0]) && !$keepOpenedToolRows.get())
        )
        .slice(-MAX_DISCLOSURE_STATES)
    )
  } catch {
    return {}
  }
}

function persistToolDisclosureStates(states: ToolDisclosureStates) {
  if (typeof window === 'undefined') {
    return
  }

  try {
    const entries = Object.entries(states).slice(-MAX_DISCLOSURE_STATES)

    window.localStorage.setItem(TOOL_DISCLOSURE_STORAGE_KEY, JSON.stringify(Object.fromEntries(entries)))
  } catch {
    // Tool disclosure is a local UI preference; ignore storage failures.
  }
}

export function setToolDisclosureOpen(id: string, open: boolean) {
  if (!id) {
    return
  }

  const current = $toolDisclosureStates.get()

  if (current[id] === open) {
    return
  }

  $toolDisclosureStates.set({ ...current, [id]: open })
}

/**
 * Retract every open tool drawer in the given assistant messages — the step
 * change that makes an open row or run let go of the transcript.
 *
 * Runs on the next reasoning block, on the first tool call outside the open
 * drawer's run, on the first streamed reply token, and when the turn settles.
 * Returns how many drawers were retracted so callers (and tests) can tell a
 * real retract from a no-op without reading the whole map.
 *
 * With `$keepOpenedToolRows` on, nothing retracts: a drawer only opens when the
 * user opens it, so closing it again is theirs to do.
 */
export function retractToolDisclosures(messageIds: readonly string[]): number {
  if (messageIds.length === 0 || $keepOpenedToolRows.get()) {
    return 0
  }

  const prefixes = messageIds.flatMap(toolDrawerMessagePrefix)
  const current = $toolDisclosureStates.get()
  let next: ToolDisclosureStates | null = null
  let retracted = 0

  for (const [id, open] of Object.entries(current)) {
    if (!open || !isToolDrawerDisclosureId(id) || !prefixes.some(prefix => id.startsWith(prefix))) {
      continue
    }

    next ??= { ...current }
    next[id] = false
    retracted += 1
  }

  if (next) {
    $toolDisclosureStates.set(next)
  }

  return retracted
}

/** Retract the drawers of one assistant message. */
export function retractToolDisclosure(messageId: string): number {
  return retractToolDisclosures([messageId])
}
