/**
 * Per-pane surface colour state, scoped alongside the layout tree via `modeLayout`.
 *
 * Stores hue/intent per pane id (`slate`, `pine`, `warm-stone`, `custom:#rrggbb`, etc.) so
 * switching light/dark or dark-contrast variants re-derives every tinted pane automatically.
 * Unknown pane ids and invalid colour entries are dropped on load and during tree hydration.
 */

import { LAYOUT_KEYS } from '@/lib/layout-persistence'
import { Codecs } from '@/lib/persisted'
import { modeLayout } from '@/store/interface-mode'
import { normalizePaneColorPick } from '@/themes/pane-surface-color'

export type PaneSurfaceColors = Readonly<Record<string, string>>

/**
 * Sanitize any untrusted record into a canonical `{ [paneId]: pick }` map.
 * Drops non-plain objects, empty keys, invalid colour values, and (when provided) unknown pane ids.
 */
export function sanitizePaneColors(
  raw: unknown,
  allowedPaneIds?: ReadonlySet<string>
): Record<string, string> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return {}
  }

  const clean: Record<string, string> = {}

  for (const [paneId, value] of Object.entries(raw as Record<string, unknown>)) {
    const trimmedId = paneId.trim()

    if (!trimmedId) {
      continue
    }

    if (allowedPaneIds && !allowedPaneIds.has(trimmedId)) {
      continue
    }

    const normalized = normalizePaneColorPick(value)

    if (normalized) {
      clean[trimmedId] = normalized
    }
  }

  return clean
}

const paneColorsCodec = Codecs.json<PaneSurfaceColors>(parsed => sanitizePaneColors(parsed))

/** Per-pane surface colour overrides for the active layout scope. */
export const $paneSurfaceColors = modeLayout.atom<PaneSurfaceColors>(
  LAYOUT_KEYS.paneColors,
  () => ({}),
  paneColorsCodec
)

/** Set or clear ("Follow theme") the surface colour intent for one pane id. */
export function setPaneSurfaceColor(paneId: string, color: null | string): void {
  const trimmedId = paneId.trim()

  if (!trimmedId) {
    return
  }

  const current = $paneSurfaceColors.get()
  const normalized = normalizePaneColorPick(color)

  if (!normalized) {
    if (!(trimmedId in current)) {
      return
    }

    const next = { ...current }
    delete next[trimmedId]
    $paneSurfaceColors.set(next)

    return
  }

  if (current[trimmedId] === normalized) {
    return
  }

  $paneSurfaceColors.set({ ...current, [trimmedId]: normalized })
}

/** Clear all per-pane surface colour overrides in the active layout scope. */
export function resetPaneSurfaceColors(): void {
  if (Object.keys($paneSurfaceColors.get()).length === 0) {
    return
  }

  $paneSurfaceColors.set({})
}

/** Replace the active layout scope's pane colours (used by presets and layout preview undo). */
export function replacePaneSurfaceColors(colors: PaneSurfaceColors | undefined): void {
  const next = sanitizePaneColors(colors)
  const current = $paneSurfaceColors.get()
  const nextKeys = Object.keys(next)
  const currKeys = Object.keys(current)

  if (nextKeys.length === currKeys.length && nextKeys.every(key => current[key] === next[key])) {
    return
  }

  $paneSurfaceColors.set(next)
}

/** Drop persisted pane colour entries for pane ids that are no longer registered or present in the tree. */
export function pruneUnknownPaneColors(validPaneIds: ReadonlySet<string>): void {
  const current = $paneSurfaceColors.get()
  const entries = Object.entries(current)

  if (entries.length === 0) {
    return
  }

  const next = sanitizePaneColors(current, validPaneIds)

  if (Object.keys(next).length !== entries.length) {
    $paneSurfaceColors.set(next)
  }
}
