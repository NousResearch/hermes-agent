// quick-entry-window-picker.ts — choose another app's window by name in Quick
// Entry, capture exactly that window, and hand the image to one submit.
//
// Device-local: Quick Entry receives only the selected preview, never a
// stream or native window ID. Every step is bound to the Quick Entry
// renderer that asked (owner) and expires, and capture reuses
// createScreenshotCapture, which matches the exact OS window id and never
// falls back to a display or a similarly named window.

import { randomUUID } from 'node:crypto'

import type { createScreenshotCapture } from './command-screenshot-capture'
// Types only: window-below imports Electron, and this module stays pure.
import type { EnumeratedWindow, EnumerationFailure } from './window-below'

export interface QuickEntryWindowChoice {
  app: string
  id: string
  label: string
  title: string
}

export type QuickEntryWindowList = { ok: false; reason: string } | { ok: true; windows: QuickEntryWindowChoice[] }

export type QuickEntryWindowCaptureResult =
  | { attachmentId: string; label: string; ok: true; preview: string }
  | { ok: false; reason: 'expired' | 'screen-permission' | 'unavailable' }

interface LabelledWindow {
  label: string
  window: EnumeratedWindow
}

// Neither a recycled window ID nor two absent owner IDs establish identity.
function hasIdentity(window: EnumeratedWindow): boolean {
  return window.x11ParentId !== null && Number.isSafeInteger(window.pid) && window.pid > 0 && window.pid <= 0xffffffff
}

function candidate(window: EnumeratedWindow, selfPid: number) {
  return window.pid !== selfPid && window.bounds.width > 0 && window.bounds.height > 0 && window.title.trim()
}

/**
 * Windows a person can pick by name, front-to-back, labelled "App — Title".
 * Our own windows, zero-size windows and untitled ones are left out. A title
 * repeated within one app gets an ordinal so two "Invoice" windows stay
 * distinguishable; the same title in two apps is already told apart by app.
 */
export function labelPickableWindows(windows: EnumeratedWindow[], selfPid: number): LabelledWindow[] {
  const pickable = windows.filter(w => candidate(w, selfPid) && hasIdentity(w))

  const base = (w: EnumeratedWindow) => `${w.app.trim() || '?'} \u2014 ${w.title.trim()}`
  const totals = new Map<string, number>()

  for (const w of pickable) {
    totals.set(base(w), (totals.get(base(w)) ?? 0) + 1)
  }

  const seen = new Map<string, number>()

  return pickable.map(window => {
    const label = base(window)
    const n = (seen.get(label) ?? 0) + 1
    seen.set(label, n)

    return { label: (totals.get(label) ?? 0) > 1 ? `${label} (${n})` : label, window }
  })
}

interface PickerDependencies {
  capture: ReturnType<typeof createScreenshotCapture>
  enumerate(): Promise<EnumeratedWindow[] | EnumerationFailure>
  /** Short preview for the chip the user reviews before sending. */
  preview(png: Uint8Array): string
  /** Persist the PNG where composer images live; '' when the write failed. */
  save(png: Uint8Array): Promise<string>
  selfPid: number
  now?: () => number
  /** Which step refused a pick, for the log. Never a window title or contents. */
  onFailure?(cause: string): void
}

// A listed choice stays pickable this long; a captured image waits this long
// for its one submit. Both are owner-bound and single-use.
const CHOICE_TTL_MS = 60_000
const ATTACHMENT_TTL_MS = 10 * 60_000

export function createQuickEntryWindowPicker(deps: PickerDependencies) {
  const now = deps.now ?? Date.now
  const choices = new Map<string, { expires: number; label: string; owner: number; window: EnumeratedWindow }>()
  const generations = new Map<number, AbortController>()
  const attachments = new Map<
    number,
    { id: string; expires: number; label: string; png: Uint8Array; timer: NodeJS.Timeout }
  >()

  function release(owner: number, id: unknown) {
    const entry = attachments.get(owner)
    if (entry && entry.id === id) {
      clearTimeout(entry.timer)
      attachments.delete(owner)
    }
  }

  // OS window IDs can be recycled between listing and capture (even on X11).
  // Re-check both sides of the asynchronous capture, before exposing pixels.
  const validate = async (expected: EnumeratedWindow): Promise<'screen-permission' | 'unavailable' | null> => {
    const windows = await deps.enumerate()

    if (!Array.isArray(windows)) {
      deps.onFailure?.(`windows could not be listed: ${windows.reason}`)

      return windows.reason === 'screen-permission' ? windows.reason : 'unavailable'
    }

    const current = windows.find(w => w.id === expected.id)

    if (!current) {
      deps.onFailure?.('window no longer listed')

      return 'unavailable'
    }

    const changed = [
      (!hasIdentity(current) || current.pid !== expected.pid || current.x11ParentId !== expected.x11ParentId) &&
        'owner',
      current.app !== expected.app && 'app',
      current.title !== expected.title && 'title',
      (current.bounds.width <= 0 || current.bounds.height <= 0) && 'size'
    ].filter(Boolean)

    if (changed.length) {
      deps.onFailure?.(`window changed after it was listed: ${changed.join(', ')}`)

      return 'unavailable'
    }

    return null
  }

  const dropOwner = <T extends { owner: number }>(map: Map<string, T>, owner: number) => {
    for (const [id, entry] of map) {
      if (entry.owner === owner) {
        map.delete(id)
      }
    }
  }

  return {
    /** A fresh list replaces this owner's earlier one, so stale rows die with it. */
    async list(owner: number): Promise<QuickEntryWindowList> {
      dropOwner(choices, owner)
      generations.get(owner)?.abort()
      const generation = new AbortController()
      generations.set(owner, generation)
      const windows = await deps.enumerate()

      if (generations.get(owner) !== generation) {
        return { ok: false, reason: 'expired' }
      }

      if (!Array.isArray(windows)) {
        return { ok: false, reason: windows.reason }
      }

      const pickable = labelPickableWindows(windows, deps.selfPid)
      if (!pickable.length) {
        const candidates = windows.filter(w => candidate(w, deps.selfPid))
        if (candidates.some(w => w.x11ParentId === null)) {
          return { ok: false, reason: 'x11-frame-unavailable' }
        }
        if (candidates.length) {
          return { ok: false, reason: 'owner-unavailable' }
        }
      }
      const expires = now() + CHOICE_TTL_MS

      return {
        ok: true,
        windows: pickable.map(({ label, window }) => {
          const id = randomUUID()
          choices.set(id, { expires, label, owner, window: { ...window } })

          return { app: window.app, id, label, title: window.title }
        })
      }
    },

    async capture(owner: number, choiceId: unknown): Promise<QuickEntryWindowCaptureResult> {
      const choice = typeof choiceId === 'string' ? choices.get(choiceId) : undefined

      if (!choice || choice.owner !== owner || choice.expires <= now()) {
        return { ok: false, reason: 'expired' }
      }

      dropOwner(choices, owner)
      const generation = generations.get(owner)
      const stale = () => generations.get(owner) !== generation || choice.expires <= now()
      const before = await validate(choice.window)

      if (before) {
        return { ok: false, reason: before }
      }

      if (stale()) {
        return { ok: false, reason: 'expired' }
      }

      const { bounds, id: windowId } = choice.window
      const request = deps.capture.request(owner, { windowId, width: bounds.width, height: bounds.height })

      if (!request) {
        deps.onFailure?.('another capture is still running')

        return { ok: false, reason: 'unavailable' }
      }

      const shot = await deps.capture.take(owner, request, generation?.signal)

      if (!shot.ok) {
        return shot
      }

      const after = await validate(choice.window)

      if (after) {
        return { ok: false, reason: after }
      }

      if (stale()) {
        return { ok: false, reason: 'expired' }
      }

      // Keep at most one unsent PNG per renderer, in memory only. Persist it
      // only when an authorized submit spends the reviewed handle.
      const preview = deps.preview(shot.png)
      const id = randomUUID()
      release(owner, attachments.get(owner)?.id)
      const timer = setTimeout(() => release(owner, id), ATTACHMENT_TTL_MS)
      timer.unref()
      attachments.set(owner, { id, expires: now() + ATTACHMENT_TTL_MS, label: choice.label, png: shot.png, timer })

      return { attachmentId: id, label: choice.label, ok: true, preview }
    },

    async claim(owner: number, attachmentId: unknown): Promise<{ label: string; path: string } | null> {
      const entry = attachments.get(owner)
      if (!entry || entry.id !== attachmentId) {
        return null
      }
      release(owner, attachmentId)
      if (entry.expires <= now()) {
        return null
      }
      const path = await deps.save(entry.png)

      return path ? { label: entry.label, path } : null
    },

    release,

    clear(owner: number) {
      generations.get(owner)?.abort()
      generations.delete(owner)
      dropOwner(choices, owner)
      release(owner, attachments.get(owner)?.id)
    }
  }
}
