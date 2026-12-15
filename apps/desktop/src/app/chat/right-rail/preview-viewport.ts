/**
 * PREVIEW VIEWPORT — the temporary CSS viewport `drive_preview action=viewport`
 * puts a Browser tab at, so a responsive check runs at a known width instead of
 * whatever size the pane happens to be.
 *
 * A lease lays the guest page out at exactly W×H CSS px (main-process device
 * emulation on the guest) and shows it scaled down to fit the pane
 * (`preview-viewport-frame.tsx`). Media queries see W; the device pixel ratio
 * is the monitor's unless the agent asked for one (`scale`). Success means the
 * page itself measured the size asked for: anything else is a failure and the
 * lease is dropped.
 *
 * A lease is temporary by construction: it ends on `size=reset`, on the
 * user's Restore click, or when the turn that set it settles (Stop included),
 * so a check never leaves the user's pane at a phone width.
 *
 * A lease belongs to the check that set it (and that check's chat): a slower
 * check, or another chat's reset, never clears a newer lease on a shared tab.
 */

import { atom } from 'nanostores'

import type { PreviewActAction, PreviewActResult } from '@/lib/preview-act/types'
import { ownerIdentity, type PreviewOwner } from '@/store/preview-ownership'
import { $sessionStates } from '@/store/session-states'

import { activePreviewTabFor } from './preview-active-tab'
import { activePreviewScriptRunner, type PreviewScriptRunner } from './preview-script-runner'

export interface PreviewViewportLease {
  height: number
  label: string
  /** What the page measured at this size, once it answered. */
  measured?: { dpr: number; height: number; width: number }
  /** The runtime whose turn set it; its settling restores the pane, and only
   *  its own reset clears it. A pop-out window keeps it but sees no turn state,
   *  so the chat window sends the reset (`preview-viewport-popout.ts`). */
  runtimeId?: string
  /** Emulated device pixel ratio; absent = the monitor's. */
  scale?: number
  width: number
}

/** Tab id → its temporary viewport. No entry = the pane's own size. */
export const $previewViewports = atom<Readonly<Record<string, PreviewViewportLease>>>({})

export function setPreviewViewport(tabId: string, lease: PreviewViewportLease): void {
  $previewViewports.set({ ...$previewViewports.get(), [tabId]: lease })
}

export function clearPreviewViewport(tabId: string): void {
  const { [tabId]: gone, ...rest } = $previewViewports.get()

  if (gone) {
    $previewViewports.set(rest)
  }
}

/** Clear `tabId`'s lease only while it is still `lease`: a check that lost
 *  the tab to a newer one must not take the newer size away. */
function releaseViewport(tabId: string, lease: PreviewViewportLease): void {
  if ($previewViewports.get()[tabId] === lease) {
    clearPreviewViewport(tabId)
  }
}

/** Leases whose owning turn has settled. A runtime the window has no state
 *  for is not judged: it may be another window's session. */
export function settledViewportTabs<Lease extends { runtimeId?: string }>(
  leases: Readonly<Record<string, Lease>>,
  states: Readonly<Record<string, { busy: boolean }>>
): string[] {
  return Object.entries(leases)
    .filter(([, lease]) => lease.runtimeId && states[lease.runtimeId] && !states[lease.runtimeId].busy)
    .map(([tabId]) => tabId)
}

/** `size=reset` from `runtimeId`'s chat: every tab its checks sized, plus the
 *  active tab when no chat holds it. Another chat's lease is left alone.
 *  Returns whether anything was restored and who still holds the active tab. */
function resetViewports(activeTabId: string, runtimeId: string | undefined): { heldBy?: string; restored: boolean } {
  const leases = $previewViewports.get()
  const active = leases[activeTabId]
  const ours = (lease: PreviewViewportLease) => !lease.runtimeId || !runtimeId || lease.runtimeId === runtimeId
  const mine = Object.entries(leases).filter(([tabId, lease]) =>
    runtimeId ? lease.runtimeId === runtimeId || (tabId === activeTabId && ours(lease)) : tabId === activeTabId
  )

  for (const [tabId] of mine) {
    clearPreviewViewport(tabId)
  }

  return { heldBy: active && !ours(active) ? active.label : undefined, restored: mine.length > 0 }
}

$sessionStates.listen(states => {
  for (const tabId of settledViewportTabs($previewViewports.get(), states)) {
    clearPreviewViewport(tabId)
  }
})

/** What the page reports at its current size. */
export interface PreviewViewportMeasure {
  /** devicePixelRatio as the page sees it (the monitor's; not emulated). */
  dpr: number
  height: number
  /** Outermost elements reaching past the left or right edge, document order
   *  (document coordinates: a negative left is past a right-to-left page's start). */
  offenders: { left: number; right: number; what: string }[]
  /** CSS px the document is wider than its viewport; 0 = no horizontal scroll. */
  overflowX: number
  width: number
}

/** Runs in the guest page. Self-contained: stringified, so no closures. */
export function measureViewportInPage(): string {
  const doc = document.documentElement
  const limit = doc.clientWidth + 1
  // A right-to-left page overflows leftward: its excess starts at negative x.
  const outside = (box: DOMRect) => box.right + window.scrollX > limit || box.left + window.scrollX < -1
  const clipped = (el: Element) => {
    for (let node = el.parentElement; node && node !== document.body && node !== doc; node = node.parentElement) {
      if (getComputedStyle(node).overflowX !== 'visible') {
        return true
      }
    }

    return false
  }
  const wide: Element[] = []
  const nodes = document.body ? document.body.querySelectorAll('*') : []
  const scan = Math.min(nodes.length, 6000)

  for (let i = 0; i < scan && wide.length < 40; i++) {
    const el = nodes[i]
    const box = el.getBoundingClientRect()

    if (box.width && box.height && outside(box) && !wide.some(o => o.contains(el)) && !clipped(el)) {
      wide.push(el)
    }
  }

  const describe = (el: Element) => {
    const id = el.id ? `#${el.id}` : ''
    const cls =
      !id && typeof el.className === 'string' && el.className.trim() ? `.${el.className.trim().split(/\s+/)[0]}` : ''
    const text = (el.textContent || '').trim().replace(/\s+/g, ' ').slice(0, 40)

    return `${el.tagName.toLowerCase()}${id}${cls}${text ? ` "${text}"` : ''}`
  }

  // The size media queries see (scrollbars included; a mobile page zoomed out
  // to show overflow keeps its layout width), found by bisecting min-width.
  const mediaSize = (axis: 'height' | 'width') => {
    let low = 0
    let high = 20_000

    while (high - low > 1) {
      const mid = Math.floor((low + high) / 2)

      if (window.matchMedia(`(min-${axis}: ${mid}px)`).matches) {
        low = mid
      } else {
        high = mid
      }
    }

    return low
  }

  return JSON.stringify({
    dpr: window.devicePixelRatio,
    height: mediaSize('height'),
    offenders: wide.slice(0, 5).map(el => {
      const box = el.getBoundingClientRect()

      return {
        left: Math.round(box.left + window.scrollX),
        right: Math.round(box.right + window.scrollX),
        what: describe(el)
      }
    }),
    overflowX: Math.max(0, doc.scrollWidth - doc.clientWidth),
    width: mediaSize('width')
  })
}

const MEASURE_SCRIPT = `(${measureViewportInPage.toString()})()`
const APPLY_DEADLINE_MS = 2_000
const POLL_MS = 100
const NOTHING_OPEN = 'No live page is open in the in-app browser — open one with open_preview first.'

const wait = (ms: number) => new Promise(resolve => setTimeout(resolve, ms))

async function measure(run: PreviewScriptRunner): Promise<null | PreviewViewportMeasure> {
  try {
    const raw = await run(MEASURE_SCRIPT, AbortSignal.timeout(APPLY_DEADLINE_MS))

    return typeof raw === 'string' ? (JSON.parse(raw) as PreviewViewportMeasure) : null
  } catch {
    return null
  }
}

type Wanted = null | { dpr?: number; height: number; width: number }

/** True when the page laid out at exactly what was asked for. */
export function viewportMatches(seen: PreviewViewportMeasure, wanted: NonNullable<Wanted>): boolean {
  return (
    seen.width === wanted.width &&
    seen.height === wanted.height &&
    (wanted.dpr === undefined || Math.abs(seen.dpr - wanted.dpr) < 0.01)
  )
}

/** Measure once the page has laid out at `wanted` (null = whatever it settles at). */
async function measureSettled(run: PreviewScriptRunner, wanted: Wanted): Promise<null | PreviewViewportMeasure> {
  const deadline = Date.now() + APPLY_DEADLINE_MS
  let last: null | PreviewViewportMeasure = null

  do {
    await wait(POLL_MS)
    last = await measure(run)
  } while ((!last || (wanted !== null && !viewportMatches(last, wanted))) && Date.now() < deadline)

  return last
}

function overflowNote(seen: PreviewViewportMeasure): string {
  if (!seen.overflowX) {
    return 'No horizontal overflow.'
  }

  const edge = (o: PreviewViewportMeasure['offenders'][number]) =>
    o.left < 0 ? `left edge ${o.left}px` : `right edge ${o.right}px`
  const who = seen.offenders.map(o => `${o.what} (${edge(o)})`).join('; ')

  return `Horizontal overflow: the page is ${seen.overflowX}px wider than the viewport${who ? ` — ${who}` : ''}.`
}

/** size=reset: give the pane back (this chat's leases only) and say what the page measures. */
async function resetPreviewViewport(
  tabId: string,
  run: PreviewScriptRunner,
  runtimeId: string | undefined
): Promise<PreviewActResult> {
  const { heldBy, restored } = resetViewports(tabId, runtimeId)
  const seen = await measureSettled(run, null)

  return {
    acted: restored ? 'restored the pane size' : 'the pane was already at its own size',
    note: heldBy ? `This tab is held at ${heldBy} by another chat's check; that size was left alone.` : undefined,
    success: true,
    viewport: seen ?? undefined
  }
}

/** drive_preview action=viewport: set (or reset) the active tab's viewport and
 *  answer with what the page then measures. */
export async function actOnPreviewViewport(action: PreviewActAction, owner?: PreviewOwner): Promise<PreviewActResult> {
  const tab = activePreviewTabFor(owner)
  const run = activePreviewScriptRunner(owner)

  if (!tab || !run) {
    return { error: NOTHING_OPEN, success: false }
  }

  const runtimeId = ownerIdentity(owner ?? null).runtimeId ?? undefined

  if (action.reset) {
    return resetPreviewViewport(tab.id, run, runtimeId)
  }

  const { height, width } = action

  if (!width || !height) {
    return {
      error: 'viewport needs a width and height, or reset.',
      success: false
    }
  }

  const scale = action.scale || undefined
  const lease: PreviewViewportLease = {
    height,
    label: action.label || `${width}x${height}`,
    runtimeId,
    scale,
    width
  }
  const asked = `${width}x${height}${scale ? ` @${scale}x` : ''}`
  setPreviewViewport(tab.id, lease)

  // Stop can land before this request does: a turn that already ended owns no pane.
  if (settledViewportTabs({ [tab.id]: lease }, $sessionStates.get()).length) {
    releaseViewport(tab.id, lease)

    return {
      error: `The turn ended before the ${asked} viewport applied; the pane keeps its own size.`,
      success: false
    }
  }

  const seen = await measureSettled(run, { dpr: scale, height, width })

  // Stop (or a newer check on this tab) took the lease while the page was measured.
  if ($previewViewports.get()[tab.id] !== lease) {
    return {
      error: `The ${asked} viewport did not hold: the turn ended or another check resized this tab.`,
      success: false,
      viewport: seen ?? undefined
    }
  }

  // Never report a size the page is not at: drop the lease and say what it measured.
  if (!seen || !viewportMatches(seen, { dpr: scale, height, width })) {
    releaseViewport(tab.id, lease)

    return {
      error: seen
        ? `The page measures ${seen.width}x${seen.height} @${seen.dpr}x, not the ${asked} asked for; the pane was restored.`
        : `The page did not answer a measurement at ${asked}; the pane was restored.`,
      success: false,
      viewport: seen ?? undefined
    }
  }

  setPreviewViewport(tab.id, { ...lease, measured: { dpr: seen.dpr, height: seen.height, width: seen.width } })

  return {
    acted: `viewport ${asked}`,
    note: `Measured ${seen.width}x${seen.height} @${seen.dpr}x. ${overflowNote(seen)} Temporary: restored at the end of this turn, or with size=reset.`,
    success: true,
    viewport: seen
  }
}
