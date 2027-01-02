/**
 * The classic titlebar stays clear of the window chrome when `dir` flips (#136275).
 *
 * `--panel-titlebar-left/right` are physical reservations measured against the fixed titlebar
 * clusters, while the panel header row follows the text direction. Without a re-measure on `dir`,
 * flipping it at the same window size left the reservation on the wrong side and the 48px drag
 * handle landed on Settings. This drives the real app in the classic shell, flips `dir` on the
 * document root with the window untouched, and checks that no drag handle intersects Settings, the
 * titlebar clusters or the caption buttons (rectangles, never pixels, so it holds on macOS and on
 * Linux under xvfb).
 */

import { expect, type Page, test } from '@playwright/test'

import { CLASSIC_SHELL, seedUiPreferences } from '../ui-preferences-seed'

import { coreAppEnv, createCoreSandbox, launchCoreApp, waitForInteractive, writeProviderHome } from './harness'
import { startScriptedProvider } from './provider'

type Box = { bottom: number; left: number; right: number; top: number }

interface Snapshot {
  clusters: { left: Box; right: Box } | null
  dir: string
  /** Every non-empty [data-window-drag-handle] inside a visible [data-panel-header]. */
  handles: Box[]
  height: number
  /** Visible panel headers by tree-group id, for the mirror check. */
  headers: Record<string, Box>
  settings: Box | null
  width: number
  /** The self-drawn caption buttons (Linux/Windows); null on macOS, which has native ones. */
  windowControls: Box | null
}

function snapshot(page: Page): Promise<Snapshot> {
  return page.evaluate(() => {
    const box = (el: Element): Box => {
      const { bottom, left, right, top } = el.getBoundingClientRect()

      return { bottom, left, right, top }
    }

    const left = document.querySelector('[data-titlebar-cluster="left"]')
    const right = document.querySelector('[data-titlebar-cluster="right"]')
    const settings = right?.querySelector('button[aria-label="Open settings"]')
    const controls = document.querySelector('[data-window-controls]')
    const handles: Box[] = []
    const headers: Record<string, Box> = {}

    for (const header of document.querySelectorAll('[data-panel-header]')) {
      const rect = header.getBoundingClientRect()

      if (!rect.width || !rect.height) {
        continue
      }

      headers[header.closest('[data-tree-group]')!.getAttribute('data-tree-group')!] = box(header)

      for (const handle of header.querySelectorAll('[data-window-drag-handle]')) {
        const r = handle.getBoundingClientRect()

        // On Linux the sidebar's flex-1 handle is 0 wide at the edge of its reservation; an empty box covers nothing.
        if (r.width && r.height) {
          handles.push(box(handle))
        }
      }
    }

    return {
      clusters: left && right ? { left: box(left), right: box(right) } : null,
      dir: document.documentElement.dir,
      handles,
      headers,
      height: window.innerHeight,
      settings: settings ? box(settings) : null,
      width: window.innerWidth,
      windowControls: controls ? box(controls) : null
    }
  })
}

/** Open-interval intersection: rectangles that only share an edge do not overlap. */
const intersects = (a: Box, b: Box) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom

/** Why the drag handles are not clear of the chrome ('' when they are), so a failure names the rectangle. */
function overlapReport(s: Snapshot): string {
  if (!s.clusters || !s.settings) {
    return 'no titlebar clusters or no Settings button to measure against'
  }

  if (!s.handles.length) {
    return 'no window drag handle in a visible panel header'
  }

  const targets: Record<string, Box> = {
    'left cluster': s.clusters.left,
    'right cluster': s.clusters.right,
    Settings: s.settings
  }

  if (s.windowControls) {
    targets['window controls'] = s.windowControls
  }

  return s.handles
    .flatMap(handle =>
      Object.entries(targets)
        .filter(([, target]) => intersects(handle, target))
        .map(([name, target]) => `drag handle ${JSON.stringify(handle)} overlaps ${name} ${JSON.stringify(target)}`)
    )
    .join('; ')
}

/** Leftmost header's tree-group id: the sidebar under ltr, which must end up on the other side. */
const leftmostHeader = (s: Snapshot) => Object.entries(s.headers).sort(([, a], [, b]) => a.left - b.left)[0]?.[0] ?? ''

test('classic drag handle stays clear of Settings when dir flips without a resize', async () => {
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('titlebar-rtl')
  writeProviderHome(sandbox.hermesHome, provider.url)
  seedUiPreferences(sandbox.hermesHome, CLASSIC_SHELL)

  const { app, page } = await launchCoreApp(coreAppEnv(sandbox))

  try {
    await waitForInteractive(app, page)

    let initial!: Snapshot
    let sidebarId = ''
    let sidebarCenter = 0

    await test.step('ltr: the handles clear Settings and both clusters', async () => {
      await expect
        .poll(
          async () => {
            initial = await snapshot(page)

            return initial.dir === 'ltr' && Object.keys(initial.headers).length >= 2
              ? overlapReport(initial)
              : 'not laid out'
          },
          { message: 'classic ltr layout: two visible headers, a handle, Settings' }
        )
        .toBe('')

      sidebarId = leftmostHeader(initial)
      sidebarCenter = (initial.headers[sidebarId].left + initial.headers[sidebarId].right) / 2
      expect(sidebarCenter, 'under ltr the sidebar header is on the left half').toBeLessThan(initial.width / 2)
    })

    /** Flip `dir`, wait until the sidebar header is on the expected half AND the handles are clear, size untouched. */
    const flip = async (dir: 'ltr' | 'rtl', half: 'left' | 'right') => {
      // A clear state before the flip is laid out does not count.
      await expect
        .poll(
          async () => {
            // I18nProvider re-applies the locale (dir=ltr) when language packs register late, so set `dir` on every pass.
            const set = await page.evaluate(d => {
              if (document.documentElement.dir === d) {
                return false
              }

              document.documentElement.dir = d

              return true
            }, dir)

            if (set) {
              return 'not mirrored yet'
            }

            const s = await snapshot(page)
            const header = s.headers[sidebarId]
            const onRight = header && (header.left + header.right) / 2 > s.width / 2

            return s.dir !== dir || !header || onRight !== (half === 'right') ? 'not mirrored yet' : overlapReport(s)
          },
          { message: `${dir}: the sidebar header is on the ${half} half and the handles clear Settings` }
        )
        .toBe('')

      const after = await snapshot(page)
      expect([after.width, after.height], 'the window was not resized').toEqual([initial.width, initial.height])
    }

    await test.step('rtl, no resize: the layout mirrors and the handles still clear Settings', () =>
      flip('rtl', 'right'))

    await test.step('back to ltr: the handles still clear Settings', () => flip('ltr', 'left'))
  } finally {
    await app.close().catch(() => undefined)
    await provider.close()
    sandbox.cleanup()
  }
})
