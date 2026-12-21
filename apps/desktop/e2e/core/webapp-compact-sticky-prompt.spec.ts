/**
 * HADESK-382: Compact sticky prompt & fade visibility.
 *
 * Verifies against the real built Webapp and sandboxed gateway:
 * 1. Earlier turns completely hidden above the active sticky prompt stay clipped
 *    behind the translucent bubble while `aui_sticky-prompt-edge` stays OFF until
 *    content genuinely straddles `exclusionBottom`.
 * 2. On compact (< 640px) viewports, `.sticky-human-clamp` clamps to one line
 *    with a working touch expand/collapse toggle, `--thread-last-message-clearance`
 *    and streaming `aui_message-group` bottom padding reclaim dead space above the
 *    docked composer, and `aui_sticky-prompt-edge` uses a tighter 1rem linear fade
 *    (or suppresses completely when unobscured transcript space is tight).
 * 3. Crossing the 639 -> 640 breakpoint restores the exact DESIGN.md desktop
 *    contract (4-line clamp, 2.8rem 3-stop edge fade, +2rem clearance, 1.125rem
 *    streaming turn padding) and updates touch clamp state without stale caches.
 * 4. Non-100% Webapp UI scale (125%) keeps sticky-prompt clip and edge aligned.
 * 5. The prompt's pin unpins every prompt (in flow, unclamped, unclipped) and pins
 *    them back.
 */

import { expect, type Page, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, recordWebSockets, send, webappLaunchLink, withWebapp } from './harness'
import { gate } from './provider'

const GUIDANCE_SEEN = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

const nonce = Math.random()
  .toString(36)
  .slice(2, 8)
  .replace(/[^a-z0-9]/g, 'x')
  .padEnd(4, 'q')

const U1 = `U1-sticky${nonce}`
const A1 = `A1-sticky${nonce}`
const U2 = `U2-sticky${nonce}`
const A2 = `A2-sticky${nonce}`

const LONG_PARAGRAPHS = (marker: string, count: number) =>
  Array.from(
    { length: count },
    (_, i) =>
      `${i === 0 ? `${marker} ` : ''}Synthetic paragraph ${i + 1}: verifying compact sticky prompt layout and scroll clip alignment.\n\n`
  )

async function settleFrames(page: Page) {
  await page.evaluate(
    () =>
      new Promise<void>(resolve => {
        requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))
      })
  )
}

test('compact sticky prompt preserves visibility while keeping >=640px desktop DESIGN.md contract unchanged', async () => {
  test.setTimeout(240_000)
  const holdLiveTurn = gate()

  await withWebapp('webapp-compact-sticky-prompt', async (sandbox, provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE_SEEN),
      'hermes.desktop.interfaceMode.v1': 'advanced'
    })

    const context = await browser.newContext({
      colorScheme: 'dark',
      hasTouch: true,
      isMobile: true,
      viewport: { height: 657, width: 416 }
    })

    await context.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    const page = await context.newPage()
    const ws = recordWebSockets(page)

    try {
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      const viewport = page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()

      // Turn 1: tall completed turn so Turn 2 sits below an overflowing prior turn.
      provider.script(U1, [{ text: LONG_PARAGRAPHS(A1, 16) }])
      await send(page, `${U1} First synthetic baseline turn for overflow setup.`, 'Enter', ws)
      await expect(viewport).toContainText(A1, { timeout: 120_000 })
      await expect
        .poll(() =>
          ws.events.some(event => event.type === 'message.complete' && String(event.payload?.text ?? '').includes(A1))
        )
        .toBe(true)

      // Turn 2: ~160-char synthetic prompt (wraps to 4 lines at 416px and 3-4 lines at 639/640px).
      // Step 0 runs a tool call with no prose yet; Step 1 holds on a reasoning chunk before any
      // visible text arrives so `aui_msg-actions` is not mounted and we observe the real live
      // tool-only turn's `aui_message-group` bottom padding (8px compact vs 18px desktop).
      provider.script(U2, [
        {
          toolCalls: [
            {
              name: 'todo_list',
              args: {
                todos: [
                  { id: 'step-1', content: 'Verify compact sticky prompt height', status: 'in_progress' },
                  { id: 'step-2', content: 'Verify desktop 640px boundary', status: 'pending' }
                ]
              }
            }
          ]
        },
        {
          reasoning: ['Checking synthetic workspace verification steps before replying.'],
          text: LONG_PARAGRAPHS(A2, 20),
          holdAfterFirstChunk: holdLiveTurn
        }
      ])

      const wrappedPrompt = `${U2} Review the synthetic workspace verification report, inspect every compact mobile viewport measurement, and confirm all layout checks pass cleanly before release.`

      await send(page, wrappedPrompt, 'Enter', ws)
      await provider.streamStarted(U2, 1)
      await expect(page.locator('[data-slot="aui_message-group"]').last()).toContainText(U2, { timeout: 60_000 })
      await settleFrames(page)

      // 1) Compact live tool-only turn (no msg-actions yet): verify 1-line clamp, touch expand toggle,
      // Portal surface-relative bottom clearance (+0.5rem / 8px), and compact group padding-bottom (8px vs 18px).
      const liveToolTurn = await page.evaluate(() => {
        const scroller = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
        const surface = scroller.closest<HTMLElement>('[data-chat-surface]')!
        const groups = [...scroller.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')]
        const turn2 = groups[groups.length - 1]!
        const prompt2 = turn2.querySelector<HTMLElement>('[data-slot="aui_user-message-root"]')!
        const clamp = turn2.querySelector<HTMLElement>('.sticky-human-clamp')!
        const clearance = scroller.querySelector<HTMLElement>('[data-slot="aui_composer-clearance"]')!
        const composerSurfaceMeasured =
          Number.parseFloat(surface.style.getPropertyValue('--composer-surface-measured-height')) || 0

        return {
          clampLineHeight: Number.parseFloat(getComputedStyle(clamp.firstElementChild!).lineHeight),
          clampMask: getComputedStyle(clamp).maskImage,
          clampMaxHeight: Number.parseFloat(getComputedStyle(clamp).maxHeight),
          clampedAttr: clamp.dataset.clamped ?? null,
          clearanceExtraPx: clearance.getBoundingClientRect().height - composerSurfaceMeasured,
          hasMsgActions: Boolean(turn2.querySelector('[data-slot="aui_msg-actions"]')),
          promptHeight: prompt2.getBoundingClientRect().height,
          turn2PaddingBottom: Number.parseFloat(getComputedStyle(turn2).paddingBottom)
        }
      })

      expect(liveToolTurn.hasMsgActions, 'tool-only live turn has no msg-actions bar yet').toBe(false)
      expect(liveToolTurn.clampedAttr).toBe('true')
      // One line (plus the clamp's 0.15rem) and no second: the fade runs along the line, not down it.
      expect(liveToolTurn.clampMaxHeight).toBeGreaterThanOrEqual(liveToolTurn.clampLineHeight)
      expect(liveToolTurn.clampMaxHeight).toBeLessThan(liveToolTurn.clampLineHeight * 1.5)
      expect(liveToolTurn.clampMask).toMatch(/^linear-gradient\((90deg|to right),/)
      expect(liveToolTurn.clearanceExtraPx).toBeGreaterThanOrEqual(4)
      expect(liveToolTurn.clearanceExtraPx).toBeLessThanOrEqual(12)
      expect(liveToolTurn.turn2PaddingBottom).toBeGreaterThan(0)
      expect(liveToolTurn.turn2PaddingBottom).toBeLessThanOrEqual(10)

      // Desktop (>= 640px) keeps the original 1.125rem (18px) bottom padding on a tool-only live turn.
      await page.setViewportSize({ height: 800, width: 640 })
      await settleFrames(page)
      const desktopLivePaddingBottom = await page
        .locator('[data-slot="aui_message-group"]')
        .last()
        .evaluate(el => Number.parseFloat(getComputedStyle(el).paddingBottom))
      expect(desktopLivePaddingBottom).toBeGreaterThanOrEqual(16)
      await page.setViewportSize({ height: 657, width: 416 })
      await settleFrames(page)

      // Touch expand/collapse toggle works on the clamped compact prompt.
      const expandToggle = page
        .locator('[data-slot="aui_message-group"]')
        .last()
        .locator('[data-slot="aui_user-touch-expand"]')
      await expect(expandToggle).toBeVisible()
      await expect(expandToggle).toHaveAttribute('aria-expanded', 'false')
      const collapsedHeight = liveToolTurn.promptHeight
      await expandToggle.click()
      await expect(expandToggle).toHaveAttribute('aria-expanded', 'true')
      await settleFrames(page)
      const expandedHeight = await page
        .locator('[data-slot="aui_message-group"]')
        .last()
        .locator('[data-slot="aui_user-message-root"]')
        .evaluate(el => el.getBoundingClientRect().height)
      expect(expandedHeight).toBeGreaterThan(collapsedHeight + 16)
      await expandToggle.click()
      await expect(expandToggle).toHaveAttribute('aria-expanded', 'false')

      // Release Turn 2 so it streams all 20 paragraphs for non-straddling and straddling scroll checks.
      holdLiveTurn.open()
      await expect(viewport).toContainText('Synthetic paragraph 20', { timeout: 60_000 })
      await expect
        .poll(() =>
          ws.events.some(event => event.type === 'message.complete' && String(event.payload?.text ?? '').includes(A2))
        )
        .toBe(true)

      // Leave auto-follow through reader input before setting precise pixel offsets.
      await page.mouse.move(200, 300)
      await page.mouse.wheel(0, -240)
      await expect
        .poll(() => viewport.evaluate(el => el.scrollHeight - el.clientHeight - el.scrollTop))
        .toBeGreaterThan(100)

      // 2) Compact non-straddling pinned prompt (416x657): position Turn 2 at stickyTop (1px inside
      // viewport) so Turn 1 still intersects the top of the viewport completely hidden behind Turn 2's
      // sticky prompt while Turn 2's tool card and reply sit cleanly below exclusionBottom.
      await page.evaluate(() => {
        const scroller = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
        const groups = scroller.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
        const turn2 = groups[groups.length - 1]!
        const delta = turn2.getBoundingClientRect().top - scroller.getBoundingClientRect().top
        scroller.scrollTop += delta - 1
        scroller.dispatchEvent(new Event('scroll'))
      })
      await settleFrames(page)

      const nonStraddleCompact = await page.evaluate(() => {
        const scroller = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
        const groups = [...scroller.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')]
        const turn1 = groups[0]!
        const edge = document.querySelector<HTMLElement>('[data-slot="aui_sticky-prompt-edge"]')!

        return {
          edgeActive: edge.hasAttribute('data-sticky-prompt-edge'),
          turn1Clipped: [...turn1.children].some(child => child.hasAttribute('data-sticky-prompt-clip'))
        }
      })

      expect(nonStraddleCompact.turn1Clipped, 'earlier turn hidden above sticky prompt remains clipped').toBe(true)
      expect(nonStraddleCompact.edgeActive, 'edge fade stays OFF when nothing straddles exclusionBottom').toBe(false)

      // 3) Compact straddling scroll (390x664): edge activates with compact 1rem (16px) fade, NOT desktop 44.8px.
      await page.setViewportSize({ height: 664, width: 390 })
      await page.evaluate(() => {
        const scroller = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
        const groups = scroller.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
        const turn2 = groups[groups.length - 1]!
        const delta = turn2.getBoundingClientRect().top - scroller.getBoundingClientRect().top
        scroller.scrollTop += delta + 180
        scroller.dispatchEvent(new Event('scroll'))
      })
      await settleFrames(page)

      const straddleCompact = await page.evaluate(() => {
        const edge = document.querySelector<HTMLElement>('[data-slot="aui_sticky-prompt-edge"]')!
        const groups = document.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
        const turn2 = groups[groups.length - 1]!
        const reply = turn2.querySelector<HTMLElement>('[data-slot="aui_response-group"]')!
        const prompt = turn2.querySelector<HTMLElement>('[data-slot="aui_user-message-root"]')!

        return {
          edgeActive: edge.hasAttribute('data-sticky-prompt-edge'),
          edgeDelta: Math.abs(edge.getBoundingClientRect().top - prompt.getBoundingClientRect().bottom),
          edgeHeight: edge.getBoundingClientRect().height,
          replyClipped: reply.hasAttribute('data-sticky-prompt-clip')
        }
      })

      expect(straddleCompact.replyClipped).toBe(true)
      expect(straddleCompact.edgeActive).toBe(true)
      expect(straddleCompact.edgeHeight).toBeLessThanOrEqual(20)
      expect(straddleCompact.edgeDelta).toBeLessThanOrEqual(3)

      // 3) Tight unobscured transcript height (< 144 CSS px between sticky prompt and composer dock):
      // edge fade suppresses completely while reply clipping stays active.
      await page.setViewportSize({ height: 340, width: 390 })
      await page.evaluate(() => {
        const scroller = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
        scroller.dispatchEvent(new Event('scroll'))
      })
      await settleFrames(page)

      const tightCompact = await page.evaluate(() => {
        const edge = document.querySelector<HTMLElement>('[data-slot="aui_sticky-prompt-edge"]')!
        const groups = document.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
        const reply = groups[groups.length - 1]!.querySelector<HTMLElement>('[data-slot="aui_response-group"]')!

        return {
          edgeActive: edge.hasAttribute('data-sticky-prompt-edge'),
          replyClipped: reply.hasAttribute('data-sticky-prompt-clip')
        }
      })

      expect(tightCompact.replyClipped).toBe(true)
      expect(tightCompact.edgeActive, 'edge fade suppresses when remaining unobscured space is tight').toBe(false)

      // 4) 639 -> 640 boundary: 639 stays compact; 640 restores exact DESIGN.md desktop contract.
      await page.setViewportSize({ height: 800, width: 639 })
      await page.evaluate(() => {
        const scroller = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
        const groups = scroller.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
        const turn2 = groups[groups.length - 1]!
        const delta = turn2.getBoundingClientRect().top - scroller.getBoundingClientRect().top
        scroller.scrollTop += delta + 180
        scroller.dispatchEvent(new Event('scroll'))
      })
      await settleFrames(page)

      const at639 = await page.evaluate(() => {
        const scroller = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
        const surface = scroller.closest<HTMLElement>('[data-chat-surface]')!
        const groups = scroller.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
        const turn2 = groups[groups.length - 1]!
        const clamp = turn2.querySelector<HTMLElement>('.sticky-human-clamp')!
        const edge = document.querySelector<HTMLElement>('[data-slot="aui_sticky-prompt-edge"]')!
        const clearance = scroller.querySelector<HTMLElement>('[data-slot="aui_composer-clearance"]')!
        const composerSurface = surface.querySelector<HTMLElement>('[data-slot="composer-surface"]')!
        const composerSurfaceMeasured =
          Number.parseFloat(surface.style.getPropertyValue('--composer-surface-measured-height')) || 0
        const prevScrollTop = scroller.scrollTop
        scroller.scrollTop = scroller.scrollHeight
        const bottomGapPx = composerSurface.getBoundingClientRect().top - turn2.getBoundingClientRect().bottom
        scroller.scrollTop = prevScrollTop
        scroller.dispatchEvent(new Event('scroll'))

        return {
          bottomGapPx,
          clampLineHeight: Number.parseFloat(getComputedStyle(clamp.firstElementChild!).lineHeight),
          clampMaxHeight: Number.parseFloat(getComputedStyle(clamp).maxHeight),
          clampedAttr: clamp.dataset.clamped ?? null,
          clearanceExtraPx: clearance.getBoundingClientRect().height - composerSurfaceMeasured,
          edgeActive: edge.hasAttribute('data-sticky-prompt-edge'),
          edgeHeight: edge.getBoundingClientRect().height
        }
      })

      expect(at639.clampMaxHeight).toBeLessThan(at639.clampLineHeight * 1.5)
      expect(at639.clampedAttr).toBe('true')
      expect(at639.edgeActive).toBe(true)
      expect(at639.edgeHeight).toBeLessThanOrEqual(20)
      expect(at639.clearanceExtraPx).toBeGreaterThanOrEqual(4)
      expect(at639.clearanceExtraPx).toBeLessThanOrEqual(12)
      expect(at639.bottomGapPx, 'last message clears the composer surface at 639px').toBeGreaterThanOrEqual(8)

      await page.setViewportSize({ height: 800, width: 640 })
      await page.evaluate(() => {
        const scroller = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
        const groups = scroller.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
        const turn2 = groups[groups.length - 1]!
        const delta = turn2.getBoundingClientRect().top - scroller.getBoundingClientRect().top
        scroller.scrollTop += delta + 180
        scroller.dispatchEvent(new Event('scroll'))
      })
      await settleFrames(page)

      const at640 = await page.evaluate(() => {
        const scroller = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
        const surface = scroller.closest<HTMLElement>('[data-chat-surface]')!
        const groups = scroller.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
        const turn2 = groups[groups.length - 1]!
        const clamp = turn2.querySelector<HTMLElement>('.sticky-human-clamp')!
        const edge = document.querySelector<HTMLElement>('[data-slot="aui_sticky-prompt-edge"]')!
        const clearance = scroller.querySelector<HTMLElement>('[data-slot="aui_composer-clearance"]')!
        const composerSurface = surface.querySelector<HTMLElement>('[data-slot="composer-surface"]')!
        const composerSurfaceMeasured =
          Number.parseFloat(surface.style.getPropertyValue('--composer-surface-measured-height')) || 0
        const prevScrollTop = scroller.scrollTop
        scroller.scrollTop = scroller.scrollHeight
        const bottomGapPx = composerSurface.getBoundingClientRect().top - turn2.getBoundingClientRect().bottom
        scroller.scrollTop = prevScrollTop
        scroller.dispatchEvent(new Event('scroll'))

        return {
          bottomGapPx,
          clampMaxHeight: Number.parseFloat(getComputedStyle(clamp).maxHeight),
          clampedAttr: clamp.dataset.clamped ?? null,
          clearanceExtraPx: clearance.getBoundingClientRect().height - composerSurfaceMeasured,
          edgeActive: edge.hasAttribute('data-sticky-prompt-edge'),
          edgeHeight: edge.getBoundingClientRect().height,
          edgeMask: getComputedStyle(edge).maskImage
        }
      })

      // Desktop (>= 640px) preserves 4-line clamp (~92px), unclamps the 3-line prompt,
      // keeps the full 2.8rem (44.8px) 3-stop DESIGN.md fade, and keeps Portal's tightened
      // surface-relative clearance (+0.5rem, with the dock's top fade band outside the scroller).
      expect(at640.clampMaxHeight).toBeGreaterThan(84)
      expect(at640.clampedAttr).toBeNull()
      expect(at640.edgeActive).toBe(true)
      expect(at640.edgeHeight).toBeGreaterThan(40)
      expect(at640.edgeMask).toContain('50%')
      expect(at640.clearanceExtraPx).toBeGreaterThanOrEqual(4)
      expect(at640.clearanceExtraPx).toBeLessThanOrEqual(12)
      expect(at640.bottomGapPx, 'last message clears the composer surface at 640px').toBeGreaterThanOrEqual(16)

      // 5) Compact under 125% Webapp UI scale: sticky clip and edge stay aligned.
      await page.setViewportSize({ height: 800, width: 520 })
      await page.evaluate(async () => {
        const desktop = (window as Window & { hermesDesktop?: { zoom?: { setPercent: (percent: number) => void } } })
          .hermesDesktop

        desktop!.zoom!.setPercent(125)
        await new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))
        const scroller = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
        const groups = scroller.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
        const turn2 = groups[groups.length - 1]!
        const delta = turn2.getBoundingClientRect().top - scroller.getBoundingClientRect().top
        scroller.scrollTop += delta + 180
        scroller.dispatchEvent(new Event('scroll'))
      })
      await settleFrames(page)

      const scaledCompact = await page.evaluate(() => {
        const edge = document.querySelector<HTMLElement>('[data-slot="aui_sticky-prompt-edge"]')!
        const groups = document.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
        const turn2 = groups[groups.length - 1]!
        const prompt = turn2.querySelector<HTMLElement>('[data-slot="aui_user-message-root"]')!
        const reply = turn2.querySelector<HTMLElement>('[data-slot="aui_response-group"]')!

        return {
          edgeActive: edge.hasAttribute('data-sticky-prompt-edge'),
          edgeDelta: Math.abs(edge.getBoundingClientRect().top - prompt.getBoundingClientRect().bottom),
          replyClipped: reply.hasAttribute('data-sticky-prompt-clip'),
          uiScale: Number(document.documentElement.style.getPropertyValue('--browser-ui-scale'))
        }
      })

      expect(scaledCompact.uiScale).toBe(1.25)
      expect(scaledCompact.replyClipped).toBe(true)
      expect(scaledCompact.edgeActive).toBe(true)
      expect(scaledCompact.edgeDelta).toBeLessThanOrEqual(4)

      // 6) The prompt's pin unpins every prompt: in flow, unclamped, nothing clipped, and it scrolls
      // away with its turn. Pinning again puts the clamp and the clip back.
      const lastPrompt = page
        .locator('[data-slot="aui_message-group"]')
        .last()
        .locator('[data-slot="aui_user-message-root"]')
      const pin = lastPrompt.locator('[data-slot="aui_user-touch-pin"]')
      await expect(pin).toHaveAttribute('aria-pressed', 'true')
      await pin.click()
      await expect(pin).toHaveAttribute('aria-pressed', 'false')
      await settleFrames(page)

      const unpinned = await page.evaluate(() => {
        const scroller = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
        const groups = scroller.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
        const turn2 = groups[groups.length - 1]!
        const prompt = turn2.querySelector<HTMLElement>('[data-slot="aui_user-message-root"]')!
        const delta = turn2.getBoundingClientRect().top - scroller.getBoundingClientRect().top
        scroller.scrollTop += delta + 400
        scroller.dispatchEvent(new Event('scroll'))
        const style = getComputedStyle(prompt)

        return {
          clampCount: prompt.querySelectorAll('.sticky-human-clamp').length,
          clipped: document.querySelectorAll('[data-sticky-prompt-clip]').length,
          edgeActive: document
            .querySelector('[data-slot="aui_sticky-prompt-edge"]')!
            .hasAttribute('data-sticky-prompt-edge'),
          position: style.position,
          promptBelowTop: prompt.getBoundingClientRect().bottom - scroller.getBoundingClientRect().top,
          stored: localStorage.getItem('hermes.desktop.promptPinned')
        }
      })

      expect(unpinned.position).toBe('relative')
      expect(unpinned.clampCount).toBe(0)
      expect(unpinned.clipped).toBe(0)
      expect(unpinned.edgeActive).toBe(false)
      expect(unpinned.promptBelowTop, 'an unpinned prompt scrolls out of view with its turn').toBeLessThan(0)
      expect(unpinned.stored).toBe('false')

      await lastPrompt.scrollIntoViewIfNeeded()
      await pin.click()
      await expect(pin).toHaveAttribute('aria-pressed', 'true')
      await settleFrames(page)
      await expect(lastPrompt).toHaveCSS('position', 'sticky')
      await expect(lastPrompt.locator('.sticky-human-clamp')).toHaveAttribute('data-clamped', 'true')
    } finally {
      holdLiveTurn.open()
      await context.close()
    }
  })
})

test('a mouse at the compact width reaches the prompt pin in the bubble', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-compact-sticky-prompt-mouse', async (sandbox, provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE_SEEN),
      'hermes.desktop.interfaceMode.v1': 'advanced'
    })

    const context = await browser.newContext({ colorScheme: 'dark', viewport: { height: 657, width: 416 } })

    await context.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    const page = await context.newPage()
    const ws = recordWebSockets(page)
    const U3 = `U3-mouse${nonce}`
    const A3 = `A3-mouse${nonce}`

    try {
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      provider.script(U3, [{ text: LONG_PARAGRAPHS(A3, 20) }])
      await send(
        page,
        `${U3} Review the synthetic workspace verification report and confirm every compact layout check passes before release.`,
        'Enter',
        ws
      )
      await expect
        .poll(
          () =>
            ws.events.some(
              event => event.type === 'message.complete' && String(event.payload?.text ?? '').includes(A3)
            ),
          { timeout: 120_000 }
        )
        .toBe(true)
      await settleFrames(page)

      // The bubble fills the narrow column, so the seat beside it is off screen. The pin sits in the
      // bubble's own end corner, and a click there lands on it.
      const prompt = page
        .locator('[data-slot="aui_message-group"]')
        .last()
        .locator('[data-slot="aui_user-message-root"]')
      const pin = prompt.locator('[data-slot="aui_user-prompt-pin"]')

      await prompt.hover()
      await expect(pin).toHaveAttribute('aria-pressed', 'true')

      const reach = await pin.evaluate(element => {
        const box = element.getBoundingClientRect()
        const column = document.querySelector('[data-slot="aui_thread-viewport"]')!.getBoundingClientRect()
        const text = element
          .parentElement!.querySelector('[data-slot="aui_user-message-text"]')!
          .getBoundingClientRect()
        const hit = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2)

        return {
          clearOfText: text.right <= box.left,
          hit: Boolean(hit && element.contains(hit)),
          onScreen: box.left >= column.left && box.right <= column.right
        }
      })

      expect(reach.onScreen, 'the mouse pin sits inside the thread column').toBe(true)
      expect(reach.hit, 'a click at the pin lands on the pin').toBe(true)
      expect(reach.clearOfText, 'the bubble keeps its end corner clear of the prompt text').toBe(true)

      await pin.click()
      await expect(pin).toHaveAttribute('aria-pressed', 'false')
      await expect(prompt).toHaveCSS('position', 'relative')
      await expect(page.locator('[data-slot="aui_edit-composer-root"]')).toHaveCount(0)
    } finally {
      await context.close()
    }
  })
})

test('a compact RTL prompt in an LTR UI fades at the end of its own line', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-compact-sticky-prompt-rtl', async (sandbox, provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE_SEEN),
      'hermes.desktop.interfaceMode.v1': 'advanced'
    })

    const context = await browser.newContext({ colorScheme: 'dark', viewport: { height: 657, width: 416 } })

    await context.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    const page = await context.newPage()
    const ws = recordWebSockets(page)
    const turns = [
      {
        marker: `U4-rtl${nonce}`,
        prompt: 'مرحبا بك في مساحة العمل التجريبية، يرجى مراجعة تقرير التحقق وفحص كل قياس قبل الإصدار'
      },
      {
        marker: `U5-ltr${nonce}`,
        prompt: 'Review the synthetic workspace verification report and confirm every compact check'
      },
      {
        // HEBREW PUNCTUATION MAQAF is bidi class R, so this line lays out RTL though no letter is.
        marker: `U6-maqaf${nonce}`,
        prompt: '\u05BE Review the synthetic workspace verification report and confirm every compact check'
      }
    ]

    try {
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })

      for (const [index, turn] of turns.entries()) {
        const reply = `A${index + 4}-reply${nonce}`

        provider.script(turn.marker, [{ text: [reply] }])
        await send(page, `${turn.prompt} ${turn.marker}`, 'Enter', ws)
        await expect
          .poll(
            () =>
              ws.events.some(
                event => event.type === 'message.complete' && String(event.payload?.text ?? '').includes(reply)
              ),
            { timeout: 120_000 }
          )
          .toBe(true)
      }

      await settleFrames(page)

      const clamps = await page.locator('[data-slot="aui_message-group"] .sticky-human-clamp').evaluateAll(elements =>
        elements.map(element => ({
          clamped: (element as HTMLElement).dataset.clamped ?? null,
          mask: getComputedStyle(element).maskImage
        }))
      )

      expect(clamps).toHaveLength(3)
      expect(clamps.map(clamp => clamp.clamped)).toEqual(['true', 'true', 'true'])
      // An RTL line starts on the right, so its end (and the fade) is on the left.
      expect(clamps[0]!.mask).toMatch(/^linear-gradient\((270deg|to left),/)
      expect(clamps[1]!.mask).toMatch(/^linear-gradient\((90deg|to right),/)
      expect(clamps[2]!.mask).toMatch(/^linear-gradient\((270deg|to left),/)
    } finally {
      await context.close()
    }
  })
})

test('a compact prompt that opens with a fence shows its first code line whole', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-compact-sticky-prompt-fence', async (sandbox, provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE_SEEN),
      'hermes.desktop.interfaceMode.v1': 'advanced'
    })

    const context = await browser.newContext({ colorScheme: 'dark', viewport: { height: 657, width: 416 } })

    await context.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    const page = await context.newPage()
    const ws = recordWebSockets(page)
    const U6 = `U6-fence${nonce}`
    const A6 = `A6-fence${nonce}`

    try {
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      provider.script(U6, [{ text: [A6] }])
      // The harness's fill() can't put a newline in the rich composer, so type the lines.
      await composer(page).click()

      for (const [index, line] of [
        '```',
        'const probe = 1',
        'const second = 2',
        '```',
        `${U6} check the fence`
      ].entries()) {
        if (index > 0) {
          await page.keyboard.press('Shift+Enter')
        }

        await page.keyboard.insertText(line)
      }

      await page.keyboard.press('Enter')
      await expect
        .poll(
          () =>
            ws.events.some(
              event => event.type === 'message.complete' && String(event.payload?.text ?? '').includes(A6)
            ),
          { timeout: 120_000 }
        )
        .toBe(true)
      await settleFrames(page)

      const fence = await page
        .locator('[data-slot="aui_message-group"]')
        .last()
        .locator('[data-slot="aui_user-fence"]')
        .evaluate(pre => {
          const clamp = pre.closest('.sticky-human-clamp')!.getBoundingClientRect()
          const code = pre.querySelector('code')!.firstChild!
          const range = document.createRange()

          range.setStart(code, 0)
          range.setEnd(code, 5)
          const line = range.getBoundingClientRect()

          return { clampBottom: clamp.bottom, clampTop: clamp.top, lineBottom: line.bottom, lineTop: line.top }
        })

      expect(fence.lineTop).toBeGreaterThanOrEqual(fence.clampTop)
      expect(fence.lineBottom, 'the first code line ends inside the one-line clamp').toBeLessThanOrEqual(
        fence.clampBottom
      )
    } finally {
      await context.close()
    }
  })
})
