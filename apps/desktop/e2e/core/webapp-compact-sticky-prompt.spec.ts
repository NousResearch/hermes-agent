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
 * 6. A fresh compact viewport starts unpinned: prompts stay in flow, unclamped and
 *    unclipped.
 *
 * Every case but the last seeds `hermes.desktop.promptPinned=true`, because the sticky clamp and
 * clip they measure only exist while prompts are pinned.
 */

import { type BrowserContext, expect, type Page, test } from '@playwright/test'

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

async function scrollLastTurnBy(page: Page, offsetPx: number) {
  await page.evaluate(offset => {
    const scroller = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
    const groups = scroller.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
    const lastTurn = groups[groups.length - 1]!
    const delta = lastTurn.getBoundingClientRect().top - scroller.getBoundingClientRect().top

    scroller.scrollTop += delta + offset
    scroller.dispatchEvent(new Event('scroll'))
  }, offsetPx)
}

async function measureClearanceExtraPx(page: Page): Promise<number> {
  return page.evaluate(() => {
    const scroller = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
    const surface = scroller.closest<HTMLElement>('[data-chat-surface]')!
    const clearance = scroller.querySelector<HTMLElement>('[data-slot="aui_composer-clearance"]')!
    const composerSurfaceMeasured =
      Number.parseFloat(surface.style.getPropertyValue('--composer-surface-measured-height')) || 0

    return clearance.getBoundingClientRect().height - composerSurfaceMeasured
  })
}

async function expectClearanceExtraInRange(page: Page, minPx: number, maxPx: number) {
  await expect(async () => {
    const extraPx = await measureClearanceExtraPx(page)

    expect(extraPx).toBeGreaterThanOrEqual(minPx)
    expect(extraPx).toBeLessThanOrEqual(maxPx)
  }).toPass({ timeout: 60_000 })
}

async function measureBottomGapPx(page: Page): Promise<number> {
  return page.evaluate(() => {
    const scroller = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
    const surface = scroller.closest<HTMLElement>('[data-chat-surface]')!
    const groups = scroller.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
    const lastTurn = groups[groups.length - 1]!
    const composerSurface = surface.querySelector<HTMLElement>('[data-slot="composer-surface"]')!
    const prevScrollTop = scroller.scrollTop

    scroller.scrollTop = scroller.scrollHeight
    const bottomGapPx = composerSurface.getBoundingClientRect().top - lastTurn.getBoundingClientRect().bottom

    scroller.scrollTop = prevScrollTop
    scroller.dispatchEvent(new Event('scroll'))

    return bottomGapPx
  })
}

async function measureEdgeDeltaPx(page: Page): Promise<number> {
  return page.evaluate(() => {
    const edge = document.querySelector<HTMLElement>('[data-slot="aui_sticky-prompt-edge"]')!
    const groups = document.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
    const prompt = groups[groups.length - 1]!.querySelector<HTMLElement>('[data-slot="aui_user-message-root"]')!

    return Math.abs(edge.getBoundingClientRect().top - prompt.getBoundingClientRect().bottom)
  })
}

/** Pin prompts for this context's pages. Pinning is an explicit choice once compact (< 640px), so a
 *  fresh viewport leaves prompts in flow with no sticky clamp or clip to measure. */
async function seedPinnedPrompts(context: BrowserContext) {
  await context.addInitScript(() => {
    localStorage.setItem('hermes.desktop.promptPinned', 'true')
    localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
  })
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

    await seedPinnedPrompts(context)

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

      // Turn 2: ~138-char synthetic prompt (wraps to 3 lines at 416px/639px/640px — overflows
      // the 1-line compact clamp while staying comfortably inside desktop's 4-line clamp for
      // any random nonce width).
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

      const wrappedPrompt = `${U2} Review the synthetic workspace verification report and confirm compact mobile layout checks pass cleanly before release.`

      await send(page, wrappedPrompt, 'Enter', ws)
      await provider.streamStarted(U2, 1)

      const turn2Group = page.locator('[data-slot="aui_message-group"]').last()
      const turn2Prompt = turn2Group.locator('[data-slot="aui_user-message-root"]')
      const turn2Clamp = turn2Group.locator('.sticky-human-clamp')
      const turn2Reply = turn2Group.locator('[data-slot="aui_response-group"]')
      const stickyEdge = page.locator('[data-slot="aui_sticky-prompt-edge"]')

      await expect(turn2Group).toContainText(U2, { timeout: 60_000 })

      // 1) Compact live tool-only turn (no msg-actions yet): verify 1-line clamp, touch expand toggle,
      // Portal surface-relative bottom clearance (+0.5rem / 8px), and compact group padding-bottom (8px vs 18px).
      await expect(
        turn2Group.locator('[data-slot="aui_msg-actions"]'),
        'tool-only live turn has no msg-actions bar yet'
      ).toHaveCount(0)
      await expect(turn2Clamp).toHaveAttribute('data-clamped', 'true')

      // One line (plus the clamp's 0.15rem) and no second: the fade runs along the line, not down it.
      await expect(async () => {
        const { lineHeight, maxHeight } = await turn2Clamp.evaluate(el => ({
          lineHeight: Number.parseFloat(getComputedStyle(el.firstElementChild!).lineHeight),
          maxHeight: Number.parseFloat(getComputedStyle(el).maxHeight)
        }))

        expect(maxHeight).toBeGreaterThanOrEqual(lineHeight)
        expect(maxHeight).toBeLessThan(lineHeight * 1.5)
      }).toPass({ timeout: 60_000 })
      await expect
        .poll(() => turn2Clamp.evaluate(el => getComputedStyle(el).maskImage))
        .toMatch(/^linear-gradient\((90deg|to right),/)
      await expectClearanceExtraInRange(page, 4, 12)
      await expect(async () => {
        const paddingBottom = await turn2Group.evaluate(el => Number.parseFloat(getComputedStyle(el).paddingBottom))

        expect(paddingBottom).toBeGreaterThan(0)
        expect(paddingBottom).toBeLessThanOrEqual(10)
      }).toPass({ timeout: 60_000 })

      // Desktop (>= 640px) keeps the original 1.125rem (18px) bottom padding on a tool-only live turn.
      await page.setViewportSize({ height: 800, width: 640 })
      await expect
        .poll(() => turn2Group.evaluate(el => Number.parseFloat(getComputedStyle(el).paddingBottom)))
        .toBeGreaterThanOrEqual(16)
      await page.setViewportSize({ height: 657, width: 416 })
      await expect(turn2Clamp).toHaveAttribute('data-clamped', 'true')

      // Touch expand/collapse toggle works on the clamped compact prompt.
      const expandToggle = turn2Group.locator('[data-slot="aui_user-touch-expand"]')
      await expect(expandToggle).toBeVisible()
      await expect(expandToggle).toHaveAttribute('aria-expanded', 'false')
      const collapsedHeight = await turn2Prompt.evaluate(el => el.getBoundingClientRect().height)
      await expandToggle.click()
      await expect(expandToggle).toHaveAttribute('aria-expanded', 'true')
      await expect
        .poll(() => turn2Prompt.evaluate(el => el.getBoundingClientRect().height))
        .toBeGreaterThan(collapsedHeight + 16)
      await expandToggle.click()
      await expect(expandToggle).toHaveAttribute('aria-expanded', 'false')
      await expect(turn2Clamp).toHaveAttribute('data-clamped', 'true')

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
      await scrollLastTurnBy(page, -1)

      await expect
        .poll(
          () =>
            page.evaluate(() => {
              const scroller = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')
              const turn1 = scroller?.querySelector<HTMLElement>('[data-slot="aui_message-group"]')
              const edge = document.querySelector<HTMLElement>('[data-slot="aui_sticky-prompt-edge"]')

              if (!turn1 || !edge) {
                return null
              }

              return {
                edgeActive: edge.hasAttribute('data-sticky-prompt-edge'),
                turn1Clipped: [...turn1.children].some(child => child.hasAttribute('data-sticky-prompt-clip'))
              }
            }),
          { message: 'earlier turn stays clipped while edge fade is OFF when nothing straddles exclusionBottom' }
        )
        .toEqual({ edgeActive: false, turn1Clipped: true })

      // 3) Compact straddling scroll (390x664): edge activates with compact 1rem (16px) fade, NOT desktop 44.8px.
      await page.setViewportSize({ height: 664, width: 390 })
      await scrollLastTurnBy(page, 180)

      await expect(turn2Reply).toHaveAttribute('data-sticky-prompt-clip', '')
      await expect(stickyEdge).toHaveAttribute('data-sticky-prompt-edge', '')
      await expect.poll(() => stickyEdge.evaluate(el => el.getBoundingClientRect().height)).toBeLessThanOrEqual(20)
      await expect.poll(() => measureEdgeDeltaPx(page)).toBeLessThanOrEqual(3)

      // 3) Tight unobscured transcript height (< 144 CSS px between sticky prompt and composer dock):
      // edge fade suppresses completely while reply clipping stays active.
      await page.setViewportSize({ height: 340, width: 390 })
      await page.evaluate(() => {
        const scroller = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
        scroller.dispatchEvent(new Event('scroll'))
      })

      await expect
        .poll(
          () =>
            page.evaluate(() => {
              const edge = document.querySelector<HTMLElement>('[data-slot="aui_sticky-prompt-edge"]')
              const groups = document.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
              const reply = groups[groups.length - 1]?.querySelector<HTMLElement>('[data-slot="aui_response-group"]')

              if (!edge || !reply) {
                return null
              }

              return {
                edgeActive: edge.hasAttribute('data-sticky-prompt-edge'),
                replyClipped: reply.hasAttribute('data-sticky-prompt-clip')
              }
            }),
          { message: 'edge fade suppresses while reply clipping stays active when remaining unobscured space is tight' }
        )
        .toEqual({ edgeActive: false, replyClipped: true })

      // 4) 639 -> 640 boundary: 639 stays compact; 640 restores exact DESIGN.md desktop contract.
      await page.setViewportSize({ height: 800, width: 639 })
      await expect(turn2Clamp).toHaveAttribute('data-clamped', 'true')
      await scrollLastTurnBy(page, 180)

      await expect(async () => {
        const { lineHeight, maxHeight } = await turn2Clamp.evaluate(el => ({
          lineHeight: Number.parseFloat(getComputedStyle(el.firstElementChild!).lineHeight),
          maxHeight: Number.parseFloat(getComputedStyle(el).maxHeight)
        }))

        expect(maxHeight).toBeGreaterThanOrEqual(lineHeight)
        expect(maxHeight).toBeLessThan(lineHeight * 1.5)
      }).toPass({ timeout: 60_000 })
      await expect(stickyEdge).toHaveAttribute('data-sticky-prompt-edge', '')
      await expect.poll(() => stickyEdge.evaluate(el => el.getBoundingClientRect().height)).toBeLessThanOrEqual(20)
      await expectClearanceExtraInRange(page, 4, 12)
      await expect
        .poll(() => measureBottomGapPx(page), { message: 'last message clears the composer surface at 639px' })
        .toBeGreaterThanOrEqual(8)

      await page.setViewportSize({ height: 800, width: 640 })

      // Desktop (>= 640px) preserves 4-line clamp (~92px), unclamps the 3-line prompt,
      // keeps the full 2.8rem (44.8px) 3-stop DESIGN.md fade, and keeps Portal's tightened
      // surface-relative clearance (+0.5rem, with the dock's top fade band outside the scroller).
      await expect
        .poll(() => turn2Clamp.evaluate(el => Number.parseFloat(getComputedStyle(el).maxHeight)))
        .toBeGreaterThan(84)
      await expect(turn2Clamp).not.toHaveAttribute('data-clamped', /.*/)

      await scrollLastTurnBy(page, 180)
      await expect(stickyEdge).toHaveAttribute('data-sticky-prompt-edge', '')
      await expect.poll(() => stickyEdge.evaluate(el => el.getBoundingClientRect().height)).toBeGreaterThan(40)
      await expect.poll(() => stickyEdge.evaluate(el => getComputedStyle(el).maskImage)).toContain('50%')
      await expectClearanceExtraInRange(page, 4, 12)
      await expect
        .poll(() => measureBottomGapPx(page), { message: 'last message clears the composer surface at 640px' })
        .toBeGreaterThanOrEqual(16)

      // 5) Compact under 125% Webapp UI scale: sticky clip and edge stay aligned.
      await page.setViewportSize({ height: 800, width: 520 })
      await page.evaluate(() => {
        const desktop = (window as Window & { hermesDesktop?: { zoom?: { setPercent: (percent: number) => void } } })
          .hermesDesktop

        desktop!.zoom!.setPercent(125)
      })
      await expect
        .poll(() => page.evaluate(() => Number(document.documentElement.style.getPropertyValue('--browser-ui-scale'))))
        .toBe(1.25)
      await expect(turn2Clamp).toHaveAttribute('data-clamped', 'true')
      await scrollLastTurnBy(page, 180)

      await expect(turn2Reply).toHaveAttribute('data-sticky-prompt-clip', '')
      await expect(stickyEdge).toHaveAttribute('data-sticky-prompt-edge', '')
      await expect.poll(() => measureEdgeDeltaPx(page)).toBeLessThanOrEqual(4)

      // 6) The prompt's pin unpins every prompt: in flow, unclamped, nothing clipped, and it scrolls
      // away with its turn. Pinning again puts the clamp and the clip back.
      const pin = turn2Prompt.locator('[data-slot="aui_user-touch-pin"]')
      await expect(pin).toHaveAttribute('aria-pressed', 'true')
      await pin.click()
      await expect(pin).toHaveAttribute('aria-pressed', 'false')
      await expect(turn2Prompt).toHaveCSS('position', 'relative')
      await expect(turn2Prompt.locator('.sticky-human-clamp')).toHaveCount(0)

      await scrollLastTurnBy(page, 400)

      await expect(page.locator('[data-sticky-prompt-clip]')).toHaveCount(0)
      await expect(stickyEdge).not.toHaveAttribute('data-sticky-prompt-edge', /.*/)
      await expect
        .poll(
          () =>
            page.evaluate(() => {
              const scroller = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
              const groups = scroller.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
              const prompt = groups[groups.length - 1]!.querySelector<HTMLElement>(
                '[data-slot="aui_user-message-root"]'
              )!

              return prompt.getBoundingClientRect().bottom - scroller.getBoundingClientRect().top
            }),
          { message: 'an unpinned prompt scrolls out of view with its turn' }
        )
        .toBeLessThan(0)
      await expect.poll(() => page.evaluate(() => localStorage.getItem('hermes.desktop.promptPinned'))).toBe('false')

      await turn2Prompt.scrollIntoViewIfNeeded()
      await pin.click()
      await expect(pin).toHaveAttribute('aria-pressed', 'true')
      await expect(turn2Prompt).toHaveCSS('position', 'sticky')
      await expect(turn2Prompt.locator('.sticky-human-clamp')).toHaveAttribute('data-clamped', 'true')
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

    await seedPinnedPrompts(context)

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
      // The bubble fills the narrow column, so the seat beside it is off screen. The pin sits in the
      // bubble's own end corner, and a click there lands on it.
      const prompt = page
        .locator('[data-slot="aui_message-group"]')
        .last()
        .locator('[data-slot="aui_user-message-root"]')
      const pin = prompt.locator('[data-slot="aui_user-prompt-pin"]')

      await expect(prompt.locator('.sticky-human-clamp')).toHaveAttribute('data-clamped', 'true')
      await prompt.hover()
      await expect(pin).toHaveAttribute('aria-pressed', 'true')

      await expect
        .poll(() =>
          pin.evaluate(element => {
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
        )
        .toEqual({
          clearOfText: true,
          hit: true,
          onScreen: true
        })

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

    await seedPinnedPrompts(context)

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

      const clamps = page.locator('[data-slot="aui_message-group"] .sticky-human-clamp')

      await expect(clamps).toHaveCount(3)
      await expect(clamps.nth(0)).toHaveAttribute('data-clamped', 'true')
      await expect(clamps.nth(1)).toHaveAttribute('data-clamped', 'true')
      await expect(clamps.nth(2)).toHaveAttribute('data-clamped', 'true')

      // An RTL line starts on the right, so its end (and the fade) is on the left.
      await expect
        .poll(() => clamps.nth(0).evaluate(element => getComputedStyle(element).maskImage))
        .toMatch(/^linear-gradient\((270deg|to left),/)
      await expect
        .poll(() => clamps.nth(1).evaluate(element => getComputedStyle(element).maskImage))
        .toMatch(/^linear-gradient\((90deg|to right),/)
      await expect
        .poll(() => clamps.nth(2).evaluate(element => getComputedStyle(element).maskImage))
        .toMatch(/^linear-gradient\((270deg|to left),/)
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

    await seedPinnedPrompts(context)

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
      const fenceGroup = page.locator('[data-slot="aui_message-group"]').last()
      const fenceLocator = fenceGroup.locator('[data-slot="aui_user-fence"]')

      await expect(fenceGroup.locator('.sticky-human-clamp')).toHaveAttribute('data-clamped', 'true')
      await expect(fenceLocator).toBeVisible()

      await expect
        .poll(
          () =>
            fenceLocator.evaluate(pre => {
              const clamp = pre.closest('.sticky-human-clamp')!.getBoundingClientRect()
              const code = pre.querySelector('code')!.firstChild!
              const range = document.createRange()

              range.setStart(code, 0)
              range.setEnd(code, 5)
              const line = range.getBoundingClientRect()

              return {
                insideBottom: line.bottom <= clamp.bottom,
                insideTop: line.top >= clamp.top
              }
            }),
          { message: 'the first code line fits whole inside the one-line clamp' }
        )
        .toEqual({ insideBottom: true, insideTop: true })
    } finally {
      await context.close()
    }
  })
})

test('a fresh compact viewport starts with prompts unpinned', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-compact-sticky-prompt-unpinned', async (sandbox, provider, browser) => {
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
    const U7 = `U7-unpinned${nonce}`
    const A7 = `A7-unpinned${nonce}`

    try {
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      provider.script(U7, [{ text: [A7] }])
      await send(page, `${U7} Confirm a fresh compact viewport leaves the prompt in flow.`, 'Enter', ws)
      await expect
        .poll(
          () =>
            ws.events.some(event => event.type === 'message.complete' && String(event.payload?.text ?? '').includes(A7)),
          { timeout: 120_000 }
        )
        .toBe(true)

      const prompt = page
        .locator('[data-slot="aui_message-group"]')
        .last()
        .locator('[data-slot="aui_user-message-root"]')

      await expect(prompt).toHaveAttribute('data-prompt-unpinned', '')
      await expect(prompt).toHaveCSS('position', 'relative')
      await expect(prompt.locator('.sticky-human-clamp')).toHaveCount(0)
      await expect
        .poll(() => page.evaluate(() => localStorage.getItem('hermes.desktop.promptPinned')))
        .toBeNull()
    } finally {
      await context.close()
    }
  })
})
