/**
 * HADESK-284: In the redesigned Portal sidebar, active chats render a calm leading glyph
 * (1.2s SVG spinner while working, 2.2s dotted ring while delegating/background, static dot
 * for needs-input/unread) plus a right-hand Simple/Advanced status label with zero `.arc-border.arc-row`,
 * zero horizontal title shift, zero hover reflow when `•••` replaces the status label, and a
 * collapsed-agent roll-up ("1 working") replacing the subtitle line in place.
 */

import { expect, type Locator, type Page, test } from '@playwright/test'

import { composer, recordWebSockets, send, webappLaunchLink, withWebapp } from './harness'
import { gate } from './provider'

async function startNewChat(page: Page): Promise<void> {
  await page.evaluate(() => {
    window.location.hash = '#/'
  })
  await expect(composer(page)).toBeVisible({ timeout: 30_000 })
}

function sidebarRow(page: Page, snippet: string): Locator {
  return page.locator('.portal-session-row', { hasText: snippet }).first()
}

test('Portal sidebar renders HADESK-284 glyphs, labels, zero border arcs, hover swap, and collapsed roll-up', async () => {
  test.setTimeout(300_000)
  const holdRunning = gate()
  const holdUnread = gate()

  await withWebapp('webapp-sidebar-active', async (sandbox, provider, browser) => {
    try {
      const context = await browser.newContext({ colorScheme: 'dark', viewport: { width: 1280, height: 860 } })
      await context.addInitScript(() => {
        localStorage.setItem(
          'hermes.desktop.guidance.v1',
          JSON.stringify({ firstTimeSplash: 'seen', renameSplash: 'not_applicable' })
        )
        localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
      })
      const page = await context.newPage()
      const ws = recordWebSockets(page)
      const viewport = page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()

      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })

      // 1. Seed a settled (idle) chat.
      provider.script('U1-idle', [{ text: ['Settled ', 'reply ', 'done.'] }])
      await send(page, 'U1-idle settled conversation', 'Enter', ws)
      await expect(viewport).toContainText('Settled reply done.', { timeout: 60_000 })
      await expect(sidebarRow(page, 'U1-idle')).toBeVisible({ timeout: 30_000 })
      await expect(sidebarRow(page, 'U1-idle')).not.toHaveAttribute('data-working', 'true', { timeout: 30_000 })

      // 2. Start a second chat that finishes while unwatched so it lands in `unread`.
      await startNewChat(page)
      provider.script('U2-unread', [
        { text: ['Finished ', 'while ', 'unwatched.'], holdAfterFirstChunk: holdUnread }
      ])
      await send(page, 'U2-unread unread conversation', 'Enter', ws)
      await provider.streamStarted('U2-unread', 0)
      await expect(sidebarRow(page, 'U2-unread')).toBeVisible({ timeout: 30_000 })

      // 3. Switch away to a third chat and start a turn that stays actively running.
      await startNewChat(page)
      holdUnread.open()
      provider.script('U3-running', [
        { text: ['Working ', 'right ', 'now...'], holdAfterFirstChunk: holdRunning }
      ])
      await send(page, 'U3-running live conversation', 'Enter', ws)
      await provider.streamStarted('U3-running', 0)

      // Open U1-idle once so its read state is explicitly marked read, then switch to a fresh chat
      // and park the pointer off the sidebar so hover styling does not mask idle row ink.
      await sidebarRow(page, 'U1-idle').click()
      await expect(viewport).toContainText('Settled reply done.', { timeout: 30_000 })
      await page.mouse.move(640, 400)
      await startNewChat(page)

      const runningRow = sidebarRow(page, 'U3-running')
      const unreadRow = sidebarRow(page, 'U2-unread')
      const idleRow = sidebarRow(page, 'U1-idle')

      // Running row: leading SVG spinner, right-hand "Working" label, zero .arc-border.arc-row anywhere.
      await expect(runningRow).toBeVisible({ timeout: 30_000 })
      await expect(runningRow).toHaveAttribute('data-working', 'true')
      await expect(page.locator('.arc-border.arc-row')).toHaveCount(0)
      await expect(runningRow.locator('.portal-row-mark[data-state="working"] [data-glyph="spinner"]')).toBeVisible()
      await expect(runningRow.locator('[data-slot="session-meta"]')).toHaveText('Working')
      await expect(runningRow.locator('.portal-session-open')).toHaveAttribute('aria-label', /Working$/)

      // Unread row: full-ink still dot (primary ink, not green), timestamp, zero spinner/arc.
      await expect(unreadRow.locator('.portal-row-mark[data-state="unread"] [data-glyph="dot"]')).toBeVisible({
        timeout: 30_000
      })
      await expect(unreadRow).not.toHaveAttribute('data-working', 'true')
      await expect(unreadRow.locator('[data-glyph="spinner"]')).toHaveCount(0)

      // Idle row: quiet dot, timestamp, zero spinner/arc.
      await expect(idleRow.locator('.portal-row-mark[data-state="idle"]')).toBeVisible()
      await expect(idleRow.locator('[data-glyph="spinner"]')).toHaveCount(0)

      // Verify visual geometry & color separation in real Chromium:
      // - Titles remain vertically aligned across spinner and dot rows (no horizontal shift).
      // - Running title ink matches full-ink unread brightness (not dimmed like idle).
      // - Running spinner color (brand) differs from unread dot (primary text ink).
      // - Hovering the running row swaps the label to `•••` with zero row-height reflow.
      const beforeHoverHeight = (await runningRow.boundingBox())!.height
      const metrics = await page.evaluate(() => {
        const rows = Array.from(document.querySelectorAll<HTMLElement>('.portal-session-row'))
        const by = (needle: string) => rows.find(r => r.textContent?.includes(needle))!
        const rRun = by('U3-running')
        const rUnread = by('U2-unread')
        const rIdle = by('U1-idle')

        const titleX = (r: HTMLElement) =>
          r.querySelector<HTMLElement>('button')!.getBoundingClientRect().x

        const spinnerColor = getComputedStyle(rRun.querySelector<HTMLElement>('[data-glyph="spinner"]')!).color

        const unreadDotBg = getComputedStyle(
          rUnread.querySelector<HTMLElement>('.portal-indicator-dot--unread')!
        ).backgroundColor

        return {
          idleColor: getComputedStyle(rIdle).color,
          idleTitleX: titleX(rIdle),
          runColor: getComputedStyle(rRun).color,
          runTitleX: titleX(rRun),
          spinnerColor,
          unreadColor: getComputedStyle(rUnread).color,
          unreadDotBg,
          unreadTitleX: titleX(rUnread)
        }
      })

      expect(Math.abs(metrics.runTitleX - metrics.idleTitleX)).toBeLessThanOrEqual(1)
      expect(Math.abs(metrics.runTitleX - metrics.unreadTitleX)).toBeLessThanOrEqual(1)
      expect(metrics.runColor).toBe(metrics.unreadColor)
      expect(metrics.runColor).not.toBe(metrics.idleColor)
      expect(metrics.spinnerColor).not.toBe(metrics.unreadDotBg)

      await runningRow.hover()
      const hoverHeight = (await runningRow.boundingBox())!.height
      expect(Math.abs(hoverHeight - beforeHoverHeight)).toBeLessThanOrEqual(1)
      await page.mouse.move(640, 400)

      // 4. Collapsing the agent card replaces its subtitle with the roll-up ("1 working")
      //    with zero card height jump and zero `.arc-border.arc-row`.
      const heading = page.locator('[data-slot="agent-heading"]').first()
      const expandedCardHeight = (await heading.boundingBox())!.height
      const collapseBtn = page.locator('.portal-agent-collapse').first()
      await collapseBtn.click()

      await expect(heading).toHaveAttribute('data-working', 'true')
      await expect(page.locator('.arc-border.arc-row')).toHaveCount(0)
      await expect(heading.locator('[data-slot="collapsed-live-rollup"][data-state="working"]')).toContainText(
        '1 working'
      )
      await expect(heading.locator('.portal-agent-chat')).toHaveAttribute('aria-label', /1 working/)
      const collapsedCardHeight = (await heading.boundingBox())!.height
      expect(Math.abs(collapsedCardHeight - expandedCardHeight)).toBeLessThanOrEqual(1)

      // Expand again and finish the running turn: running indicators clear cleanly.
      await collapseBtn.click()
      holdRunning.open()
      await expect(runningRow).not.toHaveAttribute('data-working', 'true', { timeout: 30_000 })
      await expect(page.locator('.arc-border.arc-row')).toHaveCount(0)
      await expect(runningRow.locator('[data-glyph="spinner"]')).toHaveCount(0)
      await expect(runningRow.locator('[data-slot="session-meta"]')).not.toHaveText('Working')
    } finally {
      holdUnread.open()
      holdRunning.open()
    }
  })
})

test('HADESK-308: keyboard PageDown/PageUp scrolls an overflowing subagent popover from the focused row', async () => {
  test.setTimeout(300_000)
  const holdSubagents = gate()

  await withWebapp('webapp-sidebar-popover-kbd', async (sandbox, provider, browser) => {
    try {
      const context = await browser.newContext({ colorScheme: 'dark', viewport: { width: 1280, height: 440 } })
      await context.addInitScript(() => {
        localStorage.setItem(
          'hermes.desktop.guidance.v1',
          JSON.stringify({ firstTimeSplash: 'seen', renameSplash: 'not_applicable' })
        )
        localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
      })
      const page = await context.newPage()
      const ws = recordWebSockets(page)
      const viewport = page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()

      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })

      // 1. Seed a long settled chat so the visible transcript is genuinely scrollable on PageDown.
      const longReply = Array.from({ length: 45 }, (_, i) => `Transcript line ${i + 1} for scroll check.`).join('\n\n')
      provider.script('U1-long', [{ text: [longReply] }])
      await send(page, 'U1-long long settled chat', 'Enter', ws)
      await expect(viewport).toContainText('Transcript line 45', { timeout: 60_000 })
      await expect(sidebarRow(page, 'U1-long')).toBeVisible({ timeout: 30_000 })

      // 2. Start a second chat that delegates 10 parallel tasks held open on the scripted provider.
      const tasks = Array.from({ length: 10 }, (_, i) => ({
        goal: `SUBAGENT_GOAL_${i + 1}: Inspect module ${i + 1}`
      }))

      provider.scriptPrompt('subagent-hold', 'SUBAGENT_GOAL_', [
        { text: ['Subagent ', 'finished.'], holdAfterFirstChunk: holdSubagents }
      ])
      provider.script('U2-delegate', [
        { toolCalls: [{ args: { tasks }, name: 'delegate_task' }] },
        { text: ['All ten tasks completed.'] }
      ])

      await startNewChat(page)
      await send(page, 'U2-delegate fan out ten subagents', 'Enter', ws)

      const delegatingRow = sidebarRow(page, 'U2-delegate')
      await expect(delegatingRow).toBeVisible({ timeout: 30_000 })

      // Switch back to the long settled chat and scroll it to the top so any leaked PageDown is visible.
      await sidebarRow(page, 'U1-long').click()
      await expect(viewport).toContainText('Transcript line 45', { timeout: 30_000 })
      await page.mouse.move(700, 220)
      await page.mouse.wheel(0, -10000)
      await expect.poll(() => viewport.evaluate(el => el.scrollTop)).toBe(0)

      const transcriptOverflow = await viewport.evaluate(el => el.scrollHeight > el.clientHeight)
      expect(transcriptOverflow).toBe(true)

      // Wait for the delegating row's popover to hold all 10 live tasks once focused.
      // Blur before retrying if focus landed before the first subagent event made the row eligible.
      const delegatingBtn = delegatingRow.locator('.portal-session-open')
      await expect
        .poll(
          async () => {
            if ((await page.locator('[data-slot="subagent-popover"]').count()) === 0) {
              await delegatingBtn.blur()
              await delegatingBtn.focus()
            }

            return page.locator('.portal-subagent-popover-row').count()
          },
          { timeout: 60_000 }
        )
        .toBe(10)

      const tooltip = page.locator('[data-slot="subagent-popover"][role="tooltip"]')
      const list = tooltip.locator('.portal-subagent-popover-list')
      await expect(tooltip).toBeVisible()
      await expect(delegatingBtn).toHaveAttribute('aria-describedby', (await tooltip.getAttribute('id'))!)

      const initial = await list.evaluate(el => {
        const items = el.querySelectorAll<HTMLElement>('.portal-subagent-popover-row')
        const listRect = el.getBoundingClientRect()
        const lastRect = items[items.length - 1]!.getBoundingClientRect()

        return {
          clientHeight: el.clientHeight,
          lastBottom: lastRect.bottom,
          listBottom: listRect.bottom,
          scrollHeight: el.scrollHeight,
          scrollTop: el.scrollTop
        }
      })

      expect(initial.scrollHeight).toBeGreaterThan(initial.clientHeight)
      expect(initial.scrollTop).toBe(0)
      expect(initial.lastBottom).toBeGreaterThan(initial.listBottom + 1)

      // Press PageDown from the focused row until reaching the bottom: task 10 enters view,
      // focus remains on the row, and the background transcript stays at scrollTop 0.
      for (let i = 0; i < 4; i += 1) {
        await page.keyboard.press('PageDown')
      }

      const atBottom = await list.evaluate(el => {
        const items = el.querySelectorAll<HTMLElement>('.portal-subagent-popover-row')
        const listRect = el.getBoundingClientRect()
        const lastRect = items[items.length - 1]!.getBoundingClientRect()

        return {
          lastBottom: lastRect.bottom,
          lastTop: lastRect.top,
          listBottom: listRect.bottom,
          listTop: listRect.top,
          maxScrollTop: el.scrollHeight - el.clientHeight,
          scrollTop: el.scrollTop
        }
      })

      expect(atBottom.scrollTop).toBeGreaterThan(0)
      expect(Math.abs(atBottom.scrollTop - atBottom.maxScrollTop)).toBeLessThanOrEqual(1)
      expect(atBottom.lastTop).toBeGreaterThanOrEqual(atBottom.listTop - 1)
      expect(atBottom.lastBottom).toBeLessThanOrEqual(atBottom.listBottom + 1)
      expect(await viewport.evaluate(el => el.scrollTop)).toBe(0)
      expect(await delegatingBtn.evaluate(el => el.matches(':focus'))).toBe(true)

      // PageUp returns cleanly to the top without moving the transcript.
      for (let i = 0; i < 4; i += 1) {
        await page.keyboard.press('PageUp')
      }

      expect(await list.evaluate(el => el.scrollTop)).toBe(0)
      expect(await viewport.evaluate(el => el.scrollTop)).toBe(0)
      expect(await delegatingBtn.evaluate(el => el.matches(':focus'))).toBe(true)

      // Escape dismisses the tooltip; a subsequent PageDown resumes scrolling the conversation.
      await page.keyboard.press('Escape')
      await expect(tooltip).toHaveCount(0)
      await page.keyboard.press('PageDown')
      await expect.poll(async () => viewport.evaluate(el => el.scrollTop), { timeout: 5_000 }).toBeGreaterThan(0)
    } finally {
      holdSubagents.open()
    }
  })
})
