/**
 * HADESK-242: In the redesigned Portal sidebar, a running chat must display an unmistakable
 * active indicator (animated running arc + braille spinner + full-ink title) distinct from a
 * finished unread chat (static green dot, no arc) and an idle chat, without shifting the shared
 * title column, and a collapsed agent card must surface active work inside it.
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

test('Portal sidebar distinguishes running chats from unread and idle chats, including when folded', async () => {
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

      await expect(runningRow).toBeVisible({ timeout: 30_000 })
      await expect(runningRow).toHaveAttribute('data-working', 'true')
      await expect(runningRow.locator('.arc-border.arc-row')).toBeVisible()
      await expect(runningRow.locator('.portal-row-mark[data-state="working"] .portal-row-spinner')).toBeVisible()

      await expect(unreadRow.locator('.portal-row-mark[data-state="unread"]')).toBeVisible({ timeout: 30_000 })
      await expect(unreadRow).not.toHaveAttribute('data-working', 'true')
      await expect(unreadRow.locator('.arc-border.arc-row')).toHaveCount(0)
      await expect(unreadRow.locator('.portal-row-spinner')).toHaveCount(0)

      await expect(idleRow.locator('.portal-row-mark[data-state="idle"]')).toBeVisible()
      await expect(idleRow.locator('.arc-border.arc-row')).toHaveCount(0)
      await expect(idleRow.locator('.portal-row-spinner')).toHaveCount(0)

      // Verify visual geometry & color separation in real Chromium:
      // - Titles remain vertically aligned across spinner and dot rows (no horizontal shift).
      // - Running title ink matches full-ink unread brightness (not dimmed like idle).
      // - Running spinner color differs from unread green dot.
      const metrics = await page.evaluate(() => {
        const rows = Array.from(document.querySelectorAll<HTMLElement>('.portal-session-row'))
        const by = (needle: string) => rows.find(r => r.textContent?.includes(needle))!
        const rRun = by('U3-running')
        const rUnread = by('U2-unread')
        const rIdle = by('U1-idle')

        const titleX = (r: HTMLElement) =>
          r.querySelector<HTMLElement>('button')!.getBoundingClientRect().x

        const spinnerColor = getComputedStyle(rRun.querySelector<HTMLElement>('.portal-row-spinner')!).color

        const unreadDotBg = getComputedStyle(
          rUnread.querySelector<HTMLElement>('.portal-row-mark[data-state="unread"] > span > span')!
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

      // 4. Collapsing the agent card surfaces the running indicator on the heading.
      const collapseBtn = page.locator('.portal-agent-collapse').first()
      await collapseBtn.click()
      const heading = page.locator('[data-slot="agent-heading"]').first()
      await expect(heading).toHaveAttribute('data-working', 'true')
      await expect(heading.locator('.arc-border.arc-row')).toBeVisible()
      await expect(heading.locator('[data-slot="collapsed-live-status"][data-state="working"] .portal-row-spinner')).toBeVisible()

      // Expand again and finish the running turn: running indicators clear cleanly.
      await collapseBtn.click()
      holdRunning.open()
      await expect(runningRow).not.toHaveAttribute('data-working', 'true', { timeout: 30_000 })
      await expect(runningRow.locator('.arc-border.arc-row')).toHaveCount(0)
      await expect(runningRow.locator('.portal-row-spinner')).toHaveCount(0)
    } finally {
      holdUnread.open()
      holdRunning.open()
    }
  })
})
