/**
 * Classic sidebar section heights saved by dragging the seams around Sessions
 * stay a preference the window can override (PR #130733 review):
 *
 *  - a shorter tall window shrinks the sections instead of scrolling the list;
 *  - a compact window (max-height 768px) drops the saved heights, so no saved
 *    box clips its rows or lets them spill onto the next section;
 *  - back in a tall window, the saved split returns.
 *
 * Real layout, which jsdom cannot give: the built Webapp renderer in Chromium
 * against a real gateway, with pinned, recent and Telegram sessions seeded.
 */

import { execFileSync } from 'node:child_process'
import * as path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { CLASSIC_SHELL, DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp } from './harness'

const PINNED_SEAM = 'Resize Pinned and Sessions'
const BOTTOM_SEAM = 'Resize Sessions'

const TALL = { width: 1280, height: 1200 }
const SHORTER_TALL = { width: 1280, height: 820 }
const COMPACT = { width: 1280, height: 700 }

// Mirrors section-resize.ts: Sessions' floor, and one row for a neighbour.
const SESSIONS_MIN_PX = 128
const NEIGHBOUR_MIN_PX = 32

function seedSessions(sandbox: Parameters<typeof coreAppEnv>[0]): void {
  const script = `
import os, sqlite3, time
from pathlib import Path
from gateway.owner_identity import host_owner_subject
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence_assembly import open_persistence, profile_scope

home = Path(os.environ["HERMES_HOME"])
owner = host_owner_subject()
now = time.time()
token = set_hermes_home_override(home)
try:
    with open_persistence(profile_scope(home=home)) as db:
        db.sessions.get("__init__")
    conn = sqlite3.connect(str(home / "state.db"))
    try:
        def insert(sid, source, title, ts, pinned):
            conn.execute(
                "INSERT INTO sessions (id, source, user_id, model, started_at, last_activity_at, title, "
                "message_count, tool_call_count, input_tokens, output_tokens, pinned, archived) "
                "VALUES (?, ?, ?, 'mock-model', ?, ?, ?, 2, 0, 100, 50, ?, 0)",
                (sid, source, owner, ts, ts, title, pinned),
            )
            conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
                (sid, f"Seed note for {title}", ts),
            )

        for i in range(6):
            insert(f"pin-{i}", "desktop", f"Pinned chat {i}", now - 100 - i, 1)
        for i in range(30):
            insert(f"recent-{i}", "desktop", f"Recent chat {i}", now - 200 - i * 10, 0)
        for i in range(8):
            insert(f"tg-{i}", "telegram", f"Telegram thread {i}", now - 300 - i * 10, 0)
        conn.commit()
    finally:
        conn.close()
finally:
    reset_hermes_home_override(token)
`

  execFileSync(process.env.HERMES_E2E_PYTHON || 'python3', ['-c', script], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env: coreAppEnv(sandbox),
    timeout: 60_000
  })
}

/** PR before/after shots, only when a directory is given (as in webapp-backend-update-track). */
async function maybeShot(page: Page, name: string): Promise<void> {
  const dir = process.env.HADESK_360_SHOT_DIR

  if (dir) {
    await page.screenshot({ path: path.join(dir, `sidebar-section-resize-${name}.png`) })
  }
}

interface SectionLayout {
  /** How far the whole section list scrolls; 0 means every section fits. */
  outerScroll: number
  /** A section's bottom edge past the next one's top, in px (0 when they tile). */
  overlap: number
  pinnedBody: { height: number; hidden: number }
  sessions: number
  bottom: { height: number; hidden: number }
}

async function sectionLayout(page: Page): Promise<SectionLayout> {
  return page.evaluate(() => {
    const list = document.querySelector<HTMLElement>('[data-sessions-mode]')!
    const pick = (id: string) => list.querySelector<HTMLElement>(`[data-sidebar-section="${id}"]`)!
    const [pinned, sessions, bottom] = ['pinned', 'sessions', 'bottom'].map(pick)
    const pinnedBody = pinned.querySelector<HTMLElement>('[data-sidebar="group-content"]')!
    const rect = (el: HTMLElement) => el.getBoundingClientRect()

    return {
      outerScroll: list.scrollHeight - list.clientHeight,
      overlap: Math.max(0, rect(pinned).bottom - rect(sessions).top, rect(sessions).bottom - rect(bottom).top),
      pinnedBody: { height: rect(pinnedBody).height, hidden: pinnedBody.scrollHeight - pinnedBody.clientHeight },
      sessions: rect(sessions).height,
      bottom: { height: rect(bottom).height, hidden: bottom.scrollHeight - bottom.clientHeight }
    }
  })
}

const listVar = (page: Page, name: string) =>
  page.evaluate(n => document.querySelector<HTMLElement>('[data-sessions-mode]')!.style.getPropertyValue(n), name)

/** Drags a seam by `dy` px and waits until the release saved the neighbour's height. */
async function dragSeam(page: Page, name: string, dy: number, savedVar: string): Promise<void> {
  const before = await listVar(page, savedVar)
  const seam = page.getByRole('separator', { name })
  // hover() waits until the seam is stable and is what the pointer hits: the
  // boot screen is still fading out over the sidebar after its rows render.
  await seam.hover()
  const box = (await seam.boundingBox())!
  const x = box.x + box.width / 2
  const y = box.y + box.height / 2

  await page.mouse.move(x, y)
  await page.mouse.down()
  await page.mouse.move(x, y + dy, { steps: 8 })
  await page.mouse.up()
  await expect.poll(() => listVar(page, savedVar), { message: `${name} saved a height` }).not.toBe(before)
}

test('saved sidebar section heights give way to a shorter or compact window and return when it is tall again', async () => {
  await withWebapp('sidebar-section-resize', async (sandbox, _provider, browser) => {
    seedSessions(sandbox)
    seedUiPreferences(sandbox.hermesHome, {
      ...CLASSIC_SHELL,
      ...DISCOVERY_SPLASHES_SEEN,
      'hermes.desktop.guidance.v1': JSON.stringify({
        checkIn: 'dismissed',
        firstTimeSplash: 'seen',
        renameSplash: 'not_applicable',
        usageStatsOffer: 'cleared'
      })
    })

    const context = await browser.newContext({ reducedMotion: 'reduce', viewport: TALL })

    try {
      const page = await context.newPage()

      await page.goto(webappLaunchLink(sandbox))
      await expect(page.locator('html')).not.toHaveAttribute('data-shell', 'portal', { timeout: 60_000 })
      await expect(page.getByRole('separator', { name: PINNED_SEAM })).toBeVisible({ timeout: 60_000 })
      await expect(page.getByRole('separator', { name: BOTTOM_SEAM })).toBeVisible()
      // Drag only once every section has its rows: a list still filling in
      // moves the seams under the pointer.
      await expect(page.getByText('Pinned chat 5', { exact: true })).toBeVisible()
      await expect(page.getByText('Recent chat 0', { exact: true })).toBeVisible()
      await expect(page.locator('[data-sidebar-section="bottom"]')).toContainText(/telegram/i)

      // A short Pinned and a tall bottom block: the saved split the narrower
      // windows below must not honour literally.
      await dragSeam(page, PINNED_SEAM, -90, '--sidebar-pinned-h')
      await dragSeam(page, BOTTOM_SEAM, -160, '--sidebar-bottom-h')
      const saved = await sectionLayout(page)
      await maybeShot(page, 'tall-saved')

      expect(saved.outerScroll, 'the drag itself never scrolls the list').toBeLessThanOrEqual(1)
      expect(saved.pinnedBody.hidden, 'Pinned now scrolls inside its shortened body').toBeGreaterThan(0)

      await page.setViewportSize(SHORTER_TALL)
      await expect(page.getByRole('separator', { name: PINNED_SEAM })).toBeVisible()
      const shorter = await sectionLayout(page)
      await maybeShot(page, 'shorter-tall')

      expect(shorter.outerScroll, 'a shorter tall window shrinks the sections, not scrolls the list').toBeLessThanOrEqual(
        1
      )
      expect(shorter.overlap).toBeLessThanOrEqual(0.5)
      expect(shorter.sessions).toBeGreaterThanOrEqual(SESSIONS_MIN_PX - 0.5)
      expect(shorter.pinnedBody.height).toBeGreaterThanOrEqual(NEIGHBOUR_MIN_PX - 0.5)
      expect(shorter.bottom.height).toBeGreaterThanOrEqual(NEIGHBOUR_MIN_PX - 0.5)

      await page.setViewportSize(COMPACT)
      await expect(page.getByRole('separator', { name: PINNED_SEAM })).toBeHidden()
      const compact = await sectionLayout(page)
      await maybeShot(page, 'compact')

      expect(compact.pinnedBody.hidden, 'compact shows every pinned row at natural height').toBeLessThanOrEqual(1)
      expect(compact.bottom.hidden, 'compact shows the bottom block at natural height').toBeLessThanOrEqual(1)
      expect(compact.overlap, 'no saved box lets rows spill onto the next section').toBeLessThanOrEqual(0.5)

      await page.setViewportSize(TALL)
      await expect(page.getByRole('separator', { name: PINNED_SEAM })).toBeVisible()
      const restored = await sectionLayout(page)

      expect(restored.pinnedBody.height).toBeCloseTo(saved.pinnedBody.height, 0)
      expect(restored.bottom.height).toBeCloseTo(saved.bottom.height, 0)
      expect(restored.outerScroll).toBeLessThanOrEqual(1)
    } finally {
      await context.close()
    }
  })
})
